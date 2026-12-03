"""图手术：元素级链融合（ElementwiseChain）。
把 enc_combo.onnx 里连续的 Mul/Add/Sub（中间张量单消费者）压成 com.xasr/ElementwiseChain。

精度红线：逐元素、同序 f32 运算 → 逐位。为保逐位，Sub 的链张量必须是 input[0]
（acc - operand 才能保序）；Mul/Add 交换律下逐位不变，任意侧均可。

保守约束（试点）：
- 只融合 f32；算子数 >=2 的极大链
- 每个 operand 要么标量常量（initializer/Constant，1 元素），要么与链首形状完全一致（含符号维名）
- 形状未知（value_info 缺失）→ 跳过该链
- 链内张量不得是图输出

用法：
  python fuse_ewchain.py --limit 100   # 试点：前 100 条链
  python fuse_ewchain.py --all         # 全量
"""
import onnx, sys, collections, argparse, json
from onnx import helper, numpy_helper

SRC = r'D:\desktop\加速推理框架\work_kernel\models\enc_combo.onnx'
OUT_PILOT = r'D:\desktop\加速推理框架\work_kernel\models\enc_ew100.onnx'
OUT_ALL = r'D:\desktop\加速推理框架\work_kernel\models\enc_ewall.onnx'
# PC 真跑 enc_combo（Identity 替自定义算子、N=0 冷启动）导出的全部中间张量形状+dtype。
# 用它替代脆弱的 ONNX 静态推断（动态 Reshape/Expand 会级联断链）。
RT_INFO = r'C:\xasr-target\calib\out\fused\runtime_info.json'
PURE = {'Mul', 'Add', 'Sub'}
OPCODE = {'Mul': 0, 'Add': 1, 'Sub': 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()

    m = onnx.load(SRC, load_external_data=False)
    g = m.graph
    orig = list(g.node)
    prod = {o: n for n in orig for o in n.output}
    cons = collections.defaultdict(list)
    for n in orig:
        for i in n.input:
            cons[i].append(n)
    inits = {i.name: i for i in g.initializer}
    graph_outs = {o.name for o in g.output}
    rt = json.load(open(RT_INFO))
    # 图输入/输出的 dtype 兜底
    io_dtype = {}
    for v in list(g.input) + list(g.output):
        io_dtype[v.name] = v.type.tensor_type.elem_type

    def dtype_of(nm):
        if nm in inits:
            return inits[nm].data_type
        p = prod.get(nm)
        if p is not None and p.op_type == 'Constant':
            for a in p.attribute:
                if a.name == 'value':
                    return a.t.data_type
        if nm in rt:
            return rt[nm][1]
        return io_dtype.get(nm)

    def shape_of(nm):
        """形状签名（运行时真实形状）；未知返回 None，标量 ()。"""
        if nm in inits:
            return tuple(inits[nm].dims)
        p = prod.get(nm)
        if p is not None and p.op_type == 'Constant':
            for a in p.attribute:
                if a.name == 'value':
                    return tuple(a.t.dims)
            return None
        if nm in rt:
            return tuple(rt[nm][0])
        return None

    def const_scalar(nm):
        """标量 f32 常量值；非标量返回 None。"""
        t = None
        if nm in inits:
            t = inits[nm]
        else:
            p = prod.get(nm)
            if p is not None and p.op_type == 'Constant':
                for a in p.attribute:
                    if a.name == 'value':
                        t = a.t
        if t is None or t.data_type != onnx.TensorProto.FLOAT:
            return None
        if len(t.dims) > 0 and any(d != 1 for d in t.dims):
            return None
        arr = numpy_helper.to_array(t)
        if arr.size != 1:
            return None
        return float(arr.reshape(-1)[0])

    def fusable_edge(a, b):
        """a 的输出只被 b 消费，且都是 PURE f32；Sub 保序约束。"""
        if a.op_type not in PURE or b.op_type not in PURE:
            return False
        if len(a.output) != 1:
            return False
        out = a.output[0]
        if out in graph_outs:
            return False
        cs = cons[out]
        if len(cs) != 1 or cs[0] is not b:
            return False
        if dtype_of(out) != onnx.TensorProto.FLOAT:
            return False
        if b.op_type == 'Sub' and b.input[0] != out:
            return False  # operand - acc 无法用 acc OP operand 表达
        return True

    # 极大链：头节点 = 不作为任何可融合边的后继
    is_succ = set()
    edges = []
    for n in orig:
        if n.op_type not in PURE:
            continue
        for i in n.input:
            p = prod.get(i)
            if p is not None and fusable_edge(p, n):
                is_succ.add(id(n))
                edges.append((p, n))
    chains = []
    for n in orig:
        if n.op_type not in PURE or id(n) in is_succ:
            continue
        seq = [n]
        cur = n
        while True:
            out = cur.output[0]
            cs = cons[out]
            if len(cs) == 1 and fusable_edge(cur, cs[0]):
                cur = cs[0]
                seq.append(cur)
            else:
                break
        if len(seq) >= 2:
            chains.append(seq)

    print(f'可融合边 {len(edges)}，极大链 {len(chains)}')

    def bcast_ok(base, sh):
        """sh 可否按 numpy 后缀广播到 base，且至多一个非 1 维（内核约束）。
        符号维按名字相等判定。"""
        if sh is None or base is None:
            return False
        if sh == base or sh == () or sh == (1,):
            return True
        if len(sh) > len(base):
            return False
        # 后缀同布局（前缀全 1）→ contig，不限非 1 维个数
        off0 = len(base) - len(sh)
        if sh == base[off0:] and all(d == 1 for d in base[:off0]):
            return True
        def compat(a, b):
            return a == b or isinstance(a, str) or isinstance(b, str)
        # 同秩全维兼容 → 视为同形（内核按实际长度判 contig）
        if len(sh) == len(base) and all(compat(a, b) for a, b in zip(sh, base)):
            return True
        off = len(base) - len(sh)
        nonone = 0
        for j, d in enumerate(sh):
            if d == 1:
                continue
            if not compat(d, base[off + j]):
                return False
            nonone += 1
        return nonone <= 1

    # 逐链验证约束并编码
    fused = []
    skipped = collections.Counter()
    for seq in chains:
        head = seq[0]
        acc_name = head.input[0]
        operand0 = head.input[1]
        # Mul/Add 交换律逐位不变：让 numel 更大（全形）的一侧作 acc，
        # 另一侧作广播 operand。覆盖标量 acc 与“acc 是广播张量”两种形态。Sub 不可换。
        def numel(nm):
            s = shape_of(nm)
            if s is None:
                return -1
            n = 1
            for d in s:
                n *= d if isinstance(d, int) else 1
            return n
        if head.op_type in ('Mul', 'Add') and numel(acc_name) < numel(operand0):
            acc_name, operand0 = operand0, acc_name
            swapped = True
        else:
            swapped = False
        if dtype_of(acc_name) != onnx.TensorProto.FLOAT:
            skipped['head非f32'] += 1
            continue
        base_shape = shape_of(acc_name)
        if base_shape is None or base_shape == () or all(d == 1 for d in base_shape):
            skipped['head形状未知/标量'] += 1
            continue
        prog = []
        consts = []
        extra_inputs = []  # 张量 operand（去重）
        ok = True
        prev_out = None
        for k, nd in enumerate(seq):
            if k == 0:
                b = operand0
            else:
                # acc 是 prev_out；另一侧是 operand
                if nd.input[0] == prev_out:
                    b = nd.input[1]
                elif nd.input[1] == prev_out and nd.op_type in ('Mul', 'Add'):
                    b = nd.input[0]
                else:
                    ok = False
                    skipped['Sub保序不满足'] += 1
                    break
            cv = const_scalar(b)
            if cv is not None:
                src = -(len(consts) + 1)
                consts.append(cv)
            else:
                if dtype_of(b) != onnx.TensorProto.FLOAT:
                    ok = False
                    skipped['operand非f32'] += 1
                    break
                sh = shape_of(b)
                if not bcast_ok(base_shape, sh):
                    ok = False
                    skipped['operand形状不符/未知'] += 1
                    break
                if b == acc_name:
                    src = 0
                elif b in extra_inputs:
                    src = 1 + extra_inputs.index(b)
                else:
                    extra_inputs.append(b)
                    src = len(extra_inputs)
            prog.extend([OPCODE[nd.op_type], src])
            prev_out = nd.output[0]
        if not ok:
            continue
        fused.append((seq, acc_name, extra_inputs, prog, consts))

    print('通过约束的链:', len(fused), ' 跳过:', dict(skipped))
    take = fused if args.all else fused[:args.limit]
    out_path = args.out or (OUT_ALL if args.all else OUT_PILOT)

    remove = set()
    insert = {}
    idx_of = {id(n): i for i, n in enumerate(orig)}
    total_nodes = 0
    for j, (seq, acc_name, extra, prog, consts) in enumerate(take):
        final_out = seq[-1].output[0]
        nn = helper.make_node(
            'ElementwiseChain', [acc_name] + extra, [final_out],
            name=f'ewchain_{j}', domain='com.xasr',
            prog=prog)
        ca = onnx.AttributeProto()
        ca.name = 'consts'
        ca.type = onnx.AttributeProto.FLOATS
        ca.floats.extend(consts)
        nn.attribute.append(ca)
        remove |= {id(n) for n in seq}
        insert.setdefault(idx_of[id(seq[0])], []).append(nn)
        total_nodes += len(seq)
    rebuilt = []
    for i, n in enumerate(orig):
        if i in insert:
            rebuilt.extend(insert[i])
        if id(n) in remove:
            continue
        rebuilt.append(n)
    del g.node[:]
    g.node.extend(rebuilt)
    if not any(o.domain == 'com.xasr' for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid('com.xasr', 1))
    # ORT 形状壁垒：自定义算子输出在静态推断期 rank 未知（占位无形状），
    # 下游 MatMulInteger 等会报 wrong rank(0)。给链输出/输入补“符号秩”value_info
    # （只给秩，维度全符号；实际尺寸由内核 infer_shape 运行时复制输入0）。
    vi_existing = {v.name: v for v in g.value_info}
    def set_sym_rank(nm, tag):
        sh = shape_of(nm)
        if sh is None:
            return
        rank = len(sh)
        if nm in vi_existing:
            g.value_info.remove(vi_existing[nm])
        nv = helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, [f'{tag}_d{k}' for k in range(rank)])
        g.value_info.append(nv)
        vi_existing[nm] = nv
    for j, (seq, acc_name, extra, prog, consts) in enumerate(take):
        set_sym_rank(seq[-1].output[0], f'ew{j}_o')
        set_sym_rank(acc_name, f'ew{j}_a')
        for t, ex in enumerate(extra):
            set_sym_rank(ex, f'ew{j}_x{t}')
    print(f'融合 {len(take)} 条链，吸收 {total_nodes} 个节点 → {len(take)} 个 ElementwiseChain（净省 {total_nodes - len(take)}）')
    onnx.checker.check_model(m)
    onnx.save(m, out_path)
    print('已保存', out_path)


if __name__ == '__main__':
    main()
