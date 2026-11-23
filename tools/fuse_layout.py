"""图手术：布局链单趟拷贝融合（LayoutChain）。
把 enc_combo.onnx 里相邻的 Reshape>Transpose / Transpose>Reshape（长度 2、单消费者）
压成 com.xasr/LayoutChain 单 kernel（纯数据搬运 → 天然逐位）。

属性：mode(0=R>T,1=T>R)、perm、reshape_shape（直接取 Reshape 的常量 shape 输入，含 -1）。
动态 Concat 形状的 Reshape 试点跳过。

用法：python fuse_layout.py --limit 100 / --all
"""
import onnx, collections, argparse
from onnx import helper, numpy_helper

SRC = r'D:\desktop\加速推理框架\work_kernel\models\enc_combo.onnx'
OUT_PILOT = r'D:\desktop\加速推理框架\work_kernel\models\enc_ly100.onnx'
OUT_ALL = r'D:\desktop\加速推理框架\work_kernel\models\enc_lyall.onnx'
RT_INFO = r'C:\xasr-target\calib\out\fused\runtime_info.json'
RT = {'Transpose', 'Reshape'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()

    import json
    rt = json.load(open(RT_INFO))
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

    def dtype_of(nm):
        if nm in inits:
            return inits[nm].data_type
        if nm in rt:
            return rt[nm][1]
        return None

    def const_shape(nm):
        """Reshape 的 shape 输入若为常量 initializer/Constant，返回 ints（含 -1）；否则 None。"""
        t = inits.get(nm)
        if t is None:
            p = prod.get(nm)
            if p is not None and p.op_type == 'Constant':
                for a in p.attribute:
                    if a.name == 'value':
                        t = a.t
        if t is None or t.data_type not in (onnx.TensorProto.INT64, onnx.TensorProto.INT32):
            return None
        arr = numpy_helper.to_array(t).reshape(-1)
        return [int(x) for x in arr]

    def perm_of(n):
        for a in n.attribute:
            if a.name == 'perm':
                return [int(x) for x in a.ints]
        return list(range(len(rt.get(n.output[0], [[], 1])[0])))

    # 极大 RT 链
    chains = []
    for n in orig:
        if n.op_type not in RT:
            continue
        p = prod.get(n.input[0]) if n.input else None
        if p is not None and p.op_type in RT and len(p.output) == 1 and len(cons[p.output[0]]) == 1 and cons[p.output[0]][0] is n:
            continue
        seq = [n]
        cur = n
        while len(cur.output) == 1:
            us = cons[cur.output[0]]
            if len(us) == 1 and us[0].op_type in RT:
                cur = us[0]
                seq.append(cur)
            else:
                break
        if len(seq) >= 2:
            chains.append(seq)

    fused = []
    skipped = collections.Counter()
    for seq in chains:
        if len(seq) != 2:
            skipped['非长度2'] += 1
            continue
        ops = [n.op_type for n in seq]
        if ops == ['Reshape', 'Transpose']:
            mode = 0
            rs, tr = seq
        elif ops == ['Transpose', 'Reshape']:
            mode = 1
            tr, rs = seq
        else:
            skipped['非法链型'] += 1
            continue
        head_in = seq[0].input[0]
        tail_out = seq[-1].output[0]
        if tail_out in graph_outs:
            skipped['尾是图输出'] += 1
            continue
        if dtype_of(head_in) != onnx.TensorProto.FLOAT:
            skipped['head非f32'] += 1
            continue
        # 中间张量单消费者（链尾输出可多消费者，但中间必须单）
        mid = seq[0].output[0]
        if len(cons[mid]) != 1:
            skipped['中间多消费者'] += 1
            continue
        rshape = const_shape(rs.input[1])
        if rshape is None:
            skipped['reshape动态形状'] += 1
            continue
        perm = perm_of(tr)
        if sorted(perm) != list(range(len(perm))):
            skipped['perm非法'] += 1
            continue
        fused.append((seq, mode, perm, rshape, head_in, tail_out))

    print('RT链:', len(chains), ' 可融:', len(fused), ' 跳过:', dict(skipped))
    take = fused if args.all else fused[:args.limit]
    out_path = args.out or (OUT_ALL if args.all else OUT_PILOT)

    remove = set()
    insert = {}
    idx_of = {id(n): i for i, n in enumerate(orig)}
    for j, (seq, mode, perm, rshape, head_in, tail_out) in enumerate(take):
        nn = helper.make_node(
            'LayoutChain', [head_in], [tail_out],
            name=f'layout_{j}', domain='com.xasr',
            mode=mode, perm=perm, reshape_shape=rshape)
        remove |= {id(n) for n in seq}
        insert.setdefault(idx_of[id(seq[0])], []).append(nn)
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

    # 符号秩 value_info：输出秩 = len(reshape_shape)；输入秩取运行时形状秩。
    vi_existing = {v.name: v for v in g.value_info}
    def set_sym_rank(nm, rank, tag):
        if nm in vi_existing:
            g.value_info.remove(vi_existing[nm])
        nv = helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, [f'{tag}_d{k}' for k in range(rank)])
        g.value_info.append(nv)
        vi_existing[nm] = nv
    for j, (seq, mode, perm, rshape, head_in, tail_out) in enumerate(take):
        set_sym_rank(tail_out, len(rshape), f'ly{j}_o')
        in_rank = len(rt[head_in][0]) if head_in in rt else len(rshape)
        set_sym_rank(head_in, in_rank, f'ly{j}_a')

    absorbed = sum(len(s[0]) for s in take)
    print(f'融合 {len(take)} 条链，吸收 {absorbed} 节点 → {len(take)} LayoutChain（净省 {absorbed - len(take)}）')
    onnx.checker.check_model(m)
    onnx.save(m, out_path)
    print('已保存', out_path)


if __name__ == '__main__':
    main()