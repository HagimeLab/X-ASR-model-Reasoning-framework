"""图手术 B 方案（保精度混合融合）：12 节点 conv SwooshR 簇 →
SwooshPre + Exp + Add + Log + SwooshPost（5 节点）。Exp/Add/Log 保留 ORT 原核 → 逐位一致。
复用原内部张量名（neg/max/mul/exp/add/log_out），保留节点无需改线。
删 9 个算术节点（Sub,Mul,Max,Sub_1,Abs,Neg,Add_1,Sub_2,Sub_3）。
用法：python fuse_swoosh_hybrid.py
"""
import onnx, json
from onnx import helper

MODEL = r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx'
CLUSTERS = r'D:\desktop\加速推理框架\work_kernel\swoosh_full.json'
OUT = r'D:\desktop\加速推理框架\work_kernel\models\enc_hybrid.onnx'


def scalar(v):
    if isinstance(v, list):
        assert len(v) == 1
        return float(v[0])
    return float(v)


def const_input(n, consts):
    for i in n['in']:
        if i in consts:
            return scalar(consts[i])
    return None


def main():
    clusters = json.load(open(CLUSTERS, encoding='utf-8'))
    targets = [c for c in clusters if c['n_nodes'] == 12]
    print(f'B 方案目标: {len(targets)} 个 12 节点 conv SwooshR 簇')
    m = onnx.load(MODEL, load_external_data=False)
    g = m.graph
    orig = list(g.node)
    idx_of = {n.name: i for i, n in enumerate(orig)}
    remove_names = set()
    insert_pos = {}  # 原位置 -> [插入节点]

    for c in targets:
        nodes = c['nodes']
        consts = c['consts']
        x = c['ext_in'][0]
        final_out = c['ext_out'][0]
        by_op = {}
        for n in nodes:
            by_op.setdefault(n['op'], []).append(n)
        neg_n = by_op['Neg'][0]
        max_n = by_op['Max'][0]
        mul_n = next(n for n in by_op['Mul'] if x in n['in'])
        exp_n = by_op['Exp'][0]
        exp_out = exp_n['out'][0]
        add_n = next(n for n in by_op['Add'] if exp_out in n['in'])  # k0+exp
        log_n = by_op['Log'][0]
        add1_n = next(n for n in by_op['Add'] if exp_out not in n['in'])  # max+log
        sub_n = next(n for n in by_op['Sub'] if x in n['in'])  # z=x-c0
        sub3_n = next(n for n in nodes if final_out in n['out'])
        neg_out, max_out, mul_out = neg_n['out'][0], max_n['out'][0], mul_n['out'][0]
        log_out = log_n['out'][0]
        c0 = const_input(sub_n, consts)
        k1 = const_input(max_n, consts)
        k4 = const_input(mul_n, consts)
        c5 = const_input(sub3_n, consts)
        assert all(v is not None for v in (c0, k1, k4, c5)), f'{c["anchor"]} 常量缺失'
        keep = {exp_n['name'], add_n['name'], log_n['name']}
        names = {n['name'] for n in nodes}
        remove_names |= (names - keep)
        pre = helper.make_node('SwooshPre', inputs=[x],
                               outputs=[neg_out, max_out, mul_out],
                               name=c['anchor'] + '_pre', domain='com.xasr',
                               c0=c0, k1=k1, k4=k4)
        post = helper.make_node('SwooshPost', inputs=[max_out, log_out, mul_out],
                                outputs=[final_out],
                                name=c['anchor'] + '_post', domain='com.xasr', c5=c5)
        first = min(idx_of[nm] for nm in names)
        insert_pos.setdefault(first, []).append(pre)
        insert_pos.setdefault(idx_of[add1_n['name']], []).append(post)
        print(f"  {c['anchor']:28s} c0={c0} k1={k1} k4={k4} c5={c5} keep=Exp/Add/Log")

    rebuilt = []
    for i, n in enumerate(orig):
        if i in insert_pos:
            rebuilt.extend(insert_pos[i])
        if n.name in remove_names:
            continue
        rebuilt.append(n)
    del g.node[:]
    g.node.extend(rebuilt)
    if not any(o.domain == 'com.xasr' for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid('com.xasr', 1))
    print(f'移除 {len(remove_names)} 算术节点，新增 {len(targets)*2} 个 SwooshPre/Post，保留 {len(targets)*3} 个 Exp/Add/Log')
    onnx.checker.check_model(m)
    onnx.save(m, OUT)
    print('已保存', OUT)


if __name__ == '__main__':
    main()