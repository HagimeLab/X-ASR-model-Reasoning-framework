"""图手术 Phase 1：把 4 个干净的 12 节点 conv SwooshR 簇替换为 com.xasr:SwooshR 单节点。
单输入单输出、纯 fp32、无量化纠缠 → 最稳妥、可逐位一致。
常量按节点角色自动推导：c0=Sub(x,·) k4=Mul(x,·) k1=Max(·,z) k0=Add(·,exp) c5=输出Sub(·,·)。
用法：python fuse_swoosh.py [--phase1]  （默认 phase1=4 conv 簇）
"""
import onnx, json, sys
from onnx import helper, numpy_helper

MODEL = r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx'
CLUSTERS = r'D:\desktop\加速推理框架\work_kernel\swoosh_full.json'
OUT = r'D:\desktop\加速推理框架\work_kernel\models\enc_fused.onnx'

def scalar(v):
    if isinstance(v, list):
        assert len(v) == 1, f'期望标量常量，得到 {len(v)} 元素'
        return float(v[0])
    return float(v)

def derive_params(c):
    nodes = c['nodes']
    x = c['ext_in'][0]
    out = c['ext_out'][0]
    consts = c['consts']
    by_name = {n['name']: n for n in nodes}
    exp_out = next(n['out'][0] for n in nodes if n['op'] == 'Exp')
    def const_input(n):
        for i in n['in']:
            if i in consts:
                return scalar(consts[i])
        return None
    p = {}
    for n in nodes:
        if n['op'] == 'Sub' and x in n['in']:
            p['c0'] = const_input(n)
        if n['op'] == 'Mul' and x in n['in']:
            p['k4'] = const_input(n)
        if n['op'] == 'Max':
            p['k1'] = const_input(n)
        if n['op'] == 'Add' and exp_out in n['in']:
            p['k0'] = const_input(n)
        if out in n['out']:
            p['c5'] = const_input(n)
    assert all(k in p for k in ('c0','k1','k0','k4','c5')), f'{c["anchor"]} 常量推导不全: {p}'
    return p

def main():
    clusters = json.load(open(CLUSTERS, encoding='utf-8'))
    targets = [c for c in clusters if c['n_nodes'] == 12]
    print(f'Phase1 目标: {len(targets)} 个 12 节点 conv SwooshR 簇')
    m = onnx.load(MODEL, load_external_data=False)
    g = m.graph
    orig = list(g.node)
    idx_of = {n.name: i for i, n in enumerate(orig)}
    remove_names = set()
    new_nodes = []
    anchor_pos = {}  # 簇首节点原位置 -> 融合节点
    for c in targets:
        p = derive_params(c)
        print(f"  {c['anchor']:28s} c0={p['c0']} k1={p['k1']} k0={p['k0']} k4={p['k4']} c5={p['c5']}")
        print(f"      in={c['ext_in'][0]}  out={c['ext_out'][0]}")
        nn = helper.make_node(
            'SwooshR', inputs=[c['ext_in'][0]], outputs=[c['ext_out'][0]],
            name=c['anchor'] + '_fused', domain='com.xasr',
            c0=p['c0'], k1=p['k1'], k0=p['k0'], k4=p['k4'], c5=p['c5'],
        )
        new_nodes.append(nn)
        names = {n['name'] for n in c['nodes']}
        remove_names |= names
        first = min(idx_of[nm] for nm in names)
        anchor_pos[first] = nn
    # 按原顺序重建：簇首位置插入融合节点，其余簇节点删除 → 保持拓扑序
    rebuilt = []
    for i, n in enumerate(orig):
        if i in anchor_pos:
            rebuilt.append(anchor_pos[i])
        if n.name in remove_names:
            continue
        rebuilt.append(n)
    del g.node[:]
    g.node.extend(rebuilt)
    # 注册自定义域 opset
    if not any(o.domain == 'com.xasr' for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid('com.xasr', 1))
    print(f'移除 {len(remove_names)} 节点，新增 {len(new_nodes)} 个 SwooshR')
    onnx.checker.check_model(m)
    onnx.save(m, OUT)
    print('已保存', OUT)

if __name__ == '__main__':
    main()