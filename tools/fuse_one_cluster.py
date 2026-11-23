"""最小实验：仅处理 1 个 conv 簇。
mode=fuse：用 com.xasr:SwooshR 单节点替换（当前漂移的那条）
mode=verbatim：把该簇 12 节点原样重写（同 op/常量/张量名，只改 node name）——零语义变化
用法：python fuse_one_cluster.py fuse|verbatim
"""
import onnx, json, sys
from onnx import helper

MODEL = r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx'
CLUSTERS = r'D:\desktop\加速推理框架\work_kernel\swoosh_full.json'
ANCHOR = '/conv/conv.3/Exp'

mode = sys.argv[1] if len(sys.argv) > 1 else 'fuse'
OUT = rf'D:\desktop\加速推理框架\work_kernel\models\enc_one_{mode}.onnx'


def scalar(v):
    return float(v[0]) if isinstance(v, list) else float(v)


def const_input(n, consts):
    for i in n['in']:
        if i in consts:
            return scalar(consts[i])
    return None


cl = json.load(open(CLUSTERS, encoding='utf-8'))
c = next(x for x in cl if x['anchor'] == ANCHOR and x['n_nodes'] == 12)
m = onnx.load(MODEL, load_external_data=False)
g = m.graph
orig = list(g.node)
idx_of = {n.name: i for i, n in enumerate(orig)}
names = {n['name'] for n in c['nodes']}
first = min(idx_of[nm] for nm in names)

if mode == 'fuse':
    nodes = c['nodes']; consts = c['consts']
    x = c['ext_in'][0]; out = c['ext_out'][0]
    exp_out = next(n['out'][0] for n in nodes if n['op'] == 'Exp')
    p = {}
    for n in nodes:
        if n['op'] == 'Sub' and x in n['in']:
            p['c0'] = const_input(n, consts)
        if n['op'] == 'Mul' and x in n['in']:
            p['k4'] = const_input(n, consts)
        if n['op'] == 'Max':
            p['k1'] = const_input(n, consts)
        if n['op'] == 'Add' and exp_out in n['in']:
            p['k0'] = const_input(n, consts)
        if out in n['out']:
            p['c5'] = const_input(n, consts)
    nn = helper.make_node('SwooshR', [x], [out], name=c['anchor'] + '_one', domain='com.xasr', **p)
    print('params', p)
    replaced = [nn]
else:
    # verbatim：同 op / 同 in-out / 同常量引用，仅 node name 加 _vb
    replaced = []
    for n in c['nodes']:
        replaced.append(helper.make_node(n['op'], n['in'], n['out'], name=n['name'] + '_vb'))

rebuilt = []
for i, n in enumerate(orig):
    if i == first:
        rebuilt.extend(replaced)
    if n.name in names:
        continue
    rebuilt.append(n)
del g.node[:]
g.node.extend(rebuilt)
if mode == 'fuse' and not any(o.domain == 'com.xasr' for o in m.opset_import):
    m.opset_import.append(helper.make_opsetid('com.xasr', 1))
onnx.checker.check_model(m)
onnx.save(m, OUT)
print('saved', OUT, 'nodes', len(g.node))
