"""从生产 encoder.onnx 提取全部 Swoosh 簇的精确拓扑+常量，导出 JSON。
从每个 Exp 节点反向 BFS，只穿过 Swoosh 的 elementwise op，
停在非 EW 生产者（Conv/MatMul 等）= 外部输入 x；Constant/initializer = 常量参数。
"""
import onnx, json, collections
from onnx import numpy_helper

MODEL = r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx'
OUT = r'D:\desktop\加速推理框架\work_kernel\swoosh_clusters.json'
EW = {'Sub','Mul','Max','Abs','Neg','Exp','Add','Log'}

def main():
    m = onnx.load(MODEL, load_external_data=False)
    g = m.graph
    producer = {}
    for n in g.node:
        for o in n.output:
            producer[o] = n
    ini = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    # 常量节点值
    const_val = {}
    for n in g.node:
        if n.op_type == 'Constant':
            for a in n.attribute:
                if a.name == 'value':
                    const_val[n.output[0]] = numpy_helper.to_array(a.t).tolist()
    def get_const(t):
        if t in const_val: return const_val[t]
        if t in ini: return ini[t].tolist()
        return None
    # 消费者 map
    consumers = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            consumers[i].append(n)

    clusters = []
    for anchor in g.node:
        if anchor.op_type != 'Exp':
            continue
        # BFS 反向收集 EW 节点
        seen = set()
        stack = [anchor]
        nodes = []
        ext_inputs = set()
        consts = {}
        while stack:
            n = stack.pop()
            if n.name in seen: continue
            seen.add(n.name)
            nodes.append(n)
            for i in n.input:
                cv = get_const(i)
                if cv is not None:
                    consts[i] = cv
                    continue
                p = producer.get(i)
                if p is not None and p.op_type in EW:
                    stack.append(p)
                else:
                    ext_inputs.add(i)
        # 簇的最终输出：被簇外节点消费的 EW 输出
        node_names = {n.name for n in nodes}
        final_outs = []
        for n in nodes:
            for o in n.output:
                for c in consumers.get(o, []):
                    if c.name not in node_names:
                        final_outs.append(o)
        clusters.append({
            'anchor': anchor.name,
            'prefix': anchor.name.rsplit('/',1)[0],
            'ops': sorted(n.op_type for n in nodes),
            'n_nodes': len(nodes),
            'ext_inputs': sorted(ext_inputs),
            'final_outputs': sorted(set(final_outs)),
            'constants': consts,
            'nodes': [{'name':n.name,'op':n.op_type,'in':list(n.input),'out':list(n.output)} for n in nodes],
        })
    # 按 op 多重集分类 pattern
    pat = collections.Counter(tuple(c['ops']) for c in clusters)
    print('=== pattern 种类 ===')
    for p, cnt in pat.most_common():
        print(f'  {cnt:3d} 簇: {p}')
    print(f'总簇数: {len(clusters)}')
    # 打印每类一个代表的外部输入/常量/输出
    shown = set()
    for c in clusters:
        key = tuple(c['ops'])
        if key in shown: continue
        shown.add(key)
        print(f"\n--- 代表 {c['anchor']} ({c['n_nodes']} nodes) ---")
        print('  ext_inputs:', c['ext_inputs'])
        print('  final_outputs:', c['final_outputs'])
        print('  constants:', {k: v for k,v in c['constants'].items()})
    json.dump(clusters, open(OUT,'w',encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'\n已导出 {OUT}')

if __name__=='__main__':
    main()