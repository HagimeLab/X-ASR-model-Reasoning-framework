"""双向连通分量提取 Swoosh 簇：从 Exp 锚点同时向输入/输出方向生长，
只穿过 EW op，停在非 EW 边界。捕获完整簇（含正向 Log/Add 链）。
"""
import onnx, json, collections
from onnx import numpy_helper

MODEL = r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx'
OUT = r'D:\desktop\加速推理框架\work_kernel\swoosh_full.json'
EW = {'Sub','Mul','Max','Abs','Neg','Exp','Add','Log'}

def main():
    m = onnx.load(MODEL, load_external_data=False)
    g = m.graph
    producer = {o:n for n in g.node for o in n.output}
    consumers = collections.defaultdict(list)
    for n in g.node:
        for i in n.input: consumers[i].append(n)
    ini = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    const_val = {}
    for n in g.node:
        if n.op_type=='Constant':
            for a in n.attribute:
                if a.name=='value': const_val[n.output[0]]=numpy_helper.to_array(a.t).tolist()
    def get_const(t):
        if t in const_val: return const_val[t]
        if t in ini: return ini[t].tolist()
        return None

    assigned = set()
    clusters = []
    for anchor in g.node:
        if anchor.op_type!='Exp' or anchor.name in assigned: continue
        comp = set()
        stack=[anchor]
        while stack:
            n=stack.pop()
            if n.name in comp: continue
            comp.add(n.name)
            # 反向
            for i in n.input:
                if get_const(i) is not None: continue
                p=producer.get(i)
                if p is not None and p.op_type in EW and p.name not in comp:
                    stack.append(p)
            # 正向
            for o in n.output:
                for c in consumers.get(o,[]):
                    if c.op_type in EW and c.name not in comp:
                        stack.append(c)
        assigned |= comp
        nodes=[n for n in g.node if n.name in comp]
        ext_in=set(); ext_out=set(); consts={}
        for n in nodes:
            for i in n.input:
                cv=get_const(i)
                if cv is not None: consts[i]=cv
                else:
                    p=producer.get(i)
                    if p is None or p.name not in comp: ext_in.add(i)
            for o in n.output:
                for c in consumers.get(o,[]):
                    if c.name not in comp: ext_out.add(o)
                if not consumers.get(o): ext_out.add(o)
        clusters.append({
            'anchor':anchor.name,'prefix':anchor.name.rsplit('/',1)[0],
            'n_nodes':len(nodes),'ops':sorted(n.op_type for n in nodes),
            'ext_in':sorted(ext_in),'ext_out':sorted(ext_out),
            'const_keys':sorted(consts.keys()),
            'nodes':[{'name':n.name,'op':n.op_type,'in':list(n.input),'out':list(n.output)} for n in nodes],
            'consts':consts,
        })
    pat=collections.Counter((c['n_nodes'],tuple(c['ops'])) for c in clusters)
    print('=== 完整簇 pattern（节点数, op多重集）===')
    for (nn,ops),cnt in pat.most_common():
        print(f'  {cnt:3d} 簇  {nn}节点: {ops}')
    print('总簇数:',len(clusters))
    shown=set()
    for c in clusters:
        key=(c['n_nodes'],tuple(c['ops']))
        if key in shown: continue
        shown.add(key)
        print(f"\n--- 代表 {c['anchor']} ({c['n_nodes']}节点) ---")
        print('  ext_in :',c['ext_in'])
        print('  ext_out:',c['ext_out'])
        print('  常量键 :',c['const_keys'])
        print('  节点链 :')
        for n in c['nodes']:
            print(f"    {n['op']:6s} {n['name']}")
    json.dump(clusters,open(OUT,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('\n已导出',OUT)

if __name__=='__main__':
    main()