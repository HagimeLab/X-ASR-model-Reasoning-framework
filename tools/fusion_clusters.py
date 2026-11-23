"""分簇量化融合收益：大张量簇省访存，小张量簇省 dispatch。"""
import json, sys, collections

EW = {'Sub','Add','Mul','Max','Abs','Neg','Exp','Log','Where','Equal','Sigmoid','Tanh','Pow','Div'}
OVERHEAD_US = 98.0  # profiling 每事件固定开销

def numel(d):
    for t,s in d.items():
        n=1
        for x in s: n*=x
        return n
    return 0

def main():
    ev=json.load(open(sys.argv[1],encoding='utf-8'))
    chunks=int(sys.argv[sys.argv.index('--chunks')+1]) if '--chunks' in sys.argv else 32
    nodes=[e for e in ev if e.get('cat')=='Node' and e.get('name','').endswith('_kernel_time')]
    # 按前缀聚合：dur, n, 最大 numel, op 集合
    cl=collections.defaultdict(lambda:[0.0,0,0,set()])
    for e in nodes:
        a=e.get('args',{}); op=a.get('op_name')
        if op not in EW: continue
        nm=e['name'].replace('_kernel_time','')
        p=nm.rsplit('/',1)[0]
        its=a.get('input_type_shape') or []
        ne=numel(its[0]) if its else 0
        r=cl[p]; r[0]+=e.get('dur',0); r[1]+=1; r[2]=max(r[2],ne); r[3].add(op)
    print(f"{'前缀':32s} {'prof ms/ch':>10s} {'op/ch':>6s} {'maxN':>9s} {'real ms/ch':>10s}")
    rows=[]
    for p,(d,n,ne,ops) in cl.items():
        dch=d/chunks/1000; nch=n//chunks
        real=dch - nch*OVERHEAD_US/1000
        rows.append((p,dch,nch,ne,real,ops))
    for p,dch,nch,ne,real,ops in sorted(rows,key=lambda r:-r[1])[:28]:
        print(f"{p or '(root)':32s} {dch:10.2f} {nch:6d} {ne:9d} {real:10.2f}")
    # 代表簇形状明细
    print('\n=== 代表簇 input shape ===')
    seen=set()
    for e in nodes:
        a=e.get('args',{}); nm=e['name'].replace('_kernel_time','')
        p=nm.rsplit('/',1)[0]
        if p in ('/activation','/conv/conv.9','/feed_forward3/out_proj','/feed_forward1/out_proj') and p not in seen:
            if a.get('op_name')=='Exp':
                seen.add(p)
                print(f"  {p}: Exp in={a.get('input_type_shape')} out={a.get('output_type_shape')}")

if __name__=='__main__':
    main()