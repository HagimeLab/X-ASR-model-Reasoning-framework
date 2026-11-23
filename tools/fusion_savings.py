"""融合总收益：逐簇访存节省 + dispatch 节省。
标定：/activation/ N=700416 real=13.55ms，26N passes fp32。
纯访存有效带宽 BW 由 (real - exp/log计算) 反推；保守取 6.3 GB/s。
融合后每簇 = 2N 访存 + exp/log计算floor + launch；节省 = 24N 访存（上限 real-floor）。
"""
import json, sys, collections
EW={'Sub','Add','Mul','Max','Abs','Neg','Exp','Log','Where','Equal','Sigmoid','Tanh','Pow','Div'}
OH=98.0; BW=6.3e9; FLOOR=0.25  # 融合核 exp/log+launch 下界 ms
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
    cl=collections.defaultdict(lambda:[0.0,0,0,False])
    for e in nodes:
        a=e.get('args',{}); op=a.get('op_name')
        if op not in EW: continue
        nm=e['name'].replace('_kernel_time',''); p=nm.rsplit('/',1)[0]
        its=a.get('input_type_shape') or []
        ne=numel(its[0]) if its else 0
        r=cl[p]; r[0]+=e.get('dur',0); r[1]+=1; r[2]=max(r[2],ne)
        if op=='Exp': r[3]=True
    swoosh=[(p,r) for p,r in cl.items() if r[3]]
    tot_bw=0; tot_real=0; tot_nodes=0; tot_fused_nodes=0
    print(f"{'簇':30s} {'N':>8s} {'op':>3s} {'real ms':>8s} {'省ms':>7s}")
    for p,(d,n,ne,_) in sorted(swoosh,key=lambda pr:-pr[1][2]):
        nch=n//chunks; real=d/chunks/1000 - nch*OH/1000
        bw_save=24*ne*4/BW*1000
        save=max(0.0,min(bw_save, real-FLOOR))
        tot_bw+=save; tot_real+=real; tot_nodes+=nch; tot_fused_nodes+=1
        if ne>=100000 or p in('/feed_forward3/out_proj','/feed_forward1/out_proj'):
            print(f"{p:30s} {ne:8d} {nch:3d} {real:8.2f} {save:7.2f}")
    print(f"\nSwoosh 簇数={len(swoosh)}  总节点/chunk={tot_nodes} → 融合后={tot_fused_nodes}")
    print(f"  当前 real 合计={tot_real:.1f}ms/chunk")
    print(f"  访存节省合计={tot_bw:.1f}ms/chunk  ({tot_bw/244*100:.1f}% encode)")
    elim=tot_nodes-tot_fused_nodes
    for disp in (9.7,15,20):
        print(f"  +dispatch 省 {elim}节点×{disp}us = {elim*disp/1000:.1f}ms → 合计 {tot_bw+elim*disp/1000:.1f}ms ({(tot_bw+elim*disp/1000)/244*100:.1f}%)")
    # root 级（非 Swoosh）可融合链 dispatch 潜力
    root=cl.get('',[0,0,0,False])
    print(f"\n(root) 非Swoosh elementwise: {root[1]//chunks} op/chunk, real≈{root[0]/chunks/1000-root[1]//chunks*OH/1000:.1f}ms（dispatch主导，链融合另计）")

if __name__=='__main__':
    main()