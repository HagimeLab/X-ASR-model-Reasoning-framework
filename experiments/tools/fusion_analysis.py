"""算子融合收益量化：按模块前缀聚合 elementwise 耗时，
对 Swoosh 簇用访存模型估算融合后耗时与节省。
用法：python fusion_analysis.py <profile.json> [--chunks 32]
"""
import json, sys, collections

EW = {'Sub','Add','Mul','Max','Abs','Neg','Exp','Log','Where','Equal',
      'Sigmoid','Tanh','Pow','Div'}

def shape_numel(d):
    for t, s in d.items():
        n = 1
        for x in s:
            n *= x
        return n
    return 0

def main():
    path = sys.argv[1]
    chunks = int(sys.argv[sys.argv.index('--chunks')+1]) if '--chunks' in sys.argv else 32
    ev = json.load(open(path, encoding='utf-8'))
    nodes = [e for e in ev if e.get('cat')=='Node' and e.get('name','').endswith('_kernel_time')]
    pre = collections.defaultdict(lambda:[0.0,0])
    for e in nodes:
        a=e.get('args',{}); op=a.get('op_name')
        if op in EW:
            nm=e['name'].replace('_kernel_time','')
            p=nm.rsplit('/',1)[0]
            pre[p][0]+=e.get('dur',0); pre[p][1]+=1
    tot=sum(v[0] for v in pre.values())
    print(f'elementwise 总 profiled: {tot/1000:.0f}ms  ({tot/1000/chunks:.1f}ms/chunk)')
    print('=== top20 模块前缀（profiled）===')
    for p,(d,n) in sorted(pre.items(),key=lambda kv:-kv[1][0])[:20]:
        print(f'  {d/1000:7.1f}ms  n={n:5d} ({n//chunks:3d}/chunk)  {p}')

    # /activation/ 簇逐 op
    print('\n=== /activation/ 簇逐节点（ms/chunk, profiled）===')
    act_dur=0; act_n=0; numel=0
    for e in nodes:
        a=e.get('args',{}); nm=e['name'].replace('_kernel_time','')
        if nm.startswith('/activation/') and a.get('op_name') in EW:
            its=a.get('input_type_shape') or []
            ne = shape_numel(its[0]) if its else 0
            numel=max(numel,ne)
            d=e['dur']/chunks/1000
            act_dur+=d; act_n+=1
            print(f"  {a['op_name']:10s} {d:6.3f}  numel={ne}")
    print(f'  簇合计 {act_dur:.2f}ms/chunk(profiled), {act_n} ops, 张量 {numel} 元素')

    # 访存模型：Swoosh 12 op = 26N passes（10 个 2-pass + 2 个 3-pass），fp32
    # 融合后 = 2N passes。Exp/Log  transcendental 计算另计。
    N=numel
    traffic_cur = 26*N*4/1e6   # MB
    traffic_fused = 2*N*4/1e6
    print(f'\n=== 访存模型（/activation/ 簇，N={N}）===')
    print(f'  当前访存 {traffic_cur:.1f}MB/chunk（26N passes）')
    print(f'  融合后   {traffic_fused:.1f}MB/chunk（2N passes）→ {traffic_cur/traffic_fused:.0f}× 减少')
    for bw in (6,10,15):
        print(f'  @ {bw}GB/s: 当前 {traffic_cur/bw:.2f}ms → 融合 {traffic_fused/bw:.2f}ms（纯访存下界）')

    # 全模型 Swoosh 簇总节省估算：用 profiled elementwise 总时间 × 可融合比例
    # 99 簇 × 12 op = 1188 节点；elementwise 总节点数
    ew_n=sum(v[1] for v in pre.values())
    print(f'\nelementwise 总节点 {ew_n}（{ew_n//chunks}/chunk），其中 Swoosh 簇约 99×12=1188/chunk')

if __name__=='__main__':
    main()