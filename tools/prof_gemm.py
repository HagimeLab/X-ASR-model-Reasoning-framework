"""从 ORT profile 的 input/output_type_shape 精确反推 GEMM MAC 与达成率。
用法：python prof_gemm.py <profile.json> [--chunks 32]
对 DynamicQuantizeMatMul / MatMulIntegerToFloat / MatMul 三类：
  MACs = prod(batch_dims) * K * N（A=[...,M,K], C=[...,M,N]）
  GMAC/s = sum(MACs) / sum(dur)
注意：profiling 开销≈每事件固定 ~100us，大 GEMM 节点失真小；
小节点（elementwise）失真大，本脚本只算 GEMM。
"""
import json, sys, collections, math

def shape_of(d):
    # input_type_shape: [{"float": [1,96,2432]}, ...]
    for t, s in d.items():
        return s
    return None

def main():
    path = sys.argv[1]
    chunks = 32
    if "--chunks" in sys.argv:
        chunks = int(sys.argv[sys.argv.index("--chunks") + 1])
    ev = json.load(open(path, encoding="utf-8"))
    nodes = [e for e in ev if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time")]
    GEMM = {"DynamicQuantizeMatMul", "MatMulIntegerToFloat", "MatMul"}
    per_op = collections.defaultdict(lambda: [0.0, 0.0, 0])  # macs, dur_us, n
    per_node = collections.defaultdict(lambda: [0.0, 0.0, 0, None])
    skipped = collections.Counter()
    for e in nodes:
        a = e.get("args", {})
        op = a.get("op_name")
        if op not in GEMM:
            continue
        its = a.get("input_type_shape") or []
        ots = a.get("output_type_shape") or []
        if not its or not ots:
            skipped[op] += 1
            continue
        A = shape_of(its[0]); C = shape_of(ots[0])
        if not A or not C or len(A) < 2 or len(C) < 2:
            skipped[op] += 1
            continue
        M, K = A[-2], A[-1]
        N = C[-1]
        batch = math.prod(A[:-2]) if len(A) > 2 else 1
        macs = batch * M * K * N
        dur = e.get("dur", 0)
        per_op[op][0] += macs; per_op[op][1] += dur; per_op[op][2] += 1
        nm = e["name"].replace("_kernel_time", "")
        r = per_node[nm]; r[0] += macs; r[1] += dur; r[2] += 1; r[3] = (A, C)
    print(f"chunks={chunks}")
    tot_m = tot_d = 0
    for op, (m, d, n) in sorted(per_op.items(), key=lambda kv: -kv[1][1]):
        tot_m += m; tot_d += d
        print(f"{op:26s} {m/1e9:8.3f} GMAC total | {d/1000:9.1f} ms | "
              f"{m/1e9/(d/1e6):6.2f} GMAC/s | {m/chunks/1e9:.3f} GMAC/chunk | n={n} ({n//chunks}/chunk)")
    print(f"{'GEMM合计':26s} {tot_m/1e9:8.3f} GMAC total | {tot_d/1000:9.1f} ms | "
          f"{tot_m/1e9/(tot_d/1e6):6.2f} GMAC/s | {tot_m/chunks/1e9:.3f} GMAC/chunk")
    if skipped:
        print("缺形状跳过:", dict(skipped))
    print("\nTop15 GEMM 节点（按总耗时）:")
    for nm, (m, d, n, shp) in sorted(per_node.items(), key=lambda kv: -kv[1][1])[:15]:
        A, C = shp
        print(f"{d/1000:8.1f}ms {m/1e9/(d/1e6):6.2f} GMAC/s  A={A} C={C}  {nm}")

if __name__ == "__main__":
    main()