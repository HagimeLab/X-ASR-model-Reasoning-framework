"""按节点名聚合 profile，找出真正的大头（单个节点跨 chunk 的累计耗时）。"""
import json, collections, sys

P = r"C:\xasr-target\calib\out\fused\prof_c.json"
ev = json.load(open(P))
lst = ev["traceEvents"] if isinstance(ev, dict) else ev

agg = collections.defaultdict(lambda: [0, 0])
for e in lst:
    if e.get("ph") != "X":
        continue
    a = e.get("args", {})
    op = a.get("op_name")
    if not op:
        continue
    key = (op, a.get("name"))
    agg[key][0] += e.get("dur", 0)
    agg[key][1] += 1

tot = sum(v[0] for v in agg.values())
print("总节点耗时 %.2f s" % (tot / 1e6))
print("%-22s %-34s %9s %5s %6s" % ("op", "node", "sum_ms", "cnt", "share"))
for (op, name), (d, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:30]:
    print("%-22s %-34s %9.0f %5d %5.1f%%" % (op, (name or "-")[:34], d / 1000, c, 100 * d / tot))

print("\n按 op 的每调用平均耗时（us）：")
per = collections.defaultdict(lambda: [0, 0])
for (op, name), (d, c) in agg.items():
    per[op][0] += d
    per[op][1] += c
for op, (d, c) in sorted(per.items(), key=lambda x: -x[1][0] / max(1, x[1][1]))[:15]:
    print("  %-24s %8.1f us × %5d" % (op, d / max(1, c), c))

print("\n全部 op（按总耗时降序）：")
for op, (d, c) in sorted(per.items(), key=lambda x: -x[1][0]):
    print("  %-26s %8.1f ms  x%5d  %5.1f%%  avg %7.1f us" % (op, d / 1000, c, 100 * d / tot, d / max(1, c)))
