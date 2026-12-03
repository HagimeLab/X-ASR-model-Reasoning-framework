import json
CL = r"D:\desktop\加速推理框架\work_kernel\swoosh_full.json"
cl = json.load(open(CL, encoding="utf-8"))
conv = [c for c in cl if c["n_nodes"] == 12]
print("conv clusters:", len(conv))
for c in conv:
    print("=" * 70)
    print("anchor", c["anchor"], "ext_in", c["ext_in"], "ext_out", c["ext_out"])
    print("consts:", {k: v for k, v in c["consts"].items()})
    for n in c["nodes"]:
        print(f"  {n['op']:6s} {n['in']} -> {n['out']}   name={n['name']}")
