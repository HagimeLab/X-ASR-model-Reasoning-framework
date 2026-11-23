import onnx, collections, os

paths = [
    r"D:\desktop\加速推理框架\work_kernel\models\models_1920_int8\sim\encoder.onnx",
    r"D:\desktop\加速推理框架\work_kernel\models\enc_hybrid2.onnx",
    r"D:\desktop\加速推理框架\work_kernel\models\enc_fused.onnx",
    r"D:\desktop\加速推理框架\work_kernel\models\enc_afull.onnx",
]
# 修正可能路径
cand = r"D:\desktop\加速推理框架\work_kernel\models\models_1920_int8\sim\encoder.onnx"
if not os.path.exists(cand):
    cand = r"D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx"
paths[0] = cand

for p in paths:
    if not os.path.exists(p):
        print(p, "MISSING"); continue
    m = onnx.load(p, load_external_data=False)
    c = collections.Counter(n.op_type for n in m.graph.node)
    tot = sum(c.values())
    print(os.path.basename(p), "nodes=", tot, "| com.xasr:", dict((k, v) for k, v in c.items() if k.startswith("Swoosh")),
          "| Exp=", c.get("Exp", 0), "Log=", c.get("Log", 0), "MatMul=", c.get("MatMul", 0), "Conv=", c.get("Conv", 0))
