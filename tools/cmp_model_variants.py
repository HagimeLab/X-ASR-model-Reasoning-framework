# -*- coding: utf-8 -*-
"""对比 ONNX 模型的 metadata / 算子构成 / 输入输出，用于回答"相对官方原版改了什么"。"""
import collections
import os
import sys

import onnx

PATHS = {
    "prod_3840_int8": r"D:\desktop\加速推理框架\models\xasr-3840ms-int8\encoder.onnx",
    "fp32_base": r"D:\desktop\_xasr_archive_20261203\models_1920\eval_dir\encoder.onnx",
    "int8_1920": r"D:\desktop\_xasr_archive_20261203\models_1920_int8\sim\encoder.onnx",
}

KEYS = ["T", "decode_chunk_len", "left_context_len", "num_encoder_layers",
        "encoder_dims", "cnn_module_kernels", "num_heads", "query_head_dims",
        "value_head_dims", "model_type", "version", "comment", "model_author"]


def main():
    for name, path in PATHS.items():
        if not os.path.exists(path):
            print(name, "MISSING", path)
            continue
        m = onnx.load(path, load_external_data=False)
        md = {p.key: p.value for p in m.metadata_props}
        ops = collections.Counter(n.op_type for n in m.graph.node)
        print("==", name, "%.1f MB" % (os.path.getsize(path) / 1e6), "nodes", len(m.graph.node))
        for k in KEYS:
            if k in md:
                print("   ", k, "=", md[k][:120])
        q = {o: ops.get(o, 0) for o in
             ["MatMul", "MatMulInteger", "DynamicQuantizeLinear", "QLinearMatMul",
              "Conv", "ConvInteger", "Cast"]}
        print("    quant:", q)
        print("    top10:", ops.most_common(10))
        ins = [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim])
               for i in m.graph.input]
        outs = [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim])
                for o in m.graph.output]
        print("    in:", ins)
        print("    out:", outs)
        print()


if __name__ == "__main__":
    sys.exit(main())
