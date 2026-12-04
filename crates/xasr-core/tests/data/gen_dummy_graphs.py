"""生成自定义算子的最小测试图（110 B 级别，可直接入库）。

用法：
    python tests/data/gen_dummy_graphs.py

改动 xasr-kernels 里算子的输入/输出签名后重跑本脚本，
再跑 `cargo test -p xasr-core --test custom_ops`。

测试图刻意不依赖任何权重文件：只有一个节点，输入输出都是 [N] float32，
用来验证「域注册 → 图解析 → kernel 执行」这条链路，而不是数值精度。
"""

import os

import onnx
from onnx import TensorProto, helper

HERE = os.path.dirname(os.path.abspath(__file__))


def make_graph(domain: str, name: str, out_file: str) -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N"])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N"])
    node = helper.make_node("SwooshR", ["x"], ["y"], domain=domain)
    graph = helper.make_graph([node], name, [x], [y])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(domain, 1)],
        producer_name="xasr-ci",
        ir_version=9,
    )
    path = os.path.join(HERE, out_file)
    onnx.save(model, path)
    print(f"saved {path} ({os.path.getsize(path)} B)")


if __name__ == "__main__":
    # 正例：注册过的域，必须能加载并跑通
    make_graph("com.xasr", "swoosh_smoke", "swoosh_r.onnx")
    # 反例：同样节点换到未注册域，必须加载失败（保证测试有辨别力）
    make_graph("com.other", "unknown_domain", "unknown_domain.onnx")
