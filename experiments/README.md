# 实验归档

这里放的是**做加速实验时用的东西，不是部署必需**。克隆下来只为了跑推理的话，整个
`experiments/` 目录可以不看。

```
experiments/
├── tools/   # 图手术（ONNX 融合/量化）、A/B 基准、CER 评测、算子对齐、profiling 脚本
└── docs/    # 实验记录：总账、全文、两篇技术 note、框架层加速空间实测
```

## 为什么单独放

框架本体（`crates/`）只负责"把模型跑对、跑稳"；这些脚本负责"把模型改得更快"——
改完的模型才是部署时下载的那份。两者节奏不同，混在一个目录里会让接手的人很难判断
哪些是运行必需的。

## 与原文档的路径差异

`tools/` 现在叫 `experiments/tools/`。历史文档（尤其 `docs/EXPERIMENTS_FULL.md`）
里出现的 `tools/xxx.py`、`bash tools/parity.sh` 都按这个前缀理解即可；里面的
`models_1920*/…`、`work_kernel/…`、`datasets/…` 属于已归档的旧实验目录，磁盘上
不在了，复跑需要自己准备。

## 常用入口

| 目的 | 脚本 |
|---|---|
| 把自定义算子融合进 encoder | `tools/fuse_swoosh*.py`、`tools/fuse_layout.py` |
| 动态 int8 量化 | `tools/quantize_onnx.py` |
| Python 参考实现逐位对比 | `tools/oracle.py` + `tools/compare.py` |
| 外部集 CER 评测 | `tools/eval_vs_cloud.py`、`tools/cer_pair.py` |
| ORT 节点级 profile 汇总 | `tools/prof_sum.py`、`tools/prof_gemm.py` |
| A/B 跑分 | `tools/bench_*.sh`、`tools/ab_*.sh` |

脚本依赖 Python 3.9+ 与 `onnx`、`onnxruntime`、`numpy`（部分需要 `onnxsim`、`sympy`）。
