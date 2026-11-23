# 路线图与决策记录

本文件是项目的“待办 + 已决事项”。新的实验结论先改这里，再改 `README.md` 的状态摘要。

---

## 一、本次已落地（2026-11-23）

| 项 | 内容 | 验收 |
|---|---|---|
| 版本控制 | `git init` + 基线提交；模型/构建产物/音频进 `.gitignore` | `git log`、`git status` 干净 |
| 算子分层 | 新增 `crates/xasr-kernels`，`swoosh/layout/ewchain/qgemm` 迁出；`xasr-core` 透传 feature | `cargo check` 全绿；`--no-default-features` 可裁剪 |
| 文档 | README 精简；原 135KB 全文归档为 `docs/EXPERIMENTS_FULL.md`；新增实验索引/模型/验收/路线图 | 链接可点、命令可跑 |
| 脚本 | `models_manifest` / `ci` / `parity` / `setup-env` | 本机已运行 |

> 拆分后 `xasr_core::swoosh::…` 等旧路径仍可用（re-export），CLI/JNI 无需改 import。

---

## 二、P0：发布闭环（最高价值，尚未完成）

**现状**：`enc_combo` 只在 debug 版设备上生效；release 包仍挂 base 模型。
**风险**：release 用户一旦重下模型，旧清单 size/sha 与公网包不符 → 校验失败。

发版清单（每一步都要留记录）：

- [ ] 打整包：`models_1920_int8_swoosh_combo/sim` 四文件 store 压缩，记录 size + sha256
- [ ] 生成清单：`pwsh scripts/models_manifest.ps1 -Package models_1920_int8_swoosh_combo -Out docs/models_manifest_combo.json`
- [ ] 上传：GitHub Release asset + Gitee 分卷（顺序、大小、分卷 sha 全部记录）
- [ ] 改 App：`MODEL_URL`、`AsrModels` 的 `size`/`sha256`、`MODEL_TAG`、`TRACK_VER`
- [ ] 灰度：debug 包 → 小范围 release → 全量；保留回滚到 base 的开关
- [ ] 验收：L1 逐位、L2 ≥50 条 CER、L3 30 分钟长跑（见 `ACCEPTANCE.md`）
- [ ] 发布记录写入 `docs/RELEASES.md`（包 sha、App 版本、回滚方式）

**完成标志**：一台干净的、非 root 的 release 设备，全新安装后自动下载 combo 包并通过 sha 校验，字幕 rtf 进入 0.14~0.20。

---

## 三、P1：验收体系与设备矩阵

### 3.1 固定评测集

- [ ] `tests/eval_set.json`：≥50 条 / ≥60 分钟 / ≥5 域，带参考文本与来源
- [ ] 参考文本：云端 ASR + 10% 人工校对；标注“上界”口径
- [ ] 固化脚本：一条命令输出 micro/macro CER、S/D/I、标点 F1、时间轴健康度
- [ ] 基线入库：`tests/reports/baseline-<tag>.json`

### 3.2 三层验收常态化

- [ ] CI 跑 L0（fmt/clippy/test/check）
- [ ] 每次改图/改核跑 L1（多输入，≥8 条）
- [ ] 每次换模型跑 L2
- [ ] 每次定档跑 L3，报告 JSON 入库

### 3.3 设备矩阵

- [ ] 补一台 8 核中端（4×A78 + 4×A55），验证 `threads=cores/2` → 4
- [ ] 补一台有 i8mm 的机型（A710/X2），验证 KleidiAI 路径
- [ ] 每台记录：`/sys/devices/system/cpu/online`、簇 cap、内存、温度阈值
- [ ] 按结果修正 `device.rs`：当前规则只是单机经验

---

## 四、P2：技术收敛（按 ROI 排序）

| 方向 | 预期 | 状态 | 前置条件 |
|---|---|---|---|
| 识别期停渲染 | 1.77×（实测） | 未做 | UI 架构改动；先做 30 分钟稳定性 |
| 动态布局链 106 条 | ~1~2% | 未做 | 符号形状引擎；成本高 |
| 模型侧蒸馏 / 更小 encoder | 不确定，可能数倍 | 未做 | 训练管线；换模型必须重跑 L2 |
| 更大 chunk 重导（T=397） | ~6~8% | 暂缓 | 需外部集 CER；3840 已证 App 净收益仅 4~7% |
| 停用 QGemm / EwChain | 减二进制与维护面 | **已决：关闭** | 代码保留为实验，不进生产包 |
| 静态 QDQ / fp16 / XNNPACK | — | **已决：否决** | 不再投入 |

**线程口径（定档）**：

- CLI 独占：`threads = 6`（12 核机），RTF 0.104~0.111
- App 内：`threads = 4`（渲染/解码/WebView 争核），长跑稳定 0.137~0.195
- 温度：≥38℃→4，≥42℃→3

---

## 五、决策记录

| 日期 | 决策 | 依据 |
|---|---|---|
| 11-15 | 生产用 1920ms 而非 160ms | encode 6.3×，CER 低 1.0pp |
| 11-16 | 不做 VAD、不做实时字幕 | 静音仅 8.4%；流式 RTF 2.02 |
| 11-16 | GIme 走整段字幕（选项 C） | 端侧实时物理不可行 |
| 11-21 | 停止现成内核路线（QDQ/fp16/XNNPACK） | 全部实测更慢 |
| 11-22 | A 全融合否决、B 混合融合生产 | 多输入精度不稳；B 逐位 |
| 11-22 | `enc_combo` 定档 | 8 输入逐位；比 B 快 6% |
| 11-22 | QGemm / MLAS 重写判死 | 0.4×；大 N 慢 4~5× |
| 11-22 | 元素级链判死、布局链有限采纳 | 0 收益；op 级 1.5% |
| 11-23 | `combo_ly` 不强制上线 | 端到端无可测差异 |
| 11-23 | App 线程 6→4 | 资源竞争下 4T 快 20~33% |
| 11-23 | 引擎拆分 `xasr-kernels` | 生产可裁剪、依赖方向干净 |

---

## 六、下一个里程碑

**M1（1~2 周）**：combo 正式发版 + 50 条评测集 + CI 常态化。
**M2（2~4 周）**：8 核/有 i8mm 设备矩阵 + App 停渲染验证。
**M3**：模型侧（蒸馏或更小 encoder）评估，决定是否进入下一轮模型迭代。

每个里程碑只认 `ACCEPTANCE.md` 的四层证据；没有 L2/L3 报告的“优化”不进生产。
