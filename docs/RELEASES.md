# 发布记录

每次模型包或 App 版本发布都必须留一行，内容要能支撑**回滚**：包 sha、清单 sha、App 版本、设备验证结果。

## 记录模板

```markdown
### <版本号> · <日期>

- 模型包：models_1920_int8_swoosh_combo/sim
- encoder sha256：874c94b4…
- 整包 sha256 / 大小：… / …B
- 分卷：Gitee <目录/文件名>，共 N 卷，各卷 sha256: …
- App：<versionName> / <versionCode>，MODEL_URL=…
- 回滚：MODEL_URL 改回 <旧地址>，清单 size/sha 改回 <旧值>
- 验收：L1 <pass> / L2 <micro CER> / L3 <rtf, RSS, 30min 漂移>
- 设备：<机型 / Android 版本 / 是否 root>
```

## 当前状态

| 版本 | 状态 | 说明 |
|---|---|---|
| 3840 int8 **combo**（`models/xasr-3840ms-int8-combo`） | **生产包（Release 资产）** | zip 128,877,185 B / `32557e76…`；encoder 155,781,881 B / `5c186111…`；Swoosh ×65（`com.xasr`），需 `swoosh` feature；桌面 encode 相对基础包 −21~23% |
| 3840 int8mix（`models/xasr-3840ms-int8`） | 基础包（保留，Release 资产） | zip 169,811,057 B / `0f7c9c45…`；encoder 155,861,262 B；无自定义算子，ORT 1.27 直接加载 |
| base（`models_1920_int8/sim`） | 历史包 | encoder 154,636,721 B，无自定义算子 |
| combo 1920（`models_1920_int8_swoosh_combo/sim`） | 历史实验包 | encoder 154,557,340 B，Swoosh ×65；同构方案在 3840 上重做 |
| combo_ly | 不发布 | 输出等价，收益在噪声内 |

> 发版前必须完成 `docs/ROADMAP.md` 的 P0 清单；未更新清单 size/sha 就替换公网包，会导致老用户重下校验失败。

## 2026-12-03 · 3840 combo 转正

- 模型包：`models/xasr-3840ms-int8-combo`（65 个 `com.xasr` 节点，图 6,259 → 5,604）
- encoder sha256：`5c1861111093194ee44a015d2a9821e1e1091aef062b3407b99bf78d99134736`
- 整包 sha256 / 大小：`32557e76cb6fb62783d3217c941749f9361de8f3c479be2cd5fb0609e4847a6e` / 128,877,185 B
- Release：`model-xasr-zh-en-chunk3840ms-int8-combo`（zip + `SHA256SUMS.txt` + `model_info.txt`）
- 内核：`swoosh.rs` 新增 x86 AVX2 exp/log（`vexp8`/`vlog8`），桌面 encode 相对基础包 −23%（绝对值随机器状态波动）
- App：`AsrModels.MODEL_URL/size/sha256/zip` 已指向新包；**Gitee `v1.1.8-models` 分卷待重传**（新包 129 MB 按 20 MB 切 7 卷）
- 回滚：`MODEL_URL` 改回 `model-xasr-zh-en-chunk3840ms-int8mix/…int8mix-onnxsim.zip`，`MODELS` 的 size/sha 改回 169,811,057 B / `0f7c9c45…`
- 验收：L1 自洽（同包同线程逐位）；与基础包互比 token 321/321 相同、文本相同、时间戳 21/321 差 1 帧
- 设备：x86 12 核（6 线程）已测；M600 Pro 2026-12-03 复测：decode 6.4 s vs 7.6 s（−16%，充电中/34 °C，绝对值偏慢），track 尾句完整
- 尾部修正（同日）：`build_track_cb` 由「补到 chunk 边界」改为「边界 + 1 个 chunk」，
  修复 60.92 s 中文音频末尾丢 3.3 s 的问题；新增单测 `tail_pad_always_keeps_one_chunk_context`。
  App 侧已重出 `libxasr_jni.so`（1,683,648 B）并在 M600 Pro 的 debug 包验证：末段 `[57.8-60.44]`；
  **正式 APK 未发版**，老用户仍跑旧库
- 重打包（同日）：权重与图未动，只把 zip 内 `model_info.txt` 从“待真机复测 / 663~687 ms”
  改成相对值与真机复测口径，并补“配套框架：track 补尾需边界 + 1 chunk”。
  新 zip 128,877,185 B / `32557e76…`，`model_info.txt` 2,134 B / `19132670…`；
  Release 资产、`SHA256SUMS.txt`、`fetch_model` 默认值、App `MODELS` size/sha 同步替换
