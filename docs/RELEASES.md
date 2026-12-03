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
| 3840 int8 **combo**（`models/xasr-3840ms-int8-combo`） | **生产包（Release 资产）** | zip 128,876,791 B / `c0da9e44…`；encoder 155,781,881 B / `5c186111…`；Swoosh ×65（`com.xasr`），需 `swoosh` feature；桌面 60 s encode 663~687 ms |
| 3840 int8mix（`models/xasr-3840ms-int8`） | 基础包（保留，Release 资产） | zip 169,811,057 B / `0f7c9c45…`；encoder 155,861,262 B；无自定义算子，ORT 1.27 直接加载 |
| base（`models_1920_int8/sim`） | 历史包 | encoder 154,636,721 B，无自定义算子 |
| combo 1920（`models_1920_int8_swoosh_combo/sim`） | 历史实验包 | encoder 154,557,340 B，Swoosh ×65；同构方案在 3840 上重做 |
| combo_ly | 不发布 | 输出等价，收益在噪声内 |

> 发版前必须完成 `docs/ROADMAP.md` 的 P0 清单；未更新清单 size/sha 就替换公网包，会导致老用户重下校验失败。
