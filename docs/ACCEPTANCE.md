# 验收规范

目标：把“感觉快了 / 看起来一样”变成**可重复、可回滚、可比较**的证据。
所有结论必须能回答：什么模型、什么二进制、什么设备、什么线程、跑了几次、判据是什么。

---

## 一、四层验收

| 层 | 目的 | 判据 | 频率 |
|---|---|---|---|
| **L0 构建** | 代码能编译、单测能过 | `cargo check --workspace --lib --bins --tests`、`cargo test` 全绿 | 每次提交 |
| **L1 数值回归** | 改动没有意外改变数值 | 同二进制同模型同线程：encoder `max_abs = 0`、tokens sha256 相同 | 每次改内核/图 |
| **L2 精度** | 真实分布上没有退化 | ≥50 条、≥60 分钟、≥5 域；micro CER 不劣于基线 +0.2pp，单条不劣 +3pp | 每次换模型/换量化 |
| **L3 性能与稳定** | 收益真实、长跑不塌 | op 级节点耗时、CPU 秒、RSS、温度；30 分钟 rtf 漂移 ≤15% | 每次定档/发版 |

**只有 L1+L2+L3 全过，才能称为“生产就绪”。** 单条音频逐位通过不算。

---

## 二、L1：逐位与等价

### 2.1 A 级：逐位一致（回归护栏）

适用：同模型、同二进制、同线程数、只改代码不改图。

```powershell
xasr-cli decode --models models/xasr-3840ms-int8-combo `
  --wav ext_easy_60s.wav --ort onnxruntime.dll --threads 4 --tail-pad 2.1 `
  --dump-fbank f.bin --dump-enc e.bin --dump-tokens t.json --txt out.txt
```

判据：

- `f.bin`、`e.bin` 与基线 SHA256 相同
- `t.json` 的 token id 序列逐项相同、`txt` 去空白后相同

> 前提：**线程数必须一致**。ORT 的 fp32 输出本身随线程数和图结构变化，
> 4T 与 1T 的 encoder 只有约 6% 元素逐位相同（实测）。跨线程只做 B 级。

### 2.2 B 级：等价（允许浮点重排）

适用：onnxsim、图手术、量化、换线程档位。

判据（同时满足）：

- encoder `max_abs ≤ 5e-3`、`mean_abs ≤ 5e-4`（相对 fp32 参考）
- token 相似度 ≥ 99.5%，或 CER 变化 ≤ 0.05pp
- **必须跑多输入**（≥8 条）：禁止用单条输入的巧合逐位作为结论

> 教训：`enc_afull` 在一条 60s 输入上 7 轮逐位，换一条内容 token 直接差（sim 96%）。

### 2.3 基线怎么存

- 以**模型包 + 线程数**为 key，存 `tests/golden/<key>/`：`meta.json`（含 encoder/binary sha、fbank/enc/tokens/text 哈希）
- 二进制不同只记录告警，**数值仍逐位比对**；改了模型或线程才需要新建 key
- 大文件（`enc.bin` 3MB/60s）只在本地留存，仓库只存哈希
- 基线更新用 `pwsh scripts/parity.ps1 … -Update`，更新前先人工确认输出文本

---

## 三、L2：精度

### 3.1 数据集

- 规模：**≥50 条 / ≥60 分钟 / ≥5 个域**（讲解、对话、口播、访谈、嘈杂）
- 来源：与训练集无重叠；B 站/播客/自录均可，保留原始链接与切分脚本
- 参考：云端 ASR 逐字稿为**上界**（不是人工金标准）；抽 10% 做人工校对
- 固定清单：`tests/eval_set.json`（id / 时长 / 域 / 参考文本路径）

### 3.2 指标

- 主指标：**micro CER**（总编辑距离 / 总参考字数），去标点后计算
- 辅指标：S/D/I、macro CER、英文命中率、标点 F1
- 分段指标：字幕条数、平均字/条、非法时间戳数（必须为 0）、时间轴间隙数

### 3.3 通过线

| 项 | 要求 |
|---|---|
| micro CER | ≤ 基线 + 0.2pp |
| 单条 CER | ≤ 基线 + 3pp，且不允许 ≤50% 覆盖率的长片系统性变差 |
| 标点 F1 | 不低于基线 1pp 以上 |
| 时间轴 | 0 非法、0 负时长、末条覆盖 ≥ 音频时长 − 3s |

> 现状参考：8 条高覆盖子集 21.06%（1920ms int8），11 条全集 27.99%；
> 喜剧/俚语单条可到 41%，属于已知弱项，不作为回归阻断项，但必须记录。

---

## 四、L3：性能与稳定

### 4.1 三条判据，优先级从高到低

1. **op 级 profile 节点耗时**（唯一能判 1~2% 差异的判据）
2. **CPU 时间**（`/proc/stat`，HZ=100，读进程 utime+stime）
3. **墙钟**（只做粗筛，不能判 <5% 的差异）

墙钟规则：

- 交替 A/B，至少 6 对（推荐 8~10 对），丢弃首轮 warmup
- 去 top2 尖峰后取中位；同时报 min/median
- 电池温度 ≤30℃ 起测；记录亮屏/熄屏、后台负载、是否降档
- **单对差异 ±20%~40% 是这台设备的正常噪声**，不要据此下结论

### 4.2 必报字段

| 字段 | 说明 |
|---|---|
| model / encoder sha256 | 防止拿错包 |
| binary sha256 + threads | 二进制与线程数是可比前提 |
| device / SoC / 在线核 | 例如 M600 Pro，12 核（6×A55 + 6×A75） |
| load / fbank / encode / decode / total | 分段耗时 |
| RTF | encode 与整轨分别报 |
| 峰值 RSS | `VmHWM` |
| 温度曲线 | 起测/结束/最高 |
| profile 节点和 | 被融节点的 `*_kernel_time` 精确求和 |

### 4.3 稳定性

- 30 分钟连续整轨，rtf 漂移 ≤15%，无台阶式上升
- 内存不单调上涨（native PSS 波动 ≤10%）
- 取消/暂停/恢复后断点文件完整，无脏写

---

## 五、设备矩阵（当前缺口）

| 设备类 | 代表 | 状态 | 目的 |
|---|---|---|---|
| 12 核，无 i8mm | M600 Pro | 已验证 | 主基准 |
| 8 核中端（4+4） | A78/A55 机型 | **未验证** | 验证 `threads=cores/2` 落 4 |
| 有 i8mm（A710/X2） | 新中高端 | **未验证** | 解锁 KleidiAI smmla 内核 |
| x86 桌面 | 开发机 | 已验证 | 参考实现/对齐 |

在补齐前，`device.rs` 的规则只能称为**单机经验**，不能称为通用策略。

---

## 六、报告格式

每次验收写一个 JSON，放 `tests/reports/<date>-<tag>.json`：

```json
{
  "date": "2026-11-23",
  "tag": "combo-6t",
  "model": {"package": "xasr-3840ms-int8-combo", "encoder_sha256": "5c186111..."},
  "binary": {"sha256": "...", "threads": 6},
  "device": {"name": "M600 Pro", "soc": "ums512", "online_cores": 12, "temp_start_c": 24.0},
  "accuracy": {"clips": 50, "minutes": 62.0, "micro_cer": 0.2106, "baseline_cer": 0.2112,
               "worst_clip_delta_pp": 0.5, "illegal_timestamps": 0},
  "perf": {"encode_ms_median": 7595, "encode_rtf": 0.127, "load_ms": 3300,
            "decode_ms": 770, "peak_rss_mb": 276, "cpu_seconds": 49.3},
  "regression": {"l1": "bit-exact", "l2": "pass", "l3": "pass"},
  "notes": "8 对交替，去 top2 尖峰"
}
```

`regression` 三项任一为 `fail`，该包不得进入发布流程。

---

## 七、常用命令

```powershell
# L0
pwsh scripts/ci.ps1

# L1（需要一段 16k 单声道 wav）
pwsh scripts/parity.ps1 -Wav tests/data/ext_easy_60s.wav `
  -Models models/xasr-3840ms-int8-combo -Threads 4 -Update

# L2（把评测集准备好后）
python experiments/tools/eval_vs_cloud.py --models models/xasr-3840ms-int8-combo

# L3（设备端）
adb shell "cd /data/local/tmp/xasr && ./xasr-cli decode --profile p.json ..."
python experiments/tools/prof_sum.py p.json --chunks 32
python experiments/tools/prof_gemm.py p.json --chunks 32
```

---

验收数据怎么读、哪些路线已判死，见 [`EXPERIMENTS.md`](../experiments/docs/EXPERIMENTS.md)；包与算子见 [`MODELS.md`](./MODELS.md)。
