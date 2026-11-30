# Bonsai 2.5 · RTX 2080 Ti 11GB KVMem / ActKV 实验

**项目目标：** 在 **RTX 2080 Ti 11GB**（WDDM，CUDA 13.5，`sm_75`）上，让 Bonsai 2.5 27B PQ2_0 NInfer v3 模型通过 `KVMem+Ninfer+ActKV` 跑出**实测综合效果最好**的配置，并在长历史场景稳定保留 MTP 投机解码。优先保证跨文件/跨轮召回正确性与长对话稳定性，再综合权衡上下文容量、吞吐与显存/内存开销。

> 当前状态（2026-11-30，`gpu/dfly2-profile-handoff`）：**G0–G4、melis2023 §3.1–§3.3 回归、DFly2 路线剖析，以及基于 `nsys` 瓶颈定位的三项引擎/CUDA 底层优化全部完成并通过全套质量与长稳验收**（详见 [docs/2080Ti-DFly2-性能优化实测.md](docs/2080Ti-DFly2-性能优化实测.md) 与 [results/dfly2-2080ti-perf-opt.json](results/dfly2-2080ti-perf-opt.json)）。

---

## 一、达成了什么优化？比之前在用版本好多少？

### 1. 本次完成的三项真实底层优化（已默认合入构建）

先用 `Nsight Systems` 实测排除收益上限不足 `1.6%` 的 `--mtp-attention-window` 路线（详见 [docs/DFly2-GPU基线剖析.md](docs/DFly2-GPU基线剖析.md)），随后针对真实耗时大户落地三项优化（均可通过环境变量无重编回退做 A/B）：

1. **节流 `EngineCore::publish_runtime_stats()` 中的 `kvmem` 全量统计扫描**（[engine_core.h](sources/ninfer/src/runtime/engine/engine_core.h)）
   - 优化前每轮 decode 与每次 prefill chunk 均遍历归档页统计 `memory_summary().kvmem`，在 47.3K Pressure 下占用 **`941.96 ms`（`2.160 ms/round`）** CPU 时间。
   - 优化后在连续步之间按 `500 ms` 间隔复用缓存（请求结束/边界仍即时刷新；`NINFER_KVMEM_STATS_INTERVAL_MS=0` 可回退），降至 **`50.34 ms`（`0.150 ms/round`）**，质量零改动。
2. **打通 `T2_G128_FP16` `output_head`（`248320×5120`）的 INT8 Tensor Core 路径**（[t2_a8.cu](sources/ninfer/src/ops/linear/t2/t2_a8.cu)、[linear.cpp](sources/ninfer/src/ops/linear/linear.cpp)）
   - Turing（`sm_75`）没有原生 BF16 Tensor Core，`lm_head_` 因输出 `FP32` logits 此前退回 `t2_small_t_v2_kernel` 软件模拟（`T<=4` 单次 `2,487.0 us`、`T>8` Ngram 轮 `11,205.3 us`）。
   - 新增 `StoreFloatEpilogue` 使 `FP32` logits 直走 `sm_75` INT8 Tensor Core（`NINFER_T2_FP32_A8=0` 可回退），`T<=4` 单次耗时降至 **`645.1 us`（3.86×）**。
3. **为 `--kv-dtype rk4v4` 特化 ActKV `page_lse_lloyd4` 内核**（[attention_page_mass.cu](sources/ninfer/src/ops/token_sums/attention_page_mass.cu)）
   - `--kv-dtype rk4v4`（`RotatedLloyd4KeyInt4Value`）此前落入通用逐字节、多分支 `page_lse<false, false>`，每个 `(page, sample, qhead)` 重复读取 `K` 页，47.3K 会话中累计耗时 **`14,620.86 ms`（均值 `25,251.9 us`）**。
   - 新增 `page_lse_lloyd4` 使用 `uint4` 合并加载、`kv_cache_lloyd4_expand16`（硬件 `__byte_perm`）共享内存解包并跨 GQA 头与样本复用（`NINFER_PAGE_LSE_FAST=0` 可回退），单次降至 **`1,331.5 us`（累计 `431.41 ms`，19.0×）**，通过 FP64 Oracle 全量测试（最大绝对误差 `1.22454e-07 <= 2e-5`）。

### 2. 三代版本同卡对比：比“之前在用版本”好在哪里？

> 说明：统一对比 **端到端生成速度 `wall_decode_tps`（`output_tokens / first_to_last_token_s`）** 与 **Prometheus `decode_tps`**。同机 `8080` 原版数据来自同机静默/后台实测（[docs/G4-实测对比与最优配置建议.md](docs/G4-实测对比与最优配置建议.md)）与原版目录记录（`../Bonsai-2.5-27B-ninfer-q2-rk4v4/README.md`）。

| 版本阶段 | 核心路线与配置 | 安全上下文 / 实测召回 | `1.8K` 短请求 Decode | `47.3K` 冷 TTFT | `47.3K` 长历史 Decode | `88.5K` 冷 TTFT / Decode | 峰值 VRAM / 余量 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **① 最早原版（8080 无 MTP）**<br>`orig-no-mtp` | 官方 `9ba127602246`，无 KVMem / 无 ActKV / **无 MTP**（`128K→32K` 降级） | `131,072` / 100K 未 OOM | `41.95–51.95`（62 tok 实测 `31.7–43.6`） | `45.33s`（带后台 `51.88s`） | **`40.23–43.67 tok/s`** | `99.7K`: TTFT `152s` / Decode **`25.6–28 tok/s`** | `10,760–10,944 MiB`（`free 0 B` / 剩 `~266 MB`） |
| **① 最早原版（8080 带 MTP）**<br>`orig-mtp-d3` | 官方 `9ba127602246`，无 KVMem / 无 ActKV / **有 MTP**（`64K→32K` 降级） | **仅 `49K–65K`**（**无法跑 `88.5K`**） | `101.75`（静默峰 `138.72`，曾撞输出上限） | `46.43s`（带后台 `49.47s`） | `106.21–115.88`（**低谷跌至 `52.78–65.27`**） | ❌ 不支持 `88.5K` | `10,736–10,775 MiB`（`free 0 B`） |
| **② 上一版移植基线（G4 / P1）**<br>`actkv-b16k`（未含三优化） | `5fe31077 + G0-G4`，`KVMem+ActKV+MTP d3 adaptive`，`B=16K, R=1K` | **`131,072` / `88.5K` 5/5 (100%)** | `120.79–121.55` | `54.51–57.70s` | `110.19`（冷） / **`131.49`**（跨 Pressure） / `139.74`（追问峰） | `105.04–107.98s` / `115.91–121.16` | `9,294–9,688 MiB`（启动余量 `~1.3–1.6 GiB`） |
| **③ 当前最新优化版（默认）**<br>`actkv-b16k` + **三项优化**（`chunk 512`） | 补丁 [ninfer-2080ti-perf-opt.patch](patches/local/ninfer-2080ti-perf-opt.patch) 默认生效 | **`131,072` / `88.5K` 5/5 (100%)**，`45K` 30 轮 `0/30` 失败 | **`122.44`**（冷） / **`129.09`**（追问中位） | **`50.31s`**（Prefill `981.8 tok/s`，**`-7.39s`**） | **`124.95`**（冷） / **`151.69`**（跨 Pressure，**`+15.4%`**） / 峰 **`170.86`** | **`96.96s`（`-11.02s`）** / **`130.72`**（冷），追问峰 **`168.10`** | `9,716 MiB`（剩 `~1.31 GiB`） |
| **③ 当前最新优化版（可选高速 Prefill）**<br>`chunk 1024` | 同上，追加 `--prefill-chunk 1024`（显存+`9 MiB`） | **`131,072` / `47.3K` 5/5 (100%)** | **`124.45`**（冷） / **`136.46`**（追问中位） | **`49.28s`**（Prefill `1002.0 tok/s`，**`-8.42s`**） | **`123.51`**（冷） / **`152.55`**（跨 Pressure，**`+16.0%`**） / 峰 **`169.26`** | — | `9,725 MiB`（剩 `~1.31 GiB`） |

**核心结论：**
- **明显全面优于两个“之前在用版本”：**
  - 相比 **8080 原版无 MTP**（虽有 128K 但长文仅 `25.6–43.7 tok/s`）：当前版本同样拥有 `128K` 逻辑上限与 `88.5K` `100%` 实测召回，长历史生成速度提升至 **`125–171 tok/s`（3.0×–4.0×）**；
  - 相比 **8080 原版带 MTP**（仅 `49K–65K` 上限、且 `free 0 B` WDDM 极易触发掉速到 `53–65 tok/s`）：当前版本上下文翻倍扩至 `131K`（`88.5K` 100% 召回），生成速度更快更稳，且留出 `~1.3 GiB` 显存安全余量；
  - 相比 **上一阶段 G4/P1 `actkv-b16k`**：`47.3K` Decode 再快 **`+13.4%` 至 `+22.3%`**，冷 TTFT 缩短 **`7.4s–8.4s`**；`88.5K` 冷 TTFT 缩短 **`11.02s`**，冷 Decode 快 **`+12.8%`**（`115.91 -> 130.72 wall tok/s`）。
- **必须了解的客观边界与代价：**
  1. `47.3K` 下冷输入 TTFT（`49.3–50.3s`）仍比原版纯连续显存的 `orig-mtp-d3`（`46.4s`）慢约 `2.8–3.9s`，这是超出 `16K` 设备窗后 Host KV 换页与 ActKV 统计的固有开销（经 `page_lse_lloyd4` 优化已从原先慢 `+11s` 缩窄至 `+2.8–3.9s`）。
  2. `NINFER_T2_FP32_A8` 对 `output_head` 激活做 INT8 量化，个别边界 token 的 tie-break 可能轻微变化推理步数，但 `48k` Coding-Agent（`6/6`）、`45k` 30 轮长稳（`0/30` 失败）与 `88.5K` 五针（`5/5`）全部 `100%` 通过；如需要绝对与 FP32/BF16 回退路完全一致，设置 `NINFER_T2_FP32_A8=0` 即可。
  3. 本卡仅有 11GB 显存：必须在**静默 GPU**下独占运行本服务（与 `8080` 原实例互斥，不可并行加载；开启重度网页或 NVIDIA Overlay 等会挤占 WDDM 显存）。

---

## 二、之前的配置情况存档（便于对照与回溯）

### 1. 原版原项目（`../Bonsai-2.5-27B-ninfer-q2-rk4v4`，`ninfer@9ba127602246`，8080 端口）

- **无 MTP 大窗方案**（`start-Bonsai-2.5-27B-ninfer-q2-rk4v4.bat`）：
  - 启动参数：`--max-context 131072`（失败自动降级 `128K -> 96K -> 64K -> 48K -> 32K`）、`--kv-capacity auto`、`--kv-headroom-mib 0/256`、`--kv-dtype rk4v4`、`--gdn-state-fp16`、`--rope-yarn`、`--host-cache-mib auto`、`--device-snapshot-slots 1`。
  - 特性：可上 `128K`（曾实测 `99,690` tokens 未 OOM、前缀缓存命中 `215 ms`），但无投机解码，`47.3k` 实测 Decode `40.23–43.67 tok/s`，`99.7k` 实测 `25.6–28 tok/s`，显存 `free 0 B`。
- **带 MTP 提速方案**（`start-Bonsai-2.5-27B-ninfer-q2-rk4v4-MTP.bat`）：
  - 启动参数：开启 MTP（权重增至 `7.09 GiB`），上下文起始 **`65536`**（失败自动降级 `64K -> 48K -> 32K`），`--kv-headroom-mib 0`、`--device-snapshot-slots 1`。
  - 特性：短问答约 `101.8–138.7 tok/s`，文档类 `47.3k` 约 `106.2–115.9 tok/s`，但无法撑起 `88.5K` 且受 WDDM 波动影响易掉速或无法启动。
- **已验证陷阱**：禁止添加 `--wddm-evictable-budget`（会导致 prefill 跌至 `~205 tok/s` 并请求卡死）。

### 2. 上一阶段本仓库 G4 推荐配置（未含 2026-11-30 三优化）

- 基于 `ninfer@5fe31077 + staged 72b409bd + ActKV/melis2023`，参数与现版相同（`actkv-b16k` + `--prefill-chunk 512 --spec mtp --draft-tokens 3 --adaptive-mtp`）。
- 当时静默实测（[results/final-recommendation.json](results/final-recommendation.json)）：`1.8K` 短追问 `121.55 tok/s`、`47.3K` 冷 TTFT `54.51s` / 追问中位 `127.30 tok/s`、30 轮长稳中位 `130.71 tok/s`、`88.5K` 冷 TTFT `105.04s` / Decode `121.16 tok/s`。

---

## 三、现在用什么参数、用什么启动？

### 1. 默认首选配置（`actkv-b16k` + `--spec mtp --draft-tokens 3 --adaptive-mtp`）

```text
--max-context 131072 --rope-yarn --kv-dtype rk4v4 --gdn-state-fp16
--kvmem --kvmem-actkv --kvmem-recall-strategy legacy --kvmem-query-scorer page-softmax
--kvmem-budget 16384 --kvmem-gen-reserve 1024 --kvmem-query-max-tokens 512 --kvmem-query-replay-max-tokens 2048 --prefill-chunk 512
--spec mtp --draft-tokens 3 --adaptive-mtp
```

- **为什么这套是 Pareto 最优：**
  1. **`B=16384` vs `24576 / 32768 / 40960`**：大 `B` 会让注意力带宽与 Host↔GPU 换页翻倍，`88.5K` 下 `B=40960` 冷 TTFT 慢到 `135.2s`、Decode 跌至 `102.9 tok/s`；`B=16384` 全项最快且显存最省。
  2. **`--draft-tokens 3 --adaptive-mtp` vs `--draft-tokens 2`**：`draft=2` 单步期望接受 token 少（`1.81` vs `2.44`），长历史与短请求 Decode 均明显更慢。
  3. **保留 `--kvmem-actkv`、`page-softmax` 与 `512/2048` Query 上限**：保留任务前缀与工具报错/成功修改/去重读锚点，且避免超大单轮输入在触发 `KVMEM_ACTKV_PIN_FALLBACK` 时全量 Query 评分卡慢 7.7×。若调用方需要把单条 `>16K` tokens 文档直接塞入**首条 `user` 消息**且不需要工具锚点保护，可改用 `-Preset legacy-b16k`。
  4. **关于 `--prefill-chunk`**：默认脚本维持 conservative 安全值 **`512`**；若确认桌面绝对静默且追求更快冷输入 TTFT，命令行可改为 **`--prefill-chunk 1024`**（仅多占约 `9 MiB` VRAM，仍留 `~1.31 GiB` 空闲，47.3K 冷 TTFT 再快约 `1s` 至 `49.28s` / `1002 tok/s`）。

### 2. 启动方法

**图形界面直接双击根目录 [`start-recommended-8081.bat`](start-recommended-8081.bat)**（会自动绕过 Windows PowerShell `Restricted` 策略并将日志写入 `logs/`）。命令行也可调用 [`scripts/start-recommended-8081.ps1`](scripts/start-recommended-8081.ps1)：

```powershell
# 1. 默认推荐启动（actkv-b16k + 三项底层优化已内置生效，监听 http://127.0.0.1:8081/v1）
.\start-recommended-8081.bat

# 2. 单轮首条 user >16K 超长文档备选预设
.\start-recommended-8081.bat -Preset legacy-b16k

# 3. 主机内存紧张时追加 SSD 溢出缓存（如 8 GiB）
.\start-recommended-8081.bat -DiskCacheMiB 8192
```

- **可用预设（`-Preset`）**：`actkv-b16k`（默认首选）、`legacy-b16k`、`actkv-b32k`、`legacy-b32k`、`layerwise-b32k`（Host KV 减半至 `~1.71 GB @ 88.5k`，但追问 TTFT 较高且 Decode 较慢）。
- **API 端点与 Model ID**：`http://127.0.0.1:8081/v1`，Model ID 为 `bonsai2.5-27b`。
- **回退环境变量（仅用于排查/A-B，无需手动开启）**：
  - `NINFER_KVMEM_STATS_INTERVAL_MS=0`：恢复每步全量 `kvmem` 统计扫描
  - `NINFER_T2_FP32_A8=0`：恢复 `output_head` 走 BF16 模拟 MMA
  - `NINFER_PAGE_LSE_FAST=0`：恢复 `page_lse<false,false>` 通用核

---

## 四、上下文口径与最新实测速览（三优化版）

| 口径 | 数值（`actkv-b16k`） | 说明 |
| --- | --- | --- |
| **逻辑上下文上限（`max_context`）** | **`131,072` tokens（128K）** | API 层完整对话历史容量 |
| **已实测全召回深度** | **`88,542`–`92,293` tokens** | `88.5K`（实际 prompt `92,293` tokens）多针+跨文件+矛盾覆盖 **100% (5/5) 召回** |
| **GPU 活跃工作窗口** | **`17,408` tokens（`rk4v4`）** | `--kvmem-budget 16384` + `--kvmem-gen-reserve 1024`，超出部分存 Host Pinned RAM（`50k` ~`1.88 GB`、`88.5k` ~`3.42 GB`） |

最新实测汇总（[results/dfly2-2080ti-perf-opt.json](results/dfly2-2080ti-perf-opt.json)）：
- **1.8K 短请求**：冷 decode **`122.44 tok/s`**、追问中位 **`129.09 tok/s`**（`chunk 1024` 分别 **`124.45 / 136.46 tok/s`**）。
- **39.1K（48k 级别）Coding-Agent 多工具流**：`status="pass"`、`100% (6/6)` 召回、冷 TTFT **`39.39s`**、冷 decode **`131.4 tok/s`**、8 轮追问 **`132.63–157.02 tok/s`**、`0` 失败。
- **45K 连续 30 轮 `G3` 长稳**：`status="pass"`、**`30/30` 轮 `0` 失败**、`recall=1.0`、追问中位 TTFT `0.689s`、中位 Decode **`141.91 tok/s`**（区间 `116.12–177.87`）。
- **47.3K 检索 + 1,600 token 跨越 Pressure**：`recall=1.0`、`stale_leaked=False`、冷 TTFT **`50.31s`**（`chunk 1024`: **`49.28s`**）、冷 decode **`124.95 wall tok/s`**、跨 Pressure 稳定 **`151.69–152.55 wall tok/s`**（`25.20–25.77 ms/round`）、`followup_3` 峰值 **`170.86 wall tok/s`**。
- **88.5K（`92,293` prompt tokens）极限长历史**：`recall=1.0`（`5/5`）、冷 TTFT **`96.96s`**（`953.02 tok/s`）、冷 decode **`130.72 wall tok/s`（`131.08 prom tok/s`）**、追问最高 **`168.10 wall tok/s`**。

---

## 五、操作边界、固定版本与目录索引

- **隔离边界**：原项目 `../Bonsai-2.5-27B-ninfer-q2-rk4v4/`（及 `127.0.0.1:8080` 服务）**绝对只读、禁止操作**；本工作区全部自包含于当前目录，模型引用见 `local.settings.json`。详规见 [AGENTS.md](AGENTS.md)。

| 内容 | 固定来源 / 说明 |
|---|---|
| KVMem 源码 | `kvmem/kvmem@e57dff4d54d9b721c3e145c5d70e6911dfdd207e` |
| NInfer 基线与 staged 树 | `iamwavecut/ninfer-all@5fe3107796c050d5ab6e7c0e23f0a921958914e3`（staged tree `72b409bdda5a39466c5f519f7b994d5a8fc45432`） |
| 2080 Ti / ActKV 参考 | `LunaTacita/KVMem_Ninfer_ActKV_2080Ti@dcd38bcc7e66ca5796c15a10b04fe0cf40aa61d7` |
| 2080 Ti 性能优化补丁 | [patches/local/ninfer-2080ti-perf-opt.patch](patches/local/ninfer-2080ti-perf-opt.patch) |
| 原项目 NInfer（仅对比） | `9ba127602246c48df1cdd71ebfe2e51434c8e113` |

- `patches/local/`：`ninfer-actkv-legacy.patch`、`ninfer-windows-kernel-dll-mxfp8-link.patch`、`actkv_policy.h` 及本次优化补丁 `ninfer-2080ti-perf-opt.patch`。
- `docs/`：
  - [docs/2080Ti-DFly2-性能优化实测.md](docs/2080Ti-DFly2-性能优化实测.md)：三项底层优化与配对 A/B / `88.5K` / `G3` 实测（最新）
  - [docs/DFly2-GPU基线剖析.md](docs/DFly2-GPU基线剖析.md)：`nsys` 剖析排除小草稿窗口与定位三大瓶颈过程
  - [docs/G4-实测对比与最优配置建议.md](docs/G4-实测对比与最优配置建议.md)：G0–G4 参数 Pareto 与优化前/原版对比历史记录
  - [docs/G0-ActKV差异与架构审计.md](docs/G0-ActKV差异与架构审计.md) & [docs/G0-melis2023经验适用性.md](docs/G0-melis2023经验适用性.md)

## 六、复现与验证常用命令

```powershell
# 原项目隔离核验 & CPU 宿主单测（无需 GPU）
python scripts/verify_isolation.py
python scripts/run_host_tests.py

# 增量构建（注意：若修改 .h 头文件需清理对应 .obj 或整目录重编，详见 MSVC 中文 /showIncludes 说明）
powershell -ExecutionPolicy Bypass -File scripts\build_windows_sm75.ps1 -Action build -Parallel 4

# 单算子 FP64 Oracle 测试（attention_page_mass）
cmd /c build\ninfer-sm75\run_test_pagemass.cmd

# GPU 实测与回归脚本（单实例独占 127.0.0.1:8081）
python scripts/run_opt_ab.py
python scripts/run_melis_regressions.py
```
