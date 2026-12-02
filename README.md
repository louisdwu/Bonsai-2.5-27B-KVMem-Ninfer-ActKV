# Bonsai 2.5 · RTX 2080 Ti 11GB KVMem / ActKV 实验

**项目目标：** 在 **RTX 2080 Ti 11GB** 上，让 Bonsai 2.5 27B PQ2_0 NInfer v3 模型通过 `KVMem+Ninfer+ActKV` 跑出**实测综合效果最好**的配置，并在长历史场景稳定保留 MTP 投机解码。优先保证跨文件/跨轮召回正确性与长对话稳定性，再综合权衡上下文容量、吞吐与显存/内存开销。

> **归档状态（2026-12-02）：** 本机 **`NVIDIA GeForce RTX 2080 Ti 11GB`**（`11,264 MiB` VRAM，Turing `sm_75`）今日故障下线，**优化工作到此结束**。本仓库为该卡全部实测结果的最终备份；下文所有数据均来自这张 11GB 显卡，不再有后续复测计划。

> **当前主环境与最新版本：`v3` on 精简版 Win10 + NVIDIA `621.40`**（2026-12-01，`[Windows X-Lite] Optimum 10 Pro v6+_zh-CN.ISO`）：在 `v2`（`actkv-b16k + MTP draft=3 adaptive`）基础上合入三项底层引擎/CUDA 优化（[ninfer-2080ti-perf-opt.patch](patches/local/ninfer-2080ti-perf-opt.patch)），现已在新重装的 Win10 主环境完成全套复测并通过全部质量与长稳验收。当前 Win10 主环境实测见 [docs/Win10-Optimum10Pro-621.40-实测对比.md](docs/Win10-Optimum10Pro-621.40-%E5%AE%9E%E6%B5%8B%E5%AF%B9%E6%AF%94.md) 与 [results/win10-621.40-benchmark.json](results/win10-621.40-benchmark.json)；三项优化原理与 Win11 早期 A/B 档案见 [docs/2080Ti-DFly2-性能优化实测.md](docs/2080Ti-DFly2-%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E6%B5%8B.md)。

---

## 一、系统与测试环境说明（以当前 Win10 主机为主）

当前主测试与运行环境为精简版 **Windows 10 + WDDM**，前置硬件与系统约束如下：

| 环境项 | 本机当前主配置 | 说明 / 对推理的影响 |
| :--- | :--- | :--- |
| **操作系统** | **`Microsoft Windows 10 专业版`**（`10.0.19045 / Build 19045`，镜像 **`[Windows X-Lite] Optimum 10 Pro v6+_zh-CN.ISO`**） | 精简系统显著降低桌面后台开销；`nsys` 实测 WDDM 下 `cuda_graph.launch` 宿主机提交降至 **`~1.55 ms/round`**（原 Win11 `26300` 为 `~2.01 ms/round`） |
| **处理器** | `Intel(R) Core(TM) i5-10400 CPU @ 2.90GHz` | 6C12T |
| **主机内存（RAM）** | `31.84 GiB`（约 `32 GB`） | 承载 Host Pinned KV（`50k` 约 `1.88 GB`、`88.5k` 约 `3.42 GB`） |
| **显卡（GPU）** | `NVIDIA GeForce RTX 2080 Ti`（`11,264 MiB` VRAM，Turing `sm_75`，PCIe 3.0 x16） | **仅此一张 GPU**；`sm_75` **无硬件 BF16 Tensor Core**，原生仅加速 FP16/INT8 Tensor Core |
| **显卡驱动 / CUDA** | **NVIDIA Driver `621.40`** / **CUDA Toolkit `13.5`（`V13.5.37`）** | 独立 `sm_75` 构建（MSVC `14.44.35207`），裁剪 PTX 以减小 runtime 体积 |
| **模型制品（只读）** | `Ternary-Bonsai-2.5-27B-PQ2_0-ninfer-v3.ninfer`（`model_id: bonsai2.5-27b`，`7,916,473,344` bytes） | MTP 权重形态下权重显存约 `7.09 GiB`（无 MTP 约 `6.70 GiB`） |
| **静默 GPU 约束** | 单实例独占 `127.0.0.1:8081`（不与 `8080` 原实例并行） | **精简 Win10 下即使保留 NVIDIA Overlay，空闲显存占用仅 `837–849 MiB`（空闲 `10,179–10,191 MiB`）**，`v3` 加载后系统剩余 **`2.06 GiB`** 安全余量（峰值 VRAM `8,940 MiB`） |

> **历史基线说明：** `v1`、`v2` 及初版 `v3` 优化 A/B 档案采集于重装前的 **Windows 11 专业版（`10.0.26300`）+ NVIDIA `621.24`** 环境（清后台后空闲 VRAM `9,445 MiB`，加载 `v3` 余量 `~1.31 GiB`），在下表统一标注为历史基线以供对比。

---

## 二、版本定义与变更历史（`v1 → v2 → v3`）

为了清晰区分“原版在用版本”“首次移植版本”和“当前性能优化版”，全项目统一采用如下版本编号：

| 版本号 | 代号 / 状态 | 来源 / 补丁基线 | 核心变更（解决了什么、遗留什么） |
| :--- | :--- | :--- | :--- |
| **`v1`**<br>*(原版 `v1-nomtp` / `v1-mtp`)* | **原版目录历史版本**（`8080` 端口） | `../Bonsai-2.5-27B-ninfer-q2-rk4v4` 官方预编译引擎 `ninfer@9ba127602246`（CUDA 13.4，无 KVMem / 无 ActKV） | **必须二选一**：① `v1-nomtp` 靠 `--kv-capacity auto` 撑到 `128K`（`128K→32K` 降级），但无 MTP，长历史仅 `25.6–43.67 tok/s`；② `v1-mtp` 开 MTP 提速到 `~106–116 tok/s`，但只能开 `64K→32K` 阶梯、无法跑 `88.5K` 且显存余量 `free 0 B`（WDDM 波动下会跌至 `52.8–65.3 tok/s` 或启动失败）。 |
| **`v2`** | **首次集成基线**（G0–G4 + `melis2023`，已淘汰基线） | `kvmem@e57dff4d` + `ninfer@5fe31077`（staged `72b409bd`）+ `ActKV / melis2023` 补丁 | **打通 `128K + MTP` 兼得**：以 `B=16384, R=1024` 设备工作窗配合 Host Pinned RAM 换页与 `page-softmax` 检索，`88.5K` 实现 **100% (5/5) 召回**、30 轮 `0/30` 失败、保留 `~1.3–1.6 GiB` 余量；同时用 `--draft-tokens 3 --adaptive-mtp` 跑出 `110–140 tok/s`。**遗留 3 处本卡瓶颈**：每轮全量扫描 `kvmem` 统计（`2.16 ms/round`）、`output_head` 退回无 BF16 Tensor Core 的软件模拟 MMA、`rk4v4` 未特化 ActKV `page_lse`（`14.62s`）。 |
| **`v3`**<br>*(当前主力：`v3-c512` 默认 / `v3-c1024` 可选)* | **当前 Win10 主环境默认版本**（2026-12-01 复测） | 在 `v2` 上合入 [ninfer-2080ti-perf-opt.patch](patches/local/ninfer-2080ti-perf-opt.patch)（默认全部启用，可用环境变量单开关回退） | **基于 `nsys` 剖析消除上述 3 大真实瓶颈**：① `kvmem` 统计 `500 ms` 节流（CPU 统计开销 `-94.7%`）；② `T2_G128_FP16` `FP32` `output_head` 改走 `sm_75` INT8 Tensor Core（单次 `3.86×`）；③ `rk4v4` 专核 `page_lse_lloyd4`（`19.0×` 加速，FP64 Oracle 误差 `1.22e-7`）。迁入精简 Win10 + `621.40` 后，WDDM 每次 `cuda_graph.launch` 再降 `22.7%`、显存余量扩至 **`2.06 GiB`**。 |

---

## 三、全版本关键数据总对比表（以当前 Win10 主环境为主 · RTX 2080 Ti 11GB）

> **口径说明：** `v2` 与 `v3` 同机评测均按**端到端生成口径** `wall_decode_tps = output_tokens / first_to_last_token_s`（与 `timings.predicted_per_second` 一致）对照，括号补充 Prometheus `decode_tps`；`v3 (Win10)` 为当前 **Optimum 10 Pro (`19045`) + `621.40`** 实测主表，`v1 / v2 / v3 (Win11 归档)` 为迁移前 **Win11 (`26300`) + `621.24`** 历史同卡实测档案。

| 版本 / 环境 | 核心方案与关键参数 | 逻辑上下文上限 | 实测全召回深度 | 1.8K 短请求 Decode (`tok/s`) | 47.3K 冷 TTFT (`s`) | 47.3K 长历史 Decode (`tok/s`) | 88.5K 冷 TTFT (`s`) | 88.5K 长历史 Decode (`tok/s`) | 45K 30轮稳定性 | 峰值系统 VRAM / 启动余量 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`v3-c512` (Win10 主环境)**<br>*(当前默认推荐版 · 621.40)* | `v2` + **三项底层优化**，`--prefill-chunk 512` | **`131,072`** *(活跃窗 `17,408`)* | **`88.5K` (`5/5` 100%)**、`48K` Agent `6/6` | 冷 **`126.17`** / 追问中位 **`134.53`** | **`47.34`** *(`1000.0 tok/s`)* | 冷 **`124.17`** / 跨 Pressure **`151.07`** / 峰 **`186.40`** | **`91.37`** *(`970.2 tok/s`, `88,542` tok)* | 冷 **`130.34`** *(`130.65 prom`)* / 追问 `113.35–181.62` | **`0/30` 失败** *(中位 **`146.10`**)* | **`8,940 MiB`** / 余 **`2.06 GiB`** |
| **`v3-c1024` (Win10 主环境)**<br>*(可选高速 Prefill · 621.40)* | `v3` + `--prefill-chunk 1024` | **`131,072`** *(活跃窗 `17,408`)* | **`47.3K` (`5/5` 100%)** | 冷 **`127.75`** / 追问中位 **`140.36`** | **`46.64`** *(`1015.0 tok/s`)* | 冷 **`133.00`** / 跨 Pressure **`168.30`** / 峰 **`193.27`** | 沿用 `v3` 引擎 *(未单测)* | 沿用 `v3` 引擎 *(未单测)* | 沿用 `v3` 引擎 | **`9,014 MiB`** / 余 **`~2.0 GiB`** |
| *`v3-c512` (Win11 历史归档)*<br>*(Win11 26300 · 621.24)* | 同上 `--prefill-chunk 512` | `131,072` *(活跃窗 `17,408`)* | `92.3K` (`5/5` 100%)、`48K` Agent `6/6` | 冷 `122.44` / 追问中位 `129.09` | `50.31` *(`981.8 tok/s`)* | 冷 `124.95` / 跨 Pressure `151.69` / 峰 `170.86` | `96.96` *(`953.0 tok/s`, `92,293` tok)* | 冷 `130.72` / 追问 `111.97–168.10` | `0/30` 失败 *(中位 `141.91`)* | `9,716 MiB` / 余 `~1.31 GiB` |
| *`v3-c1024` (Win11 历史归档)*<br>*(Win11 26300 · 621.24)* | 同上 `--prefill-chunk 1024` | `131,072` *(活跃窗 `17,408`)* | `47.3K` (`5/5` 100%) | 冷 `124.45` / 追问中位 `136.46` | `49.28` *(`1002.0 tok/s`)* | 冷 `123.51` / 跨 Pressure `152.55` / 峰 `169.26` | 沿用 `v3` 引擎 *(未单测)* | 沿用 `v3` 引擎 *(未单测)* | 沿用 `v3` 引擎 | `9,725 MiB` / 余 `~1.31 GiB` |
| *`v2` (Win11 历史基线)*<br>*(`actkv-b16k` 优化前)* | `KVMem+ActKV+MTP d3 adaptive`，`B=16K, R=1K, chunk 512` | `131,072` *(活跃窗 `17,408`)* | `88.5K` (`5/5` 100%) | 冷 `112.16` / 追问中位 `120.79` | `57.70` *(P1 `55.33`, G4 `54.51`)* | 冷 `110.19` / 跨 Pressure `131.49` / 峰 `139.74` | `107.98` *(G4 `105.04`)* | 冷 `115.91` / 追问 `102.23–156.72` | `0/30` 失败 *(中位 `130.71`)* | `9,294–9,688 MiB` / `~1.3–1.6 GiB` |
| *`v1-nomtp` (8080 原版无 MTP)* | 无 KVMem / 无 ActKV / 无 MTP，`128K→32K` 降级 | `131,072` *(静默)* / `65,536` *(带后台)* | `99.7K` 未 OOM *(未跑 5 针集)* | `51.95` *(带后台 `41.95`)* | `45.33` *(带后台 `51.88`)* | `43.67` *(带后台 `40.23`)* | `~99.7K`: `152.0` | `~99.7K`: `25.6–28.0` | 未测 | `10,944 MiB` / **`free 0 B`** |
| *`v1-mtp` (8080 原版带 MTP)* | 无 KVMem / 无 ActKV / MTP d3，`64K→32K` 降级 | `65,536` *(带后台 `49,152`)* | ❌ **无法支撑 `88.5K`** | `138.72` *(带后台 `101.75`)* | `46.43` *(带后台 `49.47`)* | `115.88` *(首轮跌至 `65.27`)* | ❌ 不支持 | ❌ 不支持 | 未测 | `10,736–10,775 MiB` / **`free 0 B`** |

### 系统迁移专项对照（Win11 `621.24` → 精简版 Win10 `Optimum 10 Pro v6+` + `621.40`）

| 对比维度 | Win11 (`26300`) + `621.24` | 精简 Win10 (`19045`) + `621.40` | 实测改善 |
| :--- | ---: | ---: | :--- |
| 空闲桌面显存占用 / 可用 | `1,583` / `9,445 MiB` *(清后台后)* | **`837–849` / `10,179–10,191 MiB`** | 可用显存 **`+734–746 MiB`** |
| `v3-c512` 峰值 VRAM / 余量 | `9,716 MiB` / `~1.31 GiB` | **`8,940 MiB` / `2.06 GiB`** | 峰值降 `776 MiB` |
| `nsys` `cuda_graph.launch` 提交 | `2.007 ms/round` | **`1.552 ms/round`** | **`-22.7%`**（`wait` 间隙 `-14.7%`） |
| `ms_per_round` (`v3-c512` 47.3K 冷 / 跨 Pressure) | `25.486` / `25.774 ms` | **`24.762` / `24.846 ms`** | 每轮降 **`0.72–0.93 ms`** |
| 1.8K 短请求 (`v3-c512`) 冷 / 追问 | `122.44` / `129.09 tok/s` | **`126.17` / `134.53 tok/s`** | **`+3.0%` / `+4.2%`** |
| 47.3K 冷 TTFT (`v3-c512` / `v3-c1024`) | `50.31s` / `49.28s` | **`47.34s` / `46.64s`** | **`-2.97s (-5.9%)` / `-2.65s (-5.4%)`** |
| 45K 30 轮长稳 (`v3-c512`) 中位 Decode | `141.91 tok/s` (`0/30` 失败) | **`146.10 tok/s`** (`0/30` 失败) | **`+3.0%`**（`119.27–182.76`） |

**对比小结：**
1. **Win10 + `621.40` 下的 `v3` 表现**：在 `131K` 逻辑上限、`88.5K` 100% 召回与 `45K` 30 轮 `0/30` 失败的基础上，日常与长历史 Decode 稳定在 **`126–193 tok/s`**；`47.3K` 冷 TTFT 已逼近当年纯显存版 `v1-mtp`（`v3-c1024` **`46.64s`** vs `v1-mtp` `46.43s`，仅差 `0.21s`），但拥有翻倍的上下文、100% 长历史召回与 **`2.06 GiB`** 显存安全余量。
2. **`v3` vs `v2` / `v1`**：相比 `v1-nomtp`（`25.6–43.67 tok/s`）快 **3×–4.5×**；相比 `v2`（`110–140 tok/s`）结合 Win10 + `621.40` 的 WDDM 优化，长历史冷 TTFT 缩短 `10s–16s`、追问中位提升约 `+15–25 tok/s`。
3. **注意事项**：`NINFER_T2_FP32_A8` 对 `output_head` 激活做 INT8 量化，在个别 logit 极近的 tie-break 上可能改变推理措辞步数（召回与稳定性已全部通过验证）；如要求与 `v2` FP32/BF16 回退路径严格一致，可设 `NINFER_T2_FP32_A8=0`。

---

## 四、`v3` 当前优化细节与启动配置

### 1. `v3` 新增的三项默认优化与回退开关

1. **`EngineCore::publish_runtime_stats()` `kvmem` 统计节流**（`engine_core.h`）：默认每 `500 ms` 在连续步间复用缓存，`NINFER_KVMEM_STATS_INTERVAL_MS=0` 恢复每步全量扫描。
2. **`T2_G128_FP16` `FP32` 输出 INT8 Tensor Core (`StoreFloatEpilogue`)**（`t2_a8.cu` / `linear.cpp`）：消除 `sm_75` 无 BF16 硬件引发的软件 MMA 回退，`NINFER_T2_FP32_A8=0` 可回退。
3. **`rk4v4` 专核 `page_lse_lloyd4`**（`attention_page_mass.cu`）：`uint4` 合并加载 + `__byte_perm` 共享内存解包，跨 GQA 头与样本复用 `K` 页，`NINFER_PAGE_LSE_FAST=0` 可回退。

### 2. 默认推荐参数与启动方法

**推荐命令行参数（`actkv-b16k` + `--spec mtp --draft-tokens 3 --adaptive-mtp`）：**
```text
--max-context 131072 --rope-yarn --kv-dtype rk4v4 --gdn-state-fp16
--kvmem --kvmem-actkv --kvmem-recall-strategy legacy --kvmem-query-scorer page-softmax
--kvmem-budget 16384 --kvmem-gen-reserve 1024 --kvmem-query-max-tokens 512 --kvmem-query-replay-max-tokens 2048 --prefill-chunk 512
--spec mtp --draft-tokens 3 --adaptive-mtp
```

- **图形界面启动**：直接双击根目录 [`start-recommended-8081.bat`](start-recommended-8081.bat)（监听 `http://127.0.0.1:8081/v1`，Model ID `bonsai2.5-27b`，日志自动写入 `logs/`）。
- **命令行 / 预设启动**：
  ```powershell
  # 默认安全配置 v3-c512
  .\start-recommended-8081.bat

  # 若需首条 user 消息直接传入 >16K 超长单轮文本，切通用预设 legacy-b16k
  .\start-recommended-8081.bat -Preset legacy-b16k

  # 若主机内存紧张，追加 SSD 溢出缓存（如 8 GiB）
  .\start-recommended-8081.bat -DiskCacheMiB 8192
  ```
- **可选 `v3-c1024`（追求最快冷 TTFT）**：将 `--prefill-chunk 512` 改为 `--prefill-chunk 1024`（在当前 Win10 主机上峰值 VRAM 为 `9,014 MiB`，仍留有约 `2.0 GiB` 余量，`47.3K` 冷 TTFT 降至 **`46.64s` / `1015.0 tok/s`**）。

---

## 五、历史配置完整存档（`v1` 与 `v2`）

### 1. `v1` 原版在用配置（`../Bonsai-2.5-27B-ninfer-q2-rk4v4`，`ninfer@9ba127602246`，8080 端口）

- **`v1-nomtp`（`start-Bonsai-2.5-27B-ninfer-q2-rk4v4.bat`）**：`--max-context 131072`（失败按 `128K → 96K → 64K → 48K → 32K` 自动降级）、`--kv-capacity auto`、`--kv-headroom-mib 0/256`、`--kv-dtype rk4v4`、`--gdn-state-fp16`、`--rope-yarn`、`--host-cache-mib auto`、`--device-snapshot-slots 1`。
- **`v1-mtp`（`start-Bonsai-2.5-27B-ninfer-q2-rk4v4-MTP.bat`）**：启用 MTP（权重 `7.09 GiB`），起始 `--max-context 65536`（失败按 `64K → 48K → 32K` 自动降级）、`--kv-headroom-mib 0`、`--device-snapshot-slots 1`。
- **原版已知禁忌**：禁止使用 `--wddm-evictable-budget`（会把显存打满到 `~48 MB` 剩余并导致 Host KV 疯狂换页、prefill 跌至 `~205 tok/s` 卡死）。

### 2. `v2` 上一阶段基线配置（G4 / P1，未含 `v3` 三项底层优化）

- 基于 `ninfer@5fe31077 + staged 72b409bd + ActKV/melis2023`，启动参数与 `v3-c512` 相同，记录存档于 [results/final-recommendation.json](results/final-recommendation.json) 与 [results/dfly2-inspired-baseline-profile.json](results/dfly2-inspired-baseline-profile.json)。
- 选型依据：`B=16384` 为严格 Pareto 最优（对比 `B=24576/32768/40960`，后三者虽能启动但因每步带宽与换页翻倍导致全面变慢）；`--draft-tokens 3 --adaptive-mtp` 优于 `--draft-tokens 2`（单步期望接受 token 更多、`127.30` vs `118.61 tok/s`）。

---

## 六、操作边界、固定版本与复现验证

- **隔离边界**：原项目 `../Bonsai-2.5-27B-ninfer-q2-rk4v4/` 及 `127.0.0.1:8080` 服务**只读且严禁操作**；本目录完全自包含，模型路径见 `local.settings.json`。详规见 [AGENTS.md](AGENTS.md)。

| 内容 | 固定来源 / 说明 |
|---|---|
| KVMem 源码 | `kvmem/kvmem@e57dff4d54d9b721c3e145c5d70e6911dfdd207e` |
| NInfer 基线与 staged 树 | `iamwavecut/ninfer-all@5fe3107796c050d5ab6e7c0e23f0a921958914e3`（staged tree `72b409bdda5a39466c5f519f7b994d5a8fc45432`） |
| 2080 Ti / ActKV 参考 | `LunaTacita/KVMem_Ninfer_ActKV_2080Ti@dcd38bcc7e66ca5796c15a10b04fe0cf40aa61d7` |
| `v3` 性能优化补丁 | [patches/local/ninfer-2080ti-perf-opt.patch](patches/local/ninfer-2080ti-perf-opt.patch) |
| `v1` 原项目 NInfer | `9ba127602246c48df1cdd71ebfe2e51434c8e113` |

- `docs/` 文档导航：
  - [docs/Win10-Optimum10Pro-621.40-实测对比.md](docs/Win10-Optimum10Pro-621.40-%E5%AE%9E%E6%B5%8B%E5%AF%B9%E6%AF%94.md)：**当前 Win10（`Optimum 10 Pro v6+`）+ `621.40` 主环境全套复测与剖析报告（最新）**
  - [docs/2080Ti-DFly2-性能优化实测.md](docs/2080Ti-DFly2-%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E6%B5%8B.md)：`v3` 三项优化细节与 Win11 早期 A/B 实测记录
  - [docs/DFly2-GPU基线剖析.md](docs/DFly2-GPU%E5%9F%BA%E7%BA%BF%E5%89%96%E6%9E%90.md)：`v2` 的 `nsys` 剖析与路线排除过程
  - [docs/G4-实测对比与最优配置建议.md](docs/G4-%E5%AE%9E%E6%B5%8B%E5%AF%B9%E6%AF%94%E4%B8%8E%E6%9C%80%E4%BC%98%E9%85%8D%E7%BD%AE%E5%BB%BA%E8%AE%AE.md)：`v1` vs `v2` 参数 Pareto 与优化前后静默 A/B 历史记录
  - [docs/G0-ActKV差异与架构审计.md](docs/G0-ActKV%E5%B7%AE%E5%BC%82%E4%B8%8E%E6%9E%B6%E6%9E%84%E5%AE%A1%E8%AE%A1.md) & [docs/G0-melis2023经验适用性.md](docs/G0-melis2023%E7%BB%8F%E9%AA%8C%E9%80%82%E7%94%A8%E6%80%A7.md)

```powershell
# 原项目隔离核验 & CPU 宿主单测（无需 GPU）
python scripts/verify_isolation.py
python scripts/run_host_tests.py

# 工具链检查 / 增量构建
powershell -ExecutionPolicy Bypass -File scripts\build_windows_sm75.ps1 -Action check
powershell -ExecutionPolicy Bypass -File scripts\build_windows_sm75.ps1 -Action build -Parallel 4

# 单算子 FP64 Oracle 测试（attention_page_mass）
cmd /c build\ninfer-sm75\run_test_pagemass.cmd

# 当前 Win10 主环境全量基准 + 30 轮长稳 + nsys 剖析
python scripts/run_win10_eval.py --out results/win10-621.40-benchmark.json
```
