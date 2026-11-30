# DFly2-GPU基线剖析报告（P0 核验 + P1 默认配置实测）

日期：2026-11-30（UTC+08:00）  
状态：**P0 环境核验通过；P1 默认配置（`actkv-b16k + MTP draft=3 adaptive`）GPU 实测与 `nsys` 剖析完成（未实现或启用小草稿窗口）**。  
结果分支：`gpu/dfly2-profile-handoff`（基于 `620c8607108cfbf64e5f8213184f044c408953ed`，已 cherry-pick 交接提交 `1675c329ede48179c8c5da3f62f93a6df4ea763c` 为 `06034dc`）。  
结构化原始数据见 [results/dfly2-inspired-baseline-profile.json](../results/dfly2-inspired-baseline-profile.json)。

---

## 1. Git 交接、环境与隔离核验（P0）

- **Git 交接与保留**：
  - 本机远端名为 `gitea`（非 `origin`），已从 `gitea` 获取 `research/dfly2-mtp-handoff` 并核对提交哈希 `1675c329ede48179c8c5da3f62f93a6df4ea763c`；在独立结果分支 `gpu/dfly2-profile-handoff` 上完成 cherry-pick，未修改 `master`。
  - 保留 `local.settings.json`、`sources/ninfer` 中 staged 上游补丁（`write-tree` 为 `72b409bdda5a39466c5f519f7b994d5a8fc45432`，`HEAD` 为 `5fe3107796c050d5ab6e7c0e23f0a921958914e3`）、16 个本地未暂存修改文件（`patches/local/ninfer-actkv-legacy.patch` 反向校验通过）以及 `sources/kvmem`（`e57dff4d54d9b721c3e145c5d70e6911dfdd207e`）。5 个上游补丁 SHA-256 全部与 `provenance.lock.json` 一致。
- **构建与模型身份**：
  - 复用独立 sm_75 构建：`build/ninfer-sm75/portable/ninfer-serve.exe`（`ninfer-serve untagged+5fe31077-dirty`，`243,712` bytes）、`backends/cuda13/ninfer-runtime.dll`（`85,192,704` bytes）、`backends/cuda13/ninfer_kernels.dll`（`153,505,792` bytes）。
  - 只读模型：`Ternary-Bonsai-2.5-27B-PQ2_0-ninfer-v3.ninfer`（`model_id: bonsai2.5-27b`，`7,916,473,344` bytes，UTC 修改时间 `2026-11-26T00:48:43.4512847Z`）。
- **隔离与宿主测试**：
  - `python scripts/verify_isolation.py`：`pass`（17 个受保护文件 SHA-256 + 2 个大体积资产元数据校验通过）。
  - `python scripts/run_host_tests.py`：`pass`（7/7 CTest 目标及 `actkv_host_integration` 通过）。
- **实验端口与测试前显存处置**：
  - 初始检查时显存空闲仅 `8,931 MiB`、活跃图形进程占用 `2,097 MiB`；按用户指令关闭可安全退出的后台进程（`NVIDIA Overlay`、后台 `msedge`、`SystemSettings`）后，复测启动探针 `actkv-b16k` 成功加载（`free 1.28–1.61 GiB`，实测空闲前 VRAM 占用降至 `1,583 MiB` / 空闲 `9,445 MiB`，GPU-Util `4%`）。
  - 实验全程绑定 `127.0.0.1:8081`，未启动或触碰受保护端口 `8080`。

---

## 2. 实验环境与固定基线配置

- **硬件与驱动**：`NVIDIA GeForce RTX 2080 Ti`（`11,264 MiB`，WDDM，Driver `621.24`，CUDA `13.5`），跑测前空闲 `46.8°C`（`300/405 MHz`，已用 `1,583 MiB`，空闲 `9,445 MiB`，GPU-Util `4%`），跑测结束 `54.5°C`。
- **固定基线参数**（未修改小草稿窗口，`mtp_attention_window == 0` 由 `serve_options.cpp:2352` 与 `model_instance.cpp:499` 强制校验）：
  `--max-context 131072 --rope-yarn --kv-dtype rk4v4 --gdn-state-fp16 --kvmem --kvmem-actkv --kvmem-recall-strategy legacy --kvmem-query-scorer page-softmax --kvmem-budget 16384 --kvmem-gen-reserve 1024 --kvmem-query-max-tokens 512 --kvmem-query-replay-max-tokens 2048 --prefill-chunk 512 --spec mtp --draft-tokens 3 --adaptive-mtp`
- **设备容量与内存占用**：`KV 17,408 tokens, rk4v4, explicit | pages 272/272 | runtime 932.7 MiB`（weights `7.09 GiB`）；跑测期间系统总 VRAM 峰值 `9,688 MiB`（无插桩） / `9,794 MiB`（`nsys`）；47.3K 会话末 Host KV `1,024.8 MB`、`statistics 158.9 MB`、`staging 67.0 MB`；88.5K 会话末 Host KV `1,743.8 MB`、`statistics 381.5 MB`、`staging 67.0 MB`。

---

## 3. 无插桩基线实测结果（`scripts/run_dfly2_p1_profile.py`）

> 说明：本轮为单轮 P1 基线剖析与瓶颈定位（`temperature=0.0`，与 `eval_suite.py` 相同五针+矛盾覆盖+工具调用语料与答案键），不代替多轮配对 G4 统计检验。

| 路径 | 请求 | Prompt / Cached Tokens | Output | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | MTP / Ngram 接受 | 逐位接受 `[p0,p1,p2,p3+]` | ms/round | 峰值 VRAM (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| **1.8K 短请求** | 冷输入 | `1,721 / 0` | 247 | 1.5316 | 1127.89 | 111.98 | `acc=0.5486` (含2轮ngram) | `[64, 56, 38, 0]` | 25.03 | 9686 |
| **1.8K 短请求** | 5 轮缓存追问中位 | `1,792–1,968` | 50–240 | 0.2184 | 233.8–331.0 | **120.13** (`109.5–126.6`) | `acc=0.7231` | — | 24.7–27.4 | 9688 |
| **47.3K 检索** | 冷输入 (`recall=5/5`) | `47,281 / 0` | 330 | 55.3266 | 855.60 | 110.25 | MTP `220/315`, Ng `4/30` | `[90, 72, 62, 0]` | 28.56 | 9688 |
| **47.3K 追问** | `followup_1` (纯 MTP) | `47,456 / 47,276` | 391 | 0.8231 | 258.00 | 105.96 | MTP `256/408`, Ng `0/0` | `[109, 85, 62, 0]` | 28.11 | 9688 |
| **47.3K 追问** | `followup_2..5` 缓存 | `47,542–47,938` (`99.7–99.8%`) | 153–235 | 0.7221–0.8098 | 152.1–216.4 | **124.57–158.64** | 含 Ngram 辅助 | `[27..59, ...]` | 30.6–34.4 | 9688 |
| **47.3K 跨 Pressure** | `pressure_crossing_gen` | `48,231 / 47,933` | 1600 | 1.4391 | 229.45 | **135.84** | MTP `1034/1207`, Ng `139/315` | `[393, 357, 328, 12]` | 29.54 | 9688 |
| **47.3K Pressure 后** | `post_pressure_followup` | `48,275 / 48,226` | 124 | 0.6865 | 88.19 | 111.64 | MTP `71/105`, Ng `15/30` | `[31, 26, 17, 1]` | 31.62 | 9688 |
| **88.5K 检索** | 冷输入 (`recall=5/5`) | `88,542 / 0` | 346 | 107.9822 | 820.85 | 115.91 | MTP `237/312`, Ng `4/30` | `[93, 81, 67, 0]` | 28.98 | 9688 |
| **88.5K 追问** | `followup_1..5` 缓存 | `88,719–89,197` (`99.8–99.9%`) | 211–288 | 0.8448–0.9483 | 134.7–233.2 | **102.23–156.72** (中位 `150.37`) | 含 Ngram 辅助 | — | 29.1–36.5 | 9688 |

质量验证：47.3K 与 88.5K 均实现 `5/5 (1.0)` 召回、`stale_leaked=False`、全部后续多轮与跨越 `R=1024` 边界后追问均通过。

---

## 4. 诊断计数验证（`--kvmem-verify-transfers`，47.3K）

在独立诊断运行中（`logs/p1-diag-47k-transfers.log`），统计了 `809` 轮 MTP 解码期间的真实选页与换页触发次数：

- `KVMEM_ACTIVE_KV route=mtp`：**`809`** 轮
- `KVMEM_RETRIEVAL`（Query 检索）：**`8`** 次（每请求边界 1 次，**0 次**发生在普通 MTP step 内）
- `KVMEM_REPLAY_QUERY_SELECTION`：**`0`** 次（受控于 `512/2048` 上限）
- `KVMEM_PRESSURE phase=prefill`：**`60`** 次（每次 47K 冷 prefill 按 `R=1024` 步长触发 30 次）
- `KVMEM_PRESSURE phase=decode`：**`1`** 次（仅在 `pressure_crossing_gen` 生成跨越 `R=1024`、达到 `logical=48751` 时从 272 页收缩至 256 页）
- `KVMEM_ACTKV_PIN_FALLBACK`：`0` 次；`cold_mandatory`：`0` 次。

**结论**：`actkv-b16k` legacy 路径在稳态 MTP 解码中**不存在每轮重复全历史选页**。

---

## 5. `Nsight Systems` NVTX + CUDA Graph Node 阶段剖析

使用 `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none`，并通过 `scripts/analyze_nsys_p1.py` 将 `CUDA_GRAPH_NODE_EVENTS` 的 `execNodeId -> originalGraphNodeId -> 捕获期 NVTX` 与 `CUPTI_ACTIVITY_KIND_RUNTIME` 关联，实现 **0 个未归因 kernel**。

### 5.1 Profiler 开销核对（88.5K 同请求对照）

- `cold_85000` TTFT：`108.95s`（`nsys`）vs `107.98s`（无插桩），仅 `+0.90%`；
- `followup_1 / followup_3` Decode：`94.09 / 141.99 tok/s`（`nsys`）vs `102.23 / 156.72 tok/s`（无插桩），约 `-7.9%` 至 `-9.4%`（源自 `--cuda-graph-trace=node` 对每个 graph node 的硬件采集开销）；热追问 TTFT 几乎无额外开销（`+2.2%` 内）。

### 5.2 Decode GPU Kernel 与墙钟阶段拆解

| 阶段归因（GPU Kernel Time） | 47.3K 缓存追问 (`followup_2..5`) | 47.3K 跨越 Pressure (`428 rounds`) | 88.5K 缓存追问 (`followup_1..3`) | 说明 |
| :--- | ---: | ---: | ---: | :--- |
| **`decode:target.verify.post_mixer`** | 37.4%–38.8% | **39.63%** (`4,523.0 ms`) | 36.9%–40.2% | 目标模型 48 层 MLP / MoE / Norm |
| **`decode:target.verify.gdn`** | 18.6%–19.2% | **19.49%** (`2,224.4 ms`) | 18.4%–19.6% | 目标模型 36 层 GDN |
| **`decode:target.verify.attention`** | 16.2%–16.7% | **16.92%** (`1,931.4 ms`) | 16.2%–17.0% | 目标模型 12 层全注意力（读 16K KV） |
| **`decode:target.other`** | 10.9%–13.3% | **11.36%** (`1,296.5 ms`) | 10.2%–13.8% | 目标嵌入、LM Head、采样等 |
| *目标验证小计（Target Verify）* | *85.3%–85.8%* | ***87.40%*** | *85.3%–86.8%* | **Decode 绝对主力** |
| **`decode:draft.mtp.ffn_and_proj`** | 5.3%–5.9% | **5.92%** (`675.6 ms`) | 5.3%–5.9% | MTP 层 QKV / O / FFN 投影 |
| **`decode:draft.mtp.proposal`** | 3.4%–3.8% | **3.83%** (`436.7 ms`) | 3.5%–3.8% | MTP LM Head + 3 步草稿采样 |
| **`decode:draft.mtp.attention`** | **1.50%–1.57%** | **1.67%** (`190.4 ms`) | **1.52%–1.64%** | **MTP 草稿注意力（读 16K KV）** |
| `decode:draft.bridge_and_prep` + `other` | 3.2%–4.0% | 1.19% | 1.9%–4.4% | 对齐准备、杂项 |

以 47.3K `pressure_crossing_gen`（428 轮，`decode.mtp_round` 墙钟 **`12,612.1 ms`**，平均 `29.47 ms/round`）为例的 CPU 提交/同步与搬运：
- `decode.mtp.submit`：`859.9 ms`（`2.01 ms/round`，其中 `cuda_graph.launch` 占 `853.4 ms` = `1.99 ms/round`），约占 decode 墙钟 **6.8%**；
- `decode.mtp.wait`：`11,639.5 ms`（GPU decode kernel 总计 `11,413.7 ms`，剩余同步间隙约 `225.8 ms` ≈ `0.53 ms/round`）；
- `draft.mtp.attention` 占 `decode.mtp_round` 总墙钟仅 **`190.36 / 12,612.12 = 1.51%`**（在 88.5K `followup_1` 中为 **`43.72 / 2,918.27 = 1.50%`**）。

### 5.3 搬运（H2D / D2H）与冷/热 TTFT 剖析

- **88.5K 冷输入**（`wall=112,245.9 ms`）：`prefill` GPU kernel `102,091.1 ms`（占 91% 墙钟）；`prefill:HTOD` `22,282.8 MB`（`1,863.6 ms` GPU），`prefill:DTOH` `2,055.9 MB`（`172.4 ms`）；`kvmem.attention.mass-and-readback` / `feedback` / `statistics.commit` 各约 `15.9–16.3 s` 与 prefill 异步重叠运行。
- **88.5K 热追问**（`followup_1`，`wall=4,176.6 ms`，decode `2,918 ms`，TTFT 部分 ~`1.26 s`）：`prefill` GPU `424.0 ms`；冷页与状态恢复 `HTOD` 合计 `831.3 MB`（GPU 搬运 `80.5 ms`）；`kvmem` 统计读回与反馈约 `~88 ms`。

---

## 6. 结论与路线决策

按照 `docs/DFly2借鉴研究与MTP优化方案.md` 的进入条件与停止条件：

1. **停止 Route A（小草稿注意力窗口 `--mtp-attention-window` A1/A2）**：
   - `decode:draft.mtp.attention` 在 47.3K 与 88.5K 下仅占 decode GPU 时间的 **1.50%–1.67%**（占 `decode.mtp_round` 墙钟 **1.50%–1.51%**）。
   - 即使 100% 消除且接受率零损失，理论最高加速仅 **`1 / (1 - 0.0151) = 1.0153x`（+1.53%）**，远低于 10% 的瓶颈筛选门槛与 5% 的实测收益验收门槛；而一旦因限制远处页导致接受率轻微下降，反而会净减速。
2. **停止 Route B（消除每轮 `prepare_window` 重复选页）**：
   - 809 轮 MTP 解码仅触发 8 次 Query（每请求 1 次）与 1 次 `DecodePressure`，**不存在每轮重复检索**。
3. **当前推荐结论**：
   - **保留现有默认配置 `actkv-b16k + MTP draft=3 adaptive` 不变**，不修改小草稿窗口限制。
   - 若后续继续优化，真正占比较大的方向为：**WDDM 下减少 `cuda_graph.launch` 提交与同步开销（~2.5 ms/round，占 ~8%）**，以及 **目标验证层（`post_mixer` + `gdn` + `attention`，合计 ~76% decode GPU）或冷 Prefill（55s/108s）算子吞吐**。

> **后续进展（2026-11-30）**：基于上述剖析定位，已在独立补丁 [patches/local/ninfer-2080ti-perf-opt.patch](../patches/local/ninfer-2080ti-perf-opt.patch) 中完成三项真实优化（`publish_runtime_stats` 节流、`output_head` INT8 Tensor Core、`page_lse_lloyd4`），实测对比与质量验收见 [docs/2080Ti-DFly2-性能优化实测.md](2080Ti-DFly2-%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E6%B5%8B.md)。
