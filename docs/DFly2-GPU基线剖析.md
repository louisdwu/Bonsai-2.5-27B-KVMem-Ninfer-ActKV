# DFly2-GPU基线剖析与环境核验报告

日期：2026-11-30（UTC+08:00）  
状态：**P0 环境核验通过；P1 GPU 实测与剖析因显存不足及存在 GPU 活跃负载而阻塞（未启动模型服务）**。  
结果分支：`gpu/dfly2-profile-handoff`（基于 `620c8607108cfbf64e5f8213184f044c408953ed`，已 cherry-pick `1675c329ede48179c8c5da3f62f93a6df4ea763c`）。

---

## 1. Git 交接与本机隔离核验

- 远程仓库在本机命名为 `gitea`（而非 `origin`）。已从 `gitea` 获取 `research/dfly2-mtp-handoff`，核对提交哈希为 `1675c329ede48179c8c5da3f62f93a6df4ea763c`（仅包含 `AGENTS.md`、`docs/DFly2借鉴研究与MTP优化方案.md`、`docs/GPU机器交接-DFly2研究.md` 3 个文件）。
- 未修改 `master`；从现有 HEAD（`620c860`）新建独立分支 `gpu/dfly2-profile-handoff` 并 cherry-pick 该文档提交。
- 保留了 `local.settings.json`、`sources/ninfer` 中的 staged 上游补丁以及全部本地未提交源码改动。

## 2. P0 环境核验结果

### 2.1 源码与补丁身份

- `sources/ninfer`：
  - `HEAD`：`5fe3107796c050d5ab6e7c0e23f0a921958914e3`（匹配 `provenance.lock.json` 的 `base_revision`）。
  - staged tree（`git write-tree`）：`72b409bdda5a39466c5f519f7b994d5a8fc45432`（匹配 `provenance.lock.json` 的 `patched_tree`）。
  - 5 个上游补丁文件（`patches/upstream/*.patch`）原始字节 SHA-256 全部与 `provenance.lock.json` 一致，无 CRLF 破坏。
  - 本地未暂存修改共 16 个文件（759 行 diff）：`patches/local/ninfer-actkv-legacy.patch` 反向校验通过（`git apply --check --reverse` 退出码 0），`src/ops/linear/gguf/gguf_linear.cpp` 与 `gguf_mxfp8.cu` 对应 `patches/local/ninfer-windows-kernel-dll-mxfp8-link.patch`。
- `sources/kvmem`：`HEAD` 为 `e57dff4d54d9b721c3e145c5d70e6911dfdd207e`（匹配 `provenance.lock.json`）。

### 2.2 构建产物、模型与 Profiler 工具

- 已有独立 sm_75 构建可直接复用，未重复编译：
  - `build/ninfer-sm75/portable/ninfer-serve.exe`：`243,712` bytes，`2026-11-27 03:27:12`，版本输出 `ninfer-serve untagged+5fe31077-dirty`。
  - `build/ninfer-sm75/portable/backends/cuda13/ninfer-runtime.dll`：`85,192,704` bytes，`2026-11-27 12:12:52`（晚于 `12:08-12:09` 的本地 ActKV/PIN_FALLBACK 源码修改）。
  - `build/ninfer-sm75/portable/backends/cuda13/ninfer_kernels.dll`：`153,505,792` bytes，`2026-11-27 03:27:11`。
- 只读模型输入（路径见本机 `local.settings.json`）：
  - 文件名：`Ternary-Bonsai-2.5-27B-PQ2_0-ninfer-v3.ninfer`（`model_id: bonsai2.5-27b`）。
  - 大小与时间：`7,916,473,344` bytes，UTC 修改时间 `2026-11-26T00:48:43.4512847Z`。
- 已安装可用的 NVIDIA Profiler：
  - Nsight Systems：`2026.5.2.323-265239015215v0`（`nsys.exe`）。
  - Nsight Compute：`2026.4.0.0 (build 39012641)`（`ncu.exe`）。
  - `sources/ninfer/src/core/nvtx.h` 已内建完整 NVTX3 域 `"ninfer"` 标记（含 `decode.mtp_round`、`decode.mtp.submit`、`decode.mtp.wait`、`DecodeMtpTarget`、`DecodeMtpDraft`、`MtpForward`、`MtpProposal`、`Score`、`CudaGraphLaunch` 等）。

### 2.3 隔离检查与宿主 CPU 测试

- `python scripts/verify_isolation.py`：**通过**（校验 17 个受保护文件 SHA-256 及 2 个大体积资产元数据，0 错误，未执行 GPU/服务操作）。
- `python scripts/run_host_tests.py`：**通过**（Zig 0.17.1 + Ninja，7/7 CTest 目标通过：`actkv_policy_test`、`actkv_render_test`、`kvmem_store_test`、`memory_contract_test`、`generated_history_test`、`query_policy_test`、`token_options_test`；`actkv_host_integration` 编译通过）。

---

## 3. P1 前置检查与显存阻塞说明

### 3.1 端口与 GPU 实测现场

- 端口监听检查：`127.0.0.1:8080` 与 `127.0.0.1:8081` 均空闲（未触碰 8080）。
- `nvidia-smi` 实测现场：
  - 设备：`NVIDIA GeForce RTX 2080 Ti`，驱动模式 `WDDM`，驱动 `621.24`，CUDA UMD `13.5`。
  - 总显存：`11,264 MiB`（WDDM 可用上限约 `11,028 MiB`）。
  - 当前已用：**`2,097 MiB`**，当前空闲：**`8,931 MiB`**。
  - GPU 占用与频率：利用率 `8%–9%`，温度 `46.8°C`，核心 `315 MHz`，显存 `405 MHz`。
  - 当前活跃 GPU 桌面/远程/覆盖层进程：`GameViewer`、`msedgewebview2`、`NVIDIA Overlay`、`Kettu`、`Tools3000`、`argus-admin`、`dwm`（依规未自动关闭任何进程）。

### 3.2 为什么判定为显存不足并停止启动服务

依据同构本二进制历史基线日志与结果文件：
- 默认配置 `actkv-b16k` 启动阶段需加载：`weights 7.09 GiB`（约 `7,260 MiB`）+ `runtime 932.7 MiB` + `CUDA graph planning allowance 256.0 MiB` + CUDA 上下文与工作区（静默 GPU 下整机峰值 `9,295–9,348 MiB`，`ninfer-serve` 进程自身需求约 `8.6–8.8 GiB`）。
- 历史记录 `logs/g3-actkv-ps-mtp3-b16k.log` 与 `results/g3-actkv-ps-mtp3-b16k.json` 显示：即使启动后仍有 `869.4 MiB` 空闲，47K 推理峰值时系统总显存仍升至 `10,430 MiB`（仅余 `598 MiB`）。
- 当前机器仅余 **`8,931 MiB`** 空闲且存在 `8%–9%` 持续 GPU 负载：
  1. 强行加载 `actkv-b16k` 将使启动余量降至约 `0–130 MiB` 甚至为负，极易触发 CUDA OOM 或 WDDM 共享内存换出；
  2. 现有远程/桌面图形负载会污染 TTFT、decode 与 `nsys` 剖析数据，不符合 `GPU机器交接-DFly2研究.md` 的静默 GPU 验收条件。

因此本轮未启动 `ninfer-serve.exe`，未编造任何本轮 GPU 性能数值，先向用户报告显存阻塞。

---

## 4. 现有默认配置的代码级剖析（未执行 GPU 剖析前的静态定位）

默认启动入口 `scripts/start-recommended-8081.ps1 -Preset actkv-b16k -Port 8081` 的核心参数：
- 主模型与缓存：`--max-context 131072 --rope-yarn --kv-dtype rk4v4 --gdn-state-fp16`
- KVMem / ActKV：`--kvmem --kvmem-actkv --kvmem-recall-strategy legacy --kvmem-query-scorer page-softmax --kvmem-budget 16384 --kvmem-gen-reserve 1024 --kvmem-query-max-tokens 512 --kvmem-query-replay-max-tokens 2048 --prefill-chunk 512`
- 投机解码：`--spec mtp --draft-tokens 3 --adaptive-mtp`

在当前已恢复并包含本地补丁的 `sources/ninfer` 源码中已确认：
1. **小草稿窗口限制**：`src/serve/serve_options.cpp:2352` 与 `src/runtime/engine/model_instance.cpp:499` 均硬性校验 `options.speculative.mtp_attention_window == 0`，且本轮按要求暂不实现小草稿窗口。
2. **MTP 批量解码与 NVTX 分段**：`ProgramImpl::decode_mtp_batch`（`src/models/qwen3_5/program/decode.cpp:827–1120`）外层挂有 `DecodeMtpRound`，内部通过 `DecodeMtpSubmit` / `DecodeMtpWait` 包裹 CUDA Graph（或 eager）执行；在 `src/models/qwen3_5/program/speculative/mtp.cpp:82–229` 中，目标验证与草稿生成分别被 `DecodeMtpTarget`（`target_verify_accept`）和 `DecodeMtpDraft`（`mtp_prepare_next_round` + `mtp_forward_decode_batch` 对齐 + `draft_window - 1` 步 AR）清晰切分，可直接被 `nsys` 捕获用于 P1 阶段拆解。
3. **Legacy 选页触发条件**：`ProgramImpl::prepare_window`（`src/models/qwen3_5/program/storage/kvmem_window.cpp:2186–2380`）仅在 `force_selection || compact_position(sequence, end) > kvmem_window_tokens` 时触发；`SelectionReason::Query` 在前缀命中边界复用 `state.query_selected`，而正常 `DecodePressure` 从驻留 `state.pages` 与 `state.feedback.pressure_scores` 中收缩，不会在每次普通 decode step 都重跑全历史评分。

### 缺失指标（待显存释放后补充）

- 实时冷输入（47K / 88K）、缓存命中追问、跨越 Pressure 边界三类路径的 GPU 实测与 `nsys` NVTX 阶段分解（目标验证 / GDN replay / MTP 对齐与 AR / 草稿注意力 / Query 评分与重放 / 换页 H2D-D2H）。

---

## 5. 解锁 P1 实测的下一步操作

请用户释放 GPU 显存（建议关闭或暂停占用较高的远程/网页/覆盖层进程，如 `GameViewer`、`msedgewebview2`、`NVIDIA Overlay` 等，使可用显存达到约 `>= 10.0–10.5 GiB` 且 `GPU-Util` 接近 `0%`）后，即可在 `127.0.0.1:8081` 上执行：
1. 基线无剖析对照组测速与计数器采集（`actkv-b16k` 冷输入 + 追问 + Pressure 边界）。
2. `nsys profile --trace=cuda,nvtx` 采集对应阶段的精确 GPU kernel 与 NVTX 耗时占比，据此决定是否进入 P2-A 或 P2-B。
