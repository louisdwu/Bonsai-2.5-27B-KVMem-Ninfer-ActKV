# G0 差异审计：上游 KVMem+NInfer 与参考 ActKV 实现对照

**审计时间**：2026-11-26  
**底座版本**：`kvmem/kvmem@e57dff4d54d9b721c3e145c5d70e6911dfdd207e` + `iamwavecut/ninfer-all@5fe3107796c050d5ab6e7c0e23f0a921958914e3` + 5 项上游补丁（`write-tree = 72b409bdda5a39466c5f519f7b994d5a8fc45432`）  
**对照参考**：`LunaTacita/KVMem_Ninfer_ActKV_2080Ti@dcd38bcc7e66ca5796c15a10b04fe0cf40aa61d7`（`reference/2080ti-actkv/patches/v0.1.1-sm75-port.patch`）

---

## 1. 上游底座已原生具备的能力（无需再移植旧补丁）

1. **Turing `sm_75` 硬件支持已原生进入上游**
   - `sources/ninfer/CMakeLists.txt` 原生接收 `CMAKE_CUDA_ARCHITECTURES=75`（`NINFER_TIER_TURING=1`、`DeviceTier::Turing`、`TuringShapes` 64 KiB 共享内存上限适配）。
   - 不应再迁移参考仓库里针对 CUDA 12.6 的降级/手改 `sm_75` 内核补丁。
2. **Bonsai 2.5 27B PQ2_0 / Ternary (`T2_G128_FP16`) 与 MTP 已原生注册**
   - `src/core/qtype.h` 与 `src/artifact/formats.cpp` 已注册 `T2_G128_FP16`（及 `Q2_G64_FP16`、`PTQ1_G128_FP16`、`T5_G128_FP16`），`src/ops/linear/t2/` 已提供 Turing 适配。
3. **Query 检索打分、图扩散与正向 LRFU 已重构并内置**
   - `sources/kvmem` 提供 `--kvmem-query-scorer page-softmax|meanq-cosine`、`--kvmem-score-agg mean|max`、`--kvmem-graph-alpha`、`--kvmem-lrfu`（`lrfu.hpp` 已修复仅强化正证据的阈值过滤）。
   - `sources/ninfer` 额外新增 `--kvmem-recall-strategy layerwise`（按层独立调度 + 32/64-token Mean-K + `unique_query_anchor`）。
4. **运行时语义预算接口已内置**
   - `KvMemStore::set_runtime_select_budget(uint32_t tokens)` 已在 `sources/kvmem` 提供。

---

## 2. ActKV 三支柱差异与本工作区移植状态

| ActKV 支柱 | 参考实现 (`2080ti-actkv`) | 上游集成 (`kvmem@e57dff4d + ninfer@5fe31077`) | 本工作区当前状态 (`patches/local/ninfer-actkv-legacy.patch`) |
|---|---|---|---|
| **支柱一 A：动作区 Query** | `chat_template.cpp` 优先取最新 `Assistant` 可见内容作为 `memory_query`，回退到最新真实 `User` | 工具续接默认 `append + Pressure`，不设 `memory_query` | **已移植（`--kvmem-actkv`，Legacy 召回）**：同时覆盖 `Assistant` 文本与 `tool_calls` 的 `function/name` + `function/arguments`；排除未渲染 reasoning 与工具 observation |
| **支柱一 B：System + Task 强制保留** | `pinned_prefix_tokens` 覆盖前导 `System/Developer` + 首轮 `User`，但设 1/4 预算上限静默截断 | 仅按固定 `--kvmem-sink-tokens` 页数保留 | **已移植（无静默截断）**：`actkv_sink_blocks()` 覆盖完整 `pinned_prefix_tokens`，超出 `--kvmem-budget` 时通过 `validate_actkv_mandatory()` 显式报错；已同步修复 `memory_image_pages()` 的预算对齐 |
| **支柱二：置信度驱动自适应预算** | `KvMemConfidenceMonitor` + 全局开启 `arm_logprobs`/`fetch_logprobs`（`--kvmem-conf-budget`） | 未内置监控器；`set_runtime_select_budget` 接口存在 | **暂缓移植（`adaptive_budget=0`）**：参考仓库实测在 2080 Ti 上 8/8 召回无增益且每步强制 D2H 拉取 top-k logprobs 导致短 decode 降速 ~1%；待 G2/G3 跑通基本盘后再决定是否作为可选实验开关接入 |
| **支柱三：Query 相关 KV 评分与 LRFU** | 旧版 `MeanK / SubBlockMeanK(MaxSim) / PerToken` + 正向 LRFU | 新版 `PageSoftmaxCuda`（`page-softmax` / `meanq-cosine`）+ `graph_alpha` + 正向 `LrfuHistory` + `Layerwise` 策略 | **直接复用上游新版评分器与 LRFU**，待 G4 同条件对比 `page-softmax` / `meanq-cosine` / `lrfu` |

---

## 3. 已发现并处理的边界问题

1. **`tests/host` 独立纯 CPU 构建缺失 NVTX3 与部分引擎桩函数**：已通过 `tests/host/stub_include/nvtx3/nvToolsExt.h` 和 `tests/host/render_test_stubs.cpp` 修复，不侵入 `sources/ninfer` 生产代码。
2. **多模态 + ActKV 强制保留页预算检查不一致**：修复 `kvmem_window.cpp` 中 `memory_image_pages()` 在 `actkv` 开启时改用 `actkv_sink_blocks()`。
3. **待 G2/G3 重点验证的风险点**：
   - `--kvmem-actkv` 触发 `Assistant` 历史动作作为 `Query` 后，会走 `rewind_memory_query()` 重放 `query_begin -> prompt_tokens`（包含其后的 `Tool` 输出）：需在 G2/G3 实测验证其与 MTP (`--spec mtp`) 及 prefix cache 的协同稳定性与耗时开销。
   - 多轮对话出现第 2/3 个全新 `User` 任务时，当前 `pinned_prefix_tokens` 仍钉住第 1 个任务；需在长多轮测试中观察是否合理。
   - 参考仓库已知 `sm_75 + MTP + KV restore` 长多轮可能偶发 `cudaErrorMisalignedAddress`（参考文档已详细记录），本工作区新版 NInfer 底座是否已解决必须在 G2/G3 实测验证。

---

## 4. G1 编译前置环境清单（当前机器待补齐）

`sources/ninfer/CMakeLists.txt` 与 `cmake/Dependencies.cmake` 要求（当前本机均未安装）：
1. **Visual Studio 2022 Build Tools / IDE >= 17.14**（MSVC >= `19.44`，推荐 17.14.x，含 C++ 桌面开发工作负载）。
2. **NVIDIA CUDA Toolkit >= 12.8**（当前驱动 `621.24`，建议安装 **CUDA 13.4** 或 **13.5**；注意规避 13.2.0/13.2.1）。
3. **vcpkg 依赖树**（x64-windows）：`curl`（>= 7.85）、`ffmpeg[zlib]`、`pkgconf`。
