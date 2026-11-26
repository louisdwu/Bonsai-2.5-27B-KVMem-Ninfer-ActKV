# G0 对照证据：melis2023/ninfer-kvmem-actkv 经验适用性

**审计时间**：2026-11-27
**底座版本**：`kvmem/kvmem@e57dff4d54d9b721c3e145c5d70e6911dfdd207e` + `iamwavecut/ninfer-all@5fe3107796c050d5ab6e7c0e23f0a921958914e3` + 5 项上游补丁（`write-tree = 72b409bdda5a39466c5f519f7b994d5a8fc45432`）
**对照对象**：https://github.com/melis2023/ninfer-kvmem-actkv （README，2026-11-27 抓取；其自身基座为 `iamwavecut/ninfer-all@8319e8f5` 的 fork，与本地底座**不同谱系**）
**证据类型**：本地源码静态核对（grep / 文件读取，证据行号见各条）+ 对方仓库公开自报数据。**未做任何编译或 GPU 运行验证**；对方数据未在本工作区复现，不构成本项目的性能承诺。

**血缘关系**：`reference/2080ti-actkv/README.md` §十一 已将 melis2023 仓库列为"ActKV 与 KVMem 环的机制对照参考"，本对照与既有 G0 审计（`G0-ActKV差异与架构审计.md`）互补：前者对照 LunaTacita 参考实现，本文对照 melis2023 线上累积的修复与实测经验。

---

## 1. 结论总览

melis2023 的经验分三类处置：

| 类别 | 处置 | 条目数 |
|---|---|---|
| 一、已在本地底座 | 勿重复移植；G1–G4 作为验证项 | 6 |
| 二、底座确缺 | 按机制移植进 `patches/local/`（禁止直接 apply 对方补丁） | 3 + 1 项暂缓 |
| 三、方法论/不适用 | 测试设计与配置经验照抄；DFlash2/NVFP4/16GB 数字不采用 | 见 §4、§5 |

---

## 2. 已在底座的能力（勿重复移植）

| melis2023 的经验 | 本地证据 |
|---|---|
| ActKV LRFU 算法 1（hit 加原始分、miss 只衰减、首见从零；其 LongMemEval 54/60 vs EMA 50/60） | `sources/kvmem/kvmem/include/kvmem/lrfu.hpp:57–79`：`preview()` 为 `lambda_ × 旧分 + (过 top-fraction 阈值 ? 原始分 : min(原始分, 0))`，注释明确 "hit fraction gates positive reinforcement only"。语义与 ActKV 论文算法一致 |
| KVMEM_PRESSURE 压力日志 | `patches/upstream/ninfer-kvmem-2026-11-25.patch:21729`（`KVMEM_PRESSURE phase=%s logical=%u candidates=%zu selected=%zu`） |
| query replay 机制本体（`rewind_memory_query`） | 同补丁 `:16856 / :18475 / :22792`；实现位于 `sources/ninfer/src/models/qwen3_5/program/storage/kvmem_window.cpp:3342`，并已被 `patches/local/ninfer-actkv-legacy.patch` ActKV 化 |
| DFlash 草稿条件化 floor（对方 2026-11-02 修复的上游演化版） | `kvmem_window.cpp:1192`：`s.dflash_context_frontier != begin \|\| s.dflash_context_floor != 0` 的状态一致性断言——floor/frontier 契约已在底座 |
| DFlash2 模型支持全套 | `sources/ninfer/src/models/dflash2/`（`config.*`、`drafter.*`）+ `configs/bonsai2-27b-dflash2.ini` |
| MTP 投机路径 | `sources/ninfer/src/models/qwen3_5/program/speculative/`（`mtp.cpp`、`mtp_alignment.h`、`target_verification.cpp`） |

**重要约束**：melis2023 的补丁文件**不能直接 apply**。其基座为 `8319e8f5` 谱系，本地为 `5fe31077` + 官方 kvmem 集成线（2026-11-25），多数同名修复已由上游以不同实现进入本地底座。所有借鉴必须按机制重写、走 `patches/local/` 流程并配 host 测试。

**未逐行核对、留待运行期验证**：满窗口驱逐（对方 61K 场景重选 55→0 次、wall 82.2→75.8s）与差分 restore（64K 163ms→33–51ms）是否已含。静态 grep `high.?water|reselect|incremental` 在 `kvmem_window.cpp` 无直接命中；G3 通过 `KVMEM_PRESSURE` 日志的重选计数与 restore 耗时实测判定，不预先移植。

---

## 3. 底座确缺、值得按机制移植（按优先级）

### 3.1 P0：`rewind_memory_query` 崩溃兜底

- **本地现状**：`kvmem_window.cpp:3344–3347` 与 `:3350–3351` 两处 `throw std::logic_error`（"KVMem query replay has no complete exclusive checkpoint" / "…checkpoint is not the current query boundary"）。触发场景：tool 续接、fork 未 settle、StateImage 非独占——异常上抛即 worker 退出、请求 500。
- **对方语义**（其 2026-11-02 修复）：checkpoint 缺失 / 状态非独占 / fork 未 settle 时返回 false，回退普通 prefill，不再 500。
- **移植风险评估：低**。调用点已按布尔返回值分支（`patches/upstream/ninfer-kvmem-2026-11-25.patch:16856` 的 `if (rewind_memory_query(sequence))`），两处 throw 改 `return false` 即可复用现有回退分支；回退分支实际行为在 G2 验证。
- **为什么 P0**：该函数正是 `G0-ActKV差异与架构审计.md` §3 风险点 1（ActKV query 重放 × MTP × prefix cache 协同）的必经路径，也与参考包已知限制"sm_75 + MTP + 多轮 restore 偶发 `cudaErrorMisalignedAddress`"（`指南/已知问题与运行时限制.md` §1）同属 turn closure / restore 路径。是 G2 smoke 与 G3 30 轮稳定性的前提补丁。
- **测试**：`tests/host` 已有独立 CPU 构建与桩（见 G0 审计 §3.1），可为"checkpoint 缺失时返回 false"补用例。

### 3.2 P1：cold mandatory 页的 pressure 降级

- **本地现状**：全库 grep `cold_mandatory` 无命中。pressure 重选遇到冷 mandatory 页（sink / system / 工具 schema / brief）不在 `state.pages` 时的行为未核对——若沿旧逻辑抛错，长会话 + 历史 restore + 锚点组合下会打崩 worker。
- **对方语义**（其 2026-11-06 修复）：cold mandatory 页有完整 host 归档 → 保留在 working set 交给 restore；无持久副本 → 从 mandatory 降级丢弃并打日志 `KVMEM_PRESSURE cold_mandatory=N recovered=N dropped=N`，不崩溃。
- **移植时机**：G3 压力测试（多轮 + restore + 锚点）暴露该问题后移植；若底座新逻辑已隐式处理，则以日志证明并记录。

### 3.3 P1：工具消息锚点系列

- **本地现状**：引擎源码内 grep `tool_success|tool_msgs` 仅命中测试脚本局部变量（`sources/kvmem/tests/generated-history-http.py:171`）。本地 ActKV 支柱 1A/1B 只覆盖动作区 query 与 sink/任务强制保留，**没有**消息级分类保留。
- **对方语义**（其 2026-11-02/04/06 累积）：
  - 工具消息分类 Call / Result / Error / Mutation / Read；
  - 最近 2 条错误固定保留（cap 3%B）、最近 2 条成功写/改结果固定保留（cap 3%B）、普通工具消息最近 4 条（cap 8%B）；
  - 同一文件 read 只保留最新一次（重复读取不挤占窗口）；
  - 成功工具调用按 `(tool, file)` 去重的成功锚点（cap 4%B，默认留 2 条），工具名小写化、路径分隔符统一；
  - `KVMEM_PROMPT_PIN` 增加 `tool_msgs` / `tool_success` 观测字段。
- **价值定位**：这是 ActKV 论文三支柱之外、对方自加的服务端策略层，专治 agent 的 read → edit 失败 → read 循环与工具名漂移；本工作区实际负载（WorkBuddy/agent 长会话）正是目标场景。与支柱 1A/1B 互补：不动 query/sink 逻辑，只扩展 mandatory 集合与观测。
- **对方已知边界**（照抄其结论）：服务端只能保证记录不被压缩，无法阻止客户端重复发起 Read；彻底去重需客户端缓存。

### 3.4 P2（暂缓）：动态 sink / recent gating

对方经验：sink 取 `[0, first_user)` 实际页（cap 10%B）、recent 取最后 8 条消息实际页（cap 15%B）**仅在请求带 tools 时启用**，纯文本长对话回退固定 recent——动态 recent 会挤占长召回所需检索页。本地暂缓依据：参考包 40K 多针判据已 8/8 饱和、纯文本场景无增益证据；留 G4 带工具多任务场景再开。

---

## 4. 方法论与测试设计可直接复用

| 项 | 对方做法（自报数据，未本地复现） | 本地落点 |
|---|---|---|
| 多针召回夹具 | 33 针 262K NIAH、256K 三针 5%/50%/95%、128K 三针 | G3"预生成答案键 + 召回 precision/recall"蓝本；与参考包 `sm75_eval` 判据互补 |
| 跨工具/agent 夹具 | 跨工具 `send_alert` 14/14；agent 220K 逐轮 30/30；200K 多轮压力（两轮 201K/251K 均 HTTP 200） | G3 稳定性组（先 10 次短轮 smoke，再 30 轮连续）的负载形态 |
| LongMemEval 式召回 | ActKV LRFU 54/60 vs EMA 50/60 | G4 的 `lrfu` vs `page-softmax` vs `meanq-cosine` 对比预期参照 |
| MTP 观测 | 逐请求记录 draft/accepted 计数与接受率；128K 总结 MTP 接受率 40.8% vs DFlash2 28.3% | G2 已要求同等观测；数据形态照抄 |
| KV 精度 A/B | KV dtype 影响草稿接受率（其 int8 草稿同步 54.2%→70.0%，DFlash2 特有） | G4 各精度档记录接受率与召回，不只 PPL/速度 |
| MTP draft 深度 | 参考包实测 draft=2 优于更大值（接受率约 91%） | G4 扫描轴保留 draft=2 基准 |
| 思考等级 | 等级切换 = system 前缀变化 = 全量重 prefill（Qwen3.8 模板；Bonsai 同款模板） | G4 每配置固定 effort，禁止中途切换 |

---

## 5. 不适用项与理由

1. **DFlash2 作为投机主线**：底座机制齐全（§2），但 (a) 11GB 放不下 target + DFlash2 草稿双份（对方 16GB 卡上草稿占约 0.4–1.9 GiB）；(b) 无现成 Bonsai 2.5 DFlash2 草稿工件，需额外转换与验证；(c) 对方同条件实测长上下文 MTP 全面不输（128K 总结 47.7 vs 45.8 tok/s、接受率 40.8% vs 28.3%；128K 代码 ignore_eos 复测 64.7 vs 62.5 tok/s、70.0% vs 47.1%），且其 DFlash2×KVMem 交互补丁量大——不符合本工作区"优先保留 MTP"的目标。结论与项目记忆一致：MTP 为主线。
2. **NVFP4 KV / NVFP4 草稿**：Turing（sm_75）无此格式；对方数据也显示无加速。
3. **16GB 卡的 B/R 与显存数字**（如 B/R=36480/16384、启动 free 780–955 MiB）：按 11GB 用引擎起服报错提示重推（参考包 FAQ 已载报错会给出建议值），照抄必错。
4. **对方补丁文件直接套用**：基座谱系不同（§2 约束）。

---

## 6. 与推进关卡的对应

| 关卡 | 来自本对照的动作 |
|---|---|
| G1 | 无代码改动。工具链清单不变（VS2022 ≥17.14、CUDA ≥12.8 避开 13.2.x、vcpkg） |
| G2 前置 | 打 P0 补丁：`rewind_memory_query` 两处 throw → return false（`patches/local/`，附 host 用例） |
| G2 | smoke 覆盖 ActKV query 重放路径 + MTP；同时观察 `kvmem_window.cpp:1152` 的 "first-layer MTP cannot accept a preselected auxiliary history" 断言是否被 ActKV 预选历史触发 |
| G3 | 压力测试抄对方 200K 多轮模式；按暴露结果决定 §3.2 / §3.3 是否移植；用 `KVMEM_PRESSURE` 与 restore 耗时日志验证满窗口/差分 restore 是否已含 |
| G4 | A/B 矩阵含 `lrfu` vs `page-softmax` vs `meanq-cosine`；MTP+KVMem 各档 vs 原版两基线；测试夹具按 §4 融合双方设计 |

---

## 7. 静态核对的可复现记录

以下为本对照实际执行的检索（Windows / ripgrep 语义，路径相对工作区根）：

```text
grep -rn "cold_mandatory" sources/                                  → 无命中
grep -rn "tool_success|tool_msgs" sources/                          → 仅 sources/kvmem/tests/generated-history-http.py:171（测试变量，非引擎功能）
grep -n  "rewind_memory_query" patches/upstream/ninfer-kvmem-2026-11-25.patch
                                                                    → :16856（调用点）/ :18475（声明）/ :22792（定义）
grep -n  "KVMEM_PRESSURE"  patches/upstream/ninfer-kvmem-2026-11-25.patch → :21729
读取    sources/kvmem/kvmem/include/kvmem/lrfu.hpp                  → preview() 语义核对
grep -in "frontier|high.?water|reselect|incremental" sources/ninfer/src/models/qwen3_5/program/storage/kvmem_window.cpp
                                                                    → frontier/dflash_context_floor 大量命中；high-water/reselect/incremental 无直接命中
glob    sources/ninfer/src/models/dflash2/*                         → config.cpp/h、drafter.cpp/h、sources.cmake
glob    sources/ninfer/src/models/qwen3_5/program/speculative/*     → mtp.cpp、mtp_alignment.h、target_verification.cpp
```

局限：静态核对只能证明"代码存在/不存在"，不能证明运行行为；所有"对方语义"条目以其 README 自述为准，未读其内部实现。运行期行为差异一律以 G2/G3 实测为准。

---

## 8. 参考

- 对照对象：<https://github.com/melis2023/ninfer-kvmem-actkv>（README；其 `docs/CHANGELOG.md` 为其全部修补与测速汇总，本文未逐一展开）
- 本地底座审计：`docs/G0-ActKV差异与架构审计.md`
- 2080 Ti 参考实现与运行限制：`reference/2080ti-actkv/README.md`、`reference/2080ti-actkv/指南/已知问题与运行时限制.md`
- 固定来源与补丁：`provenance.lock.json`、`reference/audit/`
- 验收框架：`docs/移植目标与验收标准.md`
