# Bonsai 2.5 · RTX 2080 Ti 11GB KVMem / ActKV 实验

**项目目标：** 在 **RTX 2080 Ti 11GB** 上，让当前 Bonsai 2.5 27B PQ2_0 NInfer v3 模型通过 `KVMem+Ninfer+ActKV` 跑出**实测综合效果最好**的配置，并尽可能保留 MTP 投机解码速度。优先保证跨文件/跨轮召回正确性与长对话稳定性，再综合权衡上下文容量、吞吐与显存/内存开销。

> 当前状态：**G0–G4 与静默 GPU 优化前/后全面 A/B、melis2023 §3.1–§3.3 回归均已通过**（详见 [docs/G4-实测对比与最优配置建议.md](docs/G4-实测对比与最优配置建议.md) 与 [results/final-recommendation.json](results/final-recommendation.json)）。

---

## 一、现在什么参数最好？（默认推荐）

静默 GPU（无游戏/无视频转码）多组 A/B 实测证明，综合表现最优的配置为 **`actkv-b16k` + `--spec mtp --draft-tokens 3 --adaptive-mtp`**：

- **核心参数：**
  ```text
  --max-context 131072 --rope-yarn --kv-dtype rk4v4 --gdn-state-fp16
  --kvmem --kvmem-actkv --kvmem-recall-strategy legacy --kvmem-query-scorer page-softmax
  --kvmem-budget 16384 --kvmem-gen-reserve 1024 --kvmem-query-max-tokens 512 --kvmem-query-replay-max-tokens 2048 --prefill-chunk 512
  --spec mtp --draft-tokens 3 --adaptive-mtp
  ```
- **为什么这套最好（Pareto 最优）：**
  1. **为什么选 `B=16384` 而不是 `24576 / 32768 / 40960`？** 静默 GPU 虽能稳定启动并跑通 `B=40960`，但增大 `B` 会让每步注意力带宽与 Host↔GPU 换页量翻倍，导致 `88.5k` 压力下冷 TTFT 从 `105.0s` 慢到 `135.2s`、追问 TTFT 从 `0.87s` 慢到 `1.10s`、Decode 从 `121.2 tok/s` 降到 `102.9 tok/s`，而 `B=16384` 在保持 **100% 召回** 的同时全面最快、峰值显存最低（`9,294–9,348 MiB`，启动余量约 `1.54 GiB`）。
  2. **为什么选 `--draft-tokens 3 --adaptive-mtp` 而不是 `--draft-tokens 2`？** `draft=2` 接受率虽高（`90.3%` vs `81.2%`），但单步平均接受 token 更少，导致长上下文 Decode 仅 `118.61 tok/s`、短请求 `103.86 tok/s`；而 `--draft-tokens 3 --adaptive-mtp` 达到 **`127.30 tok/s`**（长文 `47.3k` 中位数，区间 `127.13–127.31`，波动最小）与 **`121.55 tok/s`**（短请求）。
  3. **为什么保留 `--kvmem-actkv`、`page-softmax` 与 `--kvmem-query-max-tokens 512 --kvmem-query-replay-max-tokens 2048`？** 保留任务前缀、动作区检索与最近 2 条工具报错/最近 2 条成功修改/同文件最新一次 `read` 去重锚点，且在 `88.5k` 超窗压力下 `page-softmax` 稳定 `100% (5/5)` 召回（对比 `meanq-cosine+lrfu` 在极端超窗下会退化）；同时将 Query 尾部截断至 `512`、重放上限设为 `2048`，可避免两轮超大 `user` / 自动压缩触发 `KVMEM_ACTKV_PIN_FALLBACK` 时因全量 Query 评分卡慢 7.7×（`22.7K` 压缩 TTFT 从 `189.81s` 降至 `24.67s`，见 [results/online-api-tests.json](results/online-api-tests.json)）。
- **什么时候改用 `legacy-b16k`（去掉 `--kvmem-actkv`）？**
  - 当前在 `--kvmem-actkv` 下已内置 `KVMEM_ACTKV_PIN_FALLBACK`：当首条 `user` 超过 `16,384` tokens（如自动压缩）时会自动退化为仅钉住 `System` 前缀、交由 KVMem 动态召回，不再报错中断。但如果你确定完全不需要动作区 Query 与工具锚点保护、只想纯按滑窗/检索处理超大单轮文本，仍可切 `-Preset legacy-b16k`（`47.3k` 追问 `126.67 tok/s`，`88.5k` `121.18 tok/s`，同样 100% 召回）。

---

## 二、用什么东西来启动？

**图形界面直接双击根目录的 [`start-recommended-8081.bat`](start-recommended-8081.bat)**（不要直接双击 `.ps1`：Windows 默认执行策略为 `Restricted`，直接双击 `.ps1` 会立刻闪退）。`.bat` 启动器会自动绕过执行策略、将日志写入 `logs/`，并在显存不足或报错时暂停显示完整原因。

也可以使用终端命令行启动 [`scripts/start-recommended-8081.ps1`](scripts/start-recommended-8081.ps1)（自动指向 `local.settings.json` 只读模型路径与 `build\ninfer-sm75\portable\ninfer-serve.exe`）：

```powershell
# 1. 默认推荐启动（actkv-b16k + MTP draft=3 adaptive，监听 http://127.0.0.1:8081/v1）
.\start-recommended-8081.bat
# 或等价 PowerShell 命令：
powershell -ExecutionPolicy Bypass -File scripts\start-recommended-8081.ps1

# 2. 若需一次性在首条 user 消息传入 >16K 超长文本，切换通用模式 legacy-b16k
.\start-recommended-8081.bat -Preset legacy-b16k

# 3. 若主机内存紧张，追加 SSD 溢出缓存（如 8 GiB）
.\start-recommended-8081.bat -DiskCacheMiB 8192
```

- **可用预设（`-Preset`）：** `actkv-b16k`（默认首选）、`legacy-b16k`（单轮超大 prompt 备选）、`actkv-b32k`、`legacy-b32k`、`layerwise-b32k`（Host KV 减半至 `~1.71 GB @ 88.5k`，但追问 TTFT 较高且 Decode 约 `106–108 tok/s`）。
- **API 端点与模型名：**
  - OpenAI 兼容 Base URL：`http://127.0.0.1:8081/v1`
  - Model ID：`bonsai2.5-27b`
- **直接命令行等价写法：**
  ```powershell
  .\build\ninfer-sm75\portable\ninfer-serve.exe `
    "C:\Users\Louis\Documents\vibecoding\2080ti-llm\Bonsai-2.5-27B-ninfer-q2-rk4v4\models\Ternary-Bonsai-2.5-27B-PQ2_0-ninfer-v3.ninfer" `
    --model-id bonsai2.5-27b --host 127.0.0.1 --port 8081 `
    --max-context 131072 --rope-yarn --kv-dtype rk4v4 --gdn-state-fp16 `
    --kvmem --kvmem-actkv --kvmem-recall-strategy legacy --kvmem-query-scorer page-softmax `
    --kvmem-budget 16384 --kvmem-gen-reserve 1024 --kvmem-query-max-tokens 512 --kvmem-query-replay-max-tokens 2048 --prefill-chunk 512 `
    --spec mtp --draft-tokens 3 --adaptive-mtp
  ```

---

## 三、上下文到底有多大？

严格区分“逻辑上下文”“实测召回深度”与“GPU 单步活跃窗口”，不把分层检索窗口混称为全量显存注意力窗口：

| 口径 | 数值（推荐配置 `actkv-b16k`） | 说明 |
| --- | --- | --- |
| **服务 `max_context` / 逻辑上下文上限** | **`131,072` tokens（128K）** | API 层允许的完整会话历史长度（对比原版带 MTP 在 11GB 卡上仅能安全跑 `49K–64K`）。 |
| **已实测通过的召回深度** | **`88,542` tokens（~88.5K）** | 在 `88.5k` 多针+跨文件+冲突覆盖压测中保持 **100% (5/5) 召回**、0 失败；`47.3k → ~50k` 30 轮长稳 `0/30` 失败；`52.0k → 67.6k` 工具报错/去重回归 `100%` 通过。 |
| **GPU 活跃工作窗口（物理 KV 驻留）** | **`17,408` tokens** | `--kvmem-budget 16384` + `--kvmem-gen-reserve 1024`（`rk4v4`）。超出 `16K` 的历史 KV 存放在 Host Pinned RAM（`50k` 约 `1.88 GB`，`88.5k` 约 `3.42 GB`），每步按检索分数动态换页进 GPU 参与注意力计算。 |
| **首条 `user` 钉住上限（`actkv` 模式）** | **整段钉住 `≤ ~15.5K`；超限自动回退** | `≤15.5K` 时整段 `system + 首条 user` 不可淘汰常驻；超过 `B=16384`（如自动压缩/超长单轮）时触发 `KVMEM_ACTKV_PIN_FALLBACK`，自动退回仅钉住 `System` 并由 KVMem 动态召回（配合 `--kvmem-query-max-tokens 512`）。 |

### 静默 GPU 实测性能速览（`actkv-b16k + --draft-tokens 3 --adaptive-mtp`）

- **短请求（`1.8k`）**：Decode **`121.55 tok/s`**（MTP 接受率 `72.3%`）
- **长历史（`47.3k` `n=3`）**：冷 TTFT `54.51s`、追问 TTFT **`0.704s`**、追问 Decode **`127.30 tok/s`**（MTP 接受率 `81.2%`、峰值 VRAM `9,294 MiB`）
- **连续 30 轮（`47.3k → ~50k`）**：`0/30` 失败、召回 `100%`、追问中位 Decode **`130.71 tok/s`**（MTP 接受率 `84.2%`、Host KV `1.88 GB`）
- **多工具 Agent 工作流（`39.1k`）**：`100% (6/6)` 召回、追问中位 Decode **`135.00 tok/s`**（`deduped_reads=1`）
- **极限长历史（`88.5k`）**：`100% (5/5)` 召回、冷 TTFT `105.04s`、追问 TTFT **`0.873s`**、追问 Decode **`121.16 tok/s`**（峰值 VRAM `9,348 MiB`、Host KV `3.42 GB`）

---

## 四、操作边界

- 原项目：`../Bonsai-2.5-27B-ninfer-q2-rk4v4/`，只读；原服务 `127.0.0.1:8080` 不停止、不重启、不替换。
- 本目录独立保存所有代码、补丁、构建产物、日志、缓存和结果，禁止写回原目录；模型路径见 `local.settings.json`（只读引用）。
- 实验服务默认绑定 `127.0.0.1:8081`。单卡 2080 Ti 上不能与 `8080` 模型实例同时驻留；若 `8080` 在运行，需获用户批准并串行测试。
- 更多强制规则见 [`AGENTS.md`](AGENTS.md) 与 [`docs/移植目标与验收标准.md`](docs/移植目标与验收标准.md)。

---

## 五、已固定版本与目录导航

| 内容 | 固定来源 |
|---|---|
| KVMem 源码 | `kvmem/kvmem@e57dff4d54d9b721c3e145c5d70e6911dfdd207e` |
| NInfer 基线 | `iamwavecut/ninfer-all@5fe3107796c050d5ab6e7c0e23f0a921958914e3` |
| 五补丁预期 staged tree | `72b409bdda5a39466c5f519f7b994d5a8fc45432` |
| 2080 Ti / ActKV 参考 | `LunaTacita/KVMem_Ninfer_ActKV_2080Ti@dcd38bcc7e66ca5796c15a10b04fe0cf40aa61d7` |
| 原项目 NInfer 版本（仅对比） | `9ba127602246c48df1cdd71ebfe2e51434c8e113` |

- `sources/kvmem/` 与 `sources/ninfer/`：独立源码树（NInfer 上游改动以 staged changes 保留，本地 ActKV/melis2023/sm_75 补丁在 `patches/local/`）。
- `patches/upstream/` & `patches/local/`：上游五补丁及本地补丁（含 `actkv_policy.h`、`ninfer-actkv-legacy.patch`、`ninfer-windows-kernel-dll-mxfp8-link.patch`）。
- `build/ninfer-sm75/portable/`：编译好的 `ninfer.exe`、`ninfer-serve.exe` 与 `backends/cuda13/` 运行库。
- `scripts/`：隔离校验、构建、启动与基准测试脚本；`results/`：全部 JSON 实测结果；`docs/`：各阶段审计与对比报告。

## 六、复现验证常用命令

```powershell
# 原项目隔离核验 & CPU 宿主单测（无需 GPU）
python scripts/verify_isolation.py
python scripts/run_host_tests.py

# 增量构建（注意：若修改 prepared_prompt.h / program_impl.h 需先删除 build\ninfer-sm75\...\qwen3_5\*.obj）
powershell -ExecutionPolicy Bypass -File scripts\build_windows_sm75.ps1 -Action build -Parallel 6

# GPU 实测脚本（单实例独占 127.0.0.1:8081）
python scripts/run_opt_ab.py
python scripts/run_melis_regressions.py
python scripts/run_silent_matrix.py --part all
```
