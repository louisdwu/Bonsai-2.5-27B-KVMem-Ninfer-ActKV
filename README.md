# Bonsai 2.5 · RTX 2080 Ti 11GB KVMem / ActKV 实验

**项目目标：** 在 **RTX 2080 Ti 11GB** 上，让当前 Bonsai 2.5 27B PQ2_0 NInfer v3 模型通过 `KVMem+Ninfer+ActKV` 跑出**实测综合效果最好**的配置，同时评估尽可能保留 MTP。不是为了单纯得到最大的上下文数字；优先确保跨文件/跨轮回答正确、历史召回可验证、运行稳定，再比较上下文容量、速度和资源开销。

> 这是一个隔离的移植/测试工作区。`KVMem+Ninfer+ActKV` 按用户提出的目标术语原样保留。完成源码准备不等于移植功能已实现，也不等于兼容性、质量或性能验收通过。

## 当前阶段

已在独立目录准备 KVMem/NInfer 固定版本源码和五个补丁；预期 NInfer tree 为 `72b409bdda5a39466c5f519f7b994d5a8fc45432`。**尚未**完成自定义 ActKV 差异移植、编译、加载当前模型、GPU 测试或基准对比。详细阶段和通过条件见 [`docs/移植目标与验收标准.md`](docs/移植目标与验收标准.md)；源码状态见 [`results/source-preparation.json`](results/source-preparation.json)。

## 操作边界

- 原项目：`../Bonsai-2.5-27B-ninfer-q2-rk4v4/`，只读；原服务 `127.0.0.1:8080` 不停止、不重启、不替换。
- 本目录独立保存所有代码、补丁、构建产物、日志、缓存、模型副本和结果。禁止写回原目录。
- 当前模型路径在 `local.settings.json`，仅按只读输入使用；不要覆盖、转换或复制约 7GB 权重。
- 实验服务只允许绑定 loopback 的空闲非 `8080` 端口，当前预留 `8081`；本阶段没有启动服务。
- 单卡上不要同时加载两份 27B 模型。现有服务若占显存，未经用户批准不暂停它；需要排队/延期真实 GPU 测试，而不是擅自停服。
- **现有文件的完整性检查通过；这不是 GPU 运行隔离测试。** 每次进入编译/测试前运行 `python scripts/verify_isolation.py`。
- 更多强制限制见 [`AGENTS.md`](AGENTS.md)。

## 已固定版本

| 内容 | 固定来源 |
|---|---|
| KVMem 源码 | `kvmem/kvmem@e57dff4d54d9b721c3e145c5d70e6911dfdd207e` |
| NInfer 基线 | `iamwavecut/ninfer-all@5fe3107796c050d5ab6e7c0e23f0a921958914e3` |
| 五补丁预期 tree | `72b409bdda5a39466c5f519f7b994d5a8fc45432` |
| 2080 Ti / ActKV 参考 | `LunaTacita/KVMem_Ninfer_ActKV_2080Ti@dcd38bcc7e66ca5796c15a10b04fe0cf40aa61d7` |
| 原项目 NInfer 版本（仅参考） | `9ba127602246c48df1cdd71ebfe2e51434c8e113` |

来源名称只说明仓库和固定提交，不表示 Bonsai 模型作者、NVIDIA 或其他组织的认证。锁文件、补丁 SHA-256 与历史静态审查证据见 `provenance.lock.json`、`reference/audit/`。

## 目录导航

- `sources/kvmem/` 与 `sources/ninfer/`：独立源码仓库；NInfer 的上游改动以 staged changes 保留。
- `patches/upstream/`：校验过哈希的上游五补丁。
- `reference/2080ti-actkv/`：参考实现源码摘录、发布补丁及说明，不是完整 Git 工作树。
- `reference/original/`：原项目的小文件快照、hash 基线和大型文件 metadata。
- `docs/移植目标与验收标准.md`：完整目标、隔离边界、分阶段测试、指标与通过条件。
- `scripts/`：只作用于此工作区的源码准备与原项目完整性检查。
- `build/`、`engine/`、`logs/`、`tests/`、`results/`、`cache/`、`models/`：只存本次实验产物。

## 源码准备（已完成）

在此目录执行：

```powershell
python scripts/prepare_sources.py
python scripts/verify_isolation.py
```

源码准备程序将核验固定提交和五补丁 SHA，检查每个补丁后预期 tree；不会编译、加载模型或启动服务。遇到无法解释的中间状态会停止，不自动重置或清理源代码。

后续独立配置需要指定：

```text
NINFER_KVMEM_SOURCE_DIR=<本工作区>/sources/kvmem/kvmem
```

构建输出必须写到本工作区。工具链需确认兼容 2080 Ti 的 `sm_75` 与现有 Windows/CUDA 环境；不要盲目照搬旧参考仓库的 CUDA 12.6 内核补丁。

## 如何定义“最好”

- 先淘汰模型/模板错误、远处事实漏召回、伪造答案、OOM/fatal 或长多轮状态恢复失败的配置。
- 同条件比较当前 MTP 小窗、当前 no-MTP 大窗、新引擎 MTP+不同 KVMem 档位；至少 3 次运行，报告中位数及范围。
- 分开记录长 prompt 首次 prefill、缓存命中后的后续追问、TTFT、decode tok/s、MTP 接受率、GPU VRAM、Host RAM/SSD 和跨文件证据覆盖率。
- 任何“长上下文”数值都要区分逻辑历史容量、设备工作窗口、本轮 prompt tokens 和实际检索深度；不要将逻辑历史误报为完整注意力窗口。
- 目标是找到可复现的最佳折中并保留原启动方式，不预先承诺 70 tok/s 或某个 token 上下文值。
