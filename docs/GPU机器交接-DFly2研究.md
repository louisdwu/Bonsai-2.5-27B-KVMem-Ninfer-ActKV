# GPU 机器交接：DFly2 借鉴研究

状态：研究材料交接；没有新推理实现或新的 GPU 实测结果。

## 1. 两台机器的分工与端口

- 研究机：当前对话所在机器，没有目标 GPU。完成论文核验、补丁审计、设计，以及后续可在 CPU 完成的开发与测试；通过 Git 交接。
- GPU 机器：装有 RTX 2080 Ti 11GB 的另一台机器。检查自身已有环境，负责编译、模型加载、性能剖析和正确性验收。
- 实验服务：默认在 GPU 机器监听 `127.0.0.1:8081`；原服务的 8080、进程、脚本和模型不操作。
- 8081 已占用时，报告并改用空闲实验端口，不终止占用者；同步更新测试客户端的地址。
- 两个端口仍共享同一张 GPU。不能因为 8081 空闲就并行加载模型；显存不足或需要暂停原实例时，先说明资源冲突并取得用户批准。
- 研究机的 `127.0.0.1:8081` 不会连接到另一台机器。本轮默认在 GPU 机器本地运行测试，不开放公网/局域网监听，不修改防火墙。

## 2. 本次 Git 交接内容

交接分支：`research/dfly2-mtp-handoff`，推送到现有 `origin`。仓库研究基线为 `620c8607108cfbf64e5f8213184f044c408953ed`。接收方以发送方最终消息提供的实际提交哈希核对，不只认分支名。

此次只提交三份文本：

- `docs/DFly2借鉴研究与MTP优化方案.md`：证据、源码定位、实验设计、验收门槛及停止条件。
- 本文：GPU 机器的接收顺序、操作边界与回传要求。
- `AGENTS.md`：修正双机分工，保留原项目及服务隔离规则。

不包含优化代码、新二进制、性能承诺或自动运行任务。现有运行配置仍是默认 `actkv-b16k + MTP draft=3 adaptive`；不能因收到此分支就直接试用非零 `--mtp-attention-window`。

## 3. 接收材料：先读，不覆盖现有环境

在 GPU 机器的独立实验项目根目录操作，不能进入受保护的原项目执行写操作。先运行只读检查：

```powershell
git status --short
git branch --show-current
git log -1 --oneline
git remote -v
```

确认 `origin` 是同一项目，获取交接分支：

```powershell
git fetch --no-tags origin refs/heads/research/dfly2-mtp-handoff:refs/remotes/origin/research/dfly2-mtp-handoff
git rev-parse origin/research/dfly2-mtp-handoff
git show --stat origin/research/dfly2-mtp-handoff
git diff origin/research/dfly2-mtp-handoff^ origin/research/dfly2-mtp-handoff -- AGENTS.md docs/
git show 'origin/research/dfly2-mtp-handoff:docs/GPU机器交接-DFly2研究.md'
```

先核对哈希、提交范围和文档。阅读远端文件不需要切换分支，顶层工作区有未提交改动也可以先阅读。若获取失败或远端追踪分支出现非快进，不加 `--force`，先检查版本差异。

确需将材料纳入 GPU 机器工作区，且确认顶层工作区干净、目标本地分支名未占用后，可从 GPU 机器现有 HEAD 新建分支，再仅挑入这一次文档提交：

```powershell
git switch -c gpu/dfly2-profile-handoff
git cherry-pick origin/research/dfly2-mtp-handoff
```

这一步是在当前 GPU 机器基线上接收文档，不把该机强制退回研究机基线。若已有同名分支、存在本地未提交修改、文档提交已接收或出现冲突，先检查并保留现状，不自动 stash、reset、clean 或覆盖。若实际源码版本不同于锁文件，应记录差异并先解决版本身份，不能直接把旧基准当作同条件对照。

顶层仓库的文档接收，不表示允许清理嵌套 `sources/ninfer` 中正常保留的 staged 上游补丁；也不覆盖 ignored 的 `local.settings.json`、模型、缓存和构建目录。

## 4. GPU 机器下一步执行范围

第一阶段只做研究方案的 P0/P1，先产出瓶颈数据，再决定是否实施 P2。接收 Git 材料本身不授权停止原服务。

### P0：检查已有环境

- 核对本机 `local.settings.json`、真实模型只读路径、源码版本、五补丁及本地补丁、现有构建版本；不要使用研究机或文档中其他机器的绝对路径。
- 已有可追溯的源码/构建可复用，不能因为研究机没有这些文件就重建 GPU 机器环境。缺失时才在本独立工作区准备。
- 检查补丁实际字节和行尾。研究机的 CRLF 问题不等于 GPU 机器也存在。锁定哈希不得修改；需要恢复 LF 时，先确定仅处理对应补丁文件，并保留其内容与来源证明。
- 条件齐备后运行 `python scripts/verify_isolation.py` 和 `python scripts/run_host_tests.py`；记录结果。不要在缺少本地设置和基线文件时机械执行后把失败当作模型不兼容。
- 核对现有二进制与源码身份；需要编译时仅使用本项目独立构建目录，保护原项目二进制。

### P1：先测现有默认配置

在 GPU 机器本地检查设备和端口：

```powershell
nvidia-smi
Get-NetTCPConnection -State Listen -LocalPort 8080,8081 -ErrorAction SilentlyContinue
```

上述检查不停止服务。若 GPU 被现有模型占用或算力干扰使对照无效，不启动另一模型；记录阻塞原因，等待用户安排测试窗口。

仅当显存、端口、模型路径和基线身份均已核验，且没有未获批准的资源冲突时，现有默认启动入口为：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start-recommended-8081.ps1 -Preset actkv-b16k -Port 8081
```

这是现有基线启动命令，不是 DFly2 优化启动器。若使用其他空闲端口，要修改 `-Port` 并让对应基准客户端使用相同端口；不能直接运行仍硬编码 8081 的旧测试脚本。

研究方案 P1 要求区分冷输入、缓存追问、Pressure 边界，测量起草、目标验证、GDN、Query、换页和恢复开销。现有基准的 TTFT、decode、接受率、累计搬运字节可作为起点，但不足以替代 GPU 阶段剖析。先核验可用 NVTX/profiler；缺少阶段数据时如实标为缺失，不能凭总速度反推。

基线参数须保留 `--kvmem-query-max-tokens 512 --kvmem-query-replay-max-tokens 2048`，避免混入旧版无界 Query 的慢路径。初始 GPU 测试不改主模型工作窗，不删除小草稿窗口的兼容性校验，不新增对外 API 暴露。

## 5. GPU 机器交回什么

在独立结果分支提交可复核的结果，不合并到 master、不改变默认推荐。建议新增 `results/dfly2-inspired-baseline-profile.json` 与 `docs/DFly2-GPU基线剖析.md`，至少包含：

- 实际顶层提交、NInfer/KVMem 源码与补丁身份、工作树差异摘要、构建和二进制身份、模型文件身份。
- GPU/驱动/CUDA/系统环境、实际命令与端口、测试时间、是否有其他 GPU 负载。
- 请求集及答案键身份、输入/输出实际 token 数、重复次数、冷/热缓存口径。
- 每次请求原始 TTFT、总耗时、decode、draft/accepted、验证轮次提交量；有条件时给出逐深度数据。
- 主模型与草稿的阶段耗时和搬运差值、VRAM/Pinned RAM/SSD 代价；明确采样或 profiler 开销。
- 测试通过项、失败项、缺失指标、原项目隔离核验结果及下一步路线判断。

没有 GPU 测试就只报告阻塞，不创建看似实测的数值。大日志保留在 GPU 机器项目内的 `logs/`，提交报告时引用文件名与哈希；模型、二进制、缓存、个人路径设置不提交。需要给出配置时使用去除本机绝对路径的实验摘要。

推送前仅暂存本次结果文件、检查 diff 和敏感路径；先确认没有包含模型/产物或无关改动，再推送该结果分支并交回实际提交哈希。研究机据此评估是否进入“小草稿读取页表子集”或“已证实的重复规划/搬运”路线。

## 6. 可以直接交给 GPU 机器代理的任务

> 先阅读本项目 AGENTS.md、docs/GPU机器交接-DFly2研究.md 和 docs/DFly2借鉴研究与MTP优化方案.md。当前任务先执行 P0/P1：核验 GPU 机器自身已有环境，并剖析未优化默认配置；暂不实施小草稿窗口或完整 DFly2。实验默认使用本机 127.0.0.1:8081；8080 及原项目不操作。8081 占用则报告并使用空闲实验端口。单卡显存不足、或必须暂停现有实例时先报告，未获用户批准不得暂停、重启或并行加载。保留 sources/ninfer 中 staged 上游补丁及本机 local.settings.json。不能将历史记录当作本轮实测。把真实环境、原始测量与路线建议提交到独立结果分支，返回提交哈希；缺少 profiler 或执行条件时清楚说明缺项。
