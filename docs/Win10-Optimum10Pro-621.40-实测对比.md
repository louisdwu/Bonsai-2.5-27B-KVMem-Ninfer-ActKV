# 精简版 Win10（Optimum 10 Pro v6+）+ NVIDIA 621.40 实测报告（当前主环境）

日期：2026-12-01（UTC+08:00）  
版本定位：**`v3`**（`actkv-b16k + MTP draft=3 adaptive`，合入 [ninfer-2080ti-perf-opt.patch](../patches/local/ninfer-2080ti-perf-opt.patch)）  
系统与硬件：**`Microsoft Windows 10 专业版`**（`Version 10.0.19045 / Build 19045`，镜像 **`[Windows X-Lite] Optimum 10 Pro v6+_zh-CN.ISO`**，WDDM）、`Intel Core i5-10400 @ 2.90GHz`（6C12T）、`31.84 GiB RAM`、`RTX 2080 Ti 11,264 MiB`（**Driver `621.40`** / **CUDA `13.5 V13.5.37`** / MSVC `14.44.35207`）  
结构化测量数据：[results/win10-621.40-benchmark.json](../results/win10-621.40-benchmark.json)、[results/win10-g3-30t-actkv-b16k.json](../results/win10-g3-30t-actkv-b16k.json)  
复测脚本：[scripts/run_win10_eval.py](../scripts/run_win10_eval.py)

---

## 1. 重装后环境重建与基线核验

重装为 `[Windows X-Lite] Optimum 10 Pro v6+_zh-CN.ISO` 后，在本机重新部署并核验完整工具链（保留当前 `621.40` 显示驱动不变）：

1. **工具链与路径**：
   - Python `3.12.10`、Git `2.47.1.windows.1`、VS 2022 Build Tools（MSVC `14.44.35207`）、CUDA Toolkit `13.5`（`V13.5.37`）+ Nsight Systems `2026.5.2`、`w64devkit`（提供 GNU `ar.exe` / `ranlib.exe`）。
   - 恢复 `C:\Users\louis\Documents` → `D:\Documents` 目录连接，保证 `local.settings.json` 与只读基线路径一致。
2. **隔离与构建/算子校验**：
   - `python scripts/verify_isolation.py`：`pass`（17 项受保护文件 SHA-256 + 2 项大体积资产元数据校验通过，[isolation-check.json](../results/isolation-check.json)）。
   - `python scripts/run_host_tests.py`：`pass`（7/7 CTest + `actkv_host_integration` 通过，[host-tests.json](../results/host-tests.json)）。
   - `scripts/build_windows_sm75.ps1 -Action check`：通过；`sources/ninfer` staged tree 校验 `72b409bdda5a39466c5f519f7b994d5a8fc45432` 一致。
   - `ninfer_attention_page_mass.exe`：`18/18` FP64 Oracle 用例全部通过（`storage=3` `RotatedLloyd4KeyInt4Value` `max_abs=1.22454e-07 <= 2e-5`）。

---

## 2. Win10 主环境全量性能与质量实测（`127.0.0.1:8081`）

### 2.1 空闲状态与显存余量

- **测前 / 测后空闲状态**：`47.7°C → 51.0°C`（`300/405 MHz`，GPU-Util `0%`），桌面进程显存占用仅 **`837–849 MiB`**，空闲可用 **`10,179–10,191 MiB`**（即使保留 NVIDIA Overlay，仍比先前 Win11 清后台后多出 **`+734–746 MiB`**）。
- **加载后安全余量**：`v3-c512` 启动日志显示 `KV 17,408 tokens, rk4v4, explicit | pages 272/272 | runtime 932.7 MiB | free 2.06 GiB`；跑测峰值 VRAM **`8,940 MiB`**（`v3-c1024` 为 **`9,014 MiB`**）。

### 2.2 无插桩性能对比（Win10 `621.40` 主测 vs Win11 `621.24` 历史归档）

> 口径：`wall_decode_tps` 为端到端生成速度（`timings.predicted_per_second`），括号内注明 Prometheus `decode_tps`。

| 场景 / 指标 | `v3-c512` (Win11 归档) | **`v3-c512` (Win10 主测)** | `v3-c1024` (Win11 归档) | **`v3-c1024` (Win10 主测)** |
| :--- | ---: | ---: | ---: | ---: |
| **1.8K 冷 decode (`wall tok/s`)** | 122.44 | **126.17** (`+3.0%`) | 124.45 | **127.75** (`+2.7%`) |
| **1.8K 追问中位 (`wall tok/s`)** | 129.09 | **134.53** (`+4.2%`) | 136.46 | **140.36** (`+2.9%`) |
| **1.8K 追问中位 TTFT (`s`)** | 0.2108 | **0.2020** | 0.2138 | **0.2050** |
| **47.3K 冷 TTFT (`s`)** | 50.3061 | **47.3361** (`-2.97s`) | 49.2833 | **46.6377** (`-2.65s`) |
| **47.3K 冷 Prefill (`tok/s`)** | 981.76 | **1000.01** (`+1.9%`) | 1001.99 | **1014.98** (`+1.3%`) |
| **47.3K 冷 decode (`wall tok/s` / `ms/r`)** | 124.95 / 25.486 | **124.17** / **24.762** | 123.51 / 25.534 | **133.00** / **24.910** |
| **47.3K `followup_1` (`wall tok/s` / `ms/r`)** | 117.00 / 25.545 | **117.37** / **24.432** | 114.05 / 25.643 | **123.18** / **24.505** |
| **47.3K 追问峰值 (`wall tok/s`)** | 170.86 (`f3`) | **186.40** (`f5`) | 169.26 (`f3`) | **193.27** (`f3`) |
| **47.3K `pressure_crossing` (`wall tok/s` / `ms/r`)** | 151.69 / 25.774 | 151.07 / **24.846** | 152.55 / 25.197 | **168.30** / **24.937** |
| **47.3K `post_pressure_followup` (`wall tok/s`)** | 118.02 | **127.45** (`+8.0%`) | 127.27 | **135.10** (`+6.2%`) |
| **峰值系统 VRAM (`MiB` / `11264`)** | 9,716 | **8,940** (`-776 MiB`) | 9,725 | **9,014** (`-711 MiB`) |

### 2.3 质量、长稳与 88.5K 实测（`v3-c512`）

1. **45K 30 轮长稳（`eval_suite.py` `g3`）**：`status="pass"`，`recall=1.0`，`stale_leaked=False`，**`30/30` 轮 `0` 失败**；追问中位 TTFT **`0.6783 s`**（Win11 `0.6892 s`），中位 Decode **`146.10 tok/s`**（Win11 `141.91 tok/s`，`+3.0%`；区间 `119.27–182.76 tok/s`，中位 MTP 接受率 `0.8421`）。
2. **48K Coding-Agent 工具工作流（`--kvmem-verify-transfers`）**：`status="pass"`，`6/6` 召回 `1.0`，`0` 失败；冷 Decode **`133.25 tok/s`**（Win11 `131.40`），8 轮追问 **`135.76–160.47 tok/s`**（全部快于 Win11 的 `132.63–157.02`）；该诊断模式冷 TTFT `43.1207 s`（Win11 `39.3944 s`）。
3. **88.5K 长历史（`prompt_tokens=88,542`）**：`recall=1.0`（`5/5`），`stale_leaked=False`；冷 TTFT **`91.3712 s`**（Prefill **`970.23 tok/s`**，对比 Win11 `92,293` tok 档案 `953.02 tok/s`），冷 Decode **`130.34 wall tok/s`**（`130.65 prom tok/s`，**`24.970 ms/round`** vs Win11 `25.758 ms/round`），追问最高 **`181.62 wall tok/s`**（`followup_3`）。

---

## 3. `Nsight Systems` WDDM 开销根因对照（47.3K `pressure_crossing_gen`）

使用同一 `nsys` 参数（`--trace=cuda,nvtx --cuda-graph-trace=node --sample=none`）核验 `0` 个未归因 kernel：

| `nsys` 统计项（`pressure_crossing_gen`） | Win11 (`26300`) + `621.24` (`328` rounds) | **Win10 (`19045`) + `621.40` (`461` rounds)** | 变化 |
| :--- | ---: | ---: | ---: |
| `decode.mtp.submit` 均耗 | `2.020 ms/round` (`662.50 ms`) | **`1.561 ms/round`** (`719.58 ms`) | **`-0.459 ms/round (-22.7%)`** |
| 其中 `cuda_graph.launch` 均耗 | `2.007 ms/round` (`658.30 ms`) | **`1.552 ms/round`** (`715.64 ms`) | **`-0.455 ms/round (-22.7%)`** |
| `decode.mtp.wait` 空等同步间隙 | `0.523 ms/round` | **`0.446 ms/round`** | **`-0.077 ms/round (-14.7%)`** |
| `decode` GPU kernel 均耗 | `24.887 ms/round` | **`23.599 ms/round`** | **`-1.288 ms/round (-5.2%)`** |

**结论**：在精简版 Win10（`Optimum 10 Pro v6+`）+ NVIDIA `621.40` 驱动下，桌面显存占用大幅下降且 WDDM CUDA Graph 提交与同步延迟同步缩减，成为当前 `v3` 默认配置更稳定、更快的主力运行平台。
