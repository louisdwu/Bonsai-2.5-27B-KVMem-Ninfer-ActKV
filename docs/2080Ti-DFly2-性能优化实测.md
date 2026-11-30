# RTX 2080 Ti (sm_75) 性能优化实测报告

日期：2026-11-30（UTC+08:00）  
结果分支：`gpu/dfly2-profile-handoff`  
结构化测量数据：[results/dfly2-2080ti-perf-opt.json](../results/dfly2-2080ti-perf-opt.json)  
本地工程补丁：[patches/local/ninfer-2080ti-perf-opt.patch](../patches/local/ninfer-2080ti-perf-opt.patch)

---

## 1. 剖析定位与三项真实优化

基于 P1 `nsys` + SQLite 剖析（见 [docs/DFly2-GPU基线剖析.md](DFly2-GPU基线剖析.md)），在放弃收益上限不足 `1.6%` 的 `--mtp-attention-window` 路线后，针对真实主耗时实施并验证了三项底层优化（均默认启用并保留环境变量回退开关）：

1. **节流 `EngineCore::publish_runtime_stats()` 中的 `kvmem` 全量归档扫描**
   - 文件：`sources/ninfer/src/runtime/engine/engine_core.h`
   - 根因：基线每轮 decode 与每次 prefill chunk 均调用 `instance_.program->memory_summary().kvmem`，构筑 `std::unordered_set` 并遍历归档页，在 47.3K Pressure 压力下 `engine.stats_publication` 耗费 CPU **`941.96 ms`（`2.160 ms/round`）**。
   - 优化：在 `run_decode_round` 与中间 `run_prefill_step` 边界按 `500 ms` 间隔复用缓存 `cached_kvmem_stats_`（终止/完成边界仍即时刷新；`NINFER_KVMEM_STATS_INTERVAL_MS=0` 可回退基线）。
   - 实测：`nsys` 核验 `engine.stats_publication` 由 **`941.96 ms`（`2.160 ms/round`）降至 `50.34 ms`（`0.150 ms/round`）**，质量完全零变化。

2. **为 `T2_G128_FP16` 增加 `FP32` 输出支持，打通 `sm_75` INT8 Tensor Core `output_head`**
   - 文件：`sources/ninfer/src/ops/linear/t2/t2_a8.cu`、`sources/ninfer/src/ops/linear/linear.cpp`
   - 根因：`lm_head_`（`248320 x 5120`，`T2_G128_FP16`）输出目标 logits 为 `DType::FP32`，而 `linear.cpp` 的 `t2_a8` 入口此前仅接受 `out.dtype == DType::BF16`，导致 `output_head` 退回无 BF16 Tensor Core 硬件支持的 `t2_small_t_v2_kernel`（`sm75` 软件模拟：`T<=4` 单次 **`2,487.0 us`**，`T>8` Ngram 轮单次 **`11,205.3 us`**）。
   - 优化：在 `t2_a8.cu` 新增 `StoreFloatEpilogue` 并允许 `DType::FP32` 走 `t2_a8_linear`（`NINFER_T2_FP32_A8=0` 可回退基线）。
   - 实测：`output_head`（`T<=4`）单次内核降至 **`645.1 us`（`3.86x` 加速）**，`decode:target.other` 占解码 GPU 比例降至 **`2.89%`**。

3. **为 `--kv-dtype rk4v4`（`RotatedLloyd4KeyInt4Value`）特化 ActKV `page_lse_lloyd4` 内核**
   - 文件：`sources/ninfer/src/ops/token_sums/attention_page_mass.cu`
   - 根因：ActKV Prefill 期间高频调用 `ops::attention_page_mass` 计算每页 `log-sum-exp`，但 `--kv-dtype rk4v4` 此前落入 `page_lse<false, false>` 通用逐字节/多分支回退核，每个 `(page, sample, qhead)` CTA 独立重复读取同一个 KV head 的 `K` 页，且未合并访问（`579` 次共耗时 **`14,620.86 ms`**，均值 **`25,251.9 us`**，单次峰值 **`39.60 ms`**）。
   - 优化：新增 `page_lse_lloyd4`，按 `(page, kvhead)` + 最多 `32` 个 `(sample, local_head)` 分组调度，`uint4` 合并加载并在共享内存中通过 `kv_cache_lloyd4_expand16`（硬件 `__byte_perm`）一次性解包复用到全部 GQA 头与样本（`NINFER_PAGE_LSE_FAST=0` 可回退基线）。
   - 实测：`nsys` 核验 `page_lse_lloyd4` 单次平均由 **`25,251.9 us` 降至 `1,331.5 us`（`19.0x` 加速）**，总耗时 **`431.41 ms`**，`cold_47k` 全程 `kvmem.attention.mass-and-readback` 仅 **`428.25 ms`**。

---

## 2. 同条件无插桩配对 A/B 实测（`127.0.0.1:8081`，`actkv-b16k + MTP draft=3 adaptive`）

> `wall_decode_tps` 按端到端生成口径 `output_tokens / (first_to_last_token_ms / 1000)` 统计（与 `timings.predicted_per_second` 一致），避免 `prometheus_delta` 在基线期仅统计 GPU 执行而漏算 CPU `publish_runtime_stats()` 的偏差。

| 测试项 / 指标 | `arm0_baseline` | `arm1_stats_throttle` | `arm2 (+T2_FP32_A8)` | `arm3 (+page_lse_lloyd4)` | `arm4 (+chunk 1024)` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1.8K 冷 decode (`tok/s`)** | 112.16 | 111.24 | 121.20 | **122.44** | **124.45** |
| **1.8K follow-up 中位 (`tok/s`)** | 120.79 | 120.63 | 129.01 | **129.09** | **136.46** |
| **47.3K 冷 TTFT (`s`)** | 57.6994 | 58.3107 | 58.4436 | **50.3061** (`-7.39s`) | **49.2833** (`-8.42s`) |
| **47.3K 冷 Prefill (`tok/s`)** | 855.88 | 846.85 | 844.93 | **981.76** (`+14.7%`) | **1001.99** (`+17.1%`) |
| **47.3K 冷 decode (`wall tok/s`)** | 110.19 | 113.20 | 122.08 | **124.95** (`+13.4%`) | 123.51 |
| **47.3K `followup_3` (`wall tok/s`)** | 139.74 | 149.30 | 164.83 | **170.86** (`+22.3%`) | 169.26 |
| **47.3K `pressure_crossing` (`wall tok/s`)** | 131.49 | 137.76 (`+4.8%`) | 151.00 (`+14.8%`) | **151.69** (`+15.4%`) | **152.55** (`+16.0%`) |
| **47.3K `pressure_crossing` (`ms/round`)** | 29.732 | 28.379 | 25.891 | 25.774 | **25.197** |
| **47.3K Recall / Stale** | `1.0 / False` | `1.0 / False` | `1.0 / False` | `1.0 / False` | `1.0 / False` |
| **峰值 VRAM (`MiB` / `11264`)** | 9688 | 9688 | 9688 | 9716 | 9725 (`free 1305`) |

- `arm3`（`--prefill-chunk 512`）对比 `arm2`，在 `1.8K` 6 次与 `47.3K` 8 次共 **14 次请求中输出 token 数逐一完全一致**，验证 `page_lse_lloyd4` 对真实长对话检索与生成轨迹无扰动。

---

## 3. 质量、长程稳定性与 88.5K 扩展验证

1. **FP64 Oracle 算子测试 (`ninfer_attention_page_mass.exe`)**：全部 18 组覆盖各 KV 格式与分片用例通过，其中 `storage=3` (`RotatedLloyd4KeyInt4Value`) 最大绝对误差 **`1.22454e-07`**（阈值 `2e-5`）。
2. **48k Coding-Agent 工具工作流 (`scripts/run_opt_ab.py`)**：`status="pass"`，`6/6` 召回 `1.0`（`39,148` tokens 冷启动 TTFT **`39.3944 s`**，`cold_decode_tps=131.4 tok/s`，`followup_failures=0`，8 轮 follow-up **`132.63–157.02 tok/s`**）。
3. **45k 30 轮长稳测试 (`scripts/eval_suite.py` `g3`)**：`status="pass"`，`recall=1.0`，`stale_leaked=False`，**`30/30` 轮 `0` 失败**，follow-up 中位 TTFT `0.6892 s`、中位 decode **`141.91 tok/s`**（区间 `116.12–177.87 tok/s`，中位 MTP 接受率 `0.8421`）。
4. **88.5K 长上下文实测（`prompt_tokens=92,293`）**：
   - 冷启动 TTFT 由基线 `107.9822 s`（`820.85 tok/s`）降至 **`96.9591 s`（`953.02 tok/s`，`-11.02 s` / `+16.1%`）**。
   - 冷 decode 由基线 `115.91 tok/s` 升至 **`130.72 wall tok/s`（`131.08 prom tok/s`，`25.758 ms/round`）**；follow-up 最高达 **`168.10 wall tok/s`**（`followup_3`）；`recall=1.0`（`5/5`）、`stale_leaked=False`。
5. **隔离、宿主与默认环境 Smoke 复核（最终改毕后）**：
   - `python scripts/verify_isolation.py`：`pass`（17 个受保护文件 + 2 个大体积资产校验通过）。
   - `python scripts/run_host_tests.py`：`pass`（7/7 CTest + `actkv_host_integration`）。
   - `sources/ninfer` staged tree 保持 `72b409bdda5a39466c5f519f7b994d5a8fc45432` 不变。
   - 默认环境无额外环境变量启动 `127.0.0.1:8081` smoke 通过：`ok=True`，`cold_dec=122.3 tok/s`，`followup_med_dec=129.58 tok/s`，`followup_med_ttft=0.2106 s`。

---

## 4. 与原版在用版本（8080 端口 `ninfer@9ba127602246`）对照

| 配置版本 | 上下文与 KV | 1.8K 短 Decode | 47.3K 冷 TTFT | 47.3K 长历史 Decode | 88.5K 长历史 | 显存余量 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **8080 原版无 MTP (`orig-no-mtp`)** | 128K（降级至 32K），无 MTP | 41.95–51.95 | 45.33s | 40.23–43.67 tok/s | 99.7K: TTFT 152s / 25.6–28 tok/s | `10,760–10,944 MiB`（`free 0 B`） |
| **8080 原版带 MTP (`orig-mtp-d3`)** | 64K→32K，有 MTP | 101.75–138.72 | 46.43s | 106.21–115.88（低谷 52.78–65.27） | ❌ 不支持 `88.5K` | `10,736–10,775 MiB`（`free 0 B`） |
| **当前优化版 (`actkv-b16k` 默认)** | **131K（`88.5K` 5/5 召回），MTP** | **122.44–129.09** | **50.31s**（`chunk 1024`: **49.28s**） | **124.95–170.86 tok/s**（跨 Pressure **151.69–152.55**） | **TTFT 96.96s / 冷 130.72 / 峰 168.10 tok/s** | **`9,716–9,725 MiB`（余 `~1.31 GiB`）** |
