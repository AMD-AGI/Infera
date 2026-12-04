# 主机 KV 层 A/B：UMBP → vLLM OffloadingConnector（+ 会话绑定），k24 基础

12-04，只读准备：读代码、arm 和已有记录，未在登录节点跑任何引擎。B 侧 arm：`w/arms/o01-k24-offload.sh`。

## 0. 结论

- **在本镜像上能跑。** 镜像 `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2` 与 crusoe 是同一个镜像，crusoe 上已经用它跑过：
  - R29 / R32：torch 锁页内存版；
  - R36：HIP VMM 版。
  - 这几轮的门禁（gsm8k、needle、kv-aware）都过了，decode 接受长度也正常。
  - 本 arm 沿用 crusoe 的 `b3-pfp8c-offload.sh` + `b5b.sh` 做法，只把基础换成 k24，把每 rank 的预算改成 400 GB。
- **没有阻断项**，但有两个前提必须满足：
  1. 必须带 `offload_canonical`。否则 fp8_e4m3 需要的 aiter sparse MLA 会被关掉，引擎起不来。
  2. 必须开会话绑定。私有池加上关绑定会崩塌（R33/R34：约 25 万 tok/s/GPU）。
  - arm 把这两条都写死了。
- **这不是单变量 A/B。** A 侧（f02 / auto_resume）用的是 `SESSION_AFFINITY=off`，B 侧必须开绑定。另外 B 侧的 p_spf 失去了 UMBP 命中来源，waiting 队列不再按长度排序。所以 B − A = 主机层差异 + 绑定差异 + SPF waiting 排序差异。
- **预期吞吐差在 ±1% 量级**，方向不确定：
  - crusoe 上：offload 比 UMBP +1.1%（R29，两边都开绑定）；关绑定比开绑定 +1.3%（R31，UMBP）。两者大致抵消。
  - c960 下 D 是瓶颈（k23/k24 记录），P 侧的改进主要体现在 P TTFT。
  - 要拆分各项贡献，需要再跑一轮 A' = k24 + UMBP + 绑定开（见 §6）。

## 1. 改了什么

| 项 | A：k24（现状） | B：o01-k24-offload |
|---|---|---|
| P 主机 KV 层 | UMBP：一个 MORI `umbp_standalone_server` 进程持有一个池，两个 P DP rank 共享，大小 `UMBP_GB=800`（800e9 字节）。拷贝由服务器进程的 gather kernel 完成，每个块走 gRPC put/get | vLLM `OffloadingConnector` / `CPUOffloadingSpec`，在 P 引擎进程内部。**每个 P DP 引擎一个私有池**，各 400e9 字节，合计 800e9 字节。拷贝用 `hipMemcpyBatchAsync`（VMM3 下是 D2D 地址）。写穿 on_compute，调度器侧按 key 去重，驱逐策略 LRU |
| 主机内存 | UMBP 池在 HIP VMM 上（`UMBP_POOL=vmm`，NUMA 交替） | `offload_vmm3`：CPU 层张量改到 HIP VMM 上，2 GiB 一块，NUMA 交替 |
| P 的 `--kv-transfer-config` | MultiConnector[Mooncake(kv_producer), UMBPStoreConnector(standalone)]（leg.sh:127-135） | MultiConnector[Mooncake(kv_producer)，与 leg.sh 相同；OffloadingConnector(kv_both)]。由 arm 追加在 P_ARGS_X 最后，覆盖 leg.sh 在 UMBP=0 时只给 Mooncake 的那份 |
| router 会话绑定 | `SESSION_AFFINITY=off` | `prefill`（arm 强制） |
| p_spf（k01） | running、kv_holding 和 waiting 前 64 个都排序，并做 UMBP lookahead | 只排 running 和 kv_holding。waiting 的命中未知，保持原位（`instr/p_spf.py:59-74`：没有 UMBP 调度器时 `known_hit` 恒为 None） |
| D 侧 | — | 不变 |

其余与 k24 完全相同：k23 + DSpark k=2 / AL 2.43、decode max-num-seqs 512、6 GiB 分配器缓冲、D GMU 0.945，以及 k10 以下的全部改动。

## 2. 配置（arm 关键行）

```bash
source .../arms/k24-k23-k2.sh
export UMBP=0 SMOKE_MIN_OK=7 SESSION_AFFINITY=prefill
EXTRA_INSTR+= offload_canonical offload_vmm3          # 去重追加
_off='{"kv_connector":"OffloadingConnector","kv_role":"kv_both",
       "kv_connector_extra_config":{"cpu_bytes_to_use":400000000000,"eviction_policy":"lru"}}'   # P_OFFLOAD_BYTES 可覆盖
P_ARGS_X+=(--kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer",
  "kv_load_failure_policy":"recompute","kv_connector_extra_config":{"connectors":[<Mooncake>,<_off>]}}')
P_ENV_X+=(VPD_OFFLOAD_CANONICAL=1 VPD_OFFLOAD_VMM3=1 VPD_OFFLOAD_VMM_NUMA=interleave)
```

已在登录节点 dry-source 过：P_ARGS_X 里只有一个 `--kv-transfer-config`，JSON 能解析，EXTRA_INSTR 链完整（`... d_alloc_cushion offload_canonical offload_vmm3`）。SESSION_AFFINITY=off 会被改成 prefill，并在 stderr 打一行提示。

配置依据（vLLM 快照 `/perf_apps/liyingli/bench_agentx/vllm-src-9c1d45c2/vllm`）：

- **预算按 DP 引擎算。**
  - `v1/kv_offload/cpu/spec.py:118-150`：`cpu_bytes_to_use` 必填。`num_chunks = cpu_bytes_to_use // (worker_kv_bytes_per_block × world_size × blocks_per_chunk)`，其中 `world_size = config.parallel.world_size`。
  - 每个 DP 引擎是 TP1 × PP1，所以 world_size = 1，预算就是每个 P rank 各自的。
  - 2 × 400e9 = 800e9，与 `UMBP_GB=800` 的 800e9 相同。
- **ROCm 上是私有内存，不是 /dev/shm。**
  - `spec.py:211-216`：`_uses_shared_region()` 在 ROCm 上为 False，不走 mmap 共享区。
  - 实际分配在 `gpu_worker.py:880` 的 `torch.zeros(pin_memory=True)`，由 `offload_vmm3` 截获。
- **块大小：不设 `block_size` / `blocks_per_chunk`**（`offloading/config.py:106-140`）。
  - 默认 1 个 GPU 块（128 token）= 1 个 CPU chunk，与 GPU 前缀缓存的 hash 粒度一致。
  - 如果设了 `block_size`，所有 KV group 的块大小必须相同（`:124-128` assert）。DSV4 的压缩 / indexer group 未必满足，所以不设。
- **混合 KV（DSV4 的多个 group）已支持。**
  - `offloading_connector.py:55`：`OffloadingConnector(KVConnectorBase_V1, SupportsHMA)`，`request_finished_all_groups`（:234）。
  - 卸载哪些 group 由 `get_offloading_group_ids`（`offloading/config.py:37-44`，即全部 `prefix_cacheable_group_ids`）决定；SWA 类 group 按窗口折算 chunk（`:47-60`）。
  - crusoe 实测（R29/R36）恢复后 decode 接受长度和 gsm8k 都正常。
- **fp8_e4m3 + aiter sparse MLA。**
  - `models/deepseek_v41/amd/rocm.py:95-109`：任何可能加载非规范 KV 的连接器都会让 `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA` 失效。
  - `multi_connector.py:274-280`：MultiConnector 问每个子连接器；OffloadingConnector 用基类的 `only_restores_canonical_kv()`，返回 False（`base.py:237`）。
  - 所以需要 `instr/offload_canonical.py` 把它改成 True。它只恢复本引擎写出的整块，布局相同。
- **其它可选键本 arm 不用：**
  - `store_threshold`：默认 0，即不过滤；
  - `offload_prompt_only`：默认 True，P 上本来就只有 prompt；
  - `self_describing_kv_events`：b6m 的介质感知 router 才需要；
  - `async_init`：只在 CUDA 上生效（`spec.py:106-110`）。

## 3. 预期效果

- **P 现算比例下降、TTFT 下降。**
  - 依据 R29：UMBP 共享 449 GB 对比 OffloadingConnector 私有 2 × 224 GB，现算 4.41% → 4.05%。
  - 机制：没有服务器进程、gRPC、独占写锁和约 91% 的重复 put（`host-kv-tier-vs-hicache.zh-CN.md` §0）；去重在调度器内部完成。
- **UMBP 每个请求约 0.27 s 的加载往返缩短。** 但 OffloadingConnector 同样是整请求异步加载，同样按步 poll（同一文档 §1.2）。
- **会话绑定开 → P 两个 rank 失衡、互等**（R31 的反方向，约 −1.3%）。
- **SPF 的 waiting 排序丢失 → P TTFT p90 回升。** k01 单独测时 TTFT p90 −33~−41%，吞吐持平。
- **c960 下 D 是瓶颈，端到端吞吐预计 −1%~+1%。**
  - 若 B ≥ A，说明主机层的收益盖过了绑定和 SPF 的损失。
  - 若 B < A，需要 A' 才能判断原因（§6）。

## 4. 风险 / 阻断项

| # | 风险 | 判定 | 对策 / 证据 |
|---|---|---|---|
| 1 | 不带 `offload_canonical`：aiter sparse MLA 被关，fp8_e4m3 起不来 | 阻断，arm 已处理 | `rocm.py:95-109`；prefill.log 必须有 `[offload_canonical] patched`，且没有 `... is ignored with a KV connector that may load non-canonical KV` |
| 2 | 关会话绑定会崩塌（私有池，GPU 本地命中 0.26，现算 10.8%） | 阻断，arm 强制 `prefill` | crusoe LESSONS 第 3 条，R33/R34/R39。不要用 `ROUTER_CAP`（负载上限也会崩塌，R39） |
| 3 | 不用 VMM3：torch 锁页内存即 hipHostMalloc / KFD userptr，同机内存规整时会撤 GPU 队列 | 稳定性 | arm 开了 `offload_vmm3`，NUMA 交替。R33-A 中 vmm2 单 NUMA 节点出过规整风暴。`_MIN_BYTES = 1 GiB`：小于 1 GiB 的 CPU 张量仍走 hipHostMalloc，要看日志里有没有这种张量 |
| 4 | 主机内存：800 GB VMM + Engram 2 × 189 GiB ≈ 1.2 TB，与 A 相同。TTM 上限约为整机一半（约 1.5 TB） | 与 A 持平 | 若节点 MemTotal 偏小，两侧要同比缩小（`P_OFFLOAD_BYTES` 对应 `UMBP_GB/2 × 1e9`） |
| 5 | 起栈时间：每个 P rank 用 hipMemCreate 建 400 GB（约 190 个 2 GiB 块），不清零 | 可能多几十秒 | crusoe 224 GB/rank 正常。看 up 耗时与 `[offload_vmm3] ... CPU offload tensor` 行 |
| 6 | 实际 token 容量与 UMBP 不同。CPU chunk = 一个块的全部 offload group（GPU 端约 2,188 B/token）；UMBP 对象平均 1,456 B/token | 不确定 | 同样 800 GB，B 每个 rank 约 400e9 / (2,188 × 128) ≈ 1.4M chunk ≈ 1.8 亿 token。以 VMM3 日志里张量 shape[0]（= num_cpu_chunks）为准 |
| 7 | InferenceX 元数据：`engine/agentx.sh:67-68` 在 UMBP=0 时写 `KV_OFFLOADING=none`、`TOTAL_CPU_DRAM_GB=<MemTotal>` | 只影响提交元数据，不影响 A/B 数字 | 若 B 要作为提交点，需要先改 kit，写成 `KV_OFFLOADING=dram`、`KV_OFFLOAD_BACKEND=vllm-offloading`、`TOTAL_CPU_DRAM_GB=800`（本次未改脚本） |
| 8 | p_spf 的 waiting 排序 / lookahead 失效 | 已知差异 | 日志里 `[p_spf] ... stats` 的 `known` 会是 0，`la_submit` 也是 0 |
| 9 | k24 在 crusoe 跑 c960；crusoe 的 offload 数据都在 c768（b4 基础），这个组合在 c960 下没测过 | 不确定 | 第一轮用 GATE=1 |
| 10 | `hipMemcpyBatchAsync` 在 VMM3（D2D 地址）下可能走 blit kernel，也占 CU | 未实测 | P 满步拟合（steplog-p）与 A 对比 |
| 11 | 冒烟：没有 UMBP 时部署检查少一项，GATE=0 / 重部署分支要求 ≥8 项通过 | arm 已 `export SMOKE_MIN_OK=7` | crusoe LESSONS 第 43 行 |

## 5. 日志里要核对的

- **up / router**
  - `up.log`：有 `UMBP=0: prefill keeps only its GPU prefix cache`，没有 UMBP 服务器。
  - `router.log` / `up.log`：`session affinity prefill`。
  - `run_aus.sh` 开头那行的 `SESSION_AFFINITY=` 打印的是外部环境变量，以 router 实际值为准。
- **prefill.log（两个 rank）**
  - `[offload_canonical] patched ...OffloadingConnector`。
  - `[offload_vmm3] patched vllm.v1.kv_offload.cpu.gpu_worker`。
  - `[offload_vmm3] pid ..: CPU offload tensor (N, ...) ... GiB in HIP VMM host memory (NUMA interleave)`：所有张量的 GiB 合计约 372.5 GiB/rank（400e9 B），N = num_cpu_chunks。
  - `Allocating %d CPU tensors...`（`gpu_worker.py:852`）：张量个数应等于 VMM3 打印的行数，否则说明有小于 1 GiB 的张量落到了 hipHostMalloc。
  - **不应出现** `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA is ignored`。
  - `[p_spf] patched` 有，但不应有 `UMBPStoreConnectorScheduler` 那行。
- **server_metrics（P，端口 31300）**
  - `vllm:prompt_tokens_by_source`：本地 / 外部 / 现算，对比 A（e06b/f02 的现算约 3.7%）。
  - P TTFT 均值 / p90、P 排队，`num_requests_kv_fetch_by_stage`。
  - OffloadingConnector 指标：`CPU_CACHE_USAGE_PERC`（持续接近 1 说明 store 被丢）、`CPU_ALLOCATION_SIZE`。
- **两 rank 均衡**：steplog-p 两个 rank 的长等待（绑定开时预计上升），以及 router.log 中 `session affinity pick reason=` 的计数。
- **稳定性**：`hostalloc` / KFD 撤队列次数（计分窗口内应小于 1%，且没有超过 5 s 的），host-telemetry 的 memavail。
- **门禁**：gsm8k ≥ 0.95，needle 16k/64k/128k 全对，kv-aware 两轮检查通过；decode.log 有 `num_speculative_tokens: 2`、`synthetic_acceptance_length 2.43`。

## 6. 运行命令

照抄 k24 / f02 的命令（`w/scripts/auto_resume.sh`），只换 ARM、绑定、UMBP 相关项。arm 自己也会 export `UMBP=0 SMOKE_MIN_OK=7 SESSION_AFFINITY=prefill`，命令里再写一遍，是为了让 `run_aus.sh` 的开头那行打印正确。

```bash
cd /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
EX="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
ARM=arms/o01-k24-offload.sh CONC=960 GATE=1 UMBP=0 SMOKE_MIN_OK=7 SESSION_AFFINITY=prefill \
PREFILL_GPUS=0,1 DECODE_GPUS=4,5 EXTRA_INSTR="$EX" AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 \
DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0 RUN=o01-k24-offload-c960-<node> bash scripts/run_aus.sh
```

- 在拿到的计算节点上通过 `srun --jobid=<J> --overlap` 运行。先按惯例准备节点：停遗留容器、确认镜像、页缓存超过 500 GB 时跑 node_prime、跑 node_bench。
- **A 侧**用同一节点的 f02：`ARM=arms/k24-k23-k2.sh ... UMBP_GB=800 SESSION_AFFINITY=off`，其余参数相同。最好与 B 紧挨着跑。
- **A'（建议，用来拆分各项贡献）**：`ARM=arms/k24-k23-k2.sh UMBP_GB=800 SESSION_AFFINITY=prefill`，其余相同。
  - B − A' = 主机层 + SPF waiting 排序；
  - A − A' = 会话绑定。
- `P_OFFLOAD_BYTES` 可覆盖每个 rank 的预算。若 A 改了 `UMBP_GB`，B 要同步设成 `UMBP_GB × 1e9 / 2`。
- **不要**加 `ROUTER_CAP`。不要设 `SESSION_AFFINITY=off`：arm 会强制改回 prefill。

## 7. 不确定项

- c960 + k24 基础下 B 的绝对吞吐：crusoe 数据只有 c768 / b4 基础。
- B 的 CPU 层实际能容纳多少 token，与 UMBP 有效容量怎么比：要从 VMM3 日志和 metrics 读。
- OffloadingConnector 的 KV 事件：默认不开 `self_describing`。crusoe 的 R29/R36 用同样的默认值都正常，但没有专门检查过 router 视图在 CPU 层驱逐时的行为。
- 本次没有任何实测。上面所有数字都来自 crusoe 的历史记录（R29/R31/R33/R34/R36）和代码阅读。
