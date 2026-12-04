# Infera + SGLang P4D4（GLM-5.2-MXFP4）：在最新 SGLang main 上重建 baseline 的方案（v2，2026-12-03；12-03 起已执行，结果见下方摘要）

v2 按用户 12-03 的六条意见改写：
1. 按 InferenceX 实际机器核对内存上限；
2. #48302 / #48047 按 review 意见和 PR 描述里的数据重新定位；
3. Mooncake / GEM / HIP VMM 是本集群的必需项；
4. KF MoE 和 GEMM 表不再尝试；
5. 加入新功能和"上游未合入 PR"的挖掘计划；
6. 只出方案，不执行。

v1 中被推翻的结论在相应位置注明"v2 更正"。

核对基准：
- SGLang main `303484f3`（12-03 09:10 UTC，最新 tag `v1.0.0`）；
- aiter main `43688772`；
- Mooncake main（12-03）；
- InferenceX main `1e6dd5b`。

PR 状态是 12-03 用 `gh` 查的。整理稿 `SGLANG-HISTORY.md` 在 `../vllm-to-sglang-backport-20261202/`。

---

## 执行结果摘要（12-03 15:00 起自主执行，持续更新；细节和每个决定见 `RUNLOG.zh-CN.md` 的 D1–D21）

计分：InferenceX AgentX，3600 s，K3（golden 接受长度 2.99），同一台 hyperloom 节点（v3-072），每个角色按 InferenceX 内存上限（B0 系列）。

| 臂 | 说明 | C104 | C120 |
|---|---|---|---|
| R | PR #235 原 kit（v0.5.22，含补丁 / KF / GEMM 表 / FP8 draft） | **53,537**（历史 53,351） | – |
| B0 | SGLang 1.0 main（rocm10 nightly）+ Mooncake #5584 + sglang #50938，无补丁 | 45,494（−15.0%） | 43,844 |
| B0 + `prefill_complete` | 晚分配（两侧） | **46,098**（+1.3%，TTFT p90 −26%） | 45,383（C112：46,039） |

- B0 比 R 低 15%，差距几乎全在 decode 每步（ITL p50 14.4 → 20.5 ms），对应 KF MoE / KF top-k / FP8 draft / GEMM 表（历史上合计约 +11–12%，按你的意见不做）。KF 的 sparse MLA 已由 #47278 并入 triton 后端。
- decode KV 容量筛选：`--mem-fraction-static 0.955` +1.0% KV（0.96 起不来）；decode chunk 8192、graph bs 128 不改变 KV。
- 正确性门禁：B0 GSM8K 0.972；DSA decode 后端 `aiter` 0.970、`tilelang` 0.970（两者都已排计分）。
- **Mooncake #5584**：VMM 导入 + review 修正 + 记账测试已推送（`48f01a89`），两种 ROCm 镜像测试全过，已回复 review。
- **新发现**：
  1. SGLang 1.0 去掉了 `--enable-dp-attention`，Infera 包装层需要 `effective_dp_size`（本地分支 `llying/sglang-attn-dp-size`，`f97a0218`，未推送）。
  2. Infera 镜像删掉了 cargo，SGLang 退回 Python TreeCore；但 Rust TreeCore 在我们的生产配置下输出乱码（GSM8K 0.917），官方镜像上复现不出来，暂不报上游（D19、D20）。
  3. 官方镜像里 TreeCore 的选择取决于 rustup 下载是否在 10 s 内完成，同一服务的不同 rank 可能不一致。
- v3-026 节点（按无撤队列的队尾基线 45,380 计算；队首基线 43,865 被新节点首轮的 KFD 撤队列拖低，作废）：K4（decode 0.93）42,261（−6.9%）；W=400k 45,608（+0.5%，噪声内）；DSA aiter 42,528（−6.3%）；DSA tilelang 41,123（−9.4%）；**W=400k + prefill_complete 46,267（+2.0%，当前最佳 B0best）**。B0 保持 K3 + triton DSA。
- 进行中：decode 剖析（B0 vs R，逐 kernel，第一次因导出时间不够没拿到 trace，已修正重跑）；#47897 + #47872（indexer，open PR，单独各自冒烟通过，同时开的那次冷请求出错，正在重复）；第二组实验（B0best 上的 prefill chunk 4096、C120）等 hyperloom 名额。

---

## 0. 结论

1. **InferenceX 的内存上限是按角色算的（v2 更正）**。
   - InferenceX `configs/runners.yaml` 里 `mi355x-amds` 每台 `available-cpu-dram-mib = 3,079,397`（约 2.94 TiB）；
   - `configs/CONFIGS.md` 规定，每个 inference worker 的 srun 内存上限是这个值 × 它占的 GPU 数 / 8；
   - 所以 P4D4 的 **prefill（4 卡）整个进程最多约 1.47 TiB**，HiCache、锁页内存、权重的页缓存和 Python 都算在里面；decode 也是 1.47 TiB。
   - sglang 线原来按每 4 卡约 1,499 GB 把 HiCache 定在每级 250 GB（合计约 1 TB），是对的。v1 说"整个配置可用 3 TB、可以加大"不对。
   - **vLLM 线 prefill 的 1.9 TB CPU 层超过了这个上限**，70k 在 InferenceX 上能否原样复现要重新评估（已在 `../vllm-to-sglang-backport-20261202/` 第 6 节注明）。
   - 我们自己的集群没有这个 cgroup 上限，所以计分作业要自己用 `srun --mem` 或容器 `--memory` 模拟，免得量出 InferenceX 上拿不到的数。
2. **#48302 与 #48047 的定位（v2 更正）**：
   - **#48302**：乱码已经由 **#36088**（11-19 合入，DSA + DP attention 时集合通信先把输入拷进预注册的缓冲区，即 copy-in）解决。#48302 现在只剩"直接注册"的收益：PR 描述里的 AgentX P4D4 C104 上 decode ITL 均值 −2.9%、p50 −4.2%，吞吐受 prefill 限制、在噪声内（36,389 / 35,564 / 34,984，前两个 30 min 窗口）。
     所以 **B0 的 decode 开 custom all-reduce**（v1 写的"必须关"不对），#48302 降为低优先级的对照臂。
   - **#48047**：review 中提到的 **#50469**（11-22 合入）已经把 write_back 淘汰的 fence 改到 forward stream 上，调度器不再在 CPU 上阻塞。PR 里 12-02 在 main 上的实测显示，每轮淘汰等待从约 186 s 降到约 2 s，开关开或不开吞吐都在噪声内。**不再作为实验臂**。
3. **本集群（crusoe：MI355X 虚拟机、amdgpu 6.16.13、只有 dma-buf 没有 peer memory、ionic 按 rail 互通）的 Mooncake / 显存方案是必需项**，不打就跑不起 RDMA：
   - **Mooncake**：重编 Mooncake main ≥ `87b2f53c`，其中已含 #4540 dest-local rail、#4541 `MC_IB_TIMEOUT`、#5680 并行提交。再叠 **#5584 HipGemAllocator**（open），并把它的导入方式改成 **HIP VMM 导入**（见 3.2 节）。
   - **SGLang**：叠 **#50938**（`SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM`，open）。
   - **兜底方案**：crusoe 已验证过的 LD_PRELOAD 垫片 `hip_gem_alloc.c`，默认 VMM 导入，并拦截 `hipPointerGetAttributes` 返回真实设备号。
   - **启动参数**：容器不挂宿主机 libionic；`MC_DISABLE_HIP=1 MOONCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_ENABLE_DEST_LOCAL_RAIL=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TIMEOUT=18`。
   - 这些在发布前都必须进上游：Mooncake #5584（+ VMM 导入）合入并发版、SGLang 的 `MOONCAKE_COMMIT` 升级、#50938 合入。
4. **KF MoE、GEMM 调优表不再尝试**（v2）。KF 剩下的只有三个已开 PR 的 indexer / top-k，即 #47897 / #47872 / #47276。
5. **镜像仍推荐 ROCm 10 nightly** `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-<日期 ≥ 20261203>`，同一天的 rocm724 作对照（理由不变，第 4 节）。
   v2 补充一点：main 的 **#50363（11-13）让 ROCm 上 HiCache 的 staged write-back 用 `hipMemcpyBatchAsync` 提交**。GEM KV 如果用 `hipImportExternalMemory` 导入，PP rank > 0 上的批量拷贝会落到 device 0 而访存故障（ROCm clr 的问题，vLLM 线 U2）。所以 **VMM 导入在新 main 上是必需项，不只是保险**。
6. **执行顺序**（第 5 节）：
   - 镜像与 Mooncake / GEM 栈的单项验证；
   - R（PR #235 原 kit）对 B0（新 main + 必需栈 + 只用已合入的功能）同节点比较，再做 rocm10 对 rocm724 的对照；
   - 然后是结构项：晚分配 `prefill_complete`（PP prefill 已由 #45337 支持）、MTP K、并发；
   - 最后进入第 6 节的新功能挖掘：已合入的新功能、还 open 的 PR，按"微基准 → 门禁 → 同节点成对计分"逐项评估。

---

## 1. PR #235 当时的镜像与补丁（不变，摘要）

- 基础镜像 `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`（`0.5.22.dev20261018+g8dee3f6bdb`，ROCm 7.2.0，Triton 3.7.0，torch 2.9.1，Python 3.10）。
- Mooncake 重编 `faae8dd4` + `rdma_dest_local_rail.diff` + `rdma_ack_timeout.diff`，可选加 `rdma_batch_register.diff`。crusoe 上另外用 LD_PRELOAD GEM 垫片，并改了 `mooncake/utils.py`。
- 镜像层 9 个补丁，kit 5 个整文件补丁，KF overlay 3 组，2 份 GEM 表。完整清单见 v1（本文件的 git 历史）和 `deploy/docker/patch.upstream.status.md`。

---

## 2. 逐项状态（对照 SGLang main `303484f3`）

### 2.1 镜像层与 kit 补丁

| 项 | 上游 | 状态 | 新 baseline |
|---|---|---|---|
| indexer DP 补齐行数 | #33059（ours） | main（11-09） | — |
| rank 不一致路径上的 host 同步 | #46830（ours，取代 #33973） | main（11-11） | — |
| page table 行数 | #32209 关闭；main 的 `dsa_backend.py` 已用 `repeat_interleave` 把 page table 扩到 token 行 | main≈（推断） | 门禁覆盖 MTP + DP + 长上下文 |
| draft-graph DP vote、NextN 融合共享专家 | #32196 等 | main | — |
| PP / 非 PP 下非末块的 KV 等待事件（`pp-chunk-wait` + v0522 非末块补丁） | **#54238**（12-01 合入，PP 中间块等 `launch_event`）；非 PP 时 overlap 路径推迟到结果处理之后再发 | main≈ | 镜像日期 ≥ 20261203；长上下文门禁 |
| Responses tool 参数补齐 | 无 | 无 | 不需要（AgentX 走 chat completions） |
| HiCache staged write-back 门控 | main 改成按 pool 各自判断（MLA 不用 write-back JIT，DSA 只在 CUDA 上用）；另有 #50363 在 ROCm 上用 `hipMemcpyBatchAsync` | main≈ | HiCache 一致性检查；**GEM 必须用 VMM 导入**（第 3 节） |
| absorb-BMM 配置 | #49732（ours） | main | — |
| KV metrics 不阻塞 | #46820（ours） | main | — |
| PP 中间级 embedding | #21194 | main | — |
| `dsa-graph-variant` | 乱码已由 **#36088**（copy-in，11-19 合入）解决；**#48302** 只剩直接注册的收益（AgentX ITL −2–4%，吞吐在噪声内），REVIEW_REQUIRED（Jacob0226 11-19 已批，等 codeowner） | main≈ / open | **B0 开 decode custom all-reduce**；#48302 作低优先级的臂 |
| `draft-moe-fp8` | #45800（`SGLANG_GLM_NEXTN_MOE_PTPC`） | main | 不开（InferenceX Check 13） |
| `evict-headroom` | #48047（open，已被 codeowner 批准）；但 **#50469** 之后这个开关的收益为零 | open，不再需要 | 不做 |
| `hicache-backup-quota` | #48042（ours，12-02 合入，已是默认） | main | 不设变量；镜像日期 ≥ 20261203 |
| KF sparse MLA | #47278（ours，11-25 合入，gfx950 + 64 头 + fp8 时自动启用） | main | — |
| KF indexer 打分 / 单遍 top-k / 融合 indexer | #47897 / #47872（`SGLANG_DSA_TOPK_TRITON`）/ #47276 | open | 第 6 节的 P 组 |
| KF MXFP4 MoE、BF16 GEMM 调优表、PTPC GEMM 表 | 无 | 无 | **不再尝试**（v2） |

### 2.2 环境变量与参数的变化

| 原设置 | main | 新 baseline |
|---|---|---|
| `SGLANG_USE_ROCM700A=0` | 开投机解码时默认就是 MAX_LEN gather + reduce-scatter（`SGLANG_DP_USE_REDUCE_SCATTER` 在 HIP 上默认开） | 不设 |
| decode `--disable-custom-all-reduce`（v1 建议加） | #36088 之后不会乱码 | **不加**（v2 更正） |
| `SGLANG_OPT_USE_TOPK_V2=false` | 是为 KF top-k 设的 | 不设（默认 true） |
| `SGLANG_HICACHE_BACKUP_BLOCK_QUOTA`、`SGLANG_EVICT_HEADROOM_TOKENS` | 已不存在 | 不设 |
| `index_share_for_mtp_iteration` override | checkpoint 原值是 true；空闲 rank 的访存错误由 #46822 处理 | 不 override |
| `SGLANG_PP_COMM_OVERLAP=1`、`--pp-async-batch-depth 1` | 正确性由 #54238 保证 | 照开，加长上下文门禁 |
| 其余（PP 层切分、CLIP、stream-interval、tokenizer worker、HiCache、SPF、模拟接受、超时） | 都在 | 照原值 |

---

## 3. 本集群必需的 Mooncake / 显存方案

### 3.1 为什么必需（crusoe 复现记录 `dev/pd_opt/glm_5.2_agentx:llying/pd-repro-crusoe-20261116/`）

- amdgpu 6.16.13 上，dma-buf 注册的显存被 KFD 计两次；本集群又没有 peer memory（`ibv_reg_mr` 对显存返回 EFAULT）。所以只能用 dma-buf，KV 一大就"假 OOM"，新建 stream 时段错误。**KV 必须放在 GEM BO 里**。
- HIP 对外部导入的显存一律报 `device=0`。Mooncake 按这个字段标位置 `hip:<n>`，dest-local rail 就把所有 KV 都压到 ionic_0：重传风暴、prefill KV 被锁满，最后 `Prefill out of memory` 崩溃。P4D4 上 −8.1%。
- 每张 ionic 只在自己的 rail 上互通，接收端在反压下会丢帧。必须开 dest-local rail + device affinity + `MC_IB_TIMEOUT=18`。
- 宿主机的 libionic 需要 GLIBC 2.38，镜像里没有，结果 Mooncake 报 `Found 0 HCAs`，悄悄走 TCP。**容器不能挂宿主机的 libionic**。

### 3.2 GEM 分配与 VMM 导入

| 路径 | 组成 | 状态 | 用途 |
|---|---|---|---|
| **A（上游形态，首选）** | Mooncake main ≥ `87b2f53c` + **#5584** `mooncake.allocator.HipGemAllocator`（+ #5587，只有走 TENT 时才需要）+ SGLang **#50938**（`SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM`） | 都 open | 最终要提交给 InferenceX 的形态 |
| A 的改动：VMM 导入 | #5584 现在用 `hipImportExternalMemory` + `hipExternalMemoryGetMappedBuffer` 导入，Mooncake 自己查分配器表来绕开 device 0 的问题；但 HIP 运行时的批量拷贝（`hipMemcpyBatchAsync`）仍按 device 0 执行。改成 `hipMemImportFromShareableHandle` + `hipMemAddressReserve`（2 MiB 对齐）+ `hipMemMap` + `hipMemSetAccess`，保留 external 作为回退 | 代码已有（`llying/vllm-image-v0340-20261117/gem/hip_gem_alloc.c` 的 `HIP_GEM_IMPORT=vmm`），**要移进 #5584** | 新 main 的 #50363（staged write-back 用 `hipMemcpyBatchAsync`）+ PP4 prefill 下是必需的 |
| **B（兜底）** | LD_PRELOAD `hip_gem_alloc.c`（VMM 导入、拦截 `hipPointerGetAttributes` / `hipMemGetAddressRange`）+ `SGLANG_AMD_GEM_ALLOCATOR` + #50938 | 已在 crusoe 和 vLLM 线上验证 | A 不通时先用 B 把 baseline 跑出来，A 并行修 |

- Mooncake 的可选 diff：`rdma_batch_register.diff`（`MC_REG_MR_BATCH_THREADS`，限制注册的并发度）。只在注册阶段报错或很慢时加上，并评估是否要提上游。
- 起栈后的必查项：
  - 每个 rank 都有 "Found 8 HCAs" 和 `installTransport, type=rdma`；
  - `hipPointerGetAttributes` 对 GEM 地址返回真实设备；
  - 计分前后记录 ionic 计数器，P4D4 的流量应在 ionic_4-7 上，`ack_timeout` / `retx` 不集中在某一张卡；
  - PP rank 1–3 上的 HiCache 回写不出现访存故障。
- **上游动作**（发布前必须完成）：
  1. #5584 改用 VMM 导入，然后合入；
  2. Mooncake 发版，或者 SGLang 的 `MOONCAKE_COMMIT` 升到包含 #4540 / #4541 / #5584 的提交；
  3. #50938 合入。
  - 驱动侧的根本修法是上游的 `9131cc85`（需要管理员），只作为长期选项。

### 3.3 主机内存（按 InferenceX 上限）

- prefill 进程的上限是 1.47 TiB（第 0 节）。HiCache 每级 250 GB × 4 级再加锁页开销，大约 1.0–1.1 TiB，在上限内。B0 沿用。
- 第 6 节的 H 组可以在上限内略加（例如每级约 300 GB），但所有计分都要带 `--memory` 或 `srun --mem` 上限运行，并记录锁页内存的实际量（`Shmem`、各进程的 `RssShmem`）。
- 主机侧停顿：用 vLLM 线的 `host_telemetry.sh` / `kfd_evict_summary.py` 监控 KFD 撤队列。HiCache 的 host pool 是注册给 GPU 的锁页内存，和 vLLM 的 CPU 层是同一类风险。
  main 已有 `SGLANG_DISABLE_THP`（#51351）可以关 THP；open 的 #53721 提供 `hipHostMalloc` host pool。这两项作为第 6 节的对照项。

---

## 4. 镜像选择（与 v1 相同，补两点）

推荐 **`v1.0.0-rocm10-mi35x-<≥20261203>`**，同一天的 **rocm724** 作对照，不用 rocm720。完整理由见 v1：

- **上游主线**：rocm10 每天跑两次 PR CI，7.2 系列只在周末各跑一次；
- **aiter 版本**：rocm720 的 aiter 停在 10-17 的 `285579b6`，比 rocm10 / rocm724 的 `581579ab`（11-07）落后 676 个提交；
- **Triton 3.8 的 sparse MLA 寄存器溢出**：#47278 在 Triton 3.8 上 48–128 行只要 25–56 µs，当年在 3.7 上是 113 µs，所以已经被绕开；prefill 侧和超过 128 行的情况由 rocm724 对照臂回答；
- **与 vLLM 栈对齐**：都是 ROCm SDK 10.0、Triton `669b31ac`；
- **InferenceX**：11 月以后新加的配置大多用 rocm10。

v2 补充：
- **crusoe 的驱动与 ROCm 10 用户态**：vLLM v0.34 和 nightly（ROCm 10.0）在 crusoe 的 6.16.13 上跑过 48–71k，兼容性风险低。
  GEM 垫片 / #5584 要按 ROCm 10 的 HIP 头文件重编；ROCm 10 的 SDK 装在 site-packages 里，构建脚本里写死 `/opt/rocm` 的地方要改。
- **rocm724 的 `HSA_ENABLE_IPC_MODE_LEGACY=1`**：B0 开了 custom all-reduce（走 IPC），在 rocm724 对照臂里要确认它不影响 all-reduce 的速度和正确性。

---

## 5. baseline 方案（只出方案，不执行）

### 5.1 准备（全部在计算节点的作业里做，不在登录节点拉镜像）

1. **拉镜像**：rocm10 / rocm724 同日镜像，记录 digest。在容器里核对 `sglang` / `aiter` / `triton` / `torch` / `mooncake` 的版本，以及 SGLang 提交在 #54238 和 #48042 之后。
2. **Mooncake / GEM 单项验证**（节点检查 + 小测试，参照 `probe_node.sh`、crusoe 的 `scripts/driver619/`、`mc_gem_test.py`）：
   - Mooncake main ≥ `87b2f53c` + #5584（VMM 导入版），按镜像的 ROCm 版本重编；
   - 测 GEM + dma-buf 注册 150 GiB 后的可用显存（应只扣一次）；
   - 验证 `hipPointerGetAttributes` 返回的设备号；
   - 在 GPU 1 / 3 上导入 GEM 后做 `hipMemcpyBatchAsync` D2H / H2D（VMM 应该正常，external 应该复现故障）；
   - 测同节点 RDMA 回环带宽（13–29 GB/s 量级）。
3. **Infera 引擎镜像**：新开一个 `Dockerfile.sglang.main` 变体：
   - 基础镜像按 digest 固定；
   - 不打 SGLang 补丁，只叠 #50938；
   - Mooncake 按上面的方式重编，不再打 Infera 的两个 diff（已在上游）；
   - libionic ABI 4 照装，运行时不注入宿主机的；
   - Rust router 照编。
4. **kit**：从 PR #235 kit 复制出 `-main` 版本：
   - 去掉 `patches/`、`kf_overlay/`、`aiter_csv/`；
   - 加上 GEM 和 Mooncake 环境（3.2 节）、`KIT_NO_HOST_LIBIONIC=1`、内存上限（3.3 节）、主机遥测；
   - 环境变量按 2.2 节修改。

### 5.2 B0 配置

| 项 | prefill（TP1 × PP4，GPU 0–3） | decode（TP4 + DPA4，GPU 4–7） |
|---|---|---|
| 并行与批 | PP4（20 / 20 / 20 / 18），`--disable-overlap-schedule --pp-async-batch-depth 1`，`SGLANG_PP_COMM_OVERLAP=1`，chunk 8192，SPF，mem 0.88，`--disable-custom-all-reduce`（与 PR #235 相同） | `--tp 4 --dp 4 --enable-dp-attention`，mem 0.95，cuda graph bs ≤ 256，tokenizer worker 4，`--stream-interval 30`，CLIP 8，**custom all-reduce 开** |
| 缓存 | HiCache write_back 每级 250 GB，kernel IO，page_first；进程内存上限 1.47 TiB | — |
| 共同 | FP8 KV，`--dsa-*-backend triton`，max running 256，EAGLE K3（两侧都开），草稿 BF16，`--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion`，`SGLANG_DP_USE_GATHERV=1` | 同左 |
| 传输与显存 | 3.2 节 A 路径（不通就用 B）；`MC_DISABLE_HIP=1 MOONCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_ENABLE_DEST_LOCAL_RAIL=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TIMEOUT=18 MC_GID_INDEX=1 MC_MAX_MR_SIZE=1073741824`，8 张 ionic | 同左 |
| router | Infera Rust，kv-aware 20 / 2，session affinity prefill，guard release completion，decode input demand，W = 400,000 | — |
| 计分 | AgentX（InferenceX main 客户端），3600 s，K3 golden 2.99，C104 | — |

### 5.3 门禁（每个臂都要过）

- 冒烟 6/6；GSM8K 1,319 题（真实接受）；InferenceX AL 门禁；
- 16k / 100k needle + GSM8K-in-context（覆盖 PP 非末块等待、page table 行数）；
- 1,000+ 次乱码探针（custom all-reduce + copy-in）；
- HiCache 一致性检查；
- 网卡计数器分布检查。

### 5.4 第一轮（定基线和镜像）

| 臂 | 内容 | 判据 / 参考 |
|---|---|---|
| **R** | PR #235 原 kit + 原镜像 + crusoe GEM 配置（`arm-C-prod-ptpcfix-nohip-gemkv.env`，3600 s），同一节点 | 与 crusoe 历史值 53,351 对齐（±3%）；**不加内存上限**，作为历史口径 |
| R-cap | R + prefill 内存上限 1.47 TiB | 历史配置在 InferenceX 口径下是否受影响 |
| **B0** | 5.2 节 | 纯上游 + 必需栈。估计 R 的 90–97%：去掉了 FP8 草稿（−1.6%）、KF indexer / top-k / MoE、GEM 表；KF sparse MLA、backup quota、PP 等待已在 main；custom all-reduce 保留 |
| B0-724 | B0 换 rocm724 | 相差 ±1% 以内就用 rocm10；rocm10 慢 > 2% 就查 prefill trace 和 > 128 行的 kernel |
| B0-path-B | B0 的 GEM 换成 LD_PRELOAD 垫片 | 只在 A 路径有问题时做；两条路径应该打平 |

### 5.5 第二轮（结构项）

| 臂 | 内容 | 依据 |
|---|---|---|
| S1 | `--disaggregation-decode-allocation-policy prefill_complete`（两侧都设；PP prefill 由 #45337 支持；#54294 已合入，open 的 #54576 / #54577 视情况叠加） | `../vllm-to-sglang-backport-20261202/` 3.3 节：C104 时 decode 上约 17 个请求在等传输；当年的反例是 2P1D C192、传输 1.4 GB/s。要先量 B0 的单请求传输时间 |
| S2 | MTP K3 / K4 / K5 × C88 / C104 / C120 | vLLM 草稿 4 +1.2%；sglang 从没测过 K4 |
| S3 | 并发扫描（S1 有效时扫到 C136） | 拐点 |
| S4 | #48302（直接注册） | ITL −2–4%，吞吐受 prefill 限；低优先级 |

---

## 6. 新功能与"上游未合入 PR"的挖掘计划（baseline 之后）

**方法**：

- **每周一次**：`git log v0.5.22..origin/main` 按关键词（`[AMD]`、`dsa`、`glm`、`hicache`、`disagg`、`pd`、`mooncake`、`spec`、`dp-attention`、`scheduler`、`prefill`）筛选，再用 `gh pr list --state open --search` 查 open 的 PR，按下面的模板加进候选表。
- **每个候选**：
  1. 说明对应我们的哪个瓶颈：decode 每步、decode KV 容量、prefill 每级、TTFT、传输；
  2. 先做便宜的验证：单卡微基准、只门禁；
  3. 再做 B0 上的同节点成对计分；
  4. 数值有变化的，按 InferenceX 规则补 eval。
- **open 的 PR** 用 PR 分支的 `python/` 挂载到镜像上做 A/B（#48302 自己就是这么测的）。结果回帖到对应 PR，帮它推进 review。
- **优先看的瓶颈**：
  - sglang 4+4 在 C104 两侧同时饱和：decode KV 是硬约束，prefill 66% 的时间有排队；
  - 当年的拆解：decode verify 的稀疏 MLA 6.8 ms、indexer 3.4 ms、MoE 通信 5.2 ms；prefill 单级时间由长上下文主导。

### 6.1 初始候选（12-03 调研）

| 组 | 候选 | 状态 | 针对 | 备注 |
|---|---|---|---|---|
| **P：prefill** | #46784 草稿层的 prefill KV 填充，除最后一个 token 外都跳过 attention | main（11-22） | prefill 每级（PP3 的草稿层） | 已在 B0 里；确认对 GLM-5.2 生效 |
| P | #52629 AITER Gluon prefill logits kernel（可选开） | open | prefill indexer | 单卡微基准 → A/B |
| P | #49282 prefill 不带 rope 的 bf16 KV 池 + aiter OPUS 稀疏 kernel | open | prefill 稀疏注意力 | 要确认适用于 fp8 KV |
| P | #39085 / #41697 AITER prefill / decode 元数据跨层复用 | open | host 开销 | 先看 trace 里元数据构建占多少 |
| P | #51957 / #49658 / #35637 SPF 负载自适应、aging、UniBoost | main | prefill 排队、长尾 | 只改配置的 A/B |
| P | #51265 DP prefill coalescer | main | decode 侧的 prefill 节拍 | 先读代码确认适用于 PD decode |
| **D：decode 每步** | **#47897 / #47872 / #47276** KF indexer 打分 / top-k / 融合 | open（ours） | indexer 3.4 ms | top-k 的正确性借用 vLLM 线的影子比对 |
| D | #46486 GLM-5 decode MLA 链用 Gluon kernel（gfx950） | open | 稀疏 MLA / MLA 前后处理 | 和 #47278 叠加 |
| D | #34394 合并 indexer 的 wk 和 weights_proj（AMD）；#51489 v-absorb 用转置的 w_vc | main（12-01 / 12-02） | dense GEMM | 已在 B0 里 |
| D | #54848 verify / DCP 不重复捕获双 graph、`select` 去掉 D2H；#48302 | open | graph 显存、host 同步 | 和 #48302 有重叠，看 review |
| D | #50827 GLM-5.2 路由与 AITER MoE sort 融合 | open | MoE 前处理（sort 1.1 ms） | A/B |
| D | #41639 原生 GLM MXFP4 Triton Gluon MoE；#41871 / #50113 small-M MXFP4 MoE（GLM-5.3-Flash，open） | main / open | MoE GEMM（17.7 ms，原来是 KF） | 替代 KF MoE 的上游路径，看能否用于 GLM-5.2 的形状 |
| D | #46808 HIP verify 免排序 top-p、多行 softmax；#50620 EAGLE 拒绝采样的融合 softmax + 采样；#52766 每个 EAGLE 步更少的 launch | main / main / open | 采样与草稿开销 | 模拟接受下的采样路径不同，要确认计分时走不走 |
| D | #47964 JIT custom all-reduce v2；#46692 TP4 JIT quick all-reduce；#42198 融合 AR + RMSNorm 按 token 数选 kernel | main | 通信 | 已在 B0 里，看默认是否启用 |
| **K：decode KV 容量** | **`--enable-dsa-fp4-indexer`（#50997）+ #53424（让它在 DCP1 下可用）** | main + open | indexer K 减半、KV 约 +3% | **草稿层要排除**（Check 13），需要补 PR；对应 vLLM 线的 +1.3% |
| K | #54178 / #54690 MXFP4 latent KV（`mxfp4_ds_mla`） | open | 主 KV 容量接近翻倍 | 改数值；目标层可以（eval 通过即可），草稿层不行；先看 PR 的精度数据 |
| K | 目标层 dense 在线 FP8 | 曾测：无收益（小 M 下 FP8 GEMM 慢） | KV +7.7% | 按 `../vllm-to-sglang-backport-20261202/` 4.3 节改用 hipBLASLt 路径后重测 |
| K | #47455 HiSparse 减少多余的 DSA index-K | main | KV 容量 | 先确认 HiSparse 在 ROCm、PD 下可用 |
| **T：传输与 PD** | #54294 decode 的传输信息到达时，排队发出 parked 请求的最后一段 KV | main | 晚分配 | S1 的配套 |
| T | #50895 / #53293 PD decode 的首 token 和第一次 decode 输出一起流出 / 可选时机 | main | TTFT 口径 | 看 AgentX 计分口径是否受影响 |
| T | #47025 / #52946 Mooncake TENT 后端 + closest_tier_only；Mooncake #5680 并行提交 | main | 传输时延 | TENT 下 GEM 要 #5587 |
| T | #55000 Mooncake worker 对预热探针 | open | 起栈与首请求 | 稳定性 |
| **H：主机内存与 HiCache** | #51351 `SGLANG_DISABLE_THP`；#53721 `hipHostMalloc` host pool；#43978 THP 并行分配（与前者冲突） | main / open / main | KFD 撤队列停顿 | 带遥测的 A/B |
| H | #52465 staged write-back 合并相邻页；#47126 复用淘汰堆；#33891 DSA indexer layer_first 的加载用 JIT | main | 回写 / 读回 | 已在 B0 里，trace 确认 |
| H | HiCache 在 1.47 TiB 上限内加大到每级约 300 GB | — | 命中率 | 带内存上限 |

（不在表里：只针对 NVIDIA、NPU、DSV4 / Kimi / Qwen 等其他模型的项；DCP 相关的项除非我们改并行方式，否则不看。）

---

## 7. 已确认的决定（12-03）与执行节奏

1. **计分按 InferenceX 每个角色的内存上限**：prefill 和 decode 各约 1.47 TiB，计分作业用 `--memory` / `srun --mem` 限住。R 臂另跑一次不限内存，只作为历史口径的对照。
2. **VMM 导入直接进 Mooncake #5584**，并在 baseline 之前先完成 #5584 的完善和测试，顺带完成 RDMA 侧的准备。
   - 代码：fork 分支 `llying-001/Mooncake:feat/hip-gem-allocator`，本地 `/shared_nfs/liyingli/upstream-prs/mooncake-5584`，提交 `86079da0`，还没推送。
   - 合入上游 main（`aa604689`，两处 include 冲突）。
   - VMM 导入作为默认，`MC_HIP_GEM_IMPORT=external` 回退到原来的导入方式。
   - andyluo7 的两条 review（11-25）：
     - 没开 `USE_HIP_DMABUF` 的构建在注册 GEM 缓冲区时直接拒绝，不再进 `ibv_reg_mr`；
     - `TcpTransport::registerLocalMemory` 解析一次分配器，纯 TCP 的引擎也能拿到真实设备号。
   - 新测试：VMM 导入报告分配时的 GPU；在另一张 GPU 上双向做 64 段 `hipMemcpyBatchAsync`；external 导入回退；未知的导入方式被拒绝。
   - 文档：`MC_HIP_GEM_IMPORT`、对 `USE_HIP_DMABUF` 的要求、6.16 上没有 peer memory 的虚拟机。
   - 测试作业：`/shared_nfs/liyingli/upstream-prs/mooncake-5584-test/{job.sbatch,run_tests.sh,build_mc.sh}`。
     - 镜像：rocm10 nightly（≥ 20261203，同时完成 baseline 的镜像准备）和 v0.5.22 rocm720，各跑一遍。
     - #5584 分支：分配器测试分 VMM 和 external 两遍，再跑 pin 测试，加一个关掉 dma-buf 的构建确认拒绝。
     - 回归：4 个回归测试在 PR 分支和 upstream main 上各跑一遍，对照表的格式与之前几轮回复相同。
     - 通过后推送 PR，并逐条回复 review。
3. **新功能挖掘的节奏：按瓶颈成组**（12-03 用户选定；两种节奏的区别见下）。顺序：decode KV 容量组 → prefill 每级组 → decode 每步组。

### 7.1 "每轮挑 2–3 个"和"按瓶颈成组"具体指什么

两种做法都在 baseline 定下来之后执行，每个计分臂都是"同节点、3600 s、和当前最好配置成对比较"，大约 4–5 小时（部署 + 门禁 + 两侧计分）。

- **A：按周期轮转**
  - 做法：每周从 6.1 节的候选表里挑"估计收益 / 成本"最高的 2–3 个，不管它们属于哪一组；每个单独和当前最好配置比一次，有收益就并入最好配置，下周再挑。
  - 例子：这周挑 #47897（indexer 打分）、#46784 的效果确认（草稿层 prefill）、`SGLANG_DISABLE_THP`。三者互不相关，各跑一对。
  - 优点：每周都有确定的产出，节奏稳。
  - 缺点：同一瓶颈上的几项的叠加效应看不到。vLLM 线 Triton top-k 和 prefill 阈值单独各 +1.4% / +1.6%，叠加却是 +4.5%。另外，KV 容量类的改动只有在加并发后才显出收益，在固定的 C104 上逐项单测会低估它们。
- **B：按瓶颈成组（推荐）**
  - 做法：一次只攻一个瓶颈，把 6.1 节里属于它的候选按顺序做完：
    1. 先做便宜的筛选（单卡微基准或只跑门禁），淘汰明显没用的；
    2. 剩下的每项单独和 B0 比一次；
    3. 把有效的合在一起跑一次；
    4. 对组合扫并发，找新的拐点；
    5. 定下这一组的最好配置，再换下一个瓶颈。
  - 例子：第一组是"decode KV 容量"，因为 C104 拐点的硬约束是 decode KV。成员有：
    - S1 晚分配 `prefill_complete`；
    - `--enable-dsa-fp4-indexer`（+ #53424，带草稿层排除）；
    - dense 在线 FP8（hipBLASLt 路径）；
    - #54178 / #54690 MXFP4 latent KV（先看精度）。
    大约 4 个单项 + 1 个组合 + 3 个并发点（C104 / C120 / C136）= 8 个计分臂，两台节点约 1–1.5 周。然后依次是"prefill 每级"组、"decode 每步"组。
  - 优点：能看到组内叠加的效果，并且和"把拐点往后推"的目标直接挂钩。
  - 缺点：要等一整组做完才知道这个瓶颈能拿到多少。
- **两台节点的分工**（两种节奏通用）：一台专门跑计分对，另一台跑微基准、门禁和 #5584 这类单项测试。

## 附：本次新增的依据

- InferenceX：`inferencex-e2e/configs/runners.yaml`（`mi355x-amds: gpus-per-node 8, available-cpu-dram-mib 3_079_397`）、`configs/CONFIGS.md`（按 GPU 比例的 worker 内存上限）、`docs/MODELS.md` 第 116–129 行。
- sglang#48302 描述：Motivation、Speed Tests（AgentX P4D4 三臂）；#36088（11-19 合入）。
- sglang#48047 描述与 review：xiezhq-hermann 的 CHANGES_REQUESTED（11-09）、weireweire 的 12-01 提问、llying-001 的 12-02 回复（#50469 之后结果在噪声内）；#50469（11-22 合入）。
- crusoe：`dev/pd_opt/glm_5.2_agentx:llying/pd-repro-crusoe-20261116/{README.zh-CN.md,skill/crusoe-glm52-pd/SKILL.md}`。
- VMM 导入：`llying/upstream-vllm-20261117/PR-U2-rocm-clr-imported-memory-batch-copy.md`、`llying/vllm-image-v0340-20261117/gem/hip_gem_alloc.c`。
- Mooncake #5584 / #5587、sglang #50938 描述；sglang #50363（ROCm 上 staged write-back 用 `hipMemcpyBatchAsync`）。
