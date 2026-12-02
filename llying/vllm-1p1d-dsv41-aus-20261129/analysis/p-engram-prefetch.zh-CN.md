# P 侧 Engram 主机表行预取（vllm#64500 移植到 ROCm）

2026-12-02，crusoe。对应 vllm-feature-survey #10。未上 GPU：代码与单测已写好，待跑。

## 0. 结论

- **可以用，但要移植**：PR 只支持 CUDA，而且依赖 GPUModelRunner 的钩子。我们的 P 路径（DSV4.1-Flash、TP1/DP2、`dp_shared_memory=True`、HIP VMM 主机表、eager prefill）满足它的前提（主机表不分片、CPU offload、eager），已做成运行时模块 `instr/p_engram_prefetch.py`。
- **健康节点上收益可以忽略**：survey 里的"P 满步约 3%"是 **kernel 时间**占比（2 层 × 4.5 ms / 260 ms），不是暴露在关键路径上的时间。ROCm 快照本来就在 forward 开始时把两层查表放到各自的侧流上（半数 CU），与 decoder 层 0（约 6.5 ms）重叠。预计每个 P 满步只省 0.5–2 ms（<1%，落在噪声内）。
- **真正的价值在内存碎片化的慢节点**：这类节点上 Engram 查表 14–70 ms/次（d01/d03/d04/d05），P 满步因此慢 36–75 ms。预取由 CPU 读主机表、拷贝引擎顺序上传，绕开 GPU 经 PCIe 逐行随机读主机内存，预计能收回大部分，即 P 满步 −30…−70 ms（−10…−20%）。前提是 CPU 侧读得够快（单测 D 段会测）。
- crusoe 上 `node_prime` 受作业 cgroup 限制，最多只能触碰 1000 GB，碎片化风险比 AUS 大。所以这是**保险项**，优先级低于 k01/k02。建议先跑单测，再与 c30 做同节点对照；如果遇到 Engram 慢的节点，优先在那里比较。

## 1. PR 做了什么（vllm#64500，open，基于 main 1687c2e0aa）

- 新参数 `--engram-config.host_prefetch_threads N`（默认 0 关闭）。要求 CUDA、`cpu_offload`、TP=PP=PCP=1、无 `peer_group_size`，DP>1 时还要 `dp_shared_memory`。
- 每个 step 开始时（`GPUModelRunner.execute_model` → `EngramHostPrefetch.begin_step/submit`），由 scheduler 的 prompt token id 驱动一个后台线程：
  1. 用 Numba（`nogil`、`prange`）在 CPU 上复算 n-gram 哈希；
  2. 按哈希从主机表收集行，写入 pinned 暂存区；
  3. 在私有 CUDA 流上按 4096 token 一块拷到 GPU 暂存槽（共两个槽交替使用），最后写一个**每层一个**的标记（step token）。
- `_engram_lookup_kernel` 新增 `prefetch_*` 参数：每个 tile 重新读一次标记，**标记与行哈希都匹配**时读 GPU 暂存，否则照旧读主机表。结果逐位一致，主线程从不等待 worker。
- 调度改动：凡是提交了预取的 step，每个 Engram 层都改为"用到时才查"（inline），把前面 decoder 层的时间留给 worker。槽位忙、出现图像 token、历史 token 未知时，退回原路径。
- PR 数据（PCIe 主机）：H200 上 16K token 暴露时间从 24–31 ms 降到 0.05–4.7 ms；B200 微基准查表 4.99 → 0.59 ms；4×B200 DEP4 在线 prefill-only 测试 TTFT p50 −7.6%、吞吐 +5.3%。另外指出 NVLink-C2C 平台（GH200/GB200）上应关闭。

## 2. 我们的路径与 PR 的对应

| 项 | 快照 9c1d45c2 的 ROCm P 路径 | PR 的假设 | 处理 |
|---|---|---|---|
| Engram 维度 | 层 1、14（layer_hash_index 0/1）；24 个哈希列（3 个 n-gram × 8 头）；每行 256 B FP8 + 8 B ue8m0；每层 3.84 亿行，94.42 GiB | 同（DSV4.1） | — |
| 表的位置 | `DPSharedEngramStorage` + `VLLM_ROCM_ENGRAM_HIP_VMM=1`：GPU 所在 NUMA 节点上的 hipMemCreate 主机内存；GPU 以 2 MiB 页映射，CPU 映射 dmabuf FD（TTM 按需填 4 KiB PTE）；两个 DP rank 共用一份 | pinned / cuMem 主机内存 | CPU 直接读 `emb.weight`（就是 CPU 映射） |
| 每 step 规模 | 满步每 rank 16,384 token → 每层 393,216 行，约 104 MB | 同 | — |
| 查表调度 | `prepare_embeddings` → `_start_prefetch`：ROCm 上 `_engram_lookup_thresholds` = (32768, None)，即**永不 inline**，每层各用一条侧流、半数 CU（grid 128/256），在 forward 开始时启动；`_ready_rows` 等事件 | SM90：侧流；SM100：大 step 用 inline | 第 1 个 Engram 层保留侧流调度，换成预取感知 kernel；后面的层改为用到时 inline 查（PR 的调度） |
| 哈希来源 | GPU 上 `NgramHashState`（`_hash_ids_kernel`） | CPU 用 Numba 从 token 复算（需要 runner 钩子与请求跟踪） | 改为在 prepare 时把 GPU 算好的哈希拷回主机（每层 1.5 MB），不需要任何 runner 钩子，哈希逐位相同 |
| 是否排序 | HIP VMM 表 `huge_pages=True`，不排序 | 小页表会排序 | 只支持不排序的情况；/dev/shm 兜底表（会排序）保持原路径 |
| CUDA 专属部分 | — | config 里的 `is_cuda` 检查、pinned 暂存、`.cg` 读、FABRIC 等 | 见第 4 节 |

## 3. 收益估算（来自我们的数据）

P trace 中 `_engram_lookup_kernel` 每次的耗时（`raw/*/analysis/trace-trace-p-*`，每个窗口约 20 个满步、34–42 次调用，即每步 2 次）：

- 健康节点（n10、AUS a0x）：1.1–6.8 ms/次，满步一般 3.5–6.8 ms（b04 两个 rank 为 4.49 / 6.25 ms，b07 为 6.75 / 6.75 ms）。换算有效带宽：104 MB / 4.5 ms ≈ 23 GB/s，6.75 ms 时约 15 GB/s。
- 碎片化节点：d01 21.4 / 69.7 ms，d03 69.2 / 21.4 ms，d04 15.3 / 14.1 ms，d05 18.2 / 17.4 ms，有效带宽只有 1.5–7 GB/s。
- P 满步约 260 ms（e06b 拟合 259.8 ms @0.5 Mtok），40 个 decoder 层，约 6.5 ms/层。

暴露时间分析：

- 层 1 的查表要在"embedding + 哈希 + 层 0"这段时间（约 6.5 ms）内完成；层 14 有约 14 层（约 85 ms）的余量。两层的查表在两条侧流上并发，抢同一条 PCIe。
- 健康节点：层 1 查表需要 3.5–6.8 ms，与 6.5 ms 的预算相比只多出 ≤0.3 ms。另外有干扰成本：两个延迟受限的 kernel 在层 0 期间各占 128 个 workgroup，并持续 9–13 ms 的 PCIe 随机读。估计干扰约 0.5–1.5 ms。
- 预取后：层 14 改为从 HBM 读，约 0.2 ms，不再与层 1 抢 PCIe；层 1 的查表本来就藏得住，又能有一部分行从暂存读。**预计 −0.5…−2 ms / P 满步（0.2–0.8%）**。按 k02 的经验，在 c896 这种 decode 受限的负载下，3% 的 P 改进端到端也只有 +0.3–1%，所以这里端到端基本是 0，单轮实测分不出来。
- 碎片化节点：层 1 暴露约 14−6.5 ≈ 8 ms 到 69−6.5 ≈ 63 ms，再加上层 14 的竞争。观察到的 P 满步变慢幅度为：d04 266 vs 230（+36 ms），d03 拟合 335 vs ≈260（+75 ms），d01 316 vs 227（+89 ms，其中混有 RCCL 变慢）。
- 预取后，CPU 收集一层 104 MB：8 线程按 20–30 GB/s 估算需 3.5–5 ms，上传约 2–4 ms 且分块重叠。GPU 跑到哈希 kernel 之后约 4–6 ms，层 1 的大部分块已经落地，正在跑的查表会逐块切到 HBM。**预计 −30…−70 ms / P 满步（−10…−20%）**。

前提：CPU 侧收集不随 GPU 侧碎片变慢。CPU 映射本来就是 4 KiB PTE，与 GPU 页表碎片无关，代价是每行一次 TLB miss 加 DRAM 延迟。另外 dmabuf 的 CPU 映射需要是可缓存的（见风险 1）。

## 4. 移植设计（`instr/p_engram_prefetch.py`）

由 `VPD_P_ENGRAM_PREFETCH=1` 开启；import 钩子挂在 `vllm.models.deepseek_v41.common.engram` 上，只有文件 git blob 等于快照（`1d007ce4…`）才会打补丁。

- **注册**：包装 `Engram._init_staging`，即在模型构造时注册，此时显存分析器还没跑，能把暂存算进去。层必须满足：CPU offload、`dp_size == tp_size == 1`、非 peer 表、未按头分片、非小页表、无 EngramBatch、非 SP、表是连续的 CPU 张量。第一个层注册时启动 worker 线程：绑到 GPU 所在 NUMA 节点的 CPU 上，在 worker 线程里预编译 Numba 函数，后台把表的 CPU 映射预先触碰一遍（rank 1 从没碰过这张表）。
- **暂存**：每层 2 个槽，每个槽 16,384 × 24 行 ×（256 + 8 + 4）B，外加每 2048 token 一个 int64 标记。GPU 上每 rank 约 422 MB。主机暂存放在 HIP VMM 主机内存（复用 `engram_host_table` 的 `_create_table/_map_table`，与 `uva_vmm` 相同），因为 hipHostMalloc 是 KFD userptr，页迁移会驱逐 GPU 队列（R13）。上传就是一次从 GPU 视图到设备的拷贝。`VPD_P_ENGRAM_PREFETCH_HOST=pinned` 可改回 pinned + H2D。
- **每 step 的流程**：第一个层的 `prepare_embeddings` 开启新 step，选空闲槽（槽忙则整个 step 走原路径，计入 busy）。每层：在 d2h 流上把哈希拷到主机暂存并记一个 blocking 事件，然后投递任务。worker 依次做：等事件 → 等该槽上次上传完成 → 在上传流上等该槽上一个 step 的查表读完（consumed 事件）→ 每 2048 token 一块执行"Numba 收集 → 拷贝 values/scales/ids → `fill_` 标记"。
- **查表 kernel**：拷贝了快照 `_engram_lookup_kernel` 中不排序、输出 BF16 的分支，增加一步选择：
  - 每个 tile 读本块标记（`.cv`）；
  - 标记等于 step token 且暂存哈希等于行哈希时读暂存，否则读主机表；
  - 两路各自做 masked 字节读取（主机读保持原缓存策略，暂存读用 `.cv`，防止多 XCD 时读到旧的 L2 内容），选好字节后再按原 kernel 的方式解码（fp8 位转换后 `.to(f32)`、MXFP4、SOFTWARE_FP8），所以逐位一致；
  - 可选的命中计数：每个 tile 两次 int64 atomic。
- **调度**：`VPD_P_ENGRAM_PREFETCH_EARLY=1`（默认）表示 layer_hash_index 0（层 1）保留原侧流调度、只换 kernel，所以不会变慢。其余层在 `_ready_rows` 里 inline 查。`EARLY=0` 即 PR 的调度。
- **回退**（结果始终与原路径一致）：
  - blob 不符时不打补丁；
  - 层不满足条件时保留原方法；
  - kernel 启动失败时，本次改走原 lookup，先去掉计数器重试一次，再失败就关闭预取；
  - worker 出错时关闭预取（该 step 的标记不会发布，正在跑的查表读主机表）；
  - 小 step（<2048 token）、cudagraph 捕获、超过容量的 step、槽忙，都走原路径。
- **日志**：
  - 每个导入该模块的进程打一行 `[p_engram_prefetch] patched ...`；
  - 每层一行 `registered`；
  - 前两个预取 step 及之后每 500 step 打一行计数：steps（prefetched / small / busy / …）、worker 处理的 layer-step 数与暂存行数、每个 layer-step 的哈希等待 / 槽等待 / 收集+上传 ms、各层 kernel 从暂存读的比例、at-use 回退次数。
- **环境变量**：`VPD_P_ENGRAM_PREFETCH_THREADS`（8）、`_MIN_TOKENS`（2048）、`_EARLY`（1）、`_CHUNK`（2048）、`_BACKEND`（numba|numpy）、`_HOST`（vmm|pinned）、`_CACHE`（cv|cg|none）、`_STATS`（1）、`_NUMA`（1）、`_PREFAULT`（1）、`_LOG_EVERY`（500）、`_ANY_BASE`。
- **没有移植的部分**：配置参数与校验（改用环境变量）、sleep/discard 前排空（我们不用）、排序查表、MXFP4 packed 输出、TP / DP 分片 / peer 表。

## 5. 风险

1. **dmabuf CPU 映射是否可缓存**：如果 amdgpu 把它映射成 WC/UC，CPU 随机读会极慢，几乎命中不了。结果仍然正确，只是白白占用 CPU。uva_vmm 的 CPU 视图一直在用、没有性能问题，所以大概率是可缓存的。单测 D 段直接测 VMM 表上的收集 GB/s。
2. **冷映射**：TTM 按需建 PTE（每次缺页预取 16 页）。rank 1 从未触碰 189 GiB 的表，不预触碰的话，前 10–20 个 step 的收集会很慢（落后后会回退）。预触碰在后台进行，预计几秒；每进程多出约 378 MiB 页表。
3. **多 XCD 一致性**：查表运行中途才落地的暂存数据，用 `.cv` 读取。单测 C 的自由运行 step 会验证逐位一致；如果出现不一致，先试 `VPD_P_ENGRAM_PREFETCH_EARLY=0`（只在上传完成后才读）。
4. **PCIe / CPU 竞争**：每 step 额外约 208 MB 上传，与 UMBP 的 KV 加载、Mooncake 共用 PCIe；每 rank 8 线程，每个 layer-step 忙约 4–6 ms；层 1 未落地的行仍从主机读，存在重复流量。
5. **内存**：P 每 rank 多用 0.42 GB 显存（KV −0.45%）和 0.43 GB HIP VMM 主机内存（GTT 上限远未触及）。
6. **Numba**：workqueue 线程层不允许两个线程同时进入并行区。P 进程里目前没有别的 Numba 并行用户。每个 worker 启动时编译需要几秒。
7. **层 14 超时**：如果 worker 落后，层 14 会在主流上 inline 读主机表，暴露 3–5 ms；它有约 80 ms 余量，基本不会发生。槽忙时整个 step 走原路径。
8. **正确性依赖表不变**：我们的部署不会重载权重。

## 6. 测试计划

1. 单测（一张卡，只挂载 `w`，只读）：`GPUS=<0-7> bash scripts/p_engram_prefetch_test.sh <name> [TABLE_GIB=16 THREADS_LIST=4,8,16 ...]`，日志在 `logs/p-engram-prefetch/<name>.log`。
   - A：补丁与注册（worker 后端、NUMA 节点、主机暂存类型）。
   - B：kernel 与原 lookup 逐位对比，覆盖 T = 16384 / 5000 / 500 × 侧流 / inline，以及全暂存、暂存置零（证明确实读了暂存）、过期标记、错误哈希、只发布部分块几种情况。
   - C：打补丁后的 Engram 方法逐 step 对比，覆盖自由运行、全部 at-use、worker 卡住、槽忙、小 step，以及注入 worker 错误后的情况。
   - D：计时。原 lookup 的 inline、侧流、两层并发；全命中的暂存 lookup；不同后端与线程数下的 CPU 收集 GB/s；VMM 与 pinned 的上传 GB/s；步骤仿真（40 层 × 6.5 ms 的 GEMM，Engram 在层 1、14），比较 compute-only / 原路径 / EARLY=1 / EARLY=0 的暴露时间。
   - 判读：先看 RESULT PASS；再看 D 段，收集应 ≥15–20 GB/s（否则预取在真实负载下赶不上层 1），仿真里原路径与预取的差值即健康节点的上限收益。按 GB/s 选 THREADS（arm 里用 `PEP_THREADS` 调）。
2. 引擎：先跑 k04 门禁（GATE=1 / STOP_AFTER_GATE，确认补丁与注册日志、无 OFF），再与 c30 同节点对照，看 P 满步拟合、16K 节奏、TTFT 和计数行（L1 暂存约 100%，L0 的比例，busy ≈ 0）。如果碰到 Engram 慢的节点（P 节奏异常、node_prime 不彻底），优先在那里做 c30 vs k04 对照，那才是这个功能的价值所在。

## 7. 文件

- `w/instr/p_engram_prefetch.py`、`w/instr/p_engram_prefetch.pth`
- `w/scripts/p_engram_prefetch_test.py`、`w/scripts/p_engram_prefetch_test.sh`
- `w/arms/k04-pengram-prefetch.sh`（= c30 + `EXTRA_INSTR p_engram_prefetch` + `P_ENV_X+=(VPD_P_ENGRAM_PREFETCH=1 VPD_P_ENGRAM_PREFETCH_THREADS=${PEP_THREADS:-8})`）
