# 主机 KV 层：UMBP vs vLLM OffloadingConnector vs SGLang HiCache（DSV4.1-Flash prefill）

12-01，只读分析：只读代码和已有日志，未跑 GPU 作业。

## 0. 结论

1. **数据通路不是带宽瓶颈。** b04（c832，n10）每个 P rank：
   - UMBP 加载 0.39 GB/s，store 计数 1.26 GB/s。即使全部算作真实搬运，也只占 PCIe Gen5 x16（每方向约 50+ GB/s）的约 3%。
   - 每个请求平均要加载 39.7 MB，线速约 0.8 ms，但实测在途时间约 136 ms，比线速慢两个数量级以上。所以加载受延迟限制，带宽不是问题：异步加载要按引擎步（约 228 ms）往返，再加上 gRPC 和锁的开销。
2. **UMBP 对 P 排队 / TTFT 的直接代价**（Little 定律；P 每 rank 9.75 req/s）：
   - 每个请求平均 0.27 s：in_progress 0.136 s + completed_waiting 0.137 s。
   - 这占 P 排队均值 2.28 s 的 12%，占 P TTFT 2.96 s 的 9%。
   - 其余 88% 是 `capacity`，即 P 本身饱和。b07 同样是 0.275 s；d04 是 0.34 s（P 更慢的节点）。
3. **write-through 的 store 约 91% 是重复写入。**
   - 每个 rank 每秒 store 6,776 个对象（每个对象 128 token / 186 KB），折合 867K tok/s。新算出来的只有 45.5K tok/s，store 量是它的 19 倍，约等于"本地 GPU 命中 + 现算"的 951K tok/s。
   - 原因：新请求的 tracker 从 0 开始存，每轮都把本地 GPU 前缀命中的块再 put 一遍。只有从 UMBP 恢复的块会先查驻留再跳过（`scheduler.py:1397-1460`、`data.py:806-843`）。
   - MORI 侧遇到已存在的 key 不再拷贝（kAlreadyExists），所以"4.2 TB/h"大部分不是真实的 DMA。真正新增的 store 约 66 MB/s/rank。
   - 但每次重复 put 仍要走 gRPC，并占用服务器的**独占写锁**。日志显示数据面是 "concurrent reads"，也就是读共享、写独占。它会阻塞两个 P rank 的加载和查询。
4. **UMBP 的拷贝不在 P 的 torch trace 里。**
   - 拷贝由独立的 `umbp_standalone_server` 进程在同一块 GPU 上发起：MORI 的 `GatherFragmentsKernel`，用 CU 做 zero-copy 收集，每批之后 `hipStreamSynchronize`。
   - P trace 中没有 H2D/D2H 的 KV 拷贝。`__amd_rocclr_copyBuffer` 每 5.4 s 约 2.3–3.2 GB，速率约 1 TB/s，只可能是设备内 D2D，不是 UMBP。
   - 估计 UMBP 占 P GPU 时间约 1%（只算加载和新增 store）；如果重复 put 实际也被拷贝，最坏约 3–5%。这还需要服务器侧计数确认，见 §2.4。
5. **领导层的担心**（"vLLM CPU 缓存简陋、拷贝 kernel 慢"）对我们的配置不成立：
   - UMBP 根本不用 vLLM 的拷贝 kernel。
   - vLLM OffloadingConnector 在 ROCm 上用 `hipMemcpyBatchAsync`，不是 Triton。
   - SGLang HiCache 在 ROCm 上同样是 CU 做 gather/scatter 的 kernel（它的 HIP batch memcpy 被硬关掉了）。
   - HiCache 真正领先的是两点：逐层重叠加载（请求不等加载就能调度），以及 write-through 阈值 / write_back 策略。但对 DSV4.1，前者正是 vLLM 侧被模型结构挡住的地方（§1.4）。
6. **排序**（§3）：
   1. 去掉重复 put：查驻留或 touch 代替 put，或者打开 lazy。
   2. 压缩异步加载的往返：early load + 在步内更早检测加载完成。
   3. OffloadingConnector 路线：crusoe 实测 +1.1%。
   4. 拷贝改走 copy engine 或加大分片。
   5. 逐层重叠加载：DSV4 下代价大、收益和第 2 项重叠，不建议。

   另外 LOG 已记录 c832 时 D 是瓶颈（b04/b05）。P 侧的改进主要体现在 TTFT，tok/s 的收益预计在 0–1% 量级。

---

## 1. 三种实现的数据通路

### 1.1 UMBP（MORI standalone server + vLLM UMBPStoreConnector），我们的配置

路径前缀：`V=vllm-src-9c1d45c2/vllm/distributed/kv_transfer/kv_connector/v1/umbp`，`M=/apps/qizzhang/mori/src/umbp`。

关于 M：这是 MORI main（11-23）。镜像里是 v1.2.3.post1，本地没有源码。但 umbp.log 中的 `"(2/2 devices gatherable)"` 和 `"data plane: concurrent reads (medium=DRAM)"` 两行与 M 的代码一致（`M/local/tiers/host_registration.cpp:176`、`M/standalone/standalone_server.cpp:572`）。以下 MORI 行为按 M 推断。

| 方面 | 实现 | 出处 |
|---|---|---|
| 进程结构 | 每台主机一个 `umbp_standalone_server` 拥有 DRAM 池。worker 通过 unix socket gRPC 连接，并把 GPU KV 通过 HIP IPC 注册给服务器，由服务器直接在 GPU KV 和池之间拷贝 | `V/runtime/standalone.py:3-13`；`M/standalone/standalone_server.cpp:1448-1479`（`hipIpcOpenMemHandle`） |
| 主机内存 | 800 GB（762,939 MiB）池。`umbp_vmm_pool.so` 用 LD_PRELOAD 把它换成 HIP VMM 主机内存（373 个 2 GiB chunk，交错分布在 2 个 NUMA 节点，起栈 28.8 s），跳过 hipHostRegister，并映射到每块 GPU。UMBP 页 64 KiB | `w/instr/umbp_vmm_pool.c:1-28`；`logs/b04*/umbp.log` |
| 对象粒度 | key = (block hash, KV group, rank)。一个对象 = 一个 128-token block 在一个 group 内的所有层；每层是一个 range（region）。实测每个对象平均 186 KB（1,456 B/token）。启动日志中 GPU KV 是 2,188 B/token，SWA 等组只恢复窗口内的块 | `V/runtime/embedded.py:391-438`（`_register_load_layouts`：每 group 每层 base/stride/size）、`:440-478`（`_bulk_load_args`） |
| 提交 | 每个请求一个 job，交给 `num_workers` 个线程池线程（默认 4）。线程调用 `batch_get_ranges_into_ptr` / `batch_put_ranges_from_ptr`（同步 gRPC，释放 GIL）。store 先在计算流上记录 event，worker 线程 `event.synchronize()` 后再发起 | `embedded.py:524-578`、`:597-672`、`:889` |
| 服务器拷贝 | `HbmCopyEngine` 按 GPU 分桶。平均分片 < ~128 KiB 时把整批分片交给一个 `GatherFragmentsKernel`：每个分片最多 8 个 256 线程的 WG，16 B 向量读写，读写主机 VMM 的设备别名。之后 `hipStreamSynchronize`，所以每次调用同步完成。≥128 KiB 时退回阻塞 `hipMemcpy`，并合并相邻段。我们的分片是每层每块 1–75 KB，**全部走 gather kernel，占用 P GPU 的 CU** | `M/distributed/transfer/hbm_copy_engine.cpp:64-79`、`:586-729`、`:809-837`；`M/local/tiers/device_gather.hip:51-75`、`:178`；`M/include/umbp/common/device_gather.h:38-58`（每分片约 0.57 µs 提交成本，hipMemcpy 逐个提交约 5.4 µs） |
| 并发与锁 | DRAM 介质下 `shared_reads_`：Get/GetRanges/查询拿共享锁，**Put/PutRanges 拿独占锁**，与读操作和其他写互斥 | `standalone_server.cpp:566-575`、`:676-692`、`:1134-1144` |
| 去重 | 服务器上 key 已存在时返回 true，但不搬数据（kAlreadyExists）。vLLM 的 `vllm:umbp_transfer_bytes{store}` 按计划字节计数，包含这部分 | `M/distributed/pool_client.cpp:4174-4177`、`:4361-4366`；`V/worker.py:157-166` |
| 加载与调度 | DSV4 有多个 KV group 并且有 indexer，`load_async=false` 会被强制改成 true。请求停在 WAITING_FOR_REMOTE_KVS；worker 在 `get_finished`（每步一次）里 poll 完成，调度器下一步才看到。`wait_for_layer_load` 在异步模式下是空操作，**没有逐层重叠** | `V/scheduler.py:259-278`、`:613-623`；`V/worker.py:110-119`、`:185-190`、`:340-361` |
| 加载开始时机 | 只有准入循环轮到该请求且有空槽和 token 预算时才开始。批满时要先等预算再等加载（`instr/umbp_early_load.py` 说明，c25 修此） | `w/instr/umbp_early_load.py:1-20` |
| 写策略 | 默认 eager write-through。新请求从第 0 个块起存所有满块，只有 UMBP 恢复的块会先查驻留再跳过；本地 GPU 命中块会被再 put。还有 `lazy_offload`（扫描 GPU free queue 中将被驱逐的块，先 `batch_exists` 再存，相当于 write_back-on-evict），未测 | `V/scheduler.py:757-797`、`:799-857`、`:1381-1480`、`:1482-1543`（`_restored_store_blocks`）、`:285`、`:892-930`、`:953-1116` |
| 主机布局 | 池内对象是"一个 block 的一个 group 的全部层"，连续存放（类似 page-first）。GPU 是逐层张量，所以每次传输分成 ~层数个分片 | 同上 |

### 1.2 vLLM OffloadingConnector（`vllm/v1/kv_offload/`，crusoe 已测）

路径前缀：`O=vllm-src-9c1d45c2/vllm`。

| 方面 | 实现 | 出处 |
|---|---|---|
| 主机内存 | ROCm 上不用共享 mmap 区，每个 rank 有私有内存。原生实现是每个 GPU KV 张量一个 `torch.zeros(pin_memory=True)`，即 hipHostMalloc，按 2 的幂取整。我们的 `offload_vmm3` 改成 HIP VMM 主机内存，并把指针平移到设备地址，使拷贝变成 D2D | `O/v1/kv_offload/cpu/spec.py:211-216`；`O/v1/kv_offload/cpu/gpu_worker.py:866-890`；`w/instr/offload_vmm3.py:1-18` |
| 布局 | 每个 GPU KV 张量对应一个 CPU 张量 `[num_cpu_chunks, page_size*blocks_per_chunk]`，即逐层、和 GPU 同形（layer-first）。一个描述符 = 一层一块的连续页 | `gpu_worker.py:866-890`、`:94-157`（`compute_sub_block_ptrs`） |
| 拷贝 | `ops.swap_blocks_batch`：ROCm ≥7.1 时整批一次 `hipMemcpyBatchAsync`，按 `resolve_max_batch_descriptors` 分段（ROCm 7.15 在 >8192 个描述符时会出错）；更老版本退回逐个 `cudaMemcpyAsync`。Triton 快路径只用于 CUDA H2D 小页，ROCm 被排除。每个传输一条流：先 `wait_stream(compute)`，再等前一个传输的 end event，同方向串行 | `upstream/vllm-main/csrc/cache_kernels.cu:110`、`:193-235`、`:237-247`（快照没有 csrc，用 upstream 代替）；`gpu_worker.py:52-78`、`:619-662`；`swap_blocks_triton.py:12-21` |
| 加载与调度 | 命中时 `get_num_new_matched_tokens` 返回 load_async=True，请求等异步加载完成，`wait_for_layer_load` 是空操作，同样没有逐层重叠 | `O/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py:929-1010`；`offloading_connector.py:120-126` |
| 写策略 | store trigger 有 `on_compute`（块算完即存）和 `on_handoff`。调度器内的 manager 按 key 去重，已驻留则不存，没有 IPC 开销。有 `store_threshold`（≥2 时同一 key 出现 N 次才存，相当于 write_through_selective）。缓存策略 LRU / ARC | `offloading/store_triggers/on_compute.py`；`O/v1/kv_offload/cpu/manager.py:68-100`、`:269-314` |
| 与 UMBP 的差别 | 优点：没有服务器进程、gRPC、全局锁和重复 put；拷贝走批量 memcpy API。缺点：每个 rank 私有池，DP2 间不共享（要靠会话亲和）；重启即丢；两份池共同受 1.5 TB 主机上限约束。用 VMM3 时 D2D 的 `hipMemcpyBatchAsync` 很可能走 blit kernel（占 CU），这一点未实测 | — |

### 1.3 SGLang HiCache（upstream/sglang-main 959f88ab，11-18）

路径前缀：`S=upstream/sglang-main/python/sglang`。`hiradix_cache.py` 已并入 `srt/mem_cache/unified_radix_cache.py`；内核在 `S/kernels/`。

| 方面 | 实现 | 出处 |
|---|---|---|
| 拷贝方式（io_backend） | 默认 `kernel`：warp 级 gather/scatter kernel，每个 warp 搬一个 item，ROCm 用 16 B `ext_vector_type`；主机指针通过 `hipHostGetDevicePointer` 取得，走 zero-copy，**也是 CU 搬运**。JIT `hicache.cuh` 优先，HIP 上 `DEFAULT_BLOCK_QUOTA=32`（CUDA 为 2；注释说 ROCm 要更宽的 grid 才能吃满 mapped-host 带宽），`GROUP_BYTES=(128,64,32,16)` 以支持 576 B MLA 行。TMA 版只在 sm90+。`direct` 后端：合并连续段后逐层 `copy_`；CUDA ≥12.8 用 `cudaMemcpyBatchAsync`，**HIP 的 batch 路径被 `kEnableHipBatch=false` 硬关**，退回逐页拷贝 | `S/kernels/aot/csrc/kvcacheio/transfer.cu:20-36`、`:52-118`、`:343-430`、`:776`、`:1033-1100`；`S/kernels/ops/kvcache/hicache.py:20-31`、`:139` |
| 粒度 | 主机池按 token 索引、按整页分配和传输。写回 D2H 一次覆盖所有层（`backup_from_device_all_layer`）；加载 H2D **逐层**进行 | `S/srt/mem_cache/l2_transfer.py:205-262` |
| 布局 | 默认 `page_first` `[2,size,L,H,D]`，另有 layer_first / page_first_direct / page_head / page_unified。page-first 让一页跨层连续，L3（mooncake/3fs 等）可以零拷贝；代价是逐层加载时变成跨步读，所以 page_first 写回用"设备暂存区重排 + `hipMemcpyBatchAsync`（HIP ≥7.1）"的 staged 写 | `S/srt/arg_groups/fields/memory.py:146-160`；`pool_host/mha.py:316-372`、`:417-435`、`:642-680`；`kernels/jit/csrc/kvcacheio/staged_write_back.cuh:64-160` |
| 逐层重叠 | `LayerLoadingEvent` 每层一个 event，`LayerDoneCounter` 有 3 组轮换。attention 取 KV 时 `get_key_buffer` 调 `wait_until(layer)`，是 GPU 侧 stream wait。调度器构建批时 `start_loading()`，**请求不等加载完成就进入 forward**。加载少于 10 token 不回载；最多 3 个加载在途 | `S/srt/managers/cache_controller.py:81-125`、`:1255-1262`；`S/srt/mem_cache/memory_pool.py:2959-2986`；`S/srt/managers/scheduler.py:4914-4918`；`unified_radix_cache.py:657`、`:2425` |
| 写策略 | write_through（默认，阈值 1）、write_through_selective（命中 ≥2 次才备份）、write_back（GPU 驱逐时备份）。L3 预取策略有 best_effort / wait_complete / timeout（默认 timeout：1 s + 每 1K token 0.25 s） | `cache_controller.py:446-452`；`unified_radix_cache.py:639-641`、`:1057-1061`；`unified_cache/unified_tree_core.py:1261-1279`；`memory.py:184-190` |
| 主机内存 | `cudaHostRegister` + mlock；ROCm 在 `HSA_USERPTR_FOR_PAGED_MEM=0` 时改用 `hipHostMalloc`，以避免 USERPTR 页迁移卡住 GPU 队列（就是我们改用 VMM 要解决的问题）。没有 NUMA 绑定 | `S/srt/mem_cache/pool_host/common.py:207-260`、`:470-523` |
| DSV4 | 支持：`DeepSeekV4PagedHostPool`、`DeepSeekV4StateHostPool`、`build_deepseek_v4_hicache_stack`（full / SWA / C4 / C128 / indexer / rope）。DSV4 不接受 `--hicache-size`，只能用 ratio。DSA indexer 的 staged 写回只支持 CUDA | `S/srt/mem_cache/memory_pool_host.py:242`、`:807`；`hybrid_cache/hybrid_pool_assembler.py:551-569`、`:788`；`pool_host/dsa.py:277` |

kreview-20261112 中的 sglang：`transfer.cu`、`hicache.cuh` 与 main 完全相同。

### 1.4 对照：领导层关心的几项

| 项目 | UMBP（我们） | vLLM Offloading | SGLang HiCache |
|---|---|---|---|
| GPU↔主机拷贝 | 服务器进程的 CU gather kernel（分片 ≥128 KiB 时用 hipMemcpy），每次调用同步 | `hipMemcpyBatchAsync`，每次传输一条流 | CU gather kernel（HIP 上 block quota 32）；direct 后端在 HIP 上逐页拷贝 |
| 粒度 | 块 × group 的对象，每层一个分片 | 层 × 块的页 | 页；写回全层，加载逐层 |
| 加载与计算重叠 | 无。异步加载，按步往返，完成后才调度 | 无（同左） | **逐层 event**，先调度后加载 |
| 写策略 | eager write-through，**重复 put GPU 命中块**；lazy 可选 | on_compute + 去重 + store_threshold | write_through / selective / write_back |
| 主机布局 | 对象连续（page-first 式），GPU 逐层 | layer-first | 默认 page_first |
| 共享 | DP 各 rank / 引擎间共享，可跨重启 | 每 rank 私有 | 每进程私有，L3 可共享 |

为什么 vLLM 里做不了 HiCache 式的逐层重叠：`V/scheduler.py:259-278` 写明了两个约束：

- 有多个 KV group 时，core 只接受请求级的加载失败，而且只在请求等待异步加载时处理。
- sparse-attention indexer 层会在任何 `wait_for_layer_load` 之前读取恢复的状态。

DSV4.1 两条都中，所以只能整请求异步加载。要逐层重叠，需要改 core 的失败语义和 DSV4 模型的前向次序（indexer 先于 attention 读跨层 KV）。

---

## 2. 实测代价（b04 / b07 / d04，3,640 s 计分窗口，每个 P rank）

数据来源：`agentx-c832/result/conc_832/aiperf_artifacts/server_metrics_export.csv`（端口 31300 = P），`analysis/steplog.txt`，`trace-p/*.json.gz`。脚本 `/tmp/hkv/m.py`、`/tmp/hkv/t.py`，只读。

### 2.1 字节与带宽

| 运行 | 加载 GB/s | store 计数 GB/s | 加载对象/s | store 对象/s | external / 本地命中 / 现算 tok/s |
|---|---|---|---|---|---|
| b04 r0 | 0.388 | 1.263 | 2,080 | 6,776 | 266K / 906K / 45.5K |
| b07 r0 | 0.392 | 1.331 | 2,104 | 7,144 | 269K / 950K / 46.0K |
| d04 r0 | 0.387 | 1.311 | 2,078 | 7,036 | 266K / 949K / 46.2K |

（r1 与 r0 相差不到 3%。）

- **字节/对象**：加载和 store 都是 186.4 KB/对象。加载对象数 × 128 正好等于 external token 数，所以一个对象 = 一个 128-token 块，按 1,456 B/token 计。
- **store 的真实需求**：
  - 新算出的 token 只有 45.5K/s，约 66 MB/s。
  - store 计数折合 867K tok/s，是现算的 19 倍，占"本地命中 + 现算"（951K）的 91%。
  - 所以约 95% 的 store 字节是重复 put。服务器端去重后不搬数据（§1.1），但仍然产生 gRPC 往返和独占写锁。
- **带宽占用**：
  - 实际搬运（加载 + 新增 store）约 0.45 GB/s/GPU，占约 50 GB/s 的 PCIe 的 0.9%。
  - 即使重复 put 也真拷贝：1.65 GB/s，占 3.3%。
  - 结论：带宽远未用满。
- **单请求视角**：
  - 每个请求平均加载 39.7 MB（1.411 TB / 35,501 个请求），按 50 GB/s 只要约 0.8 ms。
  - 实测平均在途时间约 136 ms（见 2.3）。所以实际有效带宽约 0.29 GB/s/请求，比链路慢约 170 倍。原因是延迟：按步 poll、gRPC、每批同步、等写锁。

### 2.2 P GPU 时间

- P 的 torch trace（5.4 s 窗口，两个运行各看一个 rank）中，与主机 KV 有关的拷贝是 0：
  - `gpu_memcpy` 只有 9 次 HtoD，共 0.2 MB。
  - `__amd_rocclr_copyBuffer` 共 174 / 312 次、2.3 / 3.2 GB、2.0 / 2.5 ms，速率约 1.1 TB/s，只能是设备内 D2D，与 UMBP 无关。
  - 原因是 UMBP 的 gather kernel 由服务器进程提交，P 进程的 profiler 看不到。
  - `hipEventSynchronize` 共 11 s（45–99 次），是 store 线程等计算流上的 ready event（`embedded.py:609`、`:629`），不在主线程关键路径上。
- **估算**：
  - P 是 4.65 步/s，每步平均 228 ms，p50 为 16,384 token，即满预算。
  - 服务器 gather kernel 搬 0.45 GB/s：按 kernel 的 zero-copy 有效带宽 30–50 GB/s 计，约 9–15 ms/s，即 **P GPU 时间约 1–1.5%**。这些时间与 prefill kernel 并发，抢的是 CU 和 HBM，不是串行插在中间。
  - 若重复 put 也真拷贝，最坏约 3.3–5.5%。
  - crusoe 上 OffloadingConnector 比 UMBP 高 +1.1%，与"UMBP 总开销约 1%"一致。
- **未知量**：服务器上 kernel 的实际时长和路径，P 侧拿不到。下次跑时在服务器环境加 `UMBP_HBM_COPY_DEBUG=1`（`hbm_copy_engine.cpp:94-117`：每 10 s 汇总 gather / hipMemcpy 的调用数、字节和忙碌时间），或在服务器进程上跑 `rocprofv3 --kernel-trace`，看 `GatherFragmentsKernel`。先用 `strings umbp_standalone_server | grep UMBP_HBM_COPY_DEBUG` 确认 v1.2.3.post1 有这个开关。

### 2.3 请求等 UMBP 的时间（排队拆分，Little 定律 W = L / λ）

| 运行 | λ (req/s/rank) | P 排队均值 | capacity | deferred（UMBP） | 其中 in_progress | 其中 completed_waiting | P TTFT 均值 |
|---|---|---|---|---|---|---|---|
| b04 r0 | 9.75 | 2.28 s | 2.10 s（L=20.5） | **0.27 s**（L=2.66） | 0.136 s | 0.137 s | 2.96 s |
| b07 r0 | 10.0 | 2.26 s | 2.08 s | **0.275 s** | 0.132 s | 0.143 s | 2.91 s |
| d04 r0 | 10.1 | 3.42 s | 3.20 s | **0.34 s** | 0.156 s | 0.183 s | 4.20 s |

- `waiting_to_start` 恒为 0：加载一旦被准入就立即提交。in_progress + completed_waiting 约等于 deferred，口径自洽。
- UMBP 相关等待约占 P 排队的 10–12%、P TTFT 的约 9%。约 88% 的排队是 P 容量不足。
- in_progress 约 0.13–0.16 s，量级上接近 0.6–0.7 个 P 步：
  - 完成检测在 `get_finished`，每步一次（`worker.py:340-361`）。
  - 调度器下一步才能把请求放进批。
  - 服务器侧 put 持有独占锁时，加载还要排队（09:45 出现过一次 `batch_exists got no reply within 1s`）。
- completed_waiting 约 0.14–0.18 s：加载已完成，但批满、没有 token 预算，属于 P 饱和的一部分。
- 若能把 in_progress 压到接近 0：每个请求平均少约 0.13 s，P TTFT −4~5%。P 吞吐基本不变，P 本来就满；LOG 记录 c832 时 D 是瓶颈。

---

## 3. 改进选项（按对我们的预期收益排序）

前提：

- P 在 c832–c864 接近饱和（每步 p50 满 16,384 token）。
- 现算占 3.7%，UMBP 供给 21–25% 的 prompt token。
- D 已成瓶颈（LOG b04/b05）。

所以下面的收益主要体现在 P TTFT 和稳健性上，tok/s 的增益都在约 1% 以内。

### ① 去掉 write-through 的重复 put

- **改法**（二选一）：
  - (a) `_store_plans` 对"本地 GPU 命中区间"也走 `_restored_store_blocks` 式的驻留查询（`batch_exists`），只 put 不驻留的块。可选：把命中块的 key 交给 `batch_touch` 刷新 LRU（c26 / #70776，但镜像里的 MORI 可能没有 `batch_touch`）。
  - (b) 直接用 `lazy_offload=true`（c16 已备）。
- **改动量**：(a) 约 50 行连接器补丁，可以做成 instr/*.py 运行时补丁；(b) 只改配置。
- **风险**：
  - (a) 每步多一次查询 RPC，key 数约等于当前 put 数，查询比 put 轻得多。块在池里被驱逐、而 GPU 仍命中时会补 put，语义不变。
  - (b) 语义变成驱逐时才存。DP2 两个 rank 之间共享会延迟（要靠会话亲和）；块可能在入池前就被 GPU 驱逐，导致现算上升。
- **预期**：
  - store RPC 和对象数 −90%，服务器独占锁的占用大幅下降。
  - 加载 in_progress 下降（估计 −10~30%，即每请求 −15~40 ms）。
  - lookup 超时 / "unavailable" 减少。
  - 若 v1.2.3.post1 实际不去重，还能省 1.2 GB/s/GPU 的 gather 拷贝，P GPU 约 −2~4%。
- **测量**：`vllm:umbp_transfer_completed{store}` 速率（目标约 0.5K/s/rank）、`num_requests_kv_fetch_by_stage{in_progress}` 均值、P `prompt_tokens_by_source{local_compute}`（不应高于 3.7%）、P TTFT 均值/p90、umbp.log 告警、服务器上 `UMBP_HBM_COPY_DEBUG` 汇总。

### ② 压缩异步加载的往返

- **改法**：
  - (a) c25 early load（`VPD_UMBP_EARLY=1` + `--max-num-inflight-kv-loads N`）：批满时也提前开始加载。
  - (b) 在 worker 的 `start_load_kv` 之后、forward 结束前多 poll 一次。或者调度器在 `schedule()` 开头直接查已完成的加载：standalone 服务器对调度器可达，可以把 job 完成状态经共享内存或服务器反馈，省掉一步。
  - (c) 加载批不要排在 store 批后面：store 用独立线程池或较低优先级，配合 ①。
- **改动量**：(a) 已备；(b) 中等，要改 core 的 finished_recving 交付时机；(c) 小。
- **风险**：(a) 提前占 GPU 块，c832 受前缀缓存容量约束，N 不宜大；(b) 有 core 改动的竞态风险。
- **预期**：in_progress 0.13 s → 约 0.05 s，P TTFT 均值 −0.05~0.1 s（−2~3%），吞吐约 0。
- **测量**：同 ①，另看 P 日志中 RustFrontend 打出的 "KV fetch: .. waiting to start, .. in progress"，以及 P 满步 token 数（不应下降）。

### ③ 换成 OffloadingConnector（HIP VMM + 会话亲和）

- **改法**：已有 arm（`offload_vmm3` + `offload_canonical`）。
- **改动量**：小。
- **风险**：每个 rank 私有池（2 × 400 GB 受 1.5 TB 上限约束，和 Engram 抢 TTM）；DP 间不共享；仍是异步整请求加载，没有逐层重叠；store 在引擎进程的流上，D2D 的 hipMemcpyBatchAsync 很可能走 blit kernel，也占 CU。
- **预期**：crusoe 实测 +1.1%，主要来自没有服务器 / gRPC / 锁 / 重复 put。如果先做 ①②，这个差距会缩小。
- **测量**：同节点 A/B，n10 或 n01 同一节点同一并发，看 tok/s/GPU、P 来源占比、P TTFT。

### ④ 拷贝改走 copy engine（SDMA）或加大分片

- **改法**：
  - MORI 端：对 KV 块读写强制走 hipMemcpy 批路径（`UMBP_DRAM_GATHER_KERNEL=0` 会退回逐个阻塞 hipMemcpy，提交开销约 5.4 µs/段，按每秒数万段计会更慢，**不要直接关**）。需要 MORI 支持 `hipMemcpyBatchAsync`，或用 ROCm/mori#986 的 low_priority copy_mode。
  - 或者把每个对象合成 ≥128 KiB 的分片：要求 GPU 侧 KV 每块跨层连续，这改动整个 KV 布局，不现实。
- **改动量**：中到高（MORI C++）。
- **风险**：中。
- **预期**：把约 1% 的 CU 争用挪到 SDMA，P 步时 ≤−1%。
- **测量**：服务器 rocprofv3 中 `GatherFragmentsKernel` 时长；P 步时 p50 对照。

### ⑤ HiCache 式逐层重叠加载

- **改法**：同步加载 + 每层 event，attention 前等待。需要绕开 `scheduler.py:259-278` 的两个约束：多 group 的块级失败语义，以及 DSV4 indexer 在 `wait_for_layer_load` 之前读恢复状态。
- **改动量**：高（core + DSV4 模型前向）。
- **风险**：高（正确性，加载失败的回退）。
- **预期**：真正节省的是 ② 的往返延迟，而拷贝本身只有约 1 ms/请求，所以收益和 ② 基本相同，代价大得多。**不建议**。

### ⑥ HiCache 式 page_first 布局 / write_through_selective

- **page_first**：我们的池对象已经是"块 × group 的全部层"，即 page-first 式；gather kernel 对分片大小不敏感（`device_gather.h:44-48`）。没有收益。
- **selective（命中 ≥2 次才存）**：新增 store 只有 66 MB/s，省下的很少，还会降低第二轮的命中。不做。

### ⑦ 整体换 SGLang + HiCache

属于换引擎，不只是换主机层；DSV4 在 sglang 的 ROCm 上还有 CUDA-only 的路径（DSA indexer 的 staged 写回）。不在本题范围。

### 建议顺序

1. ①(a)：查驻留代替重复 put。同时下次运行在服务器上加 `UMBP_HBM_COPY_DEBUG=1`，补齐 §2.2 的未知量。
2. 叠加 ② 的 c25 early load。
3. 若 UMBP 仍然拖后腿，用 ③ 在同节点 A/B。
4. ④⑤ 不做。

---

## 附：数字来源与口径

- 计分窗口按 counter total / rate 算，3,640 s。
- λ = `request_queue_time_seconds` 的 count / 3,640 s。
- L 取 gauge 均值（`num_requests_waiting_by_reason`、`num_requests_kv_fetch_by_stage`）。
- P 步节奏取自 `analysis/steplog.txt`（b04：rank0 4.65 步/s，平均 227.7 ms，tokens/step p50 16,384）。
- GPU KV 每 token 字节：P 注册 90,966 MB / 43,600,026 token = 2,188 B/token（`prefill.log`、`umbp.log`）。
- MORI 行为基于 /apps/qizzhang/mori（main），未取得镜像中 v1.2.3.post1 的源码。"去重不拷贝"和"写独占锁"两条有日志字符串旁证，但应在下次运行时用服务器调试汇总确认。
