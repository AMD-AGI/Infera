# CPU KV 层与主机内存：原理、相关 PR、依赖关系与后续设计

更新：2026-12-18。范围：GLM-5.2 P4D4 recipe（Infera #256）prefill 端的 CPU KV 缓存层，以及 vLLM 上游里所有和"大块常驻主机内存怎么分配、怎么锁页"有关的 PR 与讨论。

**标注约定**：【实测】有测量数据（注明谁测的）；【代码】读 vLLM main 代码得出（main 指 2026-12-18 的 `vllm-project/vllm` main）；【推算】按代码或公式算出、没有实测；【未确认】需要上机或等别人回复才能确定。

阅读顺序：先看第 1 节的结论，第 2–3 节是原理，第 4–5 节是历史和各个 PR，第 6–9 节是 recipe 的现状、依赖关系和后续计划，第 10 节是本会话里我说错、后来更正的地方。

---

## 1. 结论速览

| 问题 | 结论 |
|---|---|
| recipe 的 CPU KV 层现在靠什么工作？ | 靠补丁 `60909-exact-size-pinned-host-buffers.diff`（= llying-001/vllm#14 `1a173830` = #60909 在 `15b5108c4` 时的版本，含 CPU KV 层那一处修改）：私有缓冲按精确大小分配锁页内存，避免取整到 2 的幂。 |
| 上游有没有 PR 覆盖它？ | **现在的 main 上没有。** #60909 现在只管 CPU offload 的权重；#69254 若合入，按推算会把我们的配置移到"每个 worker 一块的注册区域"（没有取整，但内存仍会被搬动）。 |
| #69540、#68845、#60909、#69254 是一个主题吗？ | 不是。#69540、#68845 是 CPU 层的**簿记开销**（Python 侧，已合入）；#60909、#69254（以及我们的 #69617、#72384）是**主机内存怎么分配 / 锁页**。 |
| ROCm 上有几个坑？ | 三个：① torch 锁页分配取整到 2 的幂；② amdkfd 对每次注册按进程计费、全节点一个上限；③ hipHostMalloc 和注册的内存都是 KFD userptr，会被内核搬动，导致进程的 GPU 队列被暂停（hipHostMalloc 这一半以 #72384 的探针为准，有相反的旧记录，待复核）。 |
| 长期方向 | 统一的大块主机内存分配器 `alloc_host_buffer()`（mawong-amd 提议，lobo235 认领），ROCm 上用 HIP VMM（我们的 #72384 提供），一次解决 ① 和 ③。 |
| 我们已经承诺了什么 | 12-18 在 #53042 回复：把 #72384 改成分配器的 ROCm 实现；先在 MI355X 上测 HIP VMM 在 KV 层量级下的表现；#60909 合入后提私有 KV 层那 1 行的跟进 PR；#69617 搁置。 |

---

## 2. 背景：CPU KV 层是什么、怎么工作

### 2.1 recipe 里的配置【代码：`kit/env.sh`、`kit/engine/up.sh`】

- 拓扑：一台 MI355X 节点，prefill PP4 × TP1（4 张卡，层划分 `VLLM_PP_LAYER_PARTITION=20,20,20,18`），decode DP4 × TP1（4 张卡）。
- prefill 的 KV connector 是 `MultiConnector`：
  - `MooncakeConnector`（`kv_producer`）：prefill → decode 传 KV；
  - `OffloadingConnector`（`kv_both`）：CPU KV 层，`cpu_bytes_to_use = 1.9e12`（1.9 TB ≈ 1,769.5 GiB），`eviction_policy = lru`。没有写 `spec_name`，所以用默认的 `CPUOffloadingSpec`【代码：`vllm/v1/kv_offload/factory.py:32`】。
- 其他：`--max-num-seqs 64`，`VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS=512`。
- 节点内存：`results` 里记录的 MemTotal 是 3,170,234,528 kB = 3,023.4 GiB（3.25 TB）。

### 2.2 数据怎么流动

```
prefill GPU 上的 KV 块 ──存 (store)──▶ CPU KV 层（主机内存，1.9 TB）
                       ◀─取 (load)── 新请求前缀命中时搬回来，不用重算 prefill
```

- **调度器侧**（一个进程）：`OffloadingConnector` 的 scheduler 决定哪些块存、哪些块取；`CPUOffloadingManager` 管理 CPU 层里的 chunk，满了按 LRU 淘汰（`cpu/policies/lru.py`）。
- **worker 侧**（每张卡一个进程）：真正做拷贝。拷贝是 DMA，GPU 的拷贝引擎直接读写主机内存（ROCm 上用 `ops.swap_blocks_batch`【代码：`cpu/platforms/rocm.py`】）。
- PP4 时，4 个 prefill worker 各自只持有自己那些层的 KV，所以 CPU 层里每个 chunk 也分成 4 份，每个 worker 管自己那份。

### 2.3 为什么必须"锁页"

DMA 要求主机内存是**锁页（pinned / page-locked）**的：操作系统不能把这些页换出或挪走，GPU 才能按物理地址直接访问。普通的可换页内存只能先拷到一块中转的锁页缓冲再搬，慢很多。所以 CPU KV 层的内存必须是锁页的，而且它很大（1.9 TB），一直存在到进程退出。

### 2.4 vLLM 里 CPU KV 层的三种内存布局【代码】

| 布局 | 什么时候用 | 内存从哪来 | 谁注册 |
|---|---|---|---|
| **私有张量** | 平台不支持共享区域时。**ROCm 现在一律走这条**（`RocmRuntime.capabilities = RuntimeCapabilities(cpu_offload=True)`，没有 `shared_region`）【`cpu/platforms/rocm.py`】 | 每个 worker、每个 KV cache tensor 一个 `torch.zeros(..., pin_memory=True)`【`cpu/endpoints/local.py` 约 214 行】 | 不注册，直接分配锁页内存 |
| **每个 worker 一块区域**（非 replicated） | 平台支持共享区域（CUDA：`shared_region=True`），且不满足 replicated 条件，例如 PP > 1 | 每个 worker 在 `/dev/shm` mmap 一块自己的区域（`engine_id_<rank>`，`private=True`） | 每个 worker 只注册自己那块，**按 1 份计费** |
| **replicated 共享区域** | `use_replicated_offload_layout()` 为真：MLA、整个 TP 组的 KV 完全相同、**PP == 1**、无 PCP/DCP、world_size == TP、mp 后端、本机多于 1 个 worker【`kv_connector/v1/offloading/config.py:91`】 | 同一个 engine 的所有 TP worker 共用一块 `/dev/shm` 区域 | **每个 worker 都要注册整块**（因为每个 worker 都要读写整行） |

另外，`TieringOffloadingSpec` 在 v0.34 前后用过"共享行"布局：一行切成 N 个槽，每个 worker 一个槽，注册规则见 3.3。

**对 recipe 的含义**【代码】：我们是 PP4，不满足 `PP == 1`，所以如果平台支持共享区域，用的是"每个 worker 一块区域"，不是 replicated 共享区域。

---

## 3. 两种拿到锁页内存的办法，以及 ROCm 上的三个坑

### 3.1 两种办法

```
办法 1：直接分配锁页内存                  办法 2：先分配普通内存，再"注册"成锁页
  cudaHostAlloc / hipHostMalloc             mmap(/dev/shm 或匿名) → cudaHostRegister / hipHostRegister
  torch.zeros(..., pin_memory=True)         vLLM：SharedOffloadRegion + pin_mmap_region()
  （torch 的这条路要经过它的缓存分配器）      #59848 / #72527：匿名 mmap + 注册（PLE 表）
```

CUDA 自 #50094（2026-07-29 合入，"Move CPUOffloadingSpec onto SharedOffloadRegion"）起，CPU KV 层用办法 2。ROCm 因为坑 ②，由 #57160（2026-09-18 合入，"Use private pinned tensors for CPU KV offload"）改回了办法 1。

### 3.2 坑 ①：torch 的锁页分配向上取整到 2 的幂（办法 1 经过 torch 时才有）

- 原理：`pin_memory=True` / `.pin_memory()` 走 torch 的 caching host allocator，它把每块内存向上取整到下一个 2 的幂，并缓存起来复用。对用完就还的小缓冲有用；对常驻的大缓冲没有好处，还可能多锁接近一倍，而且锁页内存操作系统收不回来。
- 数据：
  - 【实测，mawong-amd，MI355X，torch 2.14.0+rocm10.1.0】要 3 GiB 锁 4 GiB，要 5 GiB 锁 8 GiB；两个服务各配 800 GiB 的 CPU 层时，节点 Shmem 涨到 1.77 TiB 还在继续上涨。
  - 【实测，yuzhouo7，MI308X ×8，GLM-5.3 FP8 TP8】每个 worker 101 个张量（79 个 MLA 层 + 22 个 indexer cache）：配 120 GiB 实际锁 169 GiB（+41%）；650 GiB 锁 676 GiB（+4%）；700 GiB 算出来要锁 1,308 GiB（+87%），一个 worker 在分配时被杀。取整多少取决于每个张量的大小离 2 的幂有多远。
  - 【实测，总 issue #53042，GB200】`--kv-offloading-size N` 实际占 1.92 × N（vLLM 0.26.0；lobo235 指出 CUDA 自 #50094 起已改用精确注册的区域，这个问题在 ROCm 上因 #57160 又出现了）。
- 解法：
  - 自己调用 `cudaHostAlloc` / `hipHostMalloc`，分配精确大小（#60909 的 `empty_pinned()`）；
  - 或者走办法 2（注册精确大小的内存）；
  - 或者不改代码，设 torch 的分配器参数（见 6.3）。

### 3.3 坑 ②：amdkfd 对注册按进程计费，全节点一个上限（办法 2 才有）

- 原理【#69254 的说明】：ROCm 的内核驱动 amdkfd 把每一次主机内存注册，按**注册它的进程**分别计费，计入一个全节点共享的上限：`内存 − 内存/64 − 1.5 GiB`（1 TiB 的机器约 990 GiB；sysfs `no_system_mem_limit=N` 时生效）。超过上限，注册失败，之后的 GPU 分配也可能跟着失败。内核只在 `pr_debug` 里提示原因。
- 不同布局的计费：
  - replicated 共享区域：N 个 TP worker 各注册整块 → 按 **N 份**计费（#69254 的场景：TP8，120 GiB 区域按 960 GiB 计）。
  - `TieringOffloadingSpec` 的共享行布局：vLLM 的规则是只有每行能省 ≥ 3 MiB（`MIN_HOST_REGISTER_SAVED_BYTES`）时才只注册自己的槽，否则注册整块【代码：`cpu/endpoints/local.py:35`、`:86`】。GLM-5.2 PP4 每行 3,186,688 B、每槽 796,416 B，只省 2.39 MB，于是 4 个 worker 都注册整块 → **4 份**（#69617 的场景）。
  - 每个 worker 一块区域（我们 recipe 在支持共享区域时会用的布局）：每个 worker 只注册自己那块 → **1 份**。
- 我们节点的上限【推算】：3,023.4 GiB − 47.2 GiB − 1.5 GiB ≈ **2,974.6 GiB**。

### 3.4 坑 ③：KFD userptr 会被内核搬动（ROCm 上办法 1 和办法 2 **都有**，以 #72384 的探针为准）

- 原理【#72384 的分析】：在 ROCm 上，hipHostMalloc 分配的内存和 hipHostRegister 注册的内存，在 KFD 看来都是 **userptr**：页并没有真正被钉死，KFD 用 MMU notifier 盯着它们。内核一旦移动其中任何一页、或者把它改成写保护（内存规整、NUMA 平衡、`mprotect` 等），KFD 就**暂停这个进程的所有 GPU 队列**，等整个区域重新校验完才恢复；区域越大，恢复越久。
- 证据：
  - 办法 1【实测，我们，#72384】：对 hipHostMalloc 的内存做 `mprotect` 会让 GPU 队列被暂停，换成 HIP VMM 后不会（`evicted_ms` +0）。DSV4.1-Flash 1P1D 部署中，同节点另一个作业引发大量内存规整，4 个 engine worker 每个先卡 17–19 s、再卡约 40 s；追查到一个 4 GiB 的 hipHostMalloc 缓冲（`RequestState.all_token_ids`，1024 × 1M 个 int32）。
  - 办法 2：注册用户内存按定义就是 userptr。我们之前（v0.34 recipe 阶段）也记录过注册内存在页迁移时被暂停。
  - **有一条相互矛盾的旧记录**：`PATCHES.md` 在 v0.34 阶段写过"U26 用 hipHostAlloc 而不是注册内存，避免了 KFD evict/revalidate（见 `kfd_evict_summary.py`）"，但没有留下两种内存的对比数据。#72384 的 `mprotect` 探针是之后的直接测量，本文以它为准，并在测量 B' 里对 `empty_pinned()` 分配的内存直接复核（第 9 节）。
- 不受影响的：HIP VMM 主机内存（`hipMemCreate` 指定主机 NUMA 节点）是 TTM 页，内存规整不会搬它。CUDA 的 `cudaHostAlloc` / `cudaHostRegister` 是真正锁页，没有这个问题。
- **精确大小分配解决不了坑 ③。**

### 3.5 汇总

| | 坑 ① 取整 | 坑 ② amdkfd 计费 | 坑 ③ 被搬动 |
|---|---|---|---|
| 办法 1，经过 torch（`pin_memory=True`） | **有** | 无 | **有**（ROCm） |
| 办法 1，精确分配（`empty_pinned()`，hipHostMalloc） | 无 | 无 | **有**（ROCm） |
| 办法 2，注册（`hipHostRegister`） | 无 | **有**（按进程计费） | **有**（ROCm） |
| HIP VMM（`hipMemCreate`） | 无 | 【未确认】是否另有系统级上限 | 无 |

---

## 4. 历史时间线

| 日期 | 事件 |
|---|---|
| 07-29 | #50094 合入：CUDA 的 `CPUOffloadingSpec` 改用 `SharedOffloadRegion`（办法 2） |
| 09-18 | #57160 合入：ROCm 改回私有张量（办法 1），避开坑 ②，但坑 ① 回来了 |
| — | 总 issue #53042（yifjiang）："`--kv-offloading-size` 实际占 1.92 倍" |
| 10-09 | #60909（lobo235）提出：`empty_pinned()` 精确分配，覆盖 CPU KV 层和 CPU offload 的权重；同日 lobo235 在 #53042 指出这个问题在 ROCm 上又出现了 |
| 11-03 | #60909 加了 `register=` / `fallback=` 两个可选参数（为 #59848、#59849 的大表） |
| 11-16 | KV reviewer Etelis：#60909 要拆成 KV offload 和权重 offload 两个 PR；KV 这边希望 ROCm 用回共享区域，和 CUDA 走同一条路 |
| 11-22 | #69254（yuzhouo7）提出：ROCm 在注册量放得下时用共享区域，否则退回私有张量 |
| 11-24 | #69617（我们）提出：ROCm 上共享行布局只注册自己的槽 |
| 11-25 | #60909 删掉 CPU KV 层那一半，理由是"#69254 在做，不想给同一问题两个答案"（`eafac2f2`） |
| 11-30 / 12-03 | #69540、#68845 合入（A 组，簿记开销） |
| 12-07 | #72384（我们）提出：ROCm 的 UVA 缓冲改用 HIP VMM（opt-in）；同日 Infera #256（GLM-5.2 recipe）合入 |
| 12-10 | #59848 合入（Qwen4Exp PLE 表精确注册，仅 CUDA） |
| 12-12 | Etelis 对 #60909 给出 CHANGES_REQUESTED；mawong-amd 在 #53042 提出统一分配器 |
| 12-13 | #72527 合入（PLE 表的精确注册扩展到 ROCm） |
| 12-14 | lobo235 改完 #60909；在 #53042 同意做统一分配器，给出两种顺序，cc 了 @llying-001 |
| 12-18 | 我们在 #53042 回复（issuecomment-7836541882），见 8.4 |

---

## 5. 相关 PR 逐个说明

### A 组：CPU 层的簿记开销（和内存分配无关）

#### #69540（dorado269）：LRU 淘汰不再整堆重建 —— **已合入 11-30**
- 问题：`LRUCachePolicy` 用"懒删除的最小堆"，隔一段时间要对所有可淘汰 chunk 重建一次堆（`_maybe_compact_heap` 和 `_update_heap` 里的整体 `heapify`）。chunk 多了（百万量级），每次重建让调度线程卡 0.5–2 s。
- 改法：换成不需要整体重建的有序索引，淘汰顺序和原来完全一样（用差分测试对比过）。
- 数据【实测，作者】：200 万 chunk 的回放里，`on_request_finished` 最长耗时 3.008 s → 0.289 s（10.4 倍），`complete_load` 最长 3.077 s → 0.109 s；策略总 CPU 时间 −35.8%。
- recipe：在 de7cf7f8 上 cherry-pick（`69540-cpu-lru-no-heap-compaction.diff`），换到包含它的镜像后可以去掉。

#### #68845（Alex-ai-future）：统计命中来源时合并相邻区间 —— **已合入 12-03**
- 问题：请求准入时，调度器要统计命中的 token 分别来自哪一层（`CacheHitSource`，用于命中统计）。原来每个 chunk 都生成一对区间端点，再对所有端点做一遍扫描，chunk 越多 Python 工作越多。
- 改法：扫描前先把相邻且来自同一层的区间合并，只生成一对端点；重叠的区间仍走原来的扫描。**加载本身不变**（加载任务本来就是每个请求一个）。详见 `PR-EXPLAINER.zh-CN.md` §7.6。
- 数据【实测，作者】：4 个 16,384 token 的命中，调度准入中位数 22.81 → 15.19 ms（−33.4%）；一个 140,000 token 的命中，25.41 → 16.16 ms（−36.4%）。
- recipe：同上，cherry-pick，换镜像后可去掉。

### B 组：主机内存怎么分配、怎么锁页

#### #60909（lobo235）：锁页主机缓冲按精确大小分配 —— open，CHANGES_REQUESTED，可合并

**现在的实现**（head `258fbcf674`）：
- `vllm/utils/host_memory.py` 新增 `empty_pinned(size, dtype, *, stride=None)`：
  1. 按 shape / stride 算出实际字节数；
  2. 平台不支持锁页 → 返回普通内存；不是 CUDA/ROCm 或 0 字节 → 退回 torch 的锁页（仍会取整）；
  3. 否则 `_alloc(nbytes)`：用 `host_memory.py` 里缓存的 runtime 句柄（`_cudart()`，#70550）调用 `cudaHostAlloc` / `hipHostMalloc(nbytes, Portable | Mapped)`，正好 nbytes；把指针包成 torch tensor（`frombuffer` → `view` → `as_strided`）；用 `weakref.finalize` 在最后一个引用消失时调用 `cudaFreeHost`；
  4. 分配失败直接报 `RuntimeError`，不退回 torch（退回去会要接近 2 倍）；尺寸为负或超过 size_t 先报 `ValueError`（否则 ctypes 会悄悄截断）。
  - 限制：有异步拷贝在读写时、CUDA graph 捕获期间都不能释放（`cudaFreeHost` 会同步）。
- 调用点（只有 CPU offload 的权重）：
  - `offloader/prefetch.py`：prefetch offloader 在 CPU 上的那份权重；
  - `model_loader/utils.py` 的 `device_loading_context`：权重搬上 GPU 处理完后放回 CPU 的那份（长期留着的是这份），按 `empty_like` 的紧凑布局分配，带 padding 的权重放回来也是紧凑的。
- 数据【实测，作者，CUDA】：加载时锁页峰值 1.63 → 1.30 GiB，常驻 840 → 672 MiB，输出一致。

**改动历程，每次对应哪条意见**：

| 时间 | 谁 | 意见 | 改动 |
|---|---|---|---|
| 10-09 | — | 首版：helper 在 `utils/pinned_memory.py`，覆盖 CPU KV 层 + 权重 | — |
| 10-14 / 10-23 | gitbisector（#59848、#59849 作者） | ① 大表注册失败时会退回 `pin_memory=True`，失败行为要统一；② Engram 表在 GB10 上用注册内存查表更快（41.4 ms 对 22.7 ms），需要"注册"选项 | 11-03 加 `register=True`、`fallback=True`，默认关 |
| 11-16 | Etelis | 拆成 KV offload 和权重 offload 两个 PR；KV 希望 ROCm 用回共享区域 | 11-25 删掉 KV 那一半（`eafac2f2`），交给 #69254 |
| 12-12 | Etelis（CHANGES_REQUESTED） | ① 描述只讲当前范围、去掉 `Fixes #53042`（私有 KV 层包括 #69254 的退回路径仍受影响）；② 调用方都不用 `register`/`fallback`，#70550 已在 `host_memory.py` 提供相关功能；③ 重跑 prefetch 验证并给出加载时峰值 | 12-14 全部照改 |
| 12-12 行内 | Etelis | ④ 按源 tensor 的 stride 分配会把 ROCm padding 的空隙带过去，要保持 `empty_like` 布局并加 padding 测试；⑤ 测试改用 `active_bytes.current`；⑥ 每次分配新建 `CudaRTLibrary` 会扫 `/proc/self/maps`，要缓存；⑦ 若保留注册退回，报错前先释放 | 12-14：④ 加 `test_a_padded_param_comes_back_to_the_cpu_dense`；⑤⑥ 照改；⑦ 退回路径已删，不存在 |
| 12-14 | 作者自己 | 尺寸检查；`cudaFreeHost` 失败打 warning；`test_device_loading_context.py` 也放到 B200 CI | — |

- 现状：Etelis 还没在 12-14 之后重新 review；等待 review 的还有 ApostaC、orozery、khluu、Harry-Chen（后两位因为改了 `.buildkite`）。
- 和 recipe 的关系：**直接无关**（recipe 不开权重 offload），**间接有关**（`empty_pinned()` 是修私有 KV 层要用的工具；统一分配器从它演化而来）。

#### #69254（yuzhouo7）：ROCm 上按 amdkfd 上限决定是否用共享区域 —— open，有冲突，REVIEW_REQUIRED（12-17 有更新）
- 实现：
  - `DeviceRuntime.host_registration_budget()` 钩子（默认无上限）；`RocmRuntime` 按 amdkfd 上限减去每个本地 worker 10 GiB 的余量算出预算，并开始声明 `shared_region`；
  - `CPUOffloadingSpec` 比较"本机所有 DP engine 的注册量上界"和预算，放得下就用共享区域，放不下退回 #57160 的私有张量，并打 warning 给出放得下的最大 `cpu_bytes_to_use`；
  - `registers_worker_slots(row_stride, slot, page)` 同时用于 `pin_mmap_region()` 和预算估算；
  - `TieringOffloadingSpec` 放不下直接报错；文档加了 "ROCm Host Memory Limit" 一节。
- 数据【实测，作者，MI308X ×8，GLM-5.3 FP8 TP8】：110 GiB 走共享区域，8/8 注册成功，比 main 能放下的最大配置（650 GiB 私有）多存 1.35 倍 token，主机内存 120.6 GiB 对 686.6 GiB；120 GiB 退回私有并告警；去掉 10 GiB 余量时，120 GiB 会有一个 worker 在 64 GiB 处注册失败。
- 对 recipe 的影响【推算】：我们 PP4 → 每个 worker 一块区域 → 总注册量约 1,769.5 GiB + 4 × 10 GiB = 1,809.5 GiB，低于约 2,974.6 GiB 的上限 → **会改走注册区域**：没有取整，坑 ③ 仍在，每个 worker 启动时要注册自己约 440 GiB。【未确认】同节点的 decode engine 也占用一部分 amdkfd 上限，#69254 按单个 engine 估算时不会算进去。

#### #69617（我们，llying-001）：ROCm 上共享行只注册自己的槽 —— open，有冲突，没有 review，**已搁置**
- 改法：`pin_mmap_region()` 里，ROCm 上只要每行能省一页就只注册自己的槽，其他平台仍是 3 MiB。7 行代码 + 27 行测试。
- 数据【实测，我们，MI355X，1 TB 区域，GLM-5.2 PP4 共享行布局】：原规则 4 个 worker 只成功 2 个（另两个在 687.18 GB 处失败），每个 608–616 s；新规则 4/4，每个 313,805 次调用、38.5–41.2 s。线上遇到过：`TieringOffloadingSpec` PP4、1.25 TB 区域，rank 0 和 rank 2 分别在 549.74 GB 和 755.90 GB 处失败。
- 评价：它消掉了共享行布局下的 N 份重复注册，但规则本质还是按平台写死的阈值，不检查真正的上限；对 replicated 布局无效；行越小调用越多；不管坑 ③。main 上 ROCm 不走共享区域，`pin_mmap_region` 已从 `gpu_worker.py` 移到 `cpu/endpoints/local.py`，所以有冲突。
- **和 recipe 无关**：recipe 用 `CPUOffloadingSpec` + PP4，是每个 worker 一块区域，不是共享行。
- 搁置原因：ROCm 上 KV 层长期该用什么内存还没定（见 8.3）；在 #53042 里已说明搁置。

#### #52296（Oxygen56）：同一区域的各 worker 对注册成败保持一致 —— draft
- 一个 worker 注册失败时，让同一区域的所有 worker 一致地不锁页，而不是一部分锁了一部分没锁。和 #69617、#69254 互补，不在 recipe 里。

#### #72384（我们）：ROCm 的 UVA 缓冲改用 HIP VMM —— draft，12-07 提出
- 问题：`UvaBuffer` 在 ROCm 上用 hipHostMalloc，是 userptr（坑 ③）；最大的是 `RequestState.all_token_ids`（`max_num_reqs × max_model_len` 个 int32）。
- 改法：Engram 表已有的 HIP VMM 主机内存函数移到 `vllm/platforms/rocm_host_memory.py`，新增 `alloc_uva_tensors`；`UvaBuffer` 新参数 `allow_hip_vmm`，`StagedWriteTensor(uva_instead_of_gpu=True)` 传 True；`VLLM_ROCM_UVA_HIP_VMM` 打开时优先用 HIP VMM，失败或小于 1 MiB 时仍用锁页；默认关闭。
- 数据【实测，我们，DSV4.1-Flash】：开启后每个 worker 的 userptr 内存从 4.4 GB 降到 12–146 MB；`mprotect` 不再导致队列暂停；吞吐不变（16k/32：−0.2%，在漂移范围内）。
- 使用情况：DSV4.1 的上游重建 kit 在 `vllm-prs.txt` 第 17 行 cherry-pick 了它，但【未确认】kit 脚本里没找到 `VLLM_ROCM_UVA_HIP_VMM=1`，可能只带了代码没打开；GLM-5.2 recipe（Infera #256，11 个补丁）**没有用**：#72384 和 Infera #256 合入是同一天；GLM 的 `--max-num-seqs 64` 使这个缓冲小一到两个数量级；GLM 上更大的 userptr 内存是 CPU KV 层，#72384 不管它。
- 后续：按 12-18 的承诺，改成统一分配器的 ROCm 实现（见 8）。

#### #72527（tanpinsiang）：Qwen4Exp 的 PLE 表在 ROCm 上也按精确大小注册 —— **已合入 12-13**
- 背景：#59848（gitbisector，12-10 合入）为 CPU 上的 PLE 表写了"匿名 mmap 精确大小 + `cudaHostRegister`，失败退回 `pin_memory=True`"，但被 `is_cuda()` 挡在 ROCm 之外。
- 改法：+3 / −4 行，`ngram_embedding.py` 里 `is_cuda()` 改成 `is_cuda_alike()`，测试也放开到 ROCm。
- 数据【实测，作者，2 × R9700】：MXFP4 从启动 OOM 变成能启动；FP8 多 13 GiB 空闲；注册 19 GiB 用 4.9 s，原来锁 32 GiB 用 14.4 s。
- 备注：早期版本用过 DeepSeek V4.1 的大页函数（mawong-amd 提到的 `EngramConfig.use_thp` 指的是那一版），最终合入的去掉了大页。它是"私有注册"（一个进程注册自己的表），没有按进程重复计费的问题，但坑 ③ 仍在。

#### 其他相关
- #59849（gitbisector，open）：DSv4.1 Engram 表按精确大小注册；GB10 上注册内存查表更快。
- #70550（已合入 12-09）：注册 / 取消注册失败后清掉 CUDA/HIP 的错误状态；`host_memory.py` 里缓存的 runtime 就在这里。
- #72037（已合入 12-05）：sleep mode 的 CPU 备份改用 `cudaHostAlloc`。
- 总 issue #53042：讨论汇集地，见第 8 节。
- roadmap：vLLM 2026 Q4 roadmap（#61024）SIG AMD 有一条 "Improve multi-tier KV offloading across GPU, host memory, SSD, and distributed storage"；KV Offloading Roadmap（#33689，orozery）有一条"把硬件相关部分（`swap_blocks_batch`、tensor allocation/pinning）抽象出来"。统一分配器本身不在 roadmap 上。

---

## 6. recipe 现在怎么处理

### 6.1 基线和补丁
- 镜像：nightly de7cf7f8 + 11 个 vLLM 补丁（`deploy/docker/patches/vllm_glm52/series.txt`）。CPU KV 层相关的有三个：
  - `69540-cpu-lru-no-heap-compaction.diff`、`68845-coalesce-adjacent-hit-ranges.diff`（A 组，已合入上游）；
  - `60909-exact-size-pinned-host-buffers.diff` = llying-001/vllm#14（`1a173830`）= #60909 在 `15b5108c4` 时的版本。它包含 `utils/pinned_memory.py`（当时还带 `register`/`fallback` 参数）、权重 offload 的两处调用，以及 CPU KV 层的修改：

    ```python
    # vllm/v1/kv_offload/cpu/gpu_worker.py（de7cf7f8 上约 880 行）
    shape = (num_cpu_chunks, cpu_page_size_bytes)
    if pin_memory:
        cpu_tensor = empty_pinned(shape, torch.int8).zero_()
    else:
        cpu_tensor = torch.zeros(shape, dtype=torch.int8, device="cpu")
    ```
- 在 de7cf7f8 上 ROCm 不走共享区域，所以 recipe 用的是"私有张量 + 精确分配"：坑 ① 解决，坑 ② 不涉及，坑 ③ 仍在。

### 6.2 为什么不用 #69254（更正后的理由）
1. recipe 基线上 ROCm 本来就不走共享区域，精确分配是改动最小的方案，在 v0.34 recipe 里作为 U26 验证过；
2. PP4 走共享区域（当时的 `TieringOffloadingSpec` 共享行布局）实际撞到过注册失败（#69617 的数据）；
3. ~~"注册内存在页迁移时被 KFD 撤销，所以选 hipHostMalloc"~~：按 #72384 的探针，这条理由不成立，两种内存都是 userptr（3.4；待测量 B' 复核）。
4. 两条路不要在同一层混用。

### 6.3 不改代码的替代方案（待验证）
- `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:1024`：大于 1 GiB 的锁页块按精确大小分配。【实测，mawong-amd，MI355X，torch 2.14】两个 800 GiB 的 CPU 层，节点 Shmem 稳定在 1,632 GiB，正好是配置值。
- 注意：
  - torch 2.13 上单独设它有 bug（pytorch/pytorch#192722：较小的缓存块会被分给较大的请求，造成主机堆越界），2.13 要改用 `pinned_max_cached_size_mb:1024`；lobo235 的生产环境两个一起设。
  - torch 只读 `PYTORCH_ALLOC_CONF` / `PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_HIP_ALLOC_CONF` 中第一个被设置的，要加到已有的配置里。
  - 作用于整个进程。
  - 【未确认】recipe 镜像的 torch 版本；没有在 prefill 上实测。

### 6.4 recipe 的已知风险
- 坑 ③：1.9 TB 的 CPU 层是 hipHostMalloc 内存（每个 prefill worker 约 1/4），内存规整时可能导致 prefill worker 的 GPU 队列被暂停。【未确认】GLM-5.2 上是否发生过（测量 B），以及 hipHostMalloc 内存是否真的会被暂停（测量 B'）。

---

## 7. 依赖关系

```
                         总 issue #53042（CPU 层实际占用 > 配置）
                                      │
        ┌─────────────────────────────┼──────────────────────────────┐
   坑 ① 取整                        坑 ② amdkfd 计费               坑 ③ userptr 被搬动
        │                             │                               │
  #60909 empty_pinned()         #69254 按预算选共享区域          #72384 HIP VMM（UVA 缓冲）
  （现在只管权重）               ├─ 放得下：注册区域              （我们，draft）
        │                        └─ 放不下：退回私有张量 ── 仍取整     │
        │                       #69617 只注册自己的槽（共享行）         │
        │                       （我们，搁置）                         │
        │                       #52296 注册成败一致（draft）           │
        │                                                             │
        └────────────── 统一分配器 alloc_host_buffer() ──────────────────┘
                        （mawong-amd 提议，lobo235 认领）
                        CUDA：cudaHostAlloc（= empty_pinned）
                        ROCm：HIP VMM（= #72384 的函数）
                        兜底：大页 + 注册
                                      │
                  私有 KV 层改为调用它（1 行，跟进 PR）
                                      │
                     recipe 可以去掉 60909-exact-size 补丁

  其他调用点：#59848 / #72527（PLE 表，已合入，注册）、#59849（Engram 表，open，注册）、#72037（sleep mode，已合入）
  A 组（与内存无关）：#69540、#68845（已合入）
```

---

## 8. 后续设计

### 8.1 统一分配器（mawong-amd，12-12，#53042）
- 动机：这个问题正在被"一个调用点一个 PR"地分别修（#60909、#69254、#72384、#72527），而且底下其实是两个问题：① 取整（所有平台）；② ROCm 的 userptr 被搬动。精确大小的 hipHostMalloc 只解决 ①。
- 提议：`alloc_host_buffer(nbytes, *, numa_node=None, gpu_mapped=False)`，所有大块常驻主机缓冲都用它，保证精确大小和不会被搬动，可选 NUMA 位置和 GPU 映射；按平台选实现：CUDA 用 `cudaHostAlloc`，ROCm 用 HIP VMM 主机内存，兜底用大页 + 注册。小的临时缓冲继续用 torch 的分配器。
- 他请各位作者先统一方向，再提按调用点修的 PR。

### 8.2 lobo235 的认领（12-14）
同意做，两种顺序：
1. 先合入现在的 #60909，再把 `empty_pinned()` 扩展成 `alloc_host_buffer()`，加上按平台的实现，并把其他调用点迁过去；
2. 现在就把 #60909 改造成 `alloc_host_buffer()`，ROCm 先用 hipHostMalloc，等 #72384 的 HIP VMM 实现合入后切换。

他问 Etelis 和 mawong-amd 选哪种，cc 了 llying-001、tanpinsiang、yuzhouo7。截至 12-18 没有人回复。

### 8.3 ROCm 上 KV 层长期放在哪（待讨论）
- #69254 合入后，放得下的配置（按推算包括我们的）会走注册区域：没有取整，但坑 ③ 仍在，统一分配器的 HIP VMM 也用不上（它只作用于分配出来的内存）。
- 两个能同时解决取整和坑 ③ 的方向：
  - 每个 worker 一块的区域改由 `alloc_host_buffer()` 提供（即私有、按 rank 分片，延续 #57160 的设计）；
  - replicated 共享区域改用 HIP VMM 内存，通过 dmabuf 文件描述符在 worker 之间共享（DP 共享的 Engram 表已经这样做）。
- 这需要 KV 维护者（Etelis、orozery）和 #69254 作者决定。

### 8.4 我们 12-18 在 #53042 的回复（issuecomment-7836541882）
1. 支持第 1 种顺序；
2. 我们把 #72384 改成 ROCm 实现，并先在 MI355X 上测 HIP VMM 在 KV 层量级（每个 rank 几百 GiB）下的分配耗时、2 MiB 粒度的开销、`swap_blocks_batch` 带宽、是否有系统级上限；
3. 说明 recipe 的场景；#60909 合入后，私有 KV 层那 1 行（`cpu/endpoints/local.py` 里改用 `empty_pinned()`）由我们提跟进 PR，或由 lobo235 在迁移时带上；
4. 向 Etelis、yuzhouo7 提出 8.3 的问题；说明 #69617 搁置。

---

## 9. 行动计划与待办

| 项 | 内容 | 前置条件 | 状态 |
|---|---|---|---|
| 测量 A | 确认 recipe 镜像的 torch 版本；在 crusoe 上按 recipe 的张量尺寸分配，验证 `pinned_max_round_threshold_mb:1024` 下 Shmem 等于配置值（不起模型）。通过的话，recipe 可以用环境变量替代补丁 | 无 | 未开始 |
| 测量 B | 跑一轮 AgentX，读取各 prefill worker 的 KFD 队列暂停时间，判断坑 ③ 在 GLM-5.2 上是否实际发生。计数在 `/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms`（累计毫秒）；现成工具：`dsv41-opt-20261129/w/scripts/host_telemetry.sh` 采样，`kfd_evict_summary.py` 汇总（DSV4.1 用过的验收线：暂停总时长低于计分窗口的 1%，且没有单次超过 5 s） | 需要节点 | 未开始 |
| 测量 B' | 用 #72384 的 `mprotect` 探针，直接测 `empty_pinned()`（hipHostMalloc）分配的内存会不会导致队列暂停，解决 3.4 里的矛盾记录。几分钟、单卡 | 无 | 未开始 |
| 测量 C（已承诺） | HIP VMM 在 KV 层量级下的表现（见 8.4 第 2 点） | 无，单 rank 可测 | 未开始 |
| 上游 ① | 等 #53042 的回复，定下顺序和接口 | — | 等回复 |
| 上游 ② | #60909 合入后，提私有 KV 层的 1 行跟进 PR（`empty_pinned()`），附 ROCm 上改前改后的 Shmem 对比 | #60909 合入；数据来自测量 A 的工具 | 未开始 |
| 上游 ③ | #72384 改成分配器的 ROCm 实现 | 接口定下 | 未开始 |
| 上游 ④ | 分配器合入后，私有 KV 层改为调用 `alloc_host_buffer()`；recipe 去掉补丁 | ③ | — |
| 观察 | #53042、#60909（Etelis 重新 review）、#69254 的回复；#69254 若合入，recipe 换镜像时会自动改走注册区域，要重新验证 | — | 持续 |

---

## 10. 本会话中更正过的说法

1. "不用 #69254 是因为注册内存会被 KFD 撤销" → 不能作为区分理由：按 #72384 的探针，hipHostMalloc 同样是 userptr（3.4、6.2；待测量 B' 复核）。
2. "#69254 对我们的配置会退回私有缓冲，因为 PP4 每个 worker 注册整块、按 4 份计费" → 错。PP > 1 时是每个 worker 一块区域，按 1 份计费；按推算我们放得下，会改走注册区域（5 中 #69254 一节）。"4 份"是 `TieringOffloadingSpec` 共享行布局的情况（#69617）。
3. "#69617 的规则对我们的 recipe 有意义" → 无关（同上）。
4. 节点内存曾写成 3.02 TB、CPU 层写成 1.77 TiB → 应为 3,023.4 GiB（3.25 TB）、1,769.5 GiB（1.73 TiB）。
5. "recipe 用的是 #60909 的第一个提交" → 准确地说是 llying-001/vllm#14（`1a173830`），即 #60909 在 `15b5108c4` 时的版本，当时已经带 `register`/`fallback` 参数和 CPU KV 层的修改。
6. "#72527 用了大页 + 注册" → 那是早期版本；合入的版本只是把 #59848 的"精确大小注册"放开到 ROCm。
7. "坑 ③ 只有办法 2 才有" → 按 #72384 的探针，办法 1 和办法 2 都有；`PATCHES.md` 有相反的旧记录，待测量 B' 复核。

---

## 11. 未确认事项

- recipe 镜像（de7cf7f8 nightly）的 torch 版本。
- hipHostMalloc（`empty_pinned()`）分配的内存在 recipe 镜像上是否会因内存规整导致队列暂停：#72384 的探针说会，`PATCHES.md` 的旧记录说不会（测量 B'）。
- HIP VMM 主机内存在 ROCm 上是否另有系统级上限，以及在几百 GiB 到 TB 量级上的分配耗时和拷贝带宽。
- #69254 合入后，同节点 decode engine 对 amdkfd 上限的占用是否会让我们的估算失准。
- DSV4.1 的部署是否真的设置了 `VLLM_ROCM_UVA_HIP_VMM=1`。

---

## 附录：关键代码位置（vLLM main，2026-12-18）

| 内容 | 位置 |
|---|---|
| 默认 spec 是 `CPUOffloadingSpec` | `vllm/v1/kv_offload/factory.py:32` |
| replicated 布局的条件（含 PP == 1） | `vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py:91` |
| 是否用共享区域、按 rank 建区域 | `vllm/v1/kv_offload/cpu/spec.py`（`_uses_shared_region`、`create_worker`） |
| 私有张量分配、`pin_mmap_region`、3 MiB 规则 | `vllm/v1/kv_offload/cpu/endpoints/local.py`（约 214 行、55 行、35 / 86 行） |
| ROCm / CUDA 的能力声明 | `vllm/v1/kv_offload/cpu/platforms/rocm.py`、`cuda.py:171` |
| `empty_pinned()`（#60909） | `vllm/utils/host_memory.py`（PR 中） |
| HIP VMM 主机内存函数（#72384） | `vllm/platforms/rocm_host_memory.py`（PR 中） |
