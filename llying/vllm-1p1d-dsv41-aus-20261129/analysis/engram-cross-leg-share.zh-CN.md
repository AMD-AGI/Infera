# P/D 两腿共享一份 Engram host 表：可行性分析（只读调研）

日期：2026-12-06。范围：vLLM 9c1d45c2 源码（`/perf_apps/liyingli/bench_agentx/vllm-src-9c1d45c2`）、部署 kit
（`kit/examples/vllm_1p1d_dsv41_flash`）、`w/instr`、日志 `w/logs/g03-a05-base-c1152`（UMBP 800 GB 基线）和
`w/logs/g05-a07-umbp1100-c1152`（UMBP 1,100 GB）。本文没有在 GPU 上跑任何东西，所有数字都取自上述日志。凡是由
telemetry 反推、还没有被实验直接证实的结论，都标注为「推断」。

## 0. 结论速览

* **可行，但没有配置开关可以直接打开，需要一个 env 门控的 instr 模块（约 300 行 Python）。** P 和 D 的两张表逐字节相同，
  运行时只读；两腿在同一个容器里（`--ipc=host`），HIP VMM 的 dmabuf FD 可以经 unix socket（SCM_RIGHTS）跨引擎传递。
  现在的 DP 内共享走的正是这条路，只是 rendezvous 局限在单个引擎的 DP group 内。
* **节省量：host 物理内存 202.76 GB（188.83 GiB）。** 更关键的是，「首卡」card1（0000:75:00.0，P 的一张卡）的 GTT
  也会少 188.83 GiB：telemetry 显示 **D 的两张表在创建时记到 card1 的 GTT**，而不是记到 D 自己的卡上（见 §3.2）。
  g05 里顶到 1,511 GiB 上限的正是 card1（1,414 GiB）。
* **UMBP 可以加多少：** 保持 g03 的压力（card1 约 1,134 GiB）时，UMBP 可从 800 GB 提到约 **1,000 GB**；
  保持 g05 的压力（card1 1,414 GiB）时可提到约 1,300 GB。不过 g05 的压力本身已经出问题了，所以建议 A/B 用 1,000 GB。
* **主要风险：** (1) 表只能放在一个 NUMA 节点上，另一腿要跨 socket 做随机 264 B 读，D 的 ITL 或 P 的 Engram lookup 会变慢，
  必须实测；(2) 启动顺序：现在两腿并发启动（up.sh:53-60），attach 的一方要等创建方加载完权重；
  (3) 这条 amdgpu 驱动上跨进程 VMM import 是否泄漏（ROCm/rocm-systems#13573，vLLM 因此默认关掉 HIP VMM）。
  本节点日志里 D 进程退出后 GTT 立即归还（§4.3），目前看没有泄漏；(4) 现在还分不清瓶颈是 card1 的
  per-device GTT 还是全局 TTM 页数。§5.1 给了一个零代码的诊断臂，可以把两者分开。

---

## 1. 两腿的表内容是否相同？运行时是否只读？

### 1.1 相同

| 项 | P（prefill.log） | D（decode.log） | 证据 |
|---|---|---|---|
| 模型 | `/perf_apps/data/models/DeepSeek-V4.1-Flash` | 同 | 两个 `.cmd` / `non-default args` 行 |
| engram 配置 | `{"cpu_offload":true}` → 解析为 `dp_shared_memory=True` | 同 | `Resolved Engram configuration` 两份日志；kit `engine/leg.sh:72`（两腿共用的 recipe） |
| 并行 | TP1 × DP2 | TP1 × DP2 | `--tensor-parallel-size 1 --data-parallel-size 2` |
| 表 1 | 384006168 rows × 256，94.42 GiB | 同 | `engram.py:1161` 日志行 |
| 表 2 | 384016682 rows × 256，94.42 GiB | 同 | 同上 |
| token map | 129280 → 99092 ids，layers (1, 14) | 同 | `engram.py:418` 日志行 |
| HIP VMM | `VLLM_ROCM_ENGRAM_HIP_VMM=1` | 同 | `prefill.cmd` / `decode.cmd` |

切片规则：`dp_shared_memory` 打开时，`ParallelEngramEmbedding.__init__` 把有效 `dp_size` 置为 1
（`vllm/models/deepseek_v41/common/engram.py:1075-1085`）。分片数因此等于 `tp_size=1`（`_get_shard_info`，`:1179-1182`），
每张表都是完整的 `[0, vocab_end)`，与腿、与 DP rank 都无关。

行格式：fp8 行 256 B 加 ue8m0 scale 8 B，共 264 B/行（`DPSharedEngramStorage.__init__`，`common/engram.py:851-862`）。
384006168×264 = 101,377,628,352 B，384016682×264 = 101,380,404,048 B，合计 202,758,032,400 B = **188.83 GiB**
（日志里每张 94.42 GiB，与此一致）。

两腿的引擎参数差异（spec 的 rejection method、prefix cache、max-num-seqs、cudagraph mode、kv-transfer）都不进入 Engram 表的布局。

### 1.2 只读

* 写入只发生在加载阶段，而且只由 group rank 0 写：`DPSharedEngramStorage.load_weight` → `_engram_head_shard_weight_loader`
  → `param.data.copy_(shard)`，写完一次 barrier（`common/engram.py:956-963`、`:501-513`）。
* 运行时 lookup 只读：`lookup()` 取 `_storage()` 视图（`:1309-1322`），交给 `_engram_lookup_kernel`
  （`:536-677`）。kernel 对 `weight`/`scales` 只做 `tl.load`，`tl.store` 只写 `out`（staging buffer）。
* `get_views` 会拒绝参数存储被替换（`:965-973`）。ROCm 子类 `RocmEngram`（`amd/engram.py:180-281`）只改 wkv/gate，
  不碰表。没有任何 instr 模块写 Engram 表：`uva_vmm.py`、`offload_vmm3.py`、`umbp_vmm_pool.c` 只是复用
  `engram_host_table` 的分配函数。

结论：内容逐字节相同，运行时只读，满足共享的前提。

---

## 2. 现在的共享范围由什么决定？能否让 D 挂到 P 的表上？

### 2.1 现状：没有名字 key，范围就是「本引擎的 Engram DP group」

* 配置：`EngramConfig.dp_shared_memory` 的文档写明「Share CPU-offloaded embedding weights between co-located
  DP replicas」（`vllm/config/engram.py:56-64`）。`resolve_dp_shared_memory` 在 `cpu_offload and DP>1` 时默认打开（`:130-146`）。
  没有任何跨引擎的选项。`peer_group_size/peer_group_store`（`:72-82`）虽然是跨引擎的，但要求 CUDA、`cpu_offload=False`、
  表放在 HBM（`:96-97`、`:165-177`），这里用不上。不过它的 FileStore rendezvous（`common/engram.py:739-792`）
  可以作为参考写法。
* group：`parallel_state.py:2257-2306` 构造 node-local 的 `_ENGRAM_DP`；DP 规模等于整个 DP 时直接复用 `_DP`（`:2396-2398`）。
  这是引擎内部的 torch.distributed group，用引擎自己的 DP master port（leg.sh 里 P 和 D 的端口不同）。
* 分配与交换（`vllm/models/deepseek_v41/amd/ops/engram_host_table.py`）：
  * `share_host_table`（`:361-421`）：group rank 0 调 `_create_table`（`:217-233`），按 2 GiB 一块
    `hipMemCreate(PINNED, POSIX_FD, HOST_NUMA=本 GPU 的 NUMA 节点)`，每块 `hipMemExportToShareableHandle` 出一个 FD。
  * rank 0 在 `tempfile.mkdtemp(prefix="vllm_engram_", dir="/dev/shm")` 下 bind 一个 unix socket（`:382-387`），
    通过 `group.broadcast_object` 把 `(padded_bytes, socket_path)` 告诉组员（`:390`）。组员 connect 后用 `socket.recv_fds`
    收 FD（`:236-250`），rank 0 逐连接 `send_fds`（`:394-399`）。
  * 每个进程 `_map_table`（`:267-358`）：组员先 `hipMemImportFromShareableHandle`，然后 `hipMemAddressReserve`、`hipMemMap`、
    `hipMemSetAccess`（只授权本进程当前设备，`:313-314`）。CPU 侧直接对 dmabuf FD 做 `mmap(MAP_SHARED|MAP_FIXED)`（`:316-332`）。
  * 结束时关闭全部 FD、释放 handle、删除 socket 目录（`:406-412`）。**之后表的生命期完全由各进程的映射引用维持**，
    dmabuf 引用计数归零时才释放。不存在持久的名字，也不存在「谁先启动谁创建」的逻辑。
* 选择共享还是私有：AMD 模型在构造时调 `can_share_engram_tables`（`amd/model.py:678-686` → `common/engram.py:976-997`）。
  rank 0 检查 /dev/shm 是否容得下整表（作为 fallback 的容量），然后 `ParallelEngramEmbedding._allocate_weights`
  建 `DPSharedEngramStorage`，并把 weight_loader 换成 `storage.load_weight`（`:1231-1242`）。

所以 key 不是 leg 也不是 pid，而是一次性的 rendezvous：本引擎的 DP group 加上一个临时 socket 目录。
**纯配置做不到跨腿**，P 和 D 是两个互不知道对方的 torch.distributed 世界。

### 2.2 跨腿所需的条件都已具备

* 同一容器、同一 IPC 命名空间：两腿都是 `docker exec` 进同一个 `$CTR`（`leg.sh:175`）；容器以
  `--network=host --ipc=host --shm-size=64G` 启动（`common.sh:52`）。/dev/shm 是宿主的，同一路径下的 unix socket 两腿都能访问；
  SCM_RIGHTS 传 FD 不需要 ptrace 权限。
* FD 与设备无关：D 进程的 `HIP_VISIBLE_DEVICES=4,5`，P 是 `0,1`（`leg.sh:161`，`cluster/cluster.gem.sh:33-34`）。
  导入的 POSIX FD 是 host 内存的 dmabuf，`_map_table` 把它映射到导入方当前设备上即可。现在 DP1 导入 DP0 的表走的也是这条路。
* `_map_table` 已经支持「只有 FD、没有 handle」的导入方（`if not handles:` 分支，`:294-303`）。attach 端拿到 FD 以后，
  后面的流程和现在的 DP peer 完全一样。

### 2.3 最小改动方案：env 门控的 instr 模块 `w/instr/engram_xleg.py`（加 `.pth`，写法同 `uva_vmm.py`）

开关：`VPD_ENGRAM_XLEG=auto|off`、`VPD_ENGRAM_XLEG_DIR=/dev/shm/vpd_engram_xleg/<run>`、`VPD_ENGRAM_XLEG_WAIT_S`、
`VPD_ENGRAM_XLEG_NUMA=0|1|interleave`。通过 P_ENV_X/D_ENV_X 注入（`leg.sh:34-42`、`:154`），不改现有脚本。

1. **patch `engram_host_table.share_host_table`**。每个进程按调用顺序给表编号 k（0、1，构造顺序是确定的：layers 1、14）。
   只有本引擎 group rank 0 参与跨腿逻辑：
   * 对 `DIR/t{k}.lock` 加 `flock`。**拿到锁的一方是创建者**：调原来的 `_create_table`（可选：按 `VPD_ENGRAM_XLEG_NUMA`
     固定或交错 NUMA 节点，见 §4.1），对每个 FD 做 `os.dup` 并在进程生命期内保留（每表约 95 个 FD，nofile 已经是 1M），
     起一个 daemon 线程监听 `DIR/t{k}.sock`。**权重加载完成（ready）之后才应答**，应答内容为头部
     `(padded_bytes, num_bytes, n_chunks, model_path, layout 摘要, 代次 id)` 加全部 FD。
   * 没拿到锁的一方等锁（超时 `VPD_ENGRAM_XLEG_WAIT_S`，比如 1,800 s），然后 connect `t{k}.sock` 收头部和 FD，
     校验 `num_bytes` 和 model。之后像现在的 rank 0 一样，把 FD 分发给自己的 DP peer（沿用原有的 per-engine socket），
     再走 `_map_table`。attach 端同样 dup 并保留 FD、也起 server，这样创建者重启时可以反过来挂到它这份上（见 §4.3）。
   * 超时、或 socket 存在但连不上（stale）：清理后自己创建（退化为现在的行为），打一条醒目的 WARNING。
     arm 检查要求出现 `[engram_xleg] attached table k` 或 `created+serving table k`，不能出现 fallback。
2. **patch `DPSharedEngramStorage.load_weight`（attach 端）**：不写表，只做抽样比对，例如 shard 的首、尾、中间各 64 行与共享
   host 视图逐字节比较，不一致就 raise。保留原有 barrier，保证 DP 组内 load 调用次数一致。
3. **ready 信号（创建端）**：包一层 `vllm.model_executor.model_loader.utils.process_weights_after_loading`
   （`utils.py:149`）或 `load_weights` 返回点，返回后 set ready。rank 0 的写是同步的 CPU memcpy，再加上每次
   `load_weight` 的 barrier，可以保证 ready 时内容已经完整。
4. 不需要改 vLLM 源码，不影响 compile cache：`EngramConfig.compile_factors` 不变，GPU 视图和图结构不变。

工作量：模块约 250-350 行，加一个 GPU 单测脚本约 150 行（§5.2）。开发约 1 天，单测半天，节点 A/B 两到三轮（每轮约 2 h）。

### 2.4 两腿差异核对

| 项 | P | D | 对共享的影响 |
|---|---|---|---|
| TP / DP / 卡数 | 1 / 2 / 2（GPU 0,1） | 1 / 2 / 2（GPU 4,5） | 无：表都是整表 |
| 表布局 / dtype | fp8 + ue8m0，两张，行数相同 | 同 | 无 |
| GPU NUMA | socket 0（README.md:48-49：两腿分在两个 socket） | socket 1 | **有**：表只能落在一个节点上，见 §4.1 |
| lookup 量/步 | 每步最多 32,768 token × 48 行 × 264 B ≈ 415 MB（`--max-num-batched-tokens 32768`） | 约 ≤512 seq × 3 token/seq × 48 行 ≈ 19.5 MB/rank | 表放在 P 的节点上更合理；D 的跨 socket 延迟要实测 |
| 启动 | 与 D 并发启动（up.sh:53-60） | 同 | attach 方要等创建方的 ready |
| prefetch | ROCm 阈值：≥32,768 行才排序，从不 inline，全部走 side stream（`common/engram.py:79-92`，`:1869-1892`） | 同 | 跨 socket 的额外延迟部分被 side stream 掩盖，但 layer 1 前面只有 layer 0 可供重叠 |

（每 token 48 行 = 2 个 Engram 层 × `(max_ngram_size-1)=3` × `n_heads=8`，`EngramLayout`，`common/engram.py:201-253`；
模型 config：`engram_n_heads=8`，`engram_max_ngram_size=4`。）

---

## 3. 节省量、UMBP 能加多少、其他大块 host 分配

### 3.1 当前 driver 管理的 host 内存清单（g03，UMBP 800 GB）

| 分配 | 大小 | 创建者 | 证据 |
|---|---|---|---|
| UMBP DRAM 池（HIP VMM，`umbp_vmm_pool.so`） | 762,939 MiB = 745.06 GiB（800 GB），按 2 GiB 一块交错在 2 个 NUMA 节点，映射到 2 张卡 | UMBP server | `umbp.log`：`pool of 762939 MiB in HIP VMM host memory (373 chunks … interleaved over 2 NUMA nodes, 2 devices)` |
| P 的 Engram 两表 | 188.83 GiB（P 的 NUMA 节点） | P DP0 | prefill.log `engram.py:1161` |
| D 的 Engram 两表 | 188.83 GiB（D 的 NUMA 节点） | D DP0 | decode.log `engram.py:1161` |
| P 的 UvaBuffer（`uva_vmm`，all_token_ids 1024×1M int32） | 2 × 4 GiB | P DP0/DP1 | prefill.log `[uva_vmm] pid 488/490 … 4096 MiB` |
| D 的 UvaBuffer（512×1M int32） | 2 × 2 GiB | D DP0/DP1 | decode.log `[uva_vmm] pid 10459/10460 … 2048 MiB` |
| Mooncake RDMA 注册 | P 2 × 97.3 GB、D 2 × 116.2 GB，**都是 VRAM KV cache，不占 host** | — | `Auto-splitting buffer … (97301241856 bytes)` / `(116247412736 bytes)` |
| UMBP staging | 64 MB | UMBP | umbp.log `staging_buffer=64MB` |

合计 TTM/VMM host 页：745.06 + 188.83×2 + 12 = **1,134.7 GiB**（≈1,218 GB）。host-monitor 里 `memavail_gb` 从 2,881 降到
约 1,560 GB（MemTotal 3,170,248,252 kB），**物理内存并不紧张**。真正顶住的是 GTT 上限（每卡 `gtt_total_GiB=1511`，
host-telemetry.txt 头部）。

### 3.2 GTT 记账：telemetry 拆解（关键发现）

`gtt=` 列的顺序是 `/sys/class/drm/card*` 的字典序（`w/scripts/host_telemetry.sh:38`）：card1(75)、card17(65)、card25(15)、
card33(f5)、card41(85)、card49(e5)、card57(95)、card9(05)。P 是第 1 列和第 8 列（card1、card9），D 是第 4、5 列（card33、card41）。

g03 稳态（如 `host-telemetry.txt:76` 起）：`gtt=1134,0,0,190,190,0,0,937`；g05 稳态：`gtt=1414,0,0,190,190,0,0,1217`。

逐项还原（GiB，`>>30` 截断）：

| 卡 | g03 | g05 | 组成 |
|---|---|---|---|
| card1（P） | 1134 | 1414 | UMBP（745.06 / 1024.45）+ P Engram 188.83 + **D Engram 188.83** + 4 份 UvaBuffer（4+4+2+2=12） |
| card9（P） | 937 | 1217 | UMBP + P Engram 188.83 + 4（P DP1 的 UvaBuffer 映射） |
| card33/41（D） | 190 | 190 | D Engram 188.83 + 2（本卡 UvaBuffer 映射） |

两组数都精确吻合（g03：745.06+377.66+12=1134.7；g05：1024.45+377.66+12=1414.1）。时间线证据：

* `host-telemetry.txt:21-35`：UMBP 池创建时只有 card1 从 38 涨到 714/745，用了约 28 s，与 umbp.log 的「in 28.7 s」一致。
  池建完后 card9 才在 2 s 内跳到 745（映射）。
* `host-telemetry.txt:243`：13:33:02 第一个 D 进程退出（之后重启，见 `decode-133300.log`）。**card1 从 1134 掉到 941**
  （−193 = D Engram 188.83 + D UvaBuffer 4），D 两张卡掉到 0。
* `host-telemetry.txt:258-267`：D 重启后建表，**card1 逐步涨回 941→965→1001→1035→1062→1094→1118→1134**（创建过程），
  D 两卡在每张表建完映射时阶跃 2→96→190，card9 不变。D 进程的 `HIP_VISIBLE_DEVICES=4,5` 根本看不到 card1。

**推断：** 每个 `hipMemCreate(HOST_NUMA)` 分配，在创建时都把 GTT 记到 ROCr 枚举到的第一张 GPU（card1）上，与调用进程的
`HIP_VISIBLE_DEVICES` 无关（HIP_VISIBLE_DEVICES 只在 HIP 层过滤，ROCr 仍然看到全部 8 卡）。每张做了 `hipMemMap` 的其他卡
再各记一次。**跨进程 import 按卡计，不按进程计**：同一张卡被创建者和导入者同时映射时不会重复计，例如 card1 上 P 的表只计一次。
各列 GTT 总和（g05：1414+190+190+1217=3,011 GiB）远超 1,511，说明 import 没有计入一个全局 1,511 的 KFD 上限。
不过「全局唯一 TTM 页数」恰好也等于 card1 的数（1,414 GiB），因为 card1 承担了所有创建。所以 g05 的问题到底是
card1 的 per-device GTT，还是全局 TTM pages_limit（这台机 `ttm pages_limit` 不可读），**从现有数据分不开**（见 §5.1 的诊断臂）。

### 3.3 共享以后的节省

* host 物理内存：−188.83 GiB（202.76 GB），全部在 D 的 NUMA 节点上（如果表放在 P 的节点）。
* card1 GTT：−188.83 GiB（D 不再创建表）。D 自己的两张卡照旧各记 188.83（import），它们有大量余量。
* 全局唯一 TTM 页：−188.83 GiB。

### 3.4 UMBP 能加多少（UMBP_GB 以 1e9 B 计：800 → 762,939 MiB）

card1 ≈ UMBP + 188.83 + 12（共享后）：

| 目标压力 | card1 | 共享后可用的 UMBP |
|---|---|---|
| 维持 g03（800 GB，card1 1,134） | 1,134 GiB | 933 GiB ≈ **1,002 GB** |
| 维持 g05（1,100 GB，card1 1,414，已知变慢） | 1,414 GiB | 1,213 GiB ≈ 1,302 GB |

建议 A/B 用 **UMBP_GB=1000**（931.3 GiB，card1 ≈ 1,132 GiB，与 g03 持平）。g05 把 UMBP 加到 1,100 GB 使池驱逐减少 31%；
1,000 GB 大约拿到其中 2/3 的容量增量，而 GTT 压力不增加。

### 3.5 其他能削的大块分配

* **P 的 UvaBuffer 4 GiB×2**：大小是 `max_num_reqs(1024，P 默认) × max_model_len(1M) × 4 B`。P 实际并发 running
  只有约 8（p90 15，见 g05 `analysis/compare.txt`）。P 加 `--max-num-seqs 256` 可以把它缩到 1 GiB×2，card1 省 6 GiB。
  量很小，可以附带做，但要确认 P 侧没有别的逻辑依赖 1024。
* **D 的 UvaBuffer 2 GiB×2** 和 UMBP 池都在 card1 上「创建记账」。若 §5.1 证明瓶颈是 per-device，也可以把 D 的 ROCr
  首卡改成 D 自己的卡，card1 再省 4 GiB。
* Mooncake 注册的是 VRAM，不占 host。UMBP 64 MB staging 可以忽略。日志里没有看到其他 GiB 级的 host 分配；
  如需确认 userptr 小块，可以用已有的 `instr/hostalloc_log.so` 打一轮。
* 现有数据里没有更大的可削项：除 UMBP 外，Engram 那 188.83 GiB 就是唯一的大头。

---

## 4. 风险

### 4.1 NUMA / 跨 socket 读（最大的性能风险）

`_create_table` 把块放在创建者 GPU 的 NUMA 节点（`engram_host_table.py:219`，`_gpu_numa_node()` `:125-129`）。共享后，另一腿的
GPU 要经 PCIe 根复合体和 socket 间 Infinity Fabric 读远端内存，做的是随机 264 B 读。

* 放在 P 的节点：P 一个满步最多约 415 MB 的 Engram 行读，量大、对带宽敏感，保持本地。D 每步每 rank 约 19.5 MB，
  量小但对延迟敏感（ITL p50 约 67 ms 的量级，g05 compare.txt）。D 的 lookup 在 side stream 上 prefetch，
  但 layer 1 之前可重叠的计算很少。
* 交错（2 GiB 块轮流放两个节点，与 UMBP 池和 offload_vmm3 的做法相同）：两腿各有一半远端访问。
* 历史教训：把太多 VMM 内存堆在一个节点上会引发该节点的 compaction 风暴（`instr/offload_vmm3.py:13-16`、
  `instr/umbp_vmm_pool.c:25-28`）。共享后 D 的节点空出 188.83 GiB，P 的节点不变，所以这个风险不会恶化，反而略有缓解。
* 必须先在单测里量 lookup 的本地/远端/交错耗时（§5.2 第 3 步），再决定 `VPD_ENGRAM_XLEG_NUMA`。

### 4.2 启动顺序

两腿并发启动（up.sh:53-60）。用 flock 选先到者做创建者；attach 方阻塞到 ready，大约就是创建方的权重加载时间
（P 的 `Model loading took … 72 s`）。总启动时间最多多出约 1 分钟，`READY_TIMEOUT=3600` 足够。为了让表固定落在
P 的节点上，可以让 D 的 `flock` 延迟几秒，或者干脆用 `VPD_ENGRAM_XLEG_NUMA=0` 指定节点，谁创建都放 node 0。

### 4.3 生命期 / 重启 / 泄漏

* dmabuf 引用计数：只要任一进程还映射着，表就不会释放。P 重启时 D 的映射仍然有效，D 不受影响。重启后的 P 走 auto 模式，
  通过 D 保留的 FD 再挂上同一份表，不新增 188 GiB，也省掉 Engram 的加载时间。前提是两边都 dup 并保留 FD，
  且都起 server（§2.3）。
* **ROCm/rocm-systems#13573**：vLLM 正因为「某些 amdgpu 驱动（如 6.16.6）上，peer 访问过 import 的内存后，
  所有进程退出了它仍不释放」才把 `VLLM_ROCM_ENGRAM_HIP_VMM` 默认关掉（`vllm/envs.py:1521-1527`）。我们已经在用 HIP VMM
  和 DP 内 import。本节点证据：13:33:02 D 进程（创建者和导入者都在 D）退出后，card1 和 D 两卡的 GTT 立即归还
  （`host-telemetry.txt:243`），所以目前没有泄漏迹象。跨引擎 import 是新的组合（创建者在 P，导入者在 D），
  单测里必须专门验证「全部退出后 GTT 回到基线」。
* stale socket 和锁文件：放在每轮独立的 `DIR`（带 run 名）下。连不上的 socket 当作 stale，清理后重建。
  文件很小，不影响 /dev/shm 容量检查（`can_share_engram_tables` 仍要求 /dev/shm 能放下整表作为 fallback，`common/engram.py:976-997`；
  这一条件现在已经满足）。

### 4.4 正确性

* 内容相同的前提：同一 checkpoint、同一 layout。头部带 model_path 和 `num_bytes`，attach 端在 load_weight 里做抽样逐字节比对。
  另外跑 kit 的 golden/accuracy 冒烟（`engine/golden.sh`、`engine/accuracy.sh`）。
* attach 端绝不写表：patch 后的 load_weight 不调 copy。若别的路径意外写入（例如 dummy 加载格式会把表填成 1.0，
  `common/engram.py:1153-1157`），会污染另一腿。所以 attach 模式下应拒绝 `load_format=dummy`。
* 权重热重载、sleep mode：本部署没用。instr 应在检测到第二次 load 时 raise，与 `process_weights_after_loading`
  对 peer group 的处理一致（`:1278-1284`）。

### 4.5 KFD / GTT 记账

* 按 §3.2 的模型：共享后 card1 少 188.83；D 两卡各 188.83 不变（import 按卡计）；创建者若在 card1 所在的 P 进程，card1 只计一次。
* 不确定点：瓶颈是 per-device GTT 还是全局 TTM 页。两种情况下共享都能省下这 188.83 GiB，所以方案本身不受影响，
  只影响「还能再挤多少」的判断。
* KFD eviction 的另一个来源是 userptr 内存被 compaction 触及（`instr/hostalloc_log.c:3-8`）。Engram 已经是 VMM（TTM 页），
  不受影响。共享后 D 的节点空出 188 GiB 可移动内存，compaction 压力只会更小。

---

## 5. 实施与测试计划

### 5.1 先做零代码诊断臂（可选，但能回答「瓶颈是哪种记账」）

D 加 `D_ENV_X+=(ROCR_VISIBLE_DEVICES=4,5 HIP_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1)`（ROLE_ENV 排在 ENGINE_ENV 后面，
会覆盖，`leg.sh:154,172`）。按 §3.2 的推断，D 两表的「创建记账」会从 card1 挪到 D 自己的卡上，card1 应降 193 GiB，
而物理内存和全局 TTM 页不变。用 UMBP 1,000 GB 跑：

* 如果 P 满步时间、compact_stall、KFD evictions 恢复到 g03 水平 → 瓶颈是 per-device GTT，这个零代码臂本身就是一个可用的方案；
  共享方案在此基础上额外省 202 GB 物理内存。
* 如果没有恢复 → 瓶颈在全局页数或物理内存/compaction，只有共享方案有效。

注意：ROCR_VISIBLE_DEVICES 改变的是 ROCr 的枚举，需要检查 mc-topo（`cuda:i` 按 leg 内序号，`leg.sh:97-110`）、
GEM allocator、Mooncake NIC 绑定是否正常（看 smoke 和 `ionic-*.txt`）。这一臂只做诊断，不作为默认配置。

### 5.2 单测（一张空闲 GPU，经 Slurm，不在登录节点跑）

脚本 `w/scripts/engram_xleg_test.py`（新文件），起两个独立进程模拟两个引擎，各自建 world_size=1 的 gloo group，并加载 instr：

1. 进程 A（auto，先拿锁）建一张 8 GiB 表，CPU 侧写入确定性 pattern 后 set ready。进程 B attach，校验 CPU 视图和 GPU 视图
   （GPU 上跑 gather 读回比较）。
2. 记账：读 `/sys/class/drm/card*/device/mem_info_gtt_used`，确认「创建记首卡、映射记本卡、跨进程 import 同卡不重复」。
   如果节点有两张空卡，用两张卡复现「两腿不同卡」的情形。
3. NUMA 微基准：同一 GPU 上，表分别放在 node 0、node 1 和交错，跑 `ParallelEngramEmbedding.lookup` 或等价的随机
   264 B 行 gather。规模取 D（1,536 token×48 行）和 P（32,768 token×48 行，排序路径），记录 p50/p99 耗时。
4. 生命期：kill A，B 继续读且结果正确；重启 A（auto），确认它挂到 B 的 FD 上，GTT 不增加；最后全部退出，
   **GTT 回到基线**（检查 #13573）。
5. 失败注入：A 在 ready 之前死掉 → B 超时后 fallback 自建，打 WARNING。stale socket 能被清理。

### 5.3 节点 A/B（c1152，同节点交替，按现有流程）

| 臂 | 内容 |
|---|---|
| base | k39（即 a05 去掉诊断的等价臂），UMBP 800 GB |
| X | k39 + `VPD_ENGRAM_XLEG=auto`（两腿）+ `VPD_ENGRAM_XLEG_NUMA` 取 §5.2 的结论 + **UMBP_GB=1000** |
| （可选）X0 | k39 + 共享 + UMBP 800：单独度量跨 socket 读的代价，与 UMBP 容量收益分开 |
| （可选）R | §5.1 的 ROCr 诊断臂，UMBP 1000 |

指标与门槛：

* 启动检查：两腿日志里各 2 行 `[engram_xleg] created+serving` 或 `attached`，没有 fallback；card1 GTT ≈ UMBP + 201 GiB
  （X 臂应约 1,132）；D 两卡 190；`memavail_gb` 比 base 多约 200 GB。
* P 满步时间（steplog-p / `slow_steps.py`）不高于 base；compact_stall 增量和 KFD evictions（`kfd_evict_summary.py`）不高于 base。
* UMBP 池驱逐次数、首次驱逐时间（umbp.log），computed share（`p_replay_count` / kvaware）：期望驱逐明显减少，computed share 下降。
* D ITL p50/p90、TPOT：X0 相对 base 不超过 +1%（跨 socket 读的代价）。
* 吞吐：X 相对 base 的提升要大于同节点噪声（0.4%）。
* 正确性：golden/accuracy 冒烟通过；load_weight 抽样比对无报错。
* 收尾：`down` 之后 telemetry 的 GTT 回到 0（泄漏检查）。

---

## 6. 证据索引

* 配置：`vllm/config/engram.py:44-98`（字段与校验），`:130-146`（dp_shared_memory 默认），`:148-182`（并行校验）
* group：`vllm/distributed/parallel_state.py:2257-2306`、`:2396-2398`
* HIP VMM 共享：`vllm/models/deepseek_v41/amd/ops/engram_host_table.py:1-9`（说明）、`:125-137`（NUMA）、`:217-233`（创建）、
  `:236-250`（收 FD）、`:267-358`（映射）、`:361-421`（share_host_table）
* 存储与加载：`vllm/models/deepseek_v41/common/engram.py:838-873`、`:956-973`、`:976-997`、`:1075-1085`、`:1146-1177`（日志行 1161）、`:1231-1242`、`:1309-1322`、`:536-677`
* 开关：`vllm/envs.py:1521-1527`（VLLM_ROCM_ENGRAM_HIP_VMM 与 #13573）
* kit：`common.sh:52`（同容器、--ipc=host）、`engine/leg.sh:34-42,72,97-110,154,161,172-175`、`engine/up.sh:53-60`、
  `cluster/cluster.gem.sh:31-34`、`README.md:48-49`、`common.sh:96-103`（UMBP_GPUS）
* instr：`w/instr/uva_vmm.py:1-35`、`w/instr/umbp_vmm_pool.c:1-28`、`w/instr/offload_vmm3.py:1-16`、`w/instr/hostalloc_log.c:1-15`
* 日志：`w/logs/g03-a05-base-c1152/{prefill,decode}.log`（engram.py:1161、uva_vmm、Auto-splitting）、`umbp.log`（池大小）、
  `host-telemetry.txt:16`（card 映射）、`:21-35`、`:68-76`、`:243`、`:258-267`；
  `w/logs/g05-a07-umbp1100-c1152/host-telemetry.txt`（稳态 `gtt=1414,0,0,190,190,0,0,1217`）、
  `analysis/kfd-evictions.txt`（84.7 s、compact_stall 15516，对比 g03 的 27.9 s、286）

---

## 7. 实现与 GPU 单测结果（2026-12-06 晚，AUS 节点空闲时，GPU 2 / 6）

实现：`w/instr/engram_xleg.py` + `.pth`（`VPD_ENGRAM_XLEG=auto` 才生效）；单测 `w/scripts/engram_xleg_test.{sh,py}`；
A/B 臂 `w/arms/a08-k39-engramxleg.sh`（UMBP 1,000 GB）和 `a08b-k39-engramxleg-umbp800.sh`（UMBP 800 GB）。

### 7.1 功能（`w/logs/xleg-test-full1`：真实尺寸，2 张表共 188.83 GiB，**20/20 PASS**）

模拟方式：C 是「P 腿」，1 个 rank，跑在 GPU 2（socket 0）；D 是「D 腿」，DP2，两个 rank 都跑在 GPU 6（socket 1）。
两者各自有独立的 gloo world，用的是真实的 vLLM `DPSharedEngramStorage`。

* **创建与 attach：** C 创建并加载两张表（分配 11.7 s，加载合计 16.5 s），加载完成后才对外提供 FD。
  D 的两个 rank 都 attach 成功，抽样比对与 checkpoint 一致，attach 耗时 0.8 s。
* **读回一致：** C 写入 pattern（每表约 65.5K 行），D-r0、D-r1、C 三个进程通过 CPU 视图和 GPU 视图读回，全部一致。
* **kill 创建方：** D 仍然能正确读；D 接管了 rendezvous。
* **重启创建方：** 重启后的 C 挂到 D 手里那份表上（attached）。各卡 GTT 只在 C 自己的卡上增加 188.84（映射），
  card1 上没有新的创建记账；C 读回 pattern 正确。
* **checkpoint 不一致：** 一个用不同 checkpoint 的 attacher 在 load_weight 里报错：
  `RuntimeError("[engram_xleg] the shared Engram table differs ... rows [0..7]")`。
* **退出与回退：**
  * 全部进程退出后各卡 GTT 回到基线（每卡 0.02 GiB），这条 amdgpu 6.16.13 上没有看到 #13573 的泄漏。
  * 没有 P 腿提供表时，D 腿等满 5 s 后打 `FALLBACK to a per-leg table` 并自建表，正常完成。

GTT 记账（GiB）：

| 步骤 | card1 (GPU0) | card17 (GPU2, C) | card49 (GPU6, D) |
|---|---|---|---|
| C 创建并加载 | +188.84 | +188.84 | 0 |
| D 的 DP2 attach | **0** | 0 | +377.67（同卡两个进程，各记一次） |
| kill C | 0（表仍由 D 持有） | −188.84 | 0 |
| 重启 C（attach） | **0** | +188.84 | 0 |
| 全部退出 | 回到基线 | 回到基线 | 回到基线 |

由此确认 §3.2 的记账规则：

* 创建记到 card1。
* 每个做了映射的**进程**在自己的卡上各记一次；同一张卡上两个进程会记两次。生产中 D 的两个 rank 在不同卡上，各记 188.8，与 telemetry 的 190/190 一致。
* attach 不在 card1 上产生新的记账。

### 7.2 重要修正：HOST_NUMA 位置不生效，所有表都在 NUMA node 0 上

`w/logs/xleg-test-numa2`：每张 94.42 GiB 的表按三种方式创建（指定 node 0、指定 node 1、交错），分别在 GPU 2 和 GPU 6 上做；
`xleg-test-numa3-rocr` 又加了 `ROCR_VISIBLE_DEVICES=<gpu>` 重做一遍。**所有 12 次创建，node 0 的 MemFree 都下降
94.4–95.0 GiB，node 1 不变；GTT 的创建记账也始终在 card1。** 也就是说，在这个驱动上，`hipMemCreate` 的 HOST_NUMA 节点参数和调用方 GPU 都不起作用。

对前文的修正：

* **§4.1 的跨 socket 读风险其实早已存在，共享不会让它变坏。** 现在 D 的表本来就在 node 0 上，D 一直在跨 socket 读。
  实测真实 lookup kernel（24 列，BF16 输出，p50）：

  | 场景 | GPU 2（本地） | GPU 6（跨 socket） |
  |---|---|---|
  | D 规模（1,536 token） | 0.455 ms | 0.453 ms |
  | P 规模（32,768 token） | 6.28–6.31 ms | 6.26–6.28 ms |

  node 0、node 1、交错三种放法之间的差别都在 1% 以内。`VPD_ENGRAM_XLEG_NUMA` 在这个驱动上只决定哪条腿有资格创建；默认 `p`，即只有 P 创建。
* **§5.1 的 ROCR 诊断臂无效，已作废。** 加了 `ROCR_VISIBLE_DEVICES` 以后，创建记账仍在 card1，内存仍在 node 0。
* **新的、更可能的瓶颈解释（推断，待在生产中验证）：** UMBP 池用的是同一个 API（`umbp_vmm_pool.c`），
  它的「交错到 2 个 NUMA 节点」很可能同样没生效，也全部落在 node 0。node 0 一共 1,547,771 MB = 1,511 GiB，
  恰好与每卡的 `gtt_total` 相同。按这个推断：
  * g05 时 node 0 上承载了 UMBP 1,024 + Engram 377.7 + UvaBuffer 12 = 1,414 GiB 的不可移动 TTM 页，只剩约 97 GiB 给内核、page cache 和进程本身；
  * 这能解释 g05 的 compact_stall ×13–75 和 84.7 s 的 KFD eviction（compaction 发生在 node 0）。
  * 空闲时 node 1 的 MemFree 只有 1,034 GB，而 node 0 有 1,483 GB；node 1 上很可能是权重的 page cache。
  * 共享以后 node 0 和 card1 各少 188.8 GiB，正好落在这个稀缺资源上。
  * 下一轮应在 host_telemetry 里记录每个节点的 MemFree / numastat 来验证。

### 7.3 A/B 臂

| 臂 | 组成 | 说明 |
|---|---|---|
| a08 | a05 + engram_xleg（两腿都开，P 用 `LEG=p`，D 用 `LEG=d`，NUMA=p，DIR=`/dev/shm/vpd_engram_xleg/<run>`，KEY=$MODEL，WAIT=1800 s） | `export UMBP_GB=${A08_UMBP_GB:-1000}`，**会覆盖启动命令里给的 UMBP_GB** |
| a08b | `A08_UMBP_GB=800` 后 source a08 | 单独度量共享本身的代价 |

Dry-run（`env -i` 下 source）：EXTRA_INSTR 末尾带 `engram_xleg`，UMBP_GB 分别为 1000 和 800，两腿的 env 正确，其余继承自 a05/k39 不变。
pipeline_aus.sh 先 source 臂文件（`:58`），再挂载 EXTRA_INSTR（`:87`），UMBP_GB 通过 `cluster.aus.sh:27` 传给 up.sh。

预期与检查：

* prefill.log：`table 0/1: created 94.42 GiB` 和 `ready to serve`。
* decode.log：`attached 94.42 GiB` 和 `attached copy matches`，且没有 `FALLBACK`。
* decode 启动会晚到 P 的 Engram 加载完成之后（约 +1–2 min）。
* card1 GTT：a08 约 1,132 GiB，a08b 约 945 GiB；D 两卡仍各 190。
* decode 的 golden 重启只会让新 D 重新 attach，不会新增 188 GiB。
