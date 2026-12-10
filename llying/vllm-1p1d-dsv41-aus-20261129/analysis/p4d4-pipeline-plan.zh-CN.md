# 流水线扩展到 P4D4（8 卡单节点）与 P8D8（两节点）：改动清单与风险（12-09，只读调研）

背景：现在的流水线只支持单节点 4 卡 P2D2（P = DP2，D = DP2），一个 job 跑一个节点。决策依据见
`analysis/p2d2-roofline-and-topology.zh-CN.md` §3–5 和 `analysis/dep-decode-bringup.zh-CN.md`
（用户 12-07 的条件：x_DEP4 ≥ ~1.4 才申请 8 卡整节点）。本文只列改动点和风险，不提交作业、不改脚本。

路径缩写：`W=/shared_nfs/liyingli/vllm-pd-dpsk/w`，`KIT=/shared_nfs/liyingli/vllm-pd-dpsk/kit/examples/vllm_1p1d_dsv41_flash`。
行号对应 12-09 的文件内容。

---

## 0. 目标布局与命名

| 布局名 (`LAYOUT`) | P | D | 镜像 | 说明 |
|---|---|---|---|---|
| `p2d2`（现状） | 1×DP2 | DP2 TP2-MoE | 主镜像 | 8 卡 job 里也要能跑，用来做同节点基线 |
| `p2x2-d4tp` | 2×DP2（GPU 0,1 / 2,3） | DPA4 + TP4-MoE（GPU 4–7） | 主镜像（k50 系） | |
| `p2x2-d4ep` | 2×DP2 | DEP4（EP4，MoRI，MegaMoE） | 8a13616（k62c 系） | 用户 12-07 设定的目标形态 |
| `p4-d4*` | 1×DP4（GPU 0–3） | 同上两种 | 同上 | 备选：kit 改动最少 |
| `p2x4-d8ep`（两节点） | 4×DP2（P 节点） | DEP8（D 节点） | 8a13616 | 跨节点 Mooncake RDMA |

建议引入两个变量，其余全部由它们推出：
- `PREFILL_GPU_GROUPS="0,1 2,3"`：每组是一个 P 实例（空格分隔组，组内逗号）。`PREFILL_GPUS` 保留为全部 P 卡的并集，供 AgentX 计 GPU 数和 UMBP/smoke 使用。
- `DECODE_GPUS="4,5,6,7"`：D 只有一个实例（DP 大小 = 卡数，不变）。
- 端口：P 实例 i 的服务端口 `PREFILL_PORT + 10*i`（31300、31310），内部端口用 kit 已有的 `PORT_SHIFT=1000*i`（见 §2.2）。

### P 用 2×DP2 还是 1×DP4

| | 2×DP2 | 1×DP4 |
|---|---|---|
| P 每卡配方 | 与 P2D2 完全一样，现有 P 补丁全部生效，和基线可比 | MoE 变成 TP4（AgRs 4 路）；`p_moe_chunk3`、`p_fp4_passthrough`、`p_fp8_combine` 在 `world_size != 2` 时静默退回原路径（§3.4），P 每卡会变慢 |
| DP 同步 | 2 个 rank 一组 lockstep | 4 个 rank 一组 lockstep：每步等最慢的 rank，长短 prompt 混合时空转更多；DP 死锁面更大 |
| kit 改动 | 要支持多 P 实例（up.sh / leg.sh / common.sh / smoke.sh / agentx.sh，约 1–1.5 天） | 几乎不用改：`PREFILL_GPUS=0,1,2,3` 即可 |
| UMBP | 每实例一个 server，或改代码共享一个（§4.1） | 一个 server 天然可用（`UMBP_GPUS=0,1,2,3`） |
| Engram host 表 | 2 份（2×188.8 GiB） | 1 份 |
| 路由 | 2 个 worker × 2 rank = 4 个 target | 1 个 worker × 4 rank |
| AMD 做法 | prefill 用 N×DEP2（#5195） | — |

结论：**正式对比用 2×DP2**（P 每卡不变，变量只有 D）。**1×DP4 只用来做最快的 8 卡 bring-up**（M0，见 §6），验证 8 卡节点、内存、GTT、NIC、D4 本身，不进入正式对比。

---

## 1. 作业 / 节点层（run_queue.sbatch、node_check.sh、queue_loop.sh、node_*.sh）

| 位置 | 现状（硬编码） | 改法 |
|---|---|---|
| `W/run_queue.sbatch:5` | `--gres gpu:4` | 8 卡另建 `run_queue8.sbatch`（或用命令行覆盖）：`--gres gpu:8 --exclusive`，`-c` 改为整节点核数（现在 118 是半节点），`--mem 0`（整节点；现在 1200G 只是一半的 2.88 TB）。注意 QOS 的 `QOSGrpNodeLimit` 按节点计，整节点 job 和半节点 job 都占 1 个节点名额；agentx QOS 每人 2 个 job 不变 |
| `run_queue.sbatch:10-13` | 注释写死"4 GPUs = half a node""P = 低两张，D = 高两张" | 改注释 |
| `run_queue.sbatch:29-31` | `(( ${#g[@]} == 4 ))`，`PREFILL_GPUS=g0,g1 DECODE_GPUS=g2,g3` | 改成 `NGPU=${#g[@]}`，按 `LAYOUT`（queue 条目或 `--export` 给）切分：`p2d2` 取后 4 张（4–7）或前 4 张；`p2x2-*` 时 `PREFILL_GPU_GROUPS="g0,g1 g2,g3" DECODE_GPUS="g4,g5,g6,g7"`。8 卡 job 里每个 queue 条目可以有自己的 `LAYOUT`，于是 **P2D2 基线和 P4D4 可以排在同一个节点的同一个队列里**（满足同节点对比规则）。所以切分最好挪到 `pipeline_cr.sh` 里按条目做，sbatch 只导出 `JOB_GPUS="g0,...,g7"` |
| `run_queue.sbatch:37` | `rm -rf /dev/shm/lyl-dsv41-umbp` | 多实例时 UMBP 目录还是同一个（§4.1 方案 A 只换 socket 文件名），不用改；若按实例分目录，改成 `lyl-dsv41-umbp*` |
| `run_queue.sbatch:46-58` | node_prime 的 keep（50/100/300 GB）依据"有没有共租户" | 整节点独占时 `others == 0`，keep=50，逻辑可用。但 P4D4 的 host 内存占用更大（§4.5），建议把 keep 和下面的 MIN_O10_GB 都改为按布局给 |
| `run_queue.sbatch:78-83` | `MIN_O10_GB=300`，取 **所有 NUMA 节点的最小值** | P 的 2 个实例都在 NUMA0（GPU 0–3），两份 Engram 表（HIP VMM，`HOST_NUMA=本 GPU 的 NUMA`）≈ 2×203 GB 都落在 NUMA0，加 UMBP 交错的一半。建议按 NUMA 分开设：NUMA0 ≥ ~700 GB、NUMA1 ≥ ~450 GB（数值在 M0 里量出来再定） |
| `run_queue.sbatch:85` | `PAIRS="$PREFILL_GPUS $DECODE_GPUS"`，`GEMM_GPUS=P,D` | `PAIRS` 改成每个 P 组 + D 的 4 卡（node_bench.sh 的 RCCL 测试要支持 4 卡组），`GEMM_GPUS=$JOB_GPUS` |
| `W/scripts/node_bench.sh:9,15` | 默认 `0,1 4,5`、`0,1,4,5` | 默认值改成从 `JOB_GPUS` 推；RCCL AG/RS 加 4 卡（D4 的 TP4-MoE / EP4 all2all）测试 |
| `W/scripts/node_check.sh:23` | `memavail >= 1100 && shmfree >= 450`（注释：UMBP 449 GB + 两份 Engram） | 按布局算：`need = Σ UMBP_GB + n_engine × 203 + 200`（`p2x2-d4*` 是 3 个引擎：449+609+200 ≈ 1260 GB 起，UMBP 加大时更多）；`shmfree` 门限是 Engram 回退时 /dev/shm 的容量检查，3 个引擎各自检查 ≥189 GiB，不叠加，保持 450 即可 |
| `node_check.sh:19-21`（`ours` 检查） | 同节点有我们自己的其他 job 就拒绝 | 整节点不会出现；两节点时要对两个节点各跑一次 |
| `W/scripts/node_prep.sh:26` | 镜像自检 `HIP_VISIBLE_DEVICES=${PREFILL_GPUS:-0}` | 改成第一张 P 卡（`${PREFILL_GPUS%%,*}`）；8a13616 镜像的 tar 也要在 node_prep 里预载（现在由 pipeline 在条目开始时 `docker load`，`pipeline_cr.sh:62-67`） |
| `W/scripts/queue_loop.sh:69-70, 78-79` | 条目前后 `docker rm` 和 `rm -rf /dev/shm/lyl-dsv41-umbp` 只做本节点 | 单节点不用改；两节点要对 D 节点也做一次（`srun --overlap -w $DECODE_NODE`） |
| `W/scripts/env.sh` | 没有 GPU / 布局相关的硬编码 | 不用改；可在这里放 `LAYOUT` 的默认值 |

---

## 2. 主流水线 `W/scripts/pipeline_cr.sh`

| 行 | 现状 | 改法 |
|---|---|---|
| 55 | `mkdir steplog-p steplog-d trace-p trace-d` | 每个 P 实例一套：`steplog-p0 steplog-p1 trace-p0 trace-p1`（单实例时仍叫 `steplog-p`，兼容旧分析） |
| 83 | `P_ENV_X+=(VPD_STEPLOG_DIR=$LOG_DIR/steplog-p)` 写进 arm.sh，所有 P 实例共用 | 两个实例的 rank 号都是 0/1，CSV 文件名 `steps-r<rank>-<pid>.csv` 只能靠 pid 区分，`steplog_summary.py` 按 rank 合并，会把两个实例混在一起。改成在 leg.sh 里按实例覆盖（`VPD_STEPLOG_DIR=$LOG_DIR/steplog-$INST`，放在 `P_ENV_X` 之后，后者生效） |
| 85 | P 的 `--profiler-config` 目录 `trace-p` | 同上，按实例在 leg.sh 里改目录 |
| 132 | 默认 `PREFILL_GPUS=0,1 DECODE_GPUS=4,5` | 按 `LAYOUT` + `JOB_GPUS` 推出 `PREFILL_GPU_GROUPS / PREFILL_GPUS / DECODE_GPUS` |
| 133 | `PREFILL_PORT=31300 DECODE_PORT=31301` | 加 `PREFILL_PORTS`（`31300 31310`），`PREFILL_PORT` 保留为第 0 个实例 |
| 137 | `say ... P GPUs $PREFILL_GPUS D GPUs $DECODE_GPUS` | 打印 `LAYOUT` 和每个 P 组 |
| 141-146 | 读 `$PREFILL_GPUS,$DECODE_GPUS` 的空闲显存，`wc -w == 4` | 改成 `== NGPU_USED`（P 并集 + D） |
| 148 | 端口忙检查写死 `29511 29513 29610 29612 28390 28391 40000 42000` | 由实例表生成：每个 P 实例 i 加 `29511/29610/28390/40000 + 1000*i`，D 不变；加上每个实例的 KV-events 端口（§4.3） |
| 166 | `kv()` 只读 `prefill.log decode.log` | 改成遍历 `prefill*.log`（实例日志名见 §3.1） |
| 171-172 | 失败时重命名 `prefill decode up` 日志 | 同上用 glob |
| 182-186、191、196-201 | uva_vmm / dp_never_pause / HCA / Engram 回退 / **RDMA 检查** 只看 `prefill.log decode.log` | 遍历所有 P 实例日志；RDMA 检查（"每条腿都是 Mooncake RDMA"）对每个实例都要过 |
| 184 | UMBP 池信息只读 `umbp.log` | 遍历 `umbp*.log` |
| 204-207 | `hang_watch` 只看 `decode:$DECODE_PORT prefill:$PREFILL_PORT` | 每个 P 端口各起一个 `hang_watch2.sh`（输出目录加实例名，`hang_watch2.sh` 的 `OUT` 要带 LEG 后缀，否则两个 P 实例写同一个 `hang-dumps-prefill`） |
| 208 | `died_legs` 只看两份日志 | 遍历全部 P 实例日志 |
| 215、232、325 | profile 只对 `$PREFILL_PORT` | 对每个 P 端口（或只抓实例 0，写明） |
| 247、354 | try1 / ax-try1 搬移的文件列表写死 `prefill.log steplog-p ...` | 改成 glob（`prefill*.log steplog-p* trace-p* umbp*.log hang-dumps*`） |
| 265 | `kvaware_check.sh ... http://$IP:$PREFILL_PORT` | `/tokenize` 用实例 0 即可；但"8 个 two-turn 都要 cache_hits>0"在 4 个 P target 时依然成立（kv-aware 应能找到持有前缀的那个实例）。可额外统计 router.log 里 pick 落在哪个 worker，检查两个实例都被用到 |
| 307 | 卡死监视只累加 `$PREFILL_PORT $DECODE_PORT` 的 running/waiting | 加上所有 P 端口 |
| 391-392 | `steplog_summary.py steplog-p prefill`、`steplog-d decode` | 每个 P 实例一份 |
| 397 | `compare_runs.py "this=$ART:$PREFILL_PORT,$DECODE_PORT"` | `compare_runs.py` 只认 2 个端口（见 §5），改成 `P=31300+31310,D=31301` 形式 |
| 403-405 | 打包只拷 `steplog-p steplog-d` | 改 glob |
| 407 | `umbp_avail.py`（一个 UMBP server） | 见 §5 |

`W/scripts/cluster.cr.sh`（pipeline 的 wrap）：

| 行 | 现状 | 改法 |
|---|---|---|
| 9-12 | 单节点：`DECODE_NODE=PREFILL_NODE`，`DECODE_IP=PREFILL_IP` | 单节点不用改；两节点由 sbatch 传入（§7） |
| 14 | 默认 `0,1` / `4,5` | 去掉默认值或改为必须给出 |
| 20-22 | `LOOP_NIC=ionic_<第一张 D 卡>`；`RDMA_GPU_NICS` = 8 个同一 NIC | P4D4 时 D 在 4–7，`LOOP_NIC=ionic_4`（NUMA1），P 的 4 张卡在 NUMA0，KV 的 PCIe P2P 要跨 socket 到 NIC（见 §4.4）。两节点时这一套不成立（§7） |
| 25 | `UMBP_GB=449`（一个 server） | 多实例时变成"每实例"或"总量"，要说清楚；agentx.sh 的 `TOTAL_CPU_DRAM_GB` 也用它 |
| 30-31 | AgentX 时起 kit 的 `hang_watch.sh`（只看 decode） | 不用改 |

---

## 3. Infera kit（`KIT`）

### 3.1 `engine/leg.sh`（单条腿启动）

| 行 | 现状 | 改法 |
|---|---|---|
| 46-48 | `PORT=${PORT:-$PREFILL_PORT}`，`LEG=0/1` | 已支持外部传 `PORT`，可用。新增 `INST`（如 `p0`、`p1`，默认等于 `ROLE`） |
| 50 | `DP = GPUS 里的卡数` | 已通用，DP4 / DEP4 不用改 |
| 51 | `LOG="$LOG_DIR/$ROLE.log"` | 改成 `$LOG_DIR/$INST.log`（`prefill-p0.log` 等；单实例保持 `prefill.log` 以兼容所有分析） |
| 71 | `--data-parallel-rpc-port $((29610 + 2*LEG + PORT_SHIFT))` | 已有 `PORT_SHIFT`。P 实例 i 用 `PORT_SHIFT=1000*i`：29610→30610、DP master 29511→30511、`VLLM_PORT` 40000→41000、Mooncake bootstrap 28390→29390，与 D（29612/29513/42000/28391）和服务端口（31300 起）都不冲突。不要用小步长（如 +2）：vLLM 在 DP 下会从这些端口往上连续占用 |
| 81 | `VLLM_MOONCAKE_BOOTSTRAP_PORT=$((28390 + LEG + PORT_SHIFT))` | 同上。**每个 P 实例的 bootstrap 必须不同**：路由器从 worker 注册信息取 `bootstrap_addr` 填进 decode 的 `remote_bootstrap_addr`（`rust/router/src/protocol.rs` `annotate_vllm_decode`），所以多 P worker 在协议上可行 |
| 99-109 | Mooncake topo json 写到 `mc-topo-$ROLE.json`；`cpu:0 = nics[:half]`、`cpu:1 = nics[half:]` | 文件名改成 `$INST`，否则两个 P 实例互相覆盖（内容相同，不出错，但应分开）。`cuda:{i} -> nics[g]` 按物理卡号索引，8 卡没问题 |
| 125-134 | UMBP standalone：连接 `$UMBP_SOCK`（common.sh 里写死一个） | 见 §4.1：每实例一个 socket（`UMBP_SOCK_NAME=standalone-$INST`） |
| 144-147 | decode：`INFERA_VLLM_DP_ENGINE_LB=1`，vLLM 自己在 D 的 rank 之间均衡 | DP4 / DEP4 同样适用，不用改 |
| 165 | `VLLM_PORT=$((40000 + 2000*LEG + PORT_SHIFT))` | 同 71 行 |
| 171-175 | 命令写到 `$LOG_DIR/$ROLE.cmd` | 改成 `$INST.cmd` |
| 新增 | — | 每实例覆盖 `VPD_STEPLOG_DIR`、`--profiler-config` 目录、`HOSTALLOC_LOG_DIR` 可共用；**显式传 `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:<port>","topic":"kv-events"}'`**，每实例固定端口（§4.3） |

### 3.2 `engine/up.sh`

| 行 | 现状 | 改法 |
|---|---|---|
| 21-28 | `COMMON_ENV` 只传 `PREFILL_PORT DECODE_PORT` | 不需要传组信息（每个实例单独传 `GPUS/PORT/PORT_SHIFT/INST`） |
| 40-47 | 启一个 UMBP server，`UMBP_GPUS=$PREFILL_GPUS` | 对每个 P 组循环：`UMBP_GPUS=<该组> UMBP_SOCK_NAME=standalone-p$i UMBP_LOG=umbp-p$i.log UMBP_GB=<每实例>`（方案 A） |
| 56-58 | 起一个 P 腿 | 对每个组循环：`ROLE=prefill INST=prefill-p$i GPUS=<组> PORT=$((PREFILL_PORT+10*i)) PORT_SHIFT=$((1000*i))`；两个实例之间隔 ~10 s 启动（避开 KV-events 端口的竞争和同时读权重的峰值） |
| 59-60 | D 腿 | 不变（`GPUS=4,5,6,7`） |
| 77-80 | `wait_leg` 只等一个 P | 对每个 P 实例 `wait_leg`，任何一个失败就 die |
| 85 | 路由器 | 不变：所有 worker 从 etcd 发现 |

### 3.3 `common.sh`

| 行 | 现状 | 改法 |
|---|---|---|
| 31 | `UMBP_SOCK=unix:///umbp-host/umbp/standalone.grpc.sock`（写死） | `.../${UMBP_SOCK_NAME:-standalone}.grpc.sock` |
| 93 | `start_umbp` 开头 `pkill -f '[u]mbp_standalone_server'; rm -f /umbp-host/umbp/*` | **会把另一个实例的 server 一起杀掉、socket 一起删掉**。改成只删自己的 socket，只杀命令行含自己 socket 的进程（例如 `pkill -f "[u]mbp_standalone_server unix:///umbp-host/umbp/$NAME"`；用户规则：pkill/pgrep -f 不能匹配到自己的命令行，用 `[u]` 方括号写法） |
| 103 | `HIP_VISIBLE_DEVICES=$UMBP_GPUS` | 方案 A 下每个 server 只看自己那组卡，正好满足"server 看到的卡序要和 P rank 的本地 HIP 序号一致" |
| 106-108 | 日志固定 `umbp.log`，就绪判断 grep `umbp.log` | 改成 `${UMBP_LOG:-umbp.log}` |
| 140-149 | 路由器参数：kv-aware、`--session-affinity prefill`、`--kv-prefill-overlap-weight 20` | 不用改；`ROUTER_CAP` 的负载上限（`router_bin/router_extra_args_*`）按 target 生效，4 个 P target 时也适用 |
| 170-178 | `reap_leg PORT` 按端口匹配 | 各实例端口不同，可用 |

### 3.4 `engine/smoke.sh`

| 行 | 现状 | 改法 |
|---|---|---|
| 13 | `PLOG=prefill.log DLOG=decode.log` | 遍历所有 P 实例日志 |
| 40-41 | `check "router sees $np prefill + $nd decode worker(s) (want 1 + 1)"`，条件只是 `np >= 1 && nd >= 1` | 改成 `np == N_PREFILL_INST && nd == 1`；另外检查每个 worker 的 `dp_size`（P 各 2，D 4）。现在的条件在两个 P 实例里少注册一个时也会通过 |
| 62-67 | `nic_tx` 累加 P 节点所有 NIC 的发送字节 | 单节点可用；两节点时 P 节点 NIC 计数仍正确 |
| 68-74 | HCA / TCP 回退计数只看两份日志 | 遍历 |
| 77-84 | **`check "$leg runs DP2 with fp8_e4m3 KV"`，`dp = 2` 写死** | 改成每条腿期望的 DP（P 实例 2，D 4，P DP4 时 4）。现在 D4 一定 FAIL，而 `pipeline_cr.sh:274-276` 要求 `bad == 0`，GATE=0 的轮次会因此被判失败 |
| 87-93 | `gem_procs` 用 `HIP_VISIBLE_DEVICES=$PREFILL_GPUS` 精确匹配进程环境 | 多实例时并集字符串匹配不到任何进程 → FAIL。改成对每个 P 组分别检查 |
| 95-96 | UMBP：grep `prefill.log` 和 `umbp.log` | 遍历 |
| 102-103 | DSpark 只看 decode | 不变 |

`SMOKE_MIN_OK`（`pipeline_cr.sh:276`、`:368`，默认 8）是按"每条腿各一行"数出来的，多实例时 ok 行数会变多，阈值应按实例数算。

### 3.5 `engine/agentx.sh`

| 行 | 现状 | 改法 |
|---|---|---|
| 29 | `dram_gb=${UMBP_GB:-449}` → `TOTAL_CPU_DRAM_GB` | 多 server 时取总和 |
| 54-60 | `PREFILL_NUM_WORKERS=1`、`PREFILL_TP=ngpu(PREFILL_GPUS)`、`DECODE_NUM_WORKERS=1`、`DECODE_EP=1` | InferenceX 按 `NUM_WORKERS × TP` 算 GPU 数（`infx/results/agentic/__init__.py:106-124`）。2×DP2 时 `PREFILL_NUM_WORKERS=2 PREFILL_TP=2`；DEP4 时 `DECODE_EP=4`（只影响元数据，tok/s/GPU 的分母要对：8） |
| 70 | `AIPERF_SERVER_METRICS_URLS` 只有一个 P 端口 | 加上所有 P 端口（否则 server_metrics_export 里没有第二个实例，`compare_runs.py` 的 P 侧指标只剩一半） |

### 3.6 `engine/golden.sh`、`down.sh`、`hang_watch.sh`

- `golden.sh` 只重启 decode 再重启路由器，与 P 实例数无关；路由器重启后要重新从 etcd 发现所有 P worker（smoke 的 worker 数检查会兜住）。
- `down.sh` 删容器即可，不用改；两节点已支持（`nodes` 数组）。
- `hang_watch.sh` 只看 decode，不用改。

### 3.7 arm 与 instr：哪些补丁在 DP4 / TP4 / EP4 下失效

这些模块都在 `world_size != 2` 时**静默退回原路径**（不报错，但收益消失，日志里只有"fallback"计数）：

| 模块:行 | 条件 | 影响的布局 |
|---|---|---|
| `W/instr/fp8_combine_g.py:77` | `group.world_size != 2` | D DPA4+TP4-MoE（k43 起的 D combine） |
| `W/instr/d_moe_overlap.py:173, 274` | `world_size != 2`、`len(sizes) != 2` | 同上（k43 的 D MoE 重叠） |
| `W/instr/d_a4w4_dispatch.py:164, 169` | 同上 | 同上（k38 的 D a4w4 dispatch） |
| `W/instr/p_moe_chunk3.py:430, 436` | 同上 | 只影响 P DP4（2×DP2 不受影响） |
| `W/instr/p_fp4_passthrough.py:154` | 同上 | 只影响 P DP4 |
| `W/instr/p_fp8_combine.py:72` | 同上 | 只影响 P DP4 |
| `W/arms/k38-k24-da4w4.sh`（`DMOE_A4_TAG=a4map4096to2048s` 调优表） | 表按 TP2-MoE 的 per-rank 形状调 | D TP4-MoE 形状不同，查不到表 → 用 AITER 默认启发式 |
| `W/arms/k60-dep2-8a13616.sh` 的 D 参数 | `disabled_routes:["fused_ep8"]`，不设 `expert_perm`（S49 是 EP8 计划），`MORI_SHMEM_HEAP_SIZE=16G`，`DECODE_GMU=0.92` | DEP4：fused_ep8 仍不可用；MegaMoE 的 AITER profile 按每 rank 48 专家（EP8）调，EP4 是 96 个/rank，可能走启发式；MoRI heap 和 GMU 要在 M1 里重新试。DEP8（两节点）：可以打开 fused_ep8 和 S49 `expert_perm`，即 AMD 原配方 |
| `W/instr/d_mori_fp4.py:128` | `num_experts % ep_size` | 384 专家，EP4/EP8 都能整除，可用 |
| `W/instr/dp_never_pause.py`、`vpd_steplog.py`、`uva_vmm.py`、`thp_off.py` | 没有 rank 数假设 | 可用（steplog 只有目录问题，见 §2） |

所以 **D 用主镜像 DPA4+TP4-MoE 时，k50 的 D 优化基本都失效**，想把它们用上，要把 AG/RS 的 2 rank 特化扩成 N rank（每个模块 0.5–2 天，而且未必有收益）。这也是正式对比优先选 DEP4（k62c 系，补丁本来就不按 world_size 2 写）的原因。

---

## 4. 风险

### 4.1 UMBP 和多个 P 实例
- **设备序号冲突**：standalone server 用 `HIP_VISIBLE_DEVICES=$UMBP_GPUS` 看卡，P rank 报的是**自己进程内**的 HIP 序号（`common.sh:96-97` 注释）。两个 DP2 实例都会报 0/1；如果共用一个 `UMBP_GPUS=0,1,2,3` 的 server，第二个实例（物理卡 2,3）会被映射到卡 0,1 → 读写错卡的 KV（不会报错，结果错）。
- **方案 A（M1 用）**：每个实例一个 server（各自 `UMBP_GPUS`、socket、日志），不改 mori/connector。代价：两个池互不可见；一个 session 被路由到另一个实例时，host 层也命中不了（只能重算或从 D 拿不到）。池大小：整节点有 2.88 TB，可以各给 449 GB（总 898 GB），但要看 §4.5 的 GTT 限制。
- **方案 B（之后）**：一个共享 server，P 实例把全局设备号报给 server（加一个 `UMBP_DEVICE_OFFSET` 之类的环境变量，改 UMBPStoreConnector 或 mori 客户端），好处是跨实例前缀可以复用。要改代码、要做正确性单测（写入后由另一个实例读回比对）。
- `start_umbp` 的 `pkill` 和 `rm -f /umbp-host/umbp/*`（`common.sh:93`）会互相杀，必须先改。
- `umbp_avail.py` 把"第一个新出现的 pid"当作 UMBP server，两个 server 时只统计一个（§5）。
- UMBP VMM 池 `UMBP_VMM_NUMA=interleave`：P 全在 NUMA0 时，交错放会让一半 host KV 跨 socket；可在 M2 试 `UMBP_VMM_NUMA=0`（一个变量一轮）。

### 4.2 路由：两个 P 实例之间的 kv-aware 和 session 粘性
- 路由器的 target 是 `(worker, dp_rank)`（`rust/router/src/pool.rs:122-133`，key = `worker_id#dpN`），session 粘性的 lease 也按 target。2×DP2 就是 4 个 target，**粘性能力上没有问题**。
- 风险 1：**负载不均**。`--session-affinity prefill` 会把会话钉在一个 target 上；AgentX 的会话长度差异很大，两个实例的排队可能长期不平衡。P2D2 里只有 2 个 target、两边在同一个 DP 组内互相等（lockstep），不均衡的代价被 DP 同步掩盖了；跨实例时一边空一边排队就直接损失吞吐。需要看 router_picks（`pack_raw.py` 已导出每次 pick）按实例统计，以及 `ROUTER_CAP` 负载上限（r110/r125/r150）是否要重调。
- 风险 2：**跨实例前缀不可见**。kv-aware 只能看到每个实例自己的 GPU 前缀缓存（KV events），方案 A 下 UMBP 也是各自的。一旦粘性被负载上限打破、会话换到另一个实例，就是整段重算（AgentX 的前缀命中率现在 0.98，掉几个点 P 就会明显变慢）。M2 要比较 P 前缀命中率。
- 风险 3：**KV-events 端口冲突**。没给 `--kv-events-config` 时，infera 在启动时用 `free_tcp_port_block(1)` 选端口（`infera/engine/vllm/__main__.py:60-70`），而 vLLM 在模型加载完才 bind，DP 下还会按 rank 往上偏移。两个实例同时启动时可能选到同一个或相邻的端口 → 一个实例的 KV events 丢失，kv-aware 对它退化成随机。解决：每实例显式 `--kv-events-config`，端口固定且间隔 ≥ 10。
- 风险 4：`INFERA_VLLM_MOONCAKE_SERIAL=1`（先 P 后 D）和 `disagg_prefill_dp_rank` 只告诉 decode P 的 rank 号；P 是哪个实例靠 `remote_bootstrap_addr` 区分，所以 bootstrap 端口必须每实例不同（`PORT_SHIFT` 已覆盖）。
- AMD 的经验（p2d2-roofline §4）：多 P 组 + DEP decode 用 ATOMesh `dp_sticky`，比 vllm-router +5.1%、P90 TTFT −46%。我们的路由器已有 session 粘性，能做到多少要测。

### 4.3 端口总表（单节点 p2x2-d4*）

| 用途 | P0 | P1 | D |
|---|---|---|---|
| 服务端口 | 31300 | 31310 | 31301 |
| DP RPC | 29610 | 30610 | 29612 |
| DP master | 29511 | 30511 | 29513 |
| VLLM_PORT | 40000 | 41000 | 42000 |
| Mooncake bootstrap | 28390 | 29390 | 28391 |
| KV events（新增，显式） | 25557 | 25567 | —（decode 关了） |
| etcd / router | 22379(+1) / 28700 | | |

### 4.4 Mooncake 拓扑 json、NIC、NUMA（GPU 4–7）
- 现在的做法是**所有 GPU 共用一张回环 NIC**：`LOOP_NIC=ionic_<第一张 D 卡>`（`cluster.cr.sh:20-22`），原因是每张 ionic 是独立的 rail，`ionic_i` 只能到 `ionic_i`，镜像里的 Mooncake 不能按目的端选 NIC。
- 带宽：Q/020（k50 c1152，P2D2）在 AgentX 104 分钟里 `ionic_6` 发送 21,960 GB，平均约 3.5 GB/s（400G NIC 约 50 GB/s 的 7%）。P4D4 吞吐约翻倍 → 平均约 7 GB/s，峰值可能高几倍，一张 NIC 在平均值上够用，但要在 M1 看 ionic 的 `tx_rdma_retx_bytes`、`req_rx_rnr_retry_err`（Q/020 里已经很大）是否随负载恶化。
- NUMA：按 first-run-slowness 的推断，ionic_0–3 在 NUMA0、4–7 在 NUMA1，GPU 同理。P4D4 时 P（0–3，NUMA0）的 KV 要经过 socket 间互联到 `ionic_4`（NUMA1）。今天的 P2D2 job 多数 P、D 在同一个 socket（如 P 4,5、D 6,7），所以这是新情况。可选 `LOOP_NIC=ionic_0`（让 D 的写入跨 socket）做一次 A/B；先在 M0 里用 `scripts/gpu_topo.py` 确认 GPU→NUMA。
- 拓扑 json（`leg.sh:99-109`）：`cpu:0` / `cpu:1` 按 NIC 列表对半切，前提是列表有 8 项且顺序 = 物理卡号；8 卡单节点可用。

### 4.5 主机内存、GTT、node_prime（8 卡）
- MemTotal 2.88 TB。`p2x2-d4*` 的大头：3 份 Engram host 表 3×188.8 GiB ≈ 609 GB（P0、P1、D 各一份，`cpu_offload` → `dp_shared_memory`，每个引擎一份），加 UMBP（方案 A 2×449 GB = 898 GB），再加引擎 RSS 和 UVA 缓冲 → 约 1.7 TB。全节点内存够用。
- **GTT 是更紧的限制**：engram-cross-leg-share 发现 D 的两张表在创建时都记到 **card1（P 的第一张卡）** 的 GTT 上，g05 里 card1 顶到 1,414 GiB（上限约 1,375–1,511 GiB/卡）。3 个引擎的表如果都记到同一张卡，加上 UMBP（VMM 池）很可能超限。缓解：(a) `instr/engram_xleg.py`（opt 里已有，跨引擎共享一份 Engram 表，可省 2×189 GiB）；(b) 减小 UMBP；(c) M0 先测清楚每张卡的 GTT 记账（host_telemetry 已有 `gtt=`）。
- node_prime：整节点时 keep=50，触碰量约 2.8 TB，比现在的半节点多一倍，耗时也多（`node_prime_ctr.sh` 在容器里、不受 cgroup 限制）；`NODE_COMPACT` 一次 compact 的时间会更长（超时 900 s，要留意）。`MIN_O10_GB` 改成按 NUMA 分开（§1）。
- 首轮变慢问题（first-run-slowness）在 P 的两份 Engram 表都压在 NUMA0 时可能更明显：这正是 M0 要测的。

### 4.6 其他
- **DP 死锁面**：DP4 / DEP4 的 lockstep 组更大，DECODE_HANG 类死锁概率可能上升；`_d_classic_abrt.inc`（经典 HIP graph 执行器）+ `DP_NEVER_PAUSE` 都与 DP 大小无关，继续用。
- **8a13616 镜像的 P**：k60 的 P 去掉了 `p_spf`、`p_smla_rope`，P 每卡比主镜像的 k50 慢；`p2x2-d4ep` 对比 P2D2 基线时，变量里混了"P 换镜像"。同节点基线应选 k62c 的 P2D2（同镜像），而不是 k50。
- 一个 job 一个节点、queue LOCK 的方法不变；8 卡 job 更难排到（整节点空闲才行），queue 里要保证 ≥3 个待跑条目。

---

## 5. 分析脚本

| 文件:行 | 现状 | 改法 |
|---|---|---|
| `W/scripts/steplog_summary.py:28, 38` | 读一个目录的 `steps-r*-*.csv`，按 rank 号分组 | 每个 P 实例单独目录调用（§2），脚本本身不用改；输出标签加实例名 |
| `W/scripts/d_step_bins.py:39` | 读 `steplog-d/steps-r*-*.csv`，按"每 rank 的 running 请求数"分箱 | 每 rank 口径，对 DP4 / DEP4 仍然成立（不同 D 栈按每 rank 请求数对比），不用改。但 `out tok/s per decode GPU` 那列 = 每 rank 吞吐，DEP4 下 rank = GPU，仍然正确 |
| `d_step_bins.py:52` | `decode*.log` 里的 KV 大小 | 可用 |
| `W/scripts/slow_steps.py:83` | glob `steplog-*/steps-*.csv` | 自动覆盖 `steplog-p0/p1`；输出的 leg 名取目录名，可用 |
| `W/scripts/pfull_steps.py:40` | 按 rank 合并 | 和 steplog_summary 一样，按实例目录调用 |
| `W/scripts/compare_runs.py:89-95` | `P_PORT,D_PORT` 恰好两个端口；gauge 按 `(role, engine)` 汇总 | 端口表改成 `P=a+b,D=c`；两个 P 实例的 engine 号都是 0/1，gauge key 要加端口，否则两个实例的 gauge 互相覆盖；直方图按角色合并没问题 |
| `W/scripts/umbp_avail.py:40-56` | 把第一个新出现的 pid 当作 UMBP server；读 `prefill.log` | 改成从 `umbp-p*.log` 取 server pid（或 telemetry 里按命令名），逐个统计；遍历 `prefill*.log` |
| `W/scripts/kfd_evict_summary.py` | 按进程统计 | 可用 |
| `W/scripts/window_metrics.py`、`isl_time_bins.py` | 客户端口径 | 可用 |
| `W/scripts/pack_raw.py` | 打包所有小文件 + router picks | 可用（文件名变多而已）；router_picks 里的 target 已含 worker id，可以直接按实例统计 |
| `W/scripts/kvaware_check.sh:10, 21-22` | `/tokenize` 用一个 P URL；统计 `role=Prefill` 的 pick | 可用；建议加"两个实例都有命中"的打印 |
| `W/scripts/host_telemetry.sh` | 遍历所有 card | 可用 |

---

## 6. 里程碑与工作量

| 步骤 | 内容 | 工作量 |
|---|---|---|
| **M0：8 卡 bring-up（最小）** | `run_queue8.sbatch`（gpu:8、整节点、按 `LAYOUT` 切卡）；`pipeline_cr.sh` 的 132/141-148 行通用化；node_check 内存门限；smoke.sh 的 DP 期望值参数化。布局 **P = 1×DP4（GPU 0–3）+ D = DP4 主镜像（k50 的参数，TP4-MoE）**——kit 的多实例改动都不需要。`STOP_AFTER_SMOKE=1`、burst QOS。同时记录：GPU→NUMA（`gpu_topo.py`）、每卡 GTT、每 NUMA 的 o10、两个引擎的 KV 容量、RDMA 回环（ionic_4）是否通、smoke 的 16k 请求 KV 传输耗时 | 脚本 0.5–1 天，跑 1 个 burst job |
| M1：2×DP2 P + D DEP4 smoke + gate | kit 多 P 实例（leg.sh INST/PORT_SHIFT/kv-events 端口、up.sh 循环、common.sh UMBP socket 与 pkill、smoke.sh、agentx.sh），UMBP 方案 A；arm `k63-p2x2-dep4`（k62c 的 D，去掉 EP2 特有设置，MoRI heap / GMU 重试）；`GATE=1 STOP_AFTER_GATE=1`（准确率 + kv-aware） | kit 1–1.5 天，pipeline 实例循环 0.5–1 天，arm 0.5 天，1–2 个 burst job |
| M2：同节点正式对比 | 一个 8 卡 job 一个队列：k62c P2D2（GPU 4–7，同镜像基线）→ p2x2-dep4 @ 约 2 倍并发 → 并发扫点 → 尾部基线；分析脚本（§5）同步改好 | 分析脚本 0.5–1 天；队列 1–2 天机时 |
| M2b（可选） | D DPA4 + TP4-MoE（主镜像）对比 DEP4；要用上 k50 的 D 补丁需要把 AG/RS 2-rank 特化扩成 N rank | 每个模块 0.5–2 天，收益不确定，建议放在 DEP4 结果之后再决定 |
| M3：UMBP 方案 B（共享 server） | 设备号偏移 + 正确性单测 | 1–2 天 |
| M4：两节点 P8D8 | 见 §7 | 3–5 天 + Mooncake 选 NIC 的补丁（未知） |

**最小的第一个里程碑 = M0**：只验证"8 卡节点上 P4D4 能起来并通过 smoke（RDMA、KV、Engram 不回退、GTT 不爆）"。它不依赖 kit 多实例改动，失败时也能告诉我们是节点/内存问题还是 D4 本身的问题。M0 通过后马上做 M1（这才是要对比的形态）。M0 的 smoke 里"P runs DP2"的检查要先参数化，否则必然 FAIL。

---

## 7. 两节点 P8D8（P 节点 4×DP2，D 节点 DEP8）补充

kit 原生支持 `PREFILL_NODE != DECODE_NODE`（`up.sh:31-33` 按节点起容器，etcd / 路由器 / UMBP 在 P 节点，`on` 函数远程执行），但我们的外层全是单节点假设：

| 位置 | 问题 | 改法 |
|---|---|---|
| `run_queue.sbatch` | `-N 1` | `-N 2 --gres gpu:8 --exclusive`；node_ok / node_prep / node_prime / compact / node_bench 用 `srun --overlap -w <node>` 在两个节点各跑一次；resubmit 时两个节点都要排除 |
| `KIT/common.sh:35-36` `on()` | 远程节点走 `ssh` | spur 计算节点之间可能不允许 ssh；给 `SSH_CMD` 一个 `srun --overlap --jobid=$SLURM_JOB_ID -N1 -n1 -w` 的包装脚本 |
| `cluster.cr.sh:9-12` | `DECODE_NODE=PREFILL_NODE`、IP 从默认路由取 | 由 sbatch 传两个节点名和数据面 IP |
| `pipeline_cr.sh:141-151` | 显存 / 端口检查只在本节点 | 两节点各查一次 |
| `pipeline_cr.sh:128, 161` | `ionic_counters.sh`、`host_telemetry.sh` 只在本节点 | D 节点也跑一份（文件名带节点名） |
| `pipeline_cr.sh:204-207`、`hang_watch2.sh` | `docker exec` 本地容器 | decode 的 hang watch 要在 D 节点起 |
| `queue_loop.sh:69-79` | 只清本节点容器 | 两节点都清 |
| **RDMA rail** | 单节点的"所有卡共用一张回环 NIC"在跨节点不成立；`ionic_i` 只到 `ionic_i`（至少回环如此），Mooncake 不按目的端选 NIC | 先用 `preflight_rdma.sh` 扩展出一个跨节点 8×8 连通矩阵（A 节点 ionic_i → B 节点 ionic_j）。如果是纯 rail（只有 i==j 通）：要么所有卡都用同一个 rail（单 NIC 约 50 GB/s，P8 平均约 14 GB/s，峰值有风险，另一 socket 的卡要跨 socket），要么给 Mooncake 打"按远端 NIC 序号选本地 NIC"的补丁，才能用上 8 个 rail |
| `leg.sh:99-109` 拓扑 json | `RDMA_GPU_NICS` 现在是 8 个同一 NIC | 跨节点按 rail 方案重写：P 节点 `cuda:i -> ionic_<rail(i)>`，D 节点同理 |
| UMBP | P 节点 4 个实例 | 方案 A 就是 4 个 server（每个池更小），方案 B 的价值更大 |
| Engram / GTT | P 节点 4 份表 ≈ 812 GB，NUMA0/1 各两份 | 几乎必须用 `engram_xleg` 共享表，否则 card1 GTT 很可能超限 |
| D 的 DEP8 | 可以打开 `fused_ep8`、S49 `expert_perm`（AMD 原配方） | 新 arm |
| 路由器 | 8 个 P target；负载不均与跨实例重算的风险比 P4D4 更大（§4.2） | 粘性 + 负载上限要重调 |
| AgentX 客户端 | 跑在 P 节点，metrics URL 用 `DECODE_IP` | 已支持；P 节点 4 个端口都要加进 metrics URL |

两节点的前置条件：(1) QOS 允许 2 节点 job；(2) 跨节点 RDMA 连通矩阵；(3) P4D4 已证明 D 的 EP 有收益（x_DEP4）。在这之前不建议投入 M4。

---

## 8. P8D8 M0：两节点 RDMA / Mooncake 连通性测试（12-10，脚本已写，未提交作业）

> 本节的 M0–M3 是 P8D8 自己的里程碑，与 §6 的 P4D4 编号无关。

**为什么先做这个**：单节点流水线从来只走一张回环 NIC（`LOOP_NIC=ionic_<第一张 D 卡>`），跨节点 RDMA 一次也没跑过。已知事实：crusoe 每节点 8 张 ionic（400G，ionic_0–3 在 NUMA0、4–7 在 NUMA1）+ 1 张 mlx5_0（GID[1] 只有 fe80 链路本地地址，不能用）；ionic 的 GID[1] 是全局 IPv6（`fc01:0x00:6x0d:...`，每张 NIC 前缀不同，即每张一个路由 rail），不是 IPv4-mapped；回环时 `ionic_i` 只能到 `ionic_i`。InferenceX 的 MI355X（AMD 集群）配置是 `rdma-gid-index: 1`、`rdma-tc: 104`，预检查 DSCP / PFC / DCQCN（`nicctl`，需要 sudo）。Infera 的 `rocm_rdma_env` 默认设置 `MC_ENABLE_DEST_DEVICE_AFFINITY=1`（选与本端同名的对端 HCA），但 kit 的 `cluster.crusoe.sh` 注释说镜像里的 PyPI Mooncake 不能按目的端选 NIC——两者哪个对，由这次测试回答。

**脚本**：`W/scripts/xnode_rdma.sbatch`（+ `xnode_lib.sh`、`xnode_mc.py`，作业开始时复制到 `logs/xnode-<job>/bin/`）。2 节点、`--gres gpu:8 --exclusive`，全部用 `srun -N1 -w <node> --overlap`（不用 ssh）；每节点一个非特权容器 `lyl-dsv41-xnode-<job>`（`--device /dev/infiniband`、`--cap-add IPC_LOCK`、`--ulimit memlock=-1`，与 kit 的 `start_container` 相同，`--entrypoint ''` 不注入宿主 libionic），`--rm` + 有界的 `sleep`，退出时两节点按名字 `docker rm -f`。每条命令都有 `timeout`。

```
cd /shared_nfs/liyingli/vllm-pd-dpsk/w && sbatch -A amd-agentx -q amd-agentx-qos -t 01:00:00 \
    -x "$(paste -sd, exclude_nodes.txt)" scripts/xnode_rdma.sbatch
```

| 步骤 | 内容 | 输出 |
|---|---|---|
| (a) 清单 | 每节点：RDMA 设备、状态、速率、GID[0–3] 及类型、netdev 的 IPv4/IPv6、路由与 policy rule、GPU/NIC 的 PCI 与 NUMA、`nicctl` QoS/DCQCN（无 sudo 则记录失败）、错误类计数器；容器内工具探测（`ib_write_bw` 是否有、`--tclass`、Mooncake 版本、二进制里是否有 `MC_ENABLE_DEST_DEVICE_AFFINITY` / `MC_IB_TC`、GEM 分配器、GPU 数） | `info-<node>.txt`、`nics-<node>.tsv`、`tools-<node>.txt` |
| (b0) ping 矩阵 | A 的 `ionic_i` netdev → B 的 `ionic_j` GID[1] 地址，8×8 | `ping.tsv` |
| (b) 带宽矩阵 | `ib_write_bw -x 1 -s 1M -D 3`（容器内优先，其次宿主；都没有则改用 Mooncake 主机内存矩阵，每端只放一张 NIC），第 r 轮 A `ionic_i` → B `ionic_(i+r)%8`，每轮 8 对并行（每张 NIC 每端只用一次）；之后对角线再跑一轮 `--tclass=104` | `ib/r*-i*-j*.cli`，summary 里 8×8 GB/s 表 |
| (c) Mooncake GPU→GPU | A GPU0 写 B GPU0..7 各 1 GiB（32 MiB × 32，vLLM MooncakeConnector 的方向：P 写 D），kit 的 env（GEM 分配器、`MC_GID_INDEX=1`、`MC_IB_TIMEOUT=18` 等）+ kit `leg.sh` 的拓扑 json 逻辑；B 端逐块校验；两端记录哪个 ionic 的 tx/rx 字节在动。三种布局：`rail`（两端 per-GPU NIC：`RDMA_GPU_NICS=ionic_0..7`），`rail-destaff`（同上 + `MC_ENABLE_DEST_DEVICE_AFFINITY=1`），`nic0`（两端所有卡都用 ionic_0，即今天单节点做法的跨节点版） | `mc/res-<variant>-b<j>.json` |
| (d) 汇总 | `logs/xnode-<job>/summary.txt`；`logs/summary.log` 一行 `XNODE ...`（ping / ib 矩阵分类 FULL_MESH / RAIL_ONLY / PARTIAL，三种布局各 x/8 与 GB/s） | |

**怎么读结果 / 什么会挡住 P8D8**：

- **全不通**（对角线也不通，或 Mooncake 三种布局都 0/8）：P8D8 直接阻塞，先查 GID / 路由 / PFC（`info-*.txt`），可能需要管理员。
- **FULL_MESH**（64 对都通）且 `rail` 8/8：最简单，P、D 两端都用 per-GPU NIC（kit 拓扑 json 改成 `RDMA_GPU_NICS=ionic_0..7`）即可，不需要改 Mooncake。
- **RAIL_ONLY**（只有同号 NIC 对通，和回环时一样）：P8D8 里任一 P rank 要写任一 D rank，`rail` 布局下 A GPU0（ionic_0）→ B GPU j（ionic_j，j≠0）必然失败（预计 1/8）。这时：
  - `rail-destaff` 8/8 且 B 端 rx NIC = A 端 tx NIC：两端 per-GPU NIC 映射 + `MC_ENABLE_DEST_DEVICE_AFFINITY=1` 可用（B 端用同号 NIC 写入另一张卡的显存，要看 GB/s 是否掉、跨 socket 的那一半卡掉多少）。
  - 只有 `nic0` 8/8：只能所有 KV 走一条 rail（约一张 NIC 的带宽，另一 socket 的卡要跨 socket），或者给 Mooncake 打"按远端 NIC 序号选本地 NIC"的补丁才能用上 8 条 rail。这是 P8D8 的硬阻塞项，要先决定方案再做 M1。
- **对角线带宽**明显低于约 45 GB/s，或 `--tclass=104` 一轮结果不同：先解决 QoS 配置（与 AMD 集群的 tc 104 / DSCP / PFC 对齐），否则 P8D8 的 KV 传输会成为瓶颈。

**后续里程碑（P8D8）**：

| 里程碑 | 内容 |
|---|---|
| M0 | 本节测试：跨节点 NIC 连通矩阵 + Mooncake GPU→GPU，选定两节点的 NIC / 拓扑方案 |
| M1 | 节点 A 上 1×P2，节点 B 上 D8（DEP8，AMD 配方：aiter_mega_moe + MoRI + fused_ep8 + S49 expert placement；从 `arms/k60-dep2-8a13616.sh` 改成 EP8），跨节点 KV；需要 §7 的两节点 sbatch / `SSH_CMD` 走 srun 包装 / D 节点监控，按 M0 结论写拓扑 json。目标：smoke + gate 通过，KV 全程 RDMA |
| M2 | 节点 A 上 4×P2 + 路由器（本计划 §3 / §4 的 kit 多实例改动：INST / PORT_SHIFT / UMBP / 路由粘性），仍为一个 D8 |
| M3 | 正式 P8D8 对 P2D2 的每 GPU 吞吐对比（同镜像基线）；D8 两个变体：mega_moe 对 k62c |

---

## 9. P8D8 M1：节点 A 1×P2 + 节点 B D8（DEP8），两节点流水线（12-10，脚本已写，未提交作业）

M0（job 402294，LOG 12-10 04:51）的结论是本节的前提：ionic 是纯 rail 网络（A 的 `ionic_i` 只能到 B 的 `ionic_i`）；Mooncake 只有在
**两端都按 GPU 写 rail 映射 + device_name 列出全部 8 张 NIC + `MC_ENABLE_DEST_DEVICE_AFFINITY=1`** 时才能从 A 的一张卡写到 B 的任意一张卡
（`rail-destaff` 8/8，22.9–26.1 GB/s；不设亲和只有 1/8）；`ib_write_bw --tclass 104` 从 13–30 GB/s 升到 29–37 GB/s。

### 9.1 布局

| | 节点 A（batch 节点） | 节点 B |
|---|---|---|
| 进程 | P（DP2）+ etcd + UMBP + 路由器 + AgentX 客户端 | D8 = DEP8（TP1×DP8 + EP8） |
| GPU | `PREFILL_GPUS=0,1`（`XN_P_GPUS`） | `DECODE_GPUS=0,…,7`（`XN_D_GPUS`） |
| 镜像 | `infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616`（两条腿同一个镜像；AgentX 客户端仍用 `CLIENT_IMAGE` 旧镜像） | 同左 |
| 服务端口 | 31300 | 31301 |
| DP RPC / DP master / VLLM_PORT / Mooncake bootstrap | 29610 / 29511 / 40000 / 28390 | 29612 / 29513 / 42000 / 28391 |
| etcd / 路由器 | 22379(+1) / 28700 | — |
| Mooncake 拓扑 json | `mc-topo-prefill.json`：cuda:0→ionic_0，cuda:1→ionic_1 | `mc-topo-decode.json`：cuda:i→ionic_i |
| 日志 | `prefill.log`、`steplog-p/`、`trace-p/`、`host-telemetry.txt`、`ionic-<tag>-A.txt`、`docker-ctr.log`、`hang-dumps-prefill/`、`umbp.log`、`router.log` | `decode.log`、`steplog-d/`、`trace-d/`、`host-telemetry-B.txt`、`ionic-<tag>-B.txt`、`docker-ctr-B.log`、`hang-dumps-decode/` |

两个节点都写同一个 NFS 上的 `LOG_DIR`（`w/logs/<RUN>`），分析脚本照旧在 A 上跑。

为什么两条腿用同一个镜像：P 和 D 之间的 MooncakeConnector 握手、Mooncake 版本（8a13616 上是 PyPI 0.3.14）、instr 的挂载目录
（`SP`，8a13616 是 python3.14）必须一致；所以"k50 的 P"在这里是 **k50 的 P 在 8a13616 上能跑的版本** = k60 的 P（k45 的 P 去掉
`p_spf` / `p_smla_rope`，原因见 dep-decode-bringup §2）+ k50 唯一的 P 改动 `--long-prefill-token-threshold 8192`。混合镜像（P 用
9c1d45c2）没有做：要改 kit 的单一 `INFERA_IMAGE` / `CTR_MOUNT_EXTRA`，还要验证两个 vLLM 版本之间的 KV 握手。

### 9.2 文件

| 文件 | 内容 |
|---|---|
| `W/run_queue_xn.sbatch`（新） | 两节点版 run_queue.sbatch，`#SBATCH` 头与 M0 的 `xnode_rdma.sbatch` 相同（`-N 2 --ntasks-per-node=1 --gres gpu:8 --exclusive`）。A = batch 节点，B = 另一个节点。两个节点各跑 node_ok（不通过 → 排除该节点重提，`busy-ours` / 内存碎片不写入 exclude 列表）→ 并行 node_prep（两边都要把权重放到本地 NVMe）→ 两边 node_prime + compaction + 每 NUMA order-10 检查 → `queue_loop.sh`（`QL_PIPELINE=pipeline_xn.sh`、`XN_DECODE_NODE=B`）→ 退出时两边删除我们的容器 |
| `W/scripts/queue_loop.sh`（只加了环境变量开关） | `QL_PIPELINE`（默认 `pipeline_cr.sh`）决定快照和执行哪个 pipeline；`XN_DECODE_NODE` 非空时，每个条目前后也清理 B 上的容器 / UMBP 目录 / 残留监视进程。两个变量都不设时，行为与原来逐字节相同（diff 只有这三处） |
| `W/scripts/pipeline_xn.sh`（新） | pipeline_cr.sh 的两节点版（§9.3） |
| `W/scripts/cluster_xn.sh`（新） | cluster.cr.sh 的两节点版：`PREFILL_NODE/IP`=A、`DECODE_NODE/IP`=B，`SSH_CMD=xn_on.sh`，`RDMA_IB_DEVICES=RDMA_GPU_NICS=ionic_0..7`（kit leg.sh:99-109 的拓扑 json 由它生成，按物理卡号映射），`MC_ENV_EXTRA="MC_IB_TIMEOUT=18 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TC=104"`（`XN_MC_TC=` 置空即不设 tc） |
| `W/scripts/xn_on.sh`（新） | kit 的 `SSH_CMD`：本节点直接 `bash -c`，另一节点 `srun -N1 -n1 -w B --overlap --quiet bash -c "CMD" </dev/null`（与 M0 相同的调用；有 `XN_ON_TIMEOUT` 上限）。kit 一个文件都没改 |
| `W/scripts/xn_node.sh`（新） | 每个节点上的步骤（nodeok / prep / memprep / imgload / gpufree / ports / ionic / telemetry / hangwatch / ctrlogs / killwatch / cleanup / s49），A 本地跑，B 经 xn_on.sh 跑，避免多层引号 |
| `W/scripts/sync_repo_cr.sh`（追加一行） | 同步时也复制 `run_queue_xn.sbatch` |
| `W/arms/x01-p2-d8dep8mega.sh`、`W/arms/x02-p2-d8dep8k62c.sh`（新） | §9.4 |
| `W/queue/X/010-*.sh`、`020-*.sh`、`030-*.sh`（新） | §9.5 |

### 9.3 pipeline_xn.sh 与 pipeline_cr.sh 的差异

1. **镜像在两个节点都要有**：先在子 shell 里 source 一次 arm 得到 `IMAGE`，然后两边并行 `docker load`（缺镜像 → `NOT STARTED`，queue_loop 会放回重试）。
2. **跨节点 Mooncake 预检（`XN_PREFLIGHT=1`）**：复用 M0 的 `xnode_lib.sh` / `xnode_mc.py`，但用**本次部署的镜像**（M0 用的是 9c1d45c2 镜像）和本次的 NIC 设置：A 的第一张 P 卡往 B 的 8 张 D 卡各写 1 GiB 并逐块校验。先测 `tc`（rail 映射 + 目的网卡亲和 + `MC_IB_TC=104`），不是 8/8 再测 `notc`；`notc` 通过就去掉 tc 继续跑（summary.log 会写明）；两个都不过 → `XN INFRA FAIL`，不起服务。约 3–5 分钟。
3. **S49 专家放置**：`XN_EXPERT_PERM=auto` 时在镜像里找 `*S49*.npz` / `expert_plan*`（同时把 vLLM / amd-kernels 里读取 `expert_perm` 的代码行写到 `analysis/s49-probe.txt`）；也可以用 `XN_EXPERT_PERM=<容器内路径>` 直接指定，或 `XN_S49_FILE=<宿主文件>` 挂载进去。结果写到 arm.sh 的第一行，两条腿各自 source 时得到相同参数；找不到就用默认放置，并在 summary.log 里写明。
4. **每个节点分别检查**：腿所在节点的显存（每卡 ≥ 250 GiB）和端口（按 §9.1 的端口表）；ionic 计数器、host telemetry、容器日志、decode 的 hang watch 都在 B 上也跑一份（后台的 srun 在退出时会被杀掉，B 上的残留进程用 `killwatch` 再清一次）。
5. **smoke 判定**：kit 的 smoke.sh 写死了"decode runs DP2"，这一行换成"decode runs DP<D 卡数> with fp8_e4m3 KV"（从 decode.log 读）。另外加一条**跨节点 RDMA 检查**：smoke 前后各取一次两个节点的 ionic 计数器，要求 A 的 `tx_rdma_ucast_bytes` 和 B 的 `rx_rdma_ucast_bytes` 都增加 ≥ 10 MB，且承载流量的 rail（≥ 5% 字节的 NIC）两边一致；同时列出 B 上增加的 retx / err 计数器。两条腿日志都必须是 Mooncake RDMA（不允许 TCP），并打印 `Found N HCAs`。rail 检查失败、且不是引擎挂掉 → `XN INFRA FAIL`。AgentX 结束后同样打印一次整段 AgentX 的 rail 流量。
6. 门禁和以前一样：gsm8k + needle 16k/64k/128k、kv-aware 检查，通过后打印 `XN GATE PASSED`，然后 golden 重启 decode（在 B 上）→ JIT 预热 → AgentX。
7. 分析：与 pipeline_cr 相同，另外加 `d_step_bins.py`（D 步长按每 rank running 数分箱，DEP8 下每 rank 仍然 = 每 GPU）。`XN_WIN`（默认 "1200 2400"）同时决定 window_metrics 和 d_step_bins 的窗口；短跑用 "300 1200"。AgentX 引擎挂掉后的重试改为按作业剩余时间判断（原来按 6 h 作业写死）。

### 9.4 两个 arm

**x01-p2-d8dep8mega**（P = k50 的 P；D8 = AMD 的 DEP8 decode 配方）：

| 项 | x01 | 来源 |
|---|---|---|
| MoE | `--enable-expert-parallel --all2all-backend mori --moe-backend aiter_mega_moe` | #5195 / #5383 |
| amd_kernels | 全部路由打开（**包括 fused_ep8**，k60 在 EP2 时不得不关掉），`serving_transient_gib 4`，`expert_perm` = S49（若在镜像中找到） | #5195 / #5383 decode |
| MoRI 堆 | `MORI_SHMEM_HEAP_SIZE=16G` | #5383 decode |
| GMU | 0.88 | #5383 decode |
| max-num-seqs | 72（72 × 8 rank = 576 ≥ c512） | #5383 decode |
| MNBT | 1024 | #5383 decode |
| CUDA graph | 每 (1+k) 一档，最大 max-num-seqs × (1+k)：k=2 时 3, 6, …, 216（AMD k=5 时是 6, …, 432），FULL_DECODE_ONLY | #5383 decode 的做法，按我们的 k 换算 |
| 其他 env | `VLLM_RPC_TIMEOUT=600000`，`VLLM_RANDOMIZE_DP_DUMMY_INPUTS` 取默认 0 | #5383 |
| 保留我们的设置 | DSpark k=2 + golden AL 2.43；KV fp8_e4m3；Engram `cpu_offload`（AMD 单节点 DEP8 是 HBM + `embedding_across_dp`，算另一个变量）；D_PSI 2；classic HIP graph + abrt | |

去掉的 k50 decode instr（全部去掉，原因与 k60 在 EP2 时相同）：`d_a4w4_dispatch` + a4w4 专家 + dmoe 表（TP2-MoE 的 all-gather 直通和 TP2 形状，MegaMoE 自己做 dispatch 和专家计算）；`fp8_combine_g` + `d_moe_overlap`（改的是 TP-MoE 的 reduce-scatter，EP 没有 RS）；`d_topk_single`、`d_smla_flydsl`（8a13616 上由 amd_kernels 的 indexer / sparse_mla 路由替代；其 FlyDSL 覆盖文件是 python3.12 路径）；`d_alloc_cushion`（为 TP2 在 GMU 0.945 时的 verify 行增长设计，GMU 0.88 有余量）；D 上的共享专家流参数和 aux 优先级（TP-MoE 路径；MegaMoE 把共享专家融合了）；`dp_never_pause`（8a13616 上不用，`_c30.inc` 已设 0）。

**x02-p2-d8dep8k62c**：x01 去掉 `--moe-backend aiter_mega_moe`，换成 k62c 的 decode MoE：aiter fused_moe a4w4 专家（`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`，MoRI 要求关掉融合共享专家）+ MoRI EPv1 + `d_mori_fp4`（FP4 dispatch + p2p combine）。`fused_ep8` 保持关闭（它是 MegaMoE 的单 launch kernel，换了 MoE 后端就没有可融合的对象，打开反而会绕过 d_mori_fp4 改过的 MoRI handle）；默认不用 S49（`X02_S49=1` 可试；S49 是为 MegaMoE EP8 布局做的置换，a4w4 + MoRI 路径是否认它没有验证）。d_mori_fp4 只在 EP2 上单测过，但代码与 world size 无关（容量 = 8 × MNBT 1024 = 8192 行，与 k61 的 2 × 4096 相同）。

### 9.5 队列 X 与并发选择

| 条目 | 内容 | 预计（min） |
|---|---|---|
| 010-x01-bringup-c512-short | x01 完整门禁 + **短打分窗口**（DURATION 1200 s，每 lane 1 个 warmup 请求，c512），先在两节点上把打分 / 分析的路径跑通，不算正式点。失败时：`XN INFRA FAIL`（预检 / RDMA / 非 decode 侧）→ 写 `queue/X/PAUSE`，作业在本条结束后退出、释放两个节点；decode 侧失败 → 把 020 挪到 `queue/X/parked/`，接着跑 030（x02 的 MoE 路径不同）；`NOT STARTED` → 不做判断，由 queue_loop 重试 | 200 |
| 020-x01-c512 | x01 正式一小时 @ c512 | 250 |
| 030-x02-c512 | x02 正式一小时 @ c512（同一对节点，与 020 按每 rank running 分箱比较 D 步长） | 250 |

**为什么是 c512**：1 个 P2 给 8 张 decode 卡供数，P 按构造就是瓶颈（P2D2 里 decode 只有 2 张卡，P 在 c960–c1152 已经 90–97% 忙）。
再提高并发只会拉长 P 的排队和 TTFT（P2D2 c768 的冷启动第一波在一个 P2 上就要约 1,800 s），吞吐不会增加。c512 正好是 AMD 自己 DEP8
decode 的规模（#5383：72 × 8 = 576 ≥ 512），每个 D rank 约 64 个 running 请求（k=2 时每步 ≤ 216 行，在 amd_kernels 所有路由的
1024 行门限和已建的 graph 内），P 的负载也落在 k50 P2D2 有 steplog 数据的区间。M1 在这个点上测：P 饱和时的吞吐（P 忙碌比例、P 队列、
TTFT）、D8 在低负载下按 running/rank 的步长、跨节点 KV 传输是否健康（每 rail 的 tx/rx、retx、"Timeout waiting for P side ready"）。
它**不是**和 P2D2 的每 GPU 对比（10 张卡、P 受限），那是 M3。

提交命令（未提交；需要 agentx QOS 的 2 节点名额，作业约 12–13 h）：

```bash
cd /shared_nfs/liyingli/vllm-pd-dpsk/w && sbatch -A amd-agentx -q amd-agentx-qos -t 16:00:00 -J lyl-dsv41-xq-X \
    -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,QUEUE=X run_queue_xn.sbatch
```
提交前：在 COORDINATION.md 的 p8d8 行更新为 M1 进行中，并用 `scripts/commit_push.sh` 提交（会同步 arms / scripts / queue 和 run_queue_xn.sbatch）。
如果 010 写了 `queue/X/PAUSE`，先看原因，删掉 PAUSE 再重提。

### 9.6 已验证 / 未验证

已验证（登录节点，离线）：
- 所有新脚本 `bash -n` 通过；`queue_loop.sh` 的 diff 只有三处由环境变量控制的改动。
- 两个 arm 在 `_c30.inc` 之后 source，打印出的 P / D 参数与上表一致（P：k60 的 P + long-prefill 8192；D：DEP8 参数、graph 列表 3…216、kernel-config；x02：去掉 mega_moe、加 a4w4 / d_mori_fp4、fused_ep8 关闭、不带 expert_perm）；GATE 被 k38 强制为 1。
- 用打桩的 docker / srun / kit 包装把 pipeline_xn.sh 从头跑到尾：镜像加载 → S49 探测 → 两个节点的显存 / 端口检查 → up → RDMA 日志检查 → smoke 判定（用 k62c 的真实 smoke.log + 假的 DP8 decode 日志：11 ok）→ 门禁 → golden → AgentX → 分析 → 打包 → 退出时清理后台进程（没有残留）；预检失败路径（tc → notc → `XN INFRA FAIL`）也走通。跨节点 rail 检查用合成计数器单测过（5% 阈值过滤掉控制流量）。

未验证（都要等真机）：
- `srun --overlap` 作为 kit 的 SSH_CMD：wait_leg 每 15 s 两次 srun，起服务的一小时内约几百个 step；后台长时间 step（telemetry / hang watch）；step 数或速率是否受 spur 限制。
- **8a13616 镜像上的跨节点 Mooncake**（M0 用的是 9c1d45c2 镜像，两边都是 Mooncake 0.3.14，但不是同一个构建）——由预检覆盖；`MC_IB_TC=104` 对 Mooncake 是否生效（M0 只在 ib_write_bw 上验证过 tc）——预检失败会自动回退。
- 8 张 NIC 都注册大块 KV：D 每 rank 约 150+ GiB KV × 8 张 NIC（1 GiB 一个 MR）、P 每 rank 约 80 GiB × 8，注册时间和 ionic 的 MR 数上限都没测过（M0 只注册了 1 GiB）。
- 目的网卡亲和下实际走哪几条 rail：按 Mooncake 的语义，P 的两张卡（rail 0、1，NUMA0）会通过 B 的 ionic_0/1 写入 B 的全部 8 张卡（其中 4 张在 NUMA1，跨 socket）；M0 的计数器显示 A gpu0 实际走了 ionic_5/6，说明选择逻辑和我们的理解不完全一致。smoke 的 rail 检查会把实际情况打印出来。
- DEP8 本身：MegaMoE + fused_ep8 在 k=2、MNBT 1024、72 seqs、显式 graph 列表下能否起来；S49 的 npz 是否在镜像里、`expert_perm` 要的是路径还是名字（`analysis/s49-probe.txt` 会给出读取它的代码）；MoRI 堆 16G 是否够；GMU 0.88 + Engram cpu_offload 时的 KV 容量。
- x02：d_mori_fp4 在 EP8（每 rank 48 个专家）上没跑过。
- 跨节点 TCP：etcd 22379、路由器→D 31301、D→P 的 Mooncake bootstrap 28390、DP 端口在两台机器之间是否放通（M0 只验证了 Mooncake 握手用的 17100+ 端口）。
- 作业头只有 `--exclusive`（与 M0 一样，没有 `--mem`）：batch step 的内存上限取决于集群默认值；重的东西都在容器里，分析脚本较轻。

### 9.7 风险

1. **DEP8 配方细节**（最可能卡住的地方）：fused_ep8 / S49 / MoRI 堆 / graph 列表之间的约束，只在 AMD 的 k=5 配方上验证过；k=2 时 graph 尺寸、MNBT 1024 与 MegaMoE 容量的关系要看启动日志。缓解：010 是短跑，decode 侧失败会自动 park 020，转去跑 x02；各个参数都有 `X_*` 开关。
2. **跨节点 Mooncake 在 8a13616 上的行为和 MR 规模**：预检只证明了 1 GiB 能写通；真正的 KV 注册量大两个数量级。如果注册太慢或超出 MR 上限，可以把 `XN_NICS` 缩小（例如 D 端只用 P 实际用到的 rail），但那需要拓扑 json 与之配合，要先看 M1 的日志。
3. **用 srun 远程控制的稳健性**：step 太多、srun 卡住（每次调用都有 `XN_ON_TIMEOUT` 上限）、作业被抢占时 B 上残留容器（退出 trap 和 queue_loop 的 B 端清理会处理；容器名前缀 `lyl-dsv41`）。
4. **P 是瓶颈**：M1 的端到端数字主要反映 1 个 P2 的能力，D8 只能拿到低负载下的步长；D8 在高负载下的能力要到 M2 才能测。
5. **DP8 lockstep 卡死**：DP 越大，等最慢 rank 的面越大；decode 的 hang watch 在 B 上跑（经 srun），卡死时 300 s 后引擎被杀，AgentX 阶段会按剩余时间重部署一次。
6. **rail 集中**：目的网卡亲和让 KV 只走 P 卡所在的 rail（M1 是 2 条）；带宽足够（每条约 25 GB/s，P2 平均需求约 3.5 GB/s），但 B 端 NUMA0 的 NIC 写 NUMA1 的 GPU 要跨 socket；M2 的 4×P2 会用满 8 条 rail。

### 9.8 M2（节点 A 上 4×P2）如何在此基础上扩展

- 节点和作业层不用再改：run_queue_xn.sbatch、queue_loop 的 B 端清理、xn_on / xn_node、预检、rail 检查、B 端监控都直接复用。
- **kit 的多 P 实例**（§3 的改动仍然需要，这是 M2 的主要工作）：leg.sh 的 `INST` / 每实例日志和 cmd 文件 / `mc-topo-$INST.json` / 显式 kv-events 端口；up.sh 按 `PREFILL_GPU_GROUPS` 循环起 P（`PORT=31300+10*i`、`PORT_SHIFT=1000*i`）和 UMBP（方案 A：每实例一个 socket）；common.sh 的 `start_umbp` 不能再 `pkill` 所有 server；smoke.sh / agentx.sh 的 P 端口和 GPU 数。
- **pipeline_xn.sh 的改法**：`L_*` 表已经按腿组织，M2 把 prefill 一行展开成 p0…p3（各自的 GPU 组、端口、内部端口 +1000*i、日志 `prefill-p<i>.log`、steplog-p<i>/、hang watch），显存 / 端口检查、RDMA 日志检查、`kv()`、`died_legs`、stall watch、profile 都改成遍历这张表；smoke 判定里"prefill runs DP2"每个实例各检查一次；compare_runs 的端口表要能接受多个 P 端口（§5）。
- **网络**：P 实例 i 用 GPU 2i、2i+1 → rail 2i、2i+1，8 条 rail 全部用上（每条 rail 对应一张 B 端 NIC），带宽余量充足；rail 检查自然覆盖 8 条 rail。
- **内存 / GTT**：A 上 4 份 Engram 表约 812 GB（NUMA0、NUMA1 各两份），几乎必须先用 `engram_xleg` 共享表，否则 card1 的 GTT 很可能超限（§4.5）；UMBP 方案 A 是 4 个较小的池，或做方案 B（共享池）。
- **D8 参数要跟着放大**：M2 的并发大约是 M1 的 4 倍（约 c1536–2048），max-num-seqs 72 不够，需要按 c/8 × 余量重设（以及对应的 graph 列表上限和 MoRI 容量），并检查每步行数是否越过 amd_kernels 的 1024 行门限。
- 路由器：4 个 P worker × 2 rank = 8 个 target；会话粘性 + 负载上限（ROUTER_CAP）要重新调；AgentX 的 metrics URL 要包含 4 个 P 端口。

---

## 10. 全规模阶段：节点 A 四个 prefill 实例 + 节点 B 一个 8 卡 decode（12-10，脚本已写，未提交作业）

前提是 §8 的跨节点结论（ionic 是纯 rail 网络；Mooncake 必须两端按 GPU 写 rail 映射、device_name 列出 8 张 NIC、
`MC_ENABLE_DEST_DEVICE_AFFINITY=1`；`MC_IB_TC=104`）和 §9 的两节点作业层（`run_queue_xn.sbatch`、`xn_on.sh`、`xn_node.sh`、
`cluster_xn.sh`、Mooncake 预检、smoke 的跨节点 rail 检查）。本节把节点 A 从 1 个 prefill 扩成 4 个，decode 按满负载重新配置。
作业层、`queue_loop.sh`、`pipeline_xn.sh` 都没改；kit 的改动全部由新环境变量打开，不设时行为不变（§10.7 有逐字节对比）。

### 10.1 布局

| | 节点 A（batch 节点） | 节点 B |
|---|---|---|
| 引擎 | 4 个独立 prefill 实例，各 DP2，用当前最佳 P2D2 配置（k50）的 prefill 配方 | 1 个 8 卡 decode 实例（三种 decode 之一，§10.5） |
| GPU | 实例 p0…p3 = GPU (0,1) (2,3) (4,5) (6,7)（`PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7"`） | 0–7 |
| 其他 | etcd、1 个路由器（kv-aware + prefill 侧会话粘性，`SESSION_AFFINITY=prefill`；4 实例 × 2 rank = 8 个 target）、每实例 1 个 UMBP server、AgentX 客户端 | — |
| 网络 | 实例 i 的两张卡走 rail 2i、2i+1，8 条 rail 全部用上（拓扑 json 按物理卡号：`mc-topo-prefill-p<i>.json`） | 每卡自己的 rail |

每个实例的端口（实例 i；内部端口用 kit 已有的 `PORT_SHIFT = 1000*i`，vLLM 会从这些端口往上连续占用，所以步长取 1000）：

| 用途 | p0 | p1 | p2 | p3 | decode（节点 B） |
|---|---|---|---|---|---|
| 服务端口（`PREFILL_PORT + 10*i`） | 31300 | 31310 | 31320 | 31330 | 31301 |
| DP RPC / DP master | 29610 / 29511 | 30610 / 30511 | 31610 / 31511 | 32610 / 32511 | 29612 / 29513 |
| VLLM_PORT / Mooncake bootstrap | 40000 / 28390 | 41000 / 29390 | 42000 / 30390 | 43000 / 31390 | 42000 / 28391 |
| KV events（显式 `--kv-events-config`，DP rank r 用 +r） | 25557 | 25567 | 25577 | 25587 | 关 |
| 日志 / 命令 / 拓扑 | `prefill-p0.log` / `.cmd` / `mc-topo-prefill-p0.json` | … | … | … | `decode.log` … |
| UMBP | socket `standalone-p0.grpc.sock`，`umbp-p0.log` | … | … | … | — |
| steplog / trace / hang dump | `steplog-p0/`、`trace-p0/`、`hang-dumps-prefill-p0/` | … | … | … | `steplog-d/` … |

p2 的 VLLM_PORT 42000 与 decode 相同，但两者不在同一节点，不冲突。

### 10.2 kit 多实例改动（`KIT/engine/*.sh`、`common.sh`，开关 = `PREFILL_GPU_GROUPS`）

| 文件 | 改动（不设新变量时与原来相同） |
|---|---|
| `common.sh` | `UMBP_SOCK` 的文件名取 `${UMBP_SOCK_NAME:-standalone}`；`start_umbp` 在设了 `UMBP_SOCK_NAME` 时只 `pkill -f '[u]mbp_standalone_server <自己的 socket>'`、只删自己的 socket（原来的 `pkill` 全部 server + `rm -f /umbp-host/umbp/*` 会把别的实例一起杀掉），日志用 `${UMBP_LOG:-umbp.log}`，存活检查也只看自己的 server |
| `engine/leg.sh` | 新增 `INST`（默认 = `ROLE`）：腿日志 `$INST.log`、命令文件 `$INST.cmd`、拓扑 json `mc-topo-$INST.json` 按实例命名（原来 4 个实例会互相覆盖拓扑 json，而且内容不同）；新增 `KV_EVENTS_PORT`：prefill 显式传 `--kv-events-config {"endpoint":"tcp://*:<port>","topic":"kv-events",...}`（infera 的 `explicit_kv_events_port` 认这个参数并按它注册，不再在启动时自选端口，避免 4 个实例同时启动时选到同一个端口） |
| `engine/up.sh` | 设了 `PREFILL_GPU_GROUPS` 时：4 个 UMBP server 并行启动（各自 `UMBP_GPUS=<组>`、socket、日志、`UMBP_GB_PER_INST`），全部 listening 后再起腿；prefill 实例逐个启动（间隔 `PREFILL_INST_STAGGER_S`=10 s），各自 `INST=prefill-p<i> GPUS=<组> PORT PORT_SHIFT UMBP_SOCK_NAME KV_EVENTS_PORT`；`wait_leg` 对每个实例各等一次，任何一个失败就报 `prefill instance prefill-p<i> never became ready`（decode 失败的报错文字不变，流水线据此区分 decode 侧失败） |
| `engine/smoke.sh` | 多实例时：路由器必须恰好看到 N 个 prefill + 1 个 decode worker（原来是 ≥1 + ≥1）；每条腿按自己的 GPU 数检查 DP（实例 DP2、decode DP8；原来写死 DP2）；GEM 进程、UMBP 接线、HCA / TCP 回退按实例逐个检查 |
| `engine/agentx.sh` | 多实例时：`PREFILL_NUM_WORKERS=4 PREFILL_TP=2`，4 个 P 端口都进 `AIPERF_SERVER_METRICS_URLS`，`TOTAL_CPU_DRAM_GB = UMBP_GB_PER_INST × 4`；`DECODE_EP=${AGENTX_DECODE_EP:-1}`（DEP8 的 arm 设 8；InferenceX 按 `NUM_WORKERS × TP` 算 GPU 数，EP 不参与，分母仍是 4×2+8=16） |
| `golden.sh`、`down.sh`、`accuracy.sh` | 不用改（golden 只重启 decode 和路由器，路由器从 etcd 重新发现 4 个实例） |

### 10.3 主机内存与 GTT（节点 A）

- 每个引擎的 Engram host 表 = 2 张 × 94.42 GiB = **188.83 GiB（202.8 GB）**。§7.2 / engram-cross-leg-share §7.2 的实测：在 amdgpu 6.16.13 上，
  `hipMemCreate` 不管指定哪个 NUMA、哪张卡，**内存都落在 NUMA 0，创建都记在 card1 的 GTT 上**；每个映射它的进程再在自己的卡上记一次。
  UMBP 的 VMM 池用同一个 API，g05 的数字说明它也整池记在 card1 上。
- 不共享：card1 ≈ UMBP 池 + 4 × 189（创建）+ GPU0 自己的映射 189 + UVA 缓冲 ≈ UMBP + 945 GiB。即使 UMBP 总量只给 800 GB（745 GiB），
  card1 也要 ~1,690 GiB，**超过 crusoe 每卡 1,375 GiB 的 GTT**；NUMA 0（约 1,440 GB）要放 800 + 811 GB，也放不下。
- 共享（`instr/engram_xleg.py`，由 AUS 的 a08 引入，GPU 单测 20/20）：第一个拿到锁的实例创建两张表并提供 FD，其他 3 个实例 attach 并抽样
  64 行与自己的 checkpoint 比对。card1 ≈ 745（UMBP）+ 189（一次创建）+ 189（GPU0 的映射）+ ~25（UVA）≈ **1,150 GiB**，有 ~225 GiB 余量；
  NUMA 0 ≈ 1,030 GB，余 ~400 GB。8a13616 和 9c1d45c2 两个镜像里 engram_xleg 改动的代码（`engram_host_table.py`、`DPSharedEngramStorage`）
  逐字节相同（`src/img*` diff），所以两种镜像都能用。decode 在节点 B，本来就是一个 DP8 组共享一份表，不需要改。
- **UMBP 每实例 200 GB，总量 800 GB**，与 P2D2 一个池的总量相同，但每个实例只能看到自己的 200 GB（今天 P2D2 的 P 有 800 GB）。
  会话粘性让同一会话留在同一实例，命中主要靠自己的池；池小 4 倍会不会让前缀命中率下降，要看 bring-up 的命中率和 `umbp-avail.txt`。
  共享一个 server（§4.1 方案 B，需要设备号偏移）是之后的改进项。
- 流水线检查：`[engram_xleg]` 创建恰好 2 张（一个实例）、attach 2×3 张、没有 FALLBACK，否则 `XN INFRA FAIL`（`XNF_XLEG_REQUIRED=0` 可放行）；
  up 之后在 summary.log 打印 card1 的 GTT，host monitor 每 5 分钟记录每个 NUMA 的 MemFree。

### 10.4 流水线 `W/scripts/pipeline_xnf.sh`（新文件；`pipeline_xn.sh` 不动）

queue 条目里写 `QL_PIPELINE=pipeline_xnf.sh`（`queue_loop.sh` 先 source 条目、再按 `QL_PIPELINE` 拍快照），所以 `run_queue_xn.sbatch`、
`queue_loop.sh` 都不用改。与 `pipeline_xn.sh` 的差别：

- 实例表：`PREFILL_GPU_GROUPS` → 实例名 `prefill-p<i>`、端口、内部端口、KV events 端口；`PREFILL_GPUS` = 并集。
- arm.sh：steplog / profiler 目录按实例（`steplog-p<i>`、`trace-p<i>`，leg.sh 在 `set -u` 下 source arm.sh，所以通过 `_xinst=${INST:-prefill}` 取实例名）；
  `XNF_ENGRAM_XLEG=1` 时给 prefill 加 engram_xleg 的环境变量并挂载 `instr/engram_xleg.py`（从 AUS 目录复制到 crusoe 的 `w/instr/`）。
- 逐实例循环：空闲显存、端口（4 个实例的服务 / 内部 / KV events 端口）、RDMA-only、Engram 回退、KV 大小、传输与 graph、hang watch
  （`hang-dumps-prefill-p<i>`）、`died_legs`、AgentX 的卡死监视（所有 P 端口 + decode）、profile（每个实例 5 s，再 decode 3 s）、try1 / ax-try1 的文件搬移。
- smoke：kit 在多实例模式下自己检查 4+1 个 worker 和每条腿的 DP；流水线照旧替换 decode 的 DP 行、加跨节点 rail 检查；GATE=0 时的最少 ok 行数
  `SMOKE_MIN_OK = 3N+6`（N=4 时 18）。
- 负载均衡：从 router.log 的 `picked=<ip>:<port>#dp<r>` 统计每个 target 的 prefill pick（门禁时一次、AgentX 一次，`analysis/router-picks.txt`），
  加上 compare 里每个实例的 running / waiting gauge。
- 分析：`steplog_summary.py` 每个实例一份；`compare_runs.py` 支持 `P0+P1+P2+P3,D` 端口格式（gauge 按实例 P0…P3，直方图合并为 P；旧格式输出不变，
  用 cr-Q-020 的真实 CSV 对比过）；`umbp_avail.py` 新增第 3 个参数 N（N 个 server 逐个统计；不给时输出与原来逐字节相同）。
- 预检：仍是 A 的一张卡写 B 的 8 张卡（`XNF_PF_A_GPU`，默认第一张 P 卡）；4 个实例实际用到哪些 rail 由 smoke / AgentX 的 rail 检查打印。

### 10.5 三种 decode

| | AMD 原配方 decode | 我们的 decode | 放大基线 decode |
|---|---|---|---|
| arm | `arms/full-p2x4-d8-amd-recipe.sh` | `arms/full-p2x4-d8-our-a4w4-mori-fp4.sh` | `arms/full-p2x4-d8-scaled-baseline-tp8moe.sh` |
| 镜像（两节点同一个） | 8a13616 | 8a13616 | 主镜像 9c1d45c2 |
| prefill | 当前最佳配置的 prefill 在 8a13616 上能跑的版本（去掉 p_spf / p_smla_rope，§9.1） | 同左 | 当前最佳配置的完整 prefill |
| decode 并行 | DP8 注意力 + EP8 | DP8 注意力 + EP8 | DP8 注意力 + MoE 在 8 个 rank 上张量并行（vLLM 不开 EP 时的默认：每层 all-gather 8 个 rank 的 token，各算 1/8 宽，再 reduce-scatter） |
| MoE | MegaMoE + MoRI + fused_ep8 + S49 专家放置 | aiter a4w4 专家 + MoRI EPv1 + FP4 dispatch + p2p combine（`d_mori_fp4`），fused_ep8 关，默认放置 | aiter a4w4 专家（TP8） |
| max-num-seqs / rank | 512（AMD 72） | 512 | 512（与今天相同） |
| MNBT | 2048 | 2048 | 4096（与今天相同） |
| CUDA graph | 3, 6, …, 96，之后每 24 行到 1,536（92 个尺寸，`arms/_full_d8_graphs.inc`），FULL_DECODE_ONLY | 同左 | 今天的设置：最大 2304，vLLM 默认尺寸 |
| MoRI 每 rank token 容量 | = MNBT = 2048（MegaMoE 取 2 的幂） | = MNBT，接收容量 8×2048 = 16,384 行 | 不用 MoRI |
| MoRI 堆 / GMU | 32G / 0.86 | 16G / 0.88 | — / 0.945 + 分配器垫片 |
| amd_kernels | 全部路由 | 全部路由（fused_ep8 除外） | 主镜像没有 |

负载与参数的推导：c4608–5120 / 8 个 decode rank = 每 rank 576–640 个会话，running 约 350–450（今天 P2D2 c1152 时 decode 每 rank running
p50 408、KV 使用率 p50 0.89 / p90 0.97）。DSpark k=2 时每个请求每步 3 行，512 个请求 = 1,536 行，所以 MNBT 必须 ≥ 1,536（否则调度器会把一部分
running 请求挤出这一步），取 2048；vLLM 用 MNBT 同时决定 MoRI 和 MegaMoE 的每 rank 容量。AMD 原配方的 MegaMoE 把 dispatch / combine 工作区
放在 MoRI 对称堆上，容量翻倍（1024 → 2048），堆按比例从 16G 加到 32G；而 vLLM 启动时要求空闲显存 ≥ GMU × 288 GiB，16G 堆时实测空闲
267.8 GiB（k60），32G 堆约 252 GiB，GMU 上限约 0.874，取 0.86。EP8 每卡只放 1/8 的专家（今天是 1/2），所以即使 GMU 更低，每 rank 的 KV 仍比今天大。
"我们的 decode" 的 MoRI EPv1 缓冲在 16,384 行时只有几百 MB，16G 堆足够，GMU 保持 0.88。

**amd_kernels 每 rank 行数门限与回退**（`vllm/models/deepseek_v41/amd/akr_config.py` 的 GATES，行数 = running 请求 × 3）：

| 行数范围 | 路由 |
|---|---|
| ≤ 1,024 行（≤ 341 个请求） | rope_insert、norm_dual、compressor、kv_score、wo_a、router、mhc_tail、draft_router、**fused_ep8**；main_proj 640–1,024；wq_b、wo_b 769–1,024 |
| ≤ 768 行（≤ 256 个请求） | dense_gemm、indexer、sparse_mla |
| 更小 | shared_expert、mhc_ffn ≤ 192；markov ≤ 160；mhc_wo_b ≤ 64；mhc_seam 1–288 与 513–720；lm_head 113–128 与 496–512 |

超过 1,024 行（每 rank 超过 341 个 running 请求，也就是全规模窗口的大部分时间）**所有路由都走原版 kernel**。fused_ep8 按 DP 组内的
**最大**行数判断，只要有一个 rank 超过 1,024 行，8 个 rank 全部退回不融合的 MegaMoE。AMD 自己的配方（72 × 6 = 432 行）从不越过这些门限，
所以全规模下 AMD 原配方的优势会比 c512 时小；`d-step-bins.txt`（按每 rank running 数分箱的 decode 步长）会直接显示 256 / 341 请求处的跳变。

**放大基线 decode：今天 decode 补丁中在 8 个 rank 上不能生效的**（它们检查 MoE 组大小，不是 2 就悄悄退回原路径，所以 arm 里直接去掉）：

| 补丁 | 原因 |
|---|---|
| fp8_combine_g（FP8 combine 代替 bf16 reduce-scatter） | 2 rank 的 PyNccl send/recv，`world_size != 2` 退回 |
| d_moe_overlap（combine 与 GEMM2 分列重叠） | 建在 fp8_combine_g 的 2 rank 交换上，`world_size != 2`、`len(sizes) != 2` 退回 |
| d_a4w4_dispatch（MXFP4 all-gather 直接交给 a4w4 专家） | 2 rank all-gather，`len(sizes) != 2` 退回 |
| d_fp8_dispatch | 今天就不生效（环境变量早已去掉），顺手去掉挂载 |
| a4w4 调优表（AITER_CONFIG_FMOE） | 按 TP2 形状（每 rank 中间维 1,152）调的；TP8 时每 rank 288，表里没有，而且这个文件会**替换** aiter 自带的表 → 不用 |

仍然生效、保留的：a4w4 专家、mxfp4_quant_rt、d_topk_single、d_smla_flydsl、d_alloc_cushion、共享专家流门限和 aux 优先级、崩溃回溯 shim。
风险：TP8 的专家切片只有 288 宽，a4w4 / MXFP4 kernel 按 64–256 列分块，可能补齐（浪费）或在加载时拒绝；拒绝就用 `XF_SB_A4W4=0` 再试。
每层 MoE 要 all-gather 8 × ~1,200 行再 reduce-scatter（8 rank 时没有 FP8 combine），预计受通信限制——它是"不加新技术"的参照，预计最慢。

### 10.6 队列 `W/queue/XF`（新目录，未提交）

| 条目 | 内容 | 预计（min） |
|---|---|---|
| 010-amd-recipe-decode-bringup-c4608-short | AMD 原配方 decode：完整门禁（跨节点预检、smoke 4+1 worker + rail、Engram 共享检查、gsm8k + needle、kv-aware）→ golden → JIT 预热 → **短窗口** AgentX（DURATION 1200 s，每 lane 1 个 warmup）@ c4608 | 240 |
| 020-our-decode-bringup-c4608-short | 我们的 decode，同上 | 240 |
| 030-scaled-baseline-decode-bringup-c4608-short | 放大基线 decode，同上（主镜像；`XN_EXPERT_PERM=none`） | 240 |

c4608 = 4 × 今天最佳 P2D2 点（c1152）：每个 prefill 实例的负载与今天的 P2D2 相同，每个 decode rank 576 个会话，与今天 P2D2 的 decode
每 rank 负载也相同。三条都只是 bring-up，不是正式点；正式时长由用户之后决定。失败处理：`XN INFRA FAIL`（预检 / RDMA / 某个 prefill 实例 /
Engram 共享 / UMBP，后面的条目也会同样失败）→ 写 `queue/XF/PAUSE`，作业在本条结束后释放两个节点；decode 侧失败 → 继续下一条（MoE 路径不同）；
`NOT STARTED` → queue_loop 放回重试。注意 030 的 prefill 是主镜像的完整版，与 010/020 不同，端到端数字不是纯 decode 对比，但按每 rank
running 数分箱的 decode 步长仍可直接比较。

### 10.7 已验证（离线）/ 需要真机

已验证（登录节点，不提交作业）：
- 所有新 / 改脚本 `bash -n`；三个 arm 在 `_c30.inc` 之后 source，打印出的 P / D 参数与 §10.5 表一致（graph 列表 92 个、最后一个 1,536、都是 3 的倍数；
  放大基线 decode 的 EXTRA_INSTR / D_ENV 里已没有 2-rank 补丁和调优表）；三个队列条目 source 后 ARM / CONC / QL_PIPELINE 正确。
- kit 单实例回归：用打桩的 docker / curl 把**改前和改后**的 kit 各跑一遍 up + smoke + agentx（1P1D 参数）：生成的 `prefill.cmd`、`decode.cmd`、
  两份拓扑 json、AgentX 的 `runtime.env` 逐字节相同，docker 调用序列只差两个并行 wait_leg 的先后。
- kit 多实例（打桩）：4 个 UMBP server 各自的 pkill / rm 只针对自己的 socket；4 份 `.cmd` 的 GPU、服务端口、DP RPC / master、VLLM_PORT、bootstrap、
  UMBP socket、KV events 端口、steplog 目录都按 §10.1；4 份拓扑 json 分别是 ionic_0/1 … ionic_6/7；smoke 输出 4+1 worker、每实例 DP2 / decode DP8、
  每实例 GEM / UMBP；runtime.env 为 `PREFILL_NUM_WORKERS=4 PREFILL_TP=2 DECODE_EP=8 TOTAL_CPU_DRAM_GB=800`、6 个 metrics URL。
- `pipeline_xnf.sh` 三个条目各自打桩跑通（假的节点 B = srun 打桩，`XN_PREFLIGHT=0`）：镜像检查 → 两节点显存 / 端口 → up → Engram 共享检查
  （1 个实例创建、3 个 attach）→ RDMA → smoke 20 ok → 门禁 → `XN GATE PASSED` → golden → AgentX（打桩失败）→ 分析 / 打包 → 清理。
  `compare_runs.py`、`umbp_avail.py` 用真实的 cr-Q-020 数据确认旧用法输出不变。
- engram_xleg 依赖的 vLLM 代码在两个镜像里相同；vLLM 的 KV events 端口按 DP rank 偏移、infera 接受显式 `--kv-events-config`（读了源码）。

需要真机：
- 4 个 prefill 实例同时起来（权重读取、Engram 共享 attach 的等待、4 个 UMBP 池的预取）的时间和内存；card1 GTT 与 NUMA 0 的真实占用（§10.3 是估算）。
- engram_xleg 第一次在 crusoe 和 8a13616 镜像上跑（AUS 只在主镜像上跑过两条腿）；4 个 attach 方同时连接。
- 路由器在 8 个 prefill target 上的粘性与负载均衡、kv-aware 是否看到每个实例的 KV events。
- AMD 原配方 decode 在 512 seqs / MNBT 2048 / 32G 堆 / GMU 0.86 下能否起来（MegaMoE 容量 2048 的工作区、graph 捕获时间）；我们的 decode 的
  d_mori_fp4 第一次在 EP8 上跑（M1 的 X/020 会先跑一次 c512）；放大基线 decode 的 TP8 a4w4 形状。
- AgentX 客户端在 c4608 下的连接数（单节点 P2D2 最高跑过 c1152）、冷启动第一波（每个实例约 1,152 个冷 prompt，与 P2D2 c1152 相同）。
- 8 条 rail 同时承载 KV：每条 rail 的带宽、retx / RNR 计数。

### 10.8 风险

1. **UMBP 每实例只有 200 GB**：总量不变，但实例之间不共享；粘性被负载上限打破时还要整段重算。看前缀命中率（今天 0.98）和 P 的忙碌度；
   需要时再做共享 server（§4.1 方案 B）或在 GTT 余量内加大到 ~250 GB / 实例。
2. **满负载时 amd_kernels 路由大部分失效**（> 341 个请求 / rank），AMD 原配方与我们的 decode 的差别会向 MoE 路径本身集中；
   若想保住路由，可以把 max-num-seqs 压到 ~340（`XF_D_MNS`），代价是每 rank 能并发的请求少——这是一个单独的变量，bring-up 后再定。
3. **MoRI 堆 / GMU 耦合**：堆太小 MegaMoE 起不来，太大 GMU 检查失败；32G / 0.86 是按 k60 的实测线性外推的，起不来时先看启动日志里的空闲显存再调。
4. **我们的 decode 的接收容量 16,384 行**：aiter 第一阶段按容量排序，低负载时每步成本可能随 MNBT 上升——与 M1 的 c512（MNBT 1024）对比 d-step-bins。
5. **engram_xleg 失败**（模块没生效、attach 超时）会直接 `XN INFRA FAIL`，因为不共享时 GTT 必然超限；`XNF_XLEG_REQUIRED=0` 只用于诊断。
6. **路由器负载**：8 个 target 的会话粘性可能让某个实例长期排队；`router-picks.txt` 和每实例的 waiting gauge 会显示，必要时试 `ROUTER_CAP`（crusoe 上还没用过那个路由器二进制）。
7. 两节点作业、srun 远程控制、8 条 rail 的 MR 注册规模等 §9.7 的风险不变，全规模下 MR 注册量是 M1 的 4 倍（P 侧 8 张卡都注册 KV）。

### 10.9 提交命令（未提交）

需要 2 个整节点；三条 bring-up 约 12 h（另加两节点准备 ~1 h）：

```bash
cd /shared_nfs/liyingli/vllm-pd-dpsk/w && sbatch -A amd-agentx -q amd-agentx-qos -t 16:00:00 -J lyl-dsv41-xq-XF \
    -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,QUEUE=XF run_queue_xn.sbatch
```

（bring-up 按规则也可以先用 burst：`-A amd-hyperloom -q amd-burst-qos`，可被抢占。）提交前：在 COORDINATION.md 认领全规模阶段，并用
`scripts/commit_push.sh` 提交（同步 arms / scripts / instr / queue）；kit 的改动在 kit 仓库单独提交。建议先让 M1 的 queue X 跑完（它会先在
EP8 上验证我们的 decode 和两节点路径），再提交 XF；出现 `queue/XF/PAUSE` 时先看原因，删掉后再重提。
