# 复现指南：b4、b4 + OffloadingConnector@HIP VMM、R40（b6m）

适用：DeepSeek-V4.1-Flash 1P1D（P DP2 + D DP2，各 2 张 MI355X，同一节点），AgentX c768。所有数字为 tok/s/GPU（AgentX "total"，计分 3600 s）。

## 0. 配置标签对照表（先看这里）

标签 = arm 文件名（`arms/<标签>.sh`）；"会话绑定"由运行环境的 `SESSION_AFFINITY` 决定（不设 = 开，`off` = 关），**不写在 arm 文件里**。
P 的 CPU 缓存层只有两种：UMBP（独立进程，两个 P rank 共享一个 449 GB 池）或 OffloadingConnector（vLLM 自带，每个 P rank 私有 224 GB）。

| 标签 | 一句话 | 相对上一项的唯一改动 | P CPU 缓存层 | 会话绑定 | 状态 / 关键结果（c768） |
|---|---|---|---|---|---|
| b2 | 早期基线 | shared expert 与 MoE 通信重叠 + decode 经典 HIP 图执行器（防死锁） | UMBP | 开 | ≈507k |
| b3 | b2 + P FP4 dispatch | MoE all-gather 前把激活量化成 MXFP4 | UMBP | 开 | ≈519k（+2.0%） |
| **b4** | b3 + P FP8 combine | MoE reduce-scatter 改成 FP8 交换 | UMBP | 开 | **543–546k**（+3.0%） |
| **b5** | b4 + 关会话绑定 | 运行时 `SESSION_AFFINITY=off`（arm 与 b4 相同） | UMBP | **关** | **547,088**（同节点 +1.3%）——当前基线 |
| b3-pfp8c-offload | 中间件 | 把 UMBP 换成 OffloadingConnector（CPU 层用 torch 锁页内存） | OffloadingConnector（torch 锁页） | 开 | 552,048（同节点比 UMBP +1.1%） |
| **b5b**（名字取得不好） | **= b4 + OffloadingConnector@HIP VMM** | CPU 层内存从 torch 锁页改为 HIP VMM（NUMA 交替，防撤队列） | OffloadingConnector（HIP VMM） | 由运行环境决定 | 绑定开：547,168（R36）；绑定关：崩塌 258,180（R34） |
| b6 | b5b + router 负载上限 | 会话绑定开，但负载失衡（>1.25×+256 块）时允许重选 rank | OffloadingConnector（HIP VMM） | 开 + 负载上限 | 崩塌 315,979（R39） |
| **b6m** | b6 + router 看得到 CPU 缓存 | OffloadingConnector 发 CPU 层 KV 事件 + 新 router 按 GPU/CPU 介质记账 | OffloadingConnector（HIP VMM） | 开 + 负载上限 | **R40-A 进行中** |

**"torch 锁页"与"HIP VMM"是不是同一套配置？** 除了 CPU 缓存那块内存的分配方式，其余完全相同：都是 b4 + OffloadingConnector + 会话绑定开。
- torch 锁页（b3-pfp8c-offload，R29-A / R32）：vLLM 默认用 `torch.zeros(pin_memory=True)`，底层 hipHostMalloc，属于 KFD userptr，同机内存规整时可能撤 GPU 队列。
- HIP VMM（b5b 不设 SESSION_AFFINITY，R36）：`instr/offload_vmm3.py` 把这块内存改为 hipMemCreate 主机内存（与 UMBP、Engram 的稳定性修法一致）。
- 吞吐上两者在噪声内（552,048 / 549,556 vs 547,168，不同节点）；VMM 版是为了稳定性，**正式用 VMM 版**。

运行编号 R19–R40 与配置的对应见 HANDOFF；候选字母（B = FP4 dispatch，E = 两 rank 负载均衡，F = decode 图扩到 384 请求，G = DBO，H = FP8 combine）只在 HANDOFF 讨论里出现。

## 1. 代码与版本

| 组件 | 位置 / 版本 | 说明 |
|---|---|---|
| 引擎镜像源码 | `AMD-AGI/Infera` 分支 `llying/example/vllm_1p1d_dsv41_flash`，**提交 054985cc1** | 镜像 tag `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2` |
| kit（部署脚本） | 同分支 HEAD（054985cc1 之后只改 `examples/`，不影响镜像）：crusoe 包装 `cluster/cluster.crusoe.sh`、per-leg 实验钩子（ARM_FILE）、UMBP_PRELOAD_EXTRA 等 | **该分支有 7 个提交尚未推送**（3731453b8…8b65e8825） |
| vLLM 基础镜像 | `vllm/vllm-openai-rocm:nightly-9c1d45c21836370104d4eb51d3b46eda20719c47@sha256:6941087…5ee32`（`deploy/docker/Dockerfile.vllm.dsv41` 固定） | |
| 实验目录（本目录） | `Infera` 分支 `dev/pd_opt/vllm_dsv41_agentx`：`arms/`、`instr/`、`scripts/` | 运行时补丁全部是 env 开关 + `.pth` 注入，不改镜像 |
| router 改动（b6m 用） | 同分支 `rust/router`：提交 d17af2e54（会话负载上限）、418ffd51d（KV 事件 medium） | b4 / R36 不需要 |
| 压测 | InferenceX `bd334b4f`，agentx-harness 1.0.14，trace `cc-traces-weka-062126`，每 lane 10 个预热请求，计分 3600 s | |
| 模型 | DeepSeek-V4.1-Flash（HF 权重，含 config.json） | |

## 2. 构建（计算节点，有 docker）

```bash
# 2.1 引擎镜像（约 20 分钟；构建后脚本在 GPU 上跑自检）
git clone -b llying/example/vllm_1p1d_dsv41_flash git@github.com:AMD-AGI/Infera.git Infera-dsv41-kit
git -C Infera-dsv41-kit checkout 054985cc1
HIP_VISIBLE_DEVICES=0 bash Infera-dsv41-kit/examples/vllm_1p1d_dsv41_flash/build_image.sh
#   -> 打印 infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2；镜像内 /opt/infera/BUILD_INFO 记录提交
#   其他节点：docker save | docker load（scripts/node_prep.sh 会自动 load 或构建，并保存 tar 供后续节点复用）
git -C Infera-dsv41-kit checkout llying/example/vllm_1p1d_dsv41_flash   # 回到 kit HEAD 跑部署

# 2.2 instr 里的 LD_PRELOAD 小库（在引擎镜像里编译）
bash scripts/build_instr_so.sh infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2
#   umbp_vmm_pool.so（UMBP 池放 HIP VMM、NUMA 交替）对 b4 必需；abrt_bt.so 为崩溃抓取
#   （UMBP 服务器二进制在镜像的 mori 包里；需要重编时见 build_umbp.sbatch / scripts/build_umbp_inner.sh）

# 2.3 router（仅 b6m 需要）
sbatch build_router.sbatch          # rust:1-bookworm：fmt + clippy -D warnings + 全部测试 + release -> router_bin/infera-router
#   b6m 用 ROUTER_OUT=router_bin2 编到 router_bin2/（build_router.sbatch），router_extra_args_r125 = "--session-affinity-load-ratio 1.25 --session-affinity-load-slack 256"
```

## 3. 环境适配（换集群时改这些）
- `scripts/env.sh`：工作目录 W、kit 路径、镜像 tar 路径、模型路径、InferenceX 路径、gsm8k parquet。
- kit 的 `cluster/cluster.<集群>.sh`：RDMA 网卡名（crusoe 为 ionic_*）、MR 模式（gem）、GID index、LOOP_NIC。
- sbatch 头（分区 / 账户 / QOS），`scripts/node_check.sh`（docker 组检查、调度器命令、内存门槛），节点排除列表。
- 节点设置：THP 关（`THP_OFF=1` 由流水线对引擎进程生效）；无需 hugepage / root 设置。

## 4. 三个配置的运行方法（c768）

公共参数（下面三条都带）：`CONC=768 PROFILE_AT=3300 STEPLOG=1 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0 AUX_PRIO=1`。
同节点 A/B 用 `run_pair3.sbatch`（pipeline16）或 `run_pair4/5.sbatch`（pipeline17/18）；单跑用 `run_opt11/12.sbatch`。第一次跑新配置用 `GATE=1`（gsm8k + needle + kv-aware 门禁）。

### 4.1 b4（会话绑定开，UMBP）
```bash
export EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine"
sbatch -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,ARM=arms/b4.sh,AUX_PRIO=1,CONC=768,GATE=1,PROFILE_AT=3300,STEPLOG=1,DP_NEVER_PAUSE=0,HOSTALLOC_LOG=0 run_opt11.sbatch
```
`arms/b4.sh` 链：r1-capacity（P/D GMU 0.95、P 不建 decode 图、D FULL_DECODE_ONLY ≤288 请求、D prefill 调度间隔 2）→ a4w4（P）→ Engram HIP VMM →
shared expert 重叠（`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536` + AUX_PRIO）→ decode 经典 HIP 图执行器 + abrt_bt → P FP4 dispatch → P FP8 combine。
router 默认 `--session-affinity prefill`（会话绑定开）。

### 4.2 b4 + OffloadingConnector@HIP VMM + 会话绑定（R36；arm 文件名 b5b，见第 0 节）
```bash
export EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine offload_canonical offload_vmm3"
sbatch -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,ARM=arms/b5b.sh,UMBP=0,SMOKE_MIN_OK=7,AUX_PRIO=1,CONC=768,GATE=1,PROFILE_AT=3300,STEPLOG=1,DP_NEVER_PAUSE=0,HOSTALLOC_LOG=0 run_opt12.sbatch
```
- `UMBP=0`：不起 UMBP；P 的 `--kv-transfer-config` = MultiConnector[Mooncake, OffloadingConnector{cpu_bytes_to_use 224e9 / 每 DP 引擎, LRU}]（`arms/b3-pfp8c-offload.sh`）。
- `offload_canonical`：声明 OffloadingConnector 只恢复本引擎写出的整块（否则 fp8_e4m3 需要的 aiter sparse MLA 被关、起不来）。
- `offload_vmm3`：CPU 层张量改用 HIP VMM 主机内存（2 GiB 块在 NUMA 节点间交替；拷贝走 GPU 侧地址），避免 hipHostMalloc / userptr 被页迁移撤队列。
- `SMOKE_MIN_OK=7`：无 UMBP 时冒烟检查少一项（pipeline17）。**不要**同时设 `SESSION_AFFINITY=off`（私有 CPU 层 + 关绑定会崩塌，R33/R34）。

### 4.3 R40：b6m（私有 CPU 层 + router 负载上限 + 媒介感知 router）
```bash
export EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine offload_canonical offload_vmm3"
export A_ENV="AUX_PRIO=1 ROUTER_CAP=r125 ROUTER_BIN_DIR=router_bin2 UMBP=0 SMOKE_MIN_OK=7" B_ENV="AUX_PRIO=1 UMBP=0 SMOKE_MIN_OK=7"
sbatch -x "$(paste -sd, exclude_nodes.txt)" --export=ALL,ARM_A=arms/b6m.sh,ARM_B=arms/b5b.sh,CONC=768,GATE=0,PROFILE_AT=3300,STEPLOG=1,DP_NEVER_PAUSE=0,HOSTALLOC_LOG=0 run_pair5.sbatch
```
- `ROUTER_CAP=r125` + `ROUTER_BIN_DIR=router_bin2`：pipeline18 把 `router_bin2/infera-router` 与包装脚本挂到容器的 `/usr/local/bin/infera-router`（追加负载上限参数）。
- `arms/b6m.sh`：OffloadingConnector 配置加 `self_describing_kv_events: true`，CPU 层存 / 删块时发 medium=CPU 的 KV 事件；新 router 按介质记账，CPU 副本在时不把块从路由视图删掉。

### 4.4 运行期核对（每次都做）
- `logs/<run>/up.log`：`session affinity <mode>`；`router.log`：`session_affinity_load_ratio: 1.25`（b6m）；`prefill.log`：`[offload_vmm3] pid ... HIP VMM host memory (NUMA interleave)`。
- 计分窗口撤队列：`python3 scripts/kfd_evict_summary.py logs/<run> <start> <end> 500`（验收：<1% 且无 >5 s）。
- 组件：`bash scripts/pfull_run.sh logs/<run> 768`（P 满步）；P 提示 token 来源见 server_metrics 的 `vllm:prompt_tokens_by_source`（HANDOFF 中的小脚本）。

## 5. 关键数据（crusoe，c768）

| 配置 | 运行（节点） | 端到端 | TTFT p50 / p90 (s) | P 来源：GPU 本地 / 主机层 / 现算 | P 满步拟合 @0.5 Mtok | 计分窗口撤队列 |
|---|---|---|---|---|---|---|
| **b4**（绑定开，UMBP） | R27b-A（v3-209） | 543,620 | 3.00 / 11.4 | 0.747 / 0.208 / 4.40% | 281–283 ms | 4 次共 3 s |
| b4 | R29-B（v3-018） | 546,161 | 3.09 / 13.0 | 0.748 / 0.208 / 4.41% | 281 ms | 0 |
| b4 | R31-B（v3-251） | 540,088 | — | — | — | 0 |
| **b4 + offload（torch 锁页）+ 绑定** | R29-A（v3-018） | 552,048 | 2.89 / 9.7 | 0.751 / 0.208 / 4.05% | 280 ms | 0（窗口后 2 次） |
| 同上（重复） | R32（v3-018） | 549,556 | 2.69 / 9.8 | 0.750 / 0.210 / 4.03% | — | 2 次共 3.8 s（预热段） |
| **b4 + offload@HIP VMM + 绑定** | R36（v3-055） | **547,168** | 2.60 / 9.00 | 0.749 / 0.211 / 4.03% | — | 窗口内低（整场 57 次多在起栈） |
| b5（b4 + 关绑定，UMBP） | R31-A（v3-251） | 547,088 | 2.91 / 10.3 | 0.708 / 0.249 / 4.31% | 282 ms | 0 |
| b4 + 负载上限 r125（UMBP） | R38-A（v3-036） | 538,622 | 2.95 / 10.6 | 0.700 / 0.257 / 4.30% | — | 0 |
| ✗ offload + 关绑定 | R33-A / R34-A | 245,864 / 258,180 | ~95 / ~135 | 0.24–0.26 / 0.63–0.65 / 10.7–10.8% | — | 崩塌 |
| ✗ offload + 绑定 + 负载上限（router 看不到 CPU 层） | R39-A（v3-019） | 315,979 | 64.8 / 112.8 | 0.428 / 0.485 / 8.7% | — | 0 |
| **R40 A：b6m** | 334906（v3-015） | 待出（约 06:00） | | | | |
| **R40 B：b4 + offload@VMM + 绑定** | 334906（v3-015） | 待出（约 08:00） | | | | |

同节点对照结论：
- OffloadingConnector（绑定开）比 UMBP **+1.1%**（R29：552,048 vs 546,161），机制是现算 −8%（4.05% vs 4.41%）。
- 关会话绑定比 b4 **+1.3%**（R31：547,088 vs 540,088），机制是两 rank 互等的长等待 607 / 370 → 129 / 216 ms。
- 二者用"私有 CPU 层"叠加会崩塌（R33/R34/R39）；R40 验证 router 看得到 CPU 层后能否叠加。

原始日志（crusoe `vllm-dsv41-crusoe-20261123/logs/<run>/`，含 steplog、P/D trace、router.log、server_metrics）未入库；run ID 见 HANDOFF。
