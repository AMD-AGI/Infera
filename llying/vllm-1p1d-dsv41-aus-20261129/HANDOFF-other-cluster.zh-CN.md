# 在其他集群接续 DSV4.1-Flash 1P1D 优化（2026-12-02）

当前最好：**c30 + UMBP 800 GB @ c896 = 685,292 tok/s/GPU**（AUS n10-29，e06b）。全部记录见 `LOG.zh-CN.md`（结果表、当前最好、待 review 清单、下一步）。

## 1. 需要的东西
| 项 | 位置 |
|---|---|
| 实验目录（arms / instr / scripts / LOG / analysis / 每轮打包数据） | Infera 分支 `dev/pd_opt/vllm_dsv41_agentx`，目录 `llying/vllm-1p1d-dsv41-aus-20261129/` |
| 部署 kit | Infera 分支 `llying/example/vllm_1p1d_dsv41_flash`（HEAD 含 `SPEC_K`、`PORT_SHIFT`） |
| 引擎镜像 | 用 kit 的 **提交 054985cc1** 跑 `examples/vllm_1p1d_dsv41_flash/build_image.sh` → `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2`（Docker Hub 旧 token 会让拉取失败：先 `DOCKER_CONFIG=$(mktemp -d) docker pull` 基础镜像 `vllm/vllm-openai-rocm:nightly-9c1d45c2…@sha256:6941087…` 和 `rust:1-bookworm`）。已有 tar 可 `docker load` |
| instr 里的 .so | 在镜像里编：`bash scripts/build_instr_so.sh`（umbp_vmm_pool.so、abrt_bt.so、listen_backlog.so 等） |
| InferenceX | 提交 **bd334b4f**（agentx-harness 1.0.14）；HF 缓存需含 `semianalysisai/cc-traces-weka-062126` |
| 模型 | DeepSeek-V4.1-Flash（HF 权重） |

## 2. 搬到新集群要改的地方
1. 把 `llying/vllm-1p1d-dsv41-aus-20261129/{scripts,arms,instr}` 复制成新的工作目录 `$W`，然后把所有文件里的绝对路径 `/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w` 替换成新的 `$W`（arms 用绝对路径互相 source）。
2. `scripts/env.sh`：`W`、`REPO`/`KIT`（kit checkout）、`MODEL_MOUNT`/`MODEL`、`NODE_CACHE`（节点本地、自己可写）、`HFC`（trace 缓存）、`INFERENCEX_DIR`。
3. `scripts/cluster.aus.sh`（建议复制成 `cluster.<新集群>.sh` 并让 `pipeline_aus.sh` 的 `wrap()` 指向它）：
   - 数据面 IP：AUS 取 `fenic` 网卡；新集群改成对应网卡（crusoe 用 `ip route get 8.8.8.8` 的 src）。`pipeline_aus.sh` 里的 `IP=` 一行同样要改。
   - `RDMA_IB_DEVICES` / `RDMA_GPU_NICS`、`MC_GID_INDEX`：用 kit 的 `preflight_rdma.sh` 在节点上读出来，不要猜。crusoe 只能用一块回环网卡（见 kit 的 `cluster.crusoe.sh`）。
   - `MR_MODE`：脚本按 amdgpu 版本自动选（≥6.19 → gem，6.16 + peer memory → peermem）。
4. Slurm 提交方式：AUS 是"占住整机 + `srun --overlap` 进去跑"（`scripts/hold_node.sbatch` + `run_aus.sh` / `chain_next.sh`）；crusoe 是每轮一个 sbatch（旧的 `run_opt*.sbatch`）。按新集群的规则选。
5. 主机内存：UMBP 800 GB + Engram 2×189 GiB ≈ 1.2 TB 驱动管理内存，TTM 上限约为整机内存一半；内存更小的节点要相应减小 `UMBP_GB`（InferenceX 规则：4/8 卡最多 1.5 TB 用于 KV offload）。

## 3. 每台新节点先做
1. 停掉别人遗留的容器（用户已授权，只 `docker stop` 不删）；用 **HIP 编号**确认空闲 GPU（`torch.cuda.mem_get_info`，rocm-smi 编号不同）。
2. `scripts/node_prime.sh 300`：开局页缓存大（>500 GB）时必须跑，否则第一轮 P 会慢 15–40%（Engram 查表变慢）。
3. `scripts/node_bench.sh`：RCCL 16k AG/RS 应约 54–56 GB/s，bf16 GEMM 约 1,330–1,470 TFLOP/s。

## 4. 复现当前最好（第一轮带门禁）
```bash
EX="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
ARM=arms/c30-dmnbt-np.sh CONC=896 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off \
PREFILL_GPUS=0,1 DECODE_GPUS=4,5 EXTRA_INSTR="$EX" AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 \
DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0 RUN=<name> bash scripts/run_aus.sh
```
c30 = b5 基础 + D shared expert 辅助流 + D MoE 通信 FP8（MXFP8 dispatch + FP8 combine 进图）+ P FP4 直通（修了 FP4 解码 bug）+ P MoE 分块 v2 + P 关 cudagraph + DSpark k=4（黄金 AL 3.26）+ D 分段图执行器 + P/D `ROCPROFILER_REGISTER_ENABLED=0`（死锁修法）+ decode `--max-num-batched-tokens 4096`。

运行期核对：decode.log 里 `num_speculative_tokens: 4`、`synthetic_acceptance_length 3.26`；P / D 日志无 `queue-intercept`；`[p_fp4_passthrough] patched`、`[fp8_combine_g]`、`[d_fp8_dispatch]` 日志行；门禁 gsm8k ≥ 0.95、needle 16k/64k/128k 全对。

## 5. 接下来的候选（按顺序，每轮只改一个变量）
1. c30 @ c928（D KV 余量能否继续推高峰值）。
2. c31 = c30 + UMBP lazy offload @ c896（约 91% 写穿是重复写）。
3. D kernel 回移植：先跑 `scripts/decode_backport_test.sh` 单测，再 c32（单 kernel top-k）、c33（FlyDSL sparse MLA，可能编译不过）。
4. 其余：shortest-prefill-first lookahead 版、OffloadingConnector 同节点 A/B、NVFP4 KV（需规则确认）、P PP2。

## 6. 两边同时推进时的约定
- AUS 这边 37103 回来后，我按上面的顺序继续。为避免重复：**建议新集群先做第 1、2 项，AUS 做第 3 项（D kernel）**；结果都写进同一个 `LOG.zh-CN.md` 并标明集群和节点。
- 不同集群 / 节点之间的绝对值不可直接比较，只认同节点对照（AUS 节点间差 1–5%）。
