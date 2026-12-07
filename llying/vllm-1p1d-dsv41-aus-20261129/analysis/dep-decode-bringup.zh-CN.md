# D DEP2（EP2 + MegaMoE + MoRI + amd_kernels）在 4 卡 1P1D 上的拉起与 D 每卡能力测量计划（12-07，crusoe）

目的：在 AMD 官方镜像 `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616` 上，用 D = DEP2 测出 **x = D 每卡能力（k45 D 为 1）**，
据此决定是否申请 P4 + D4（DEP4）。依据：p2d2-roofline-and-topology、inferencex-mi355x-diff；AMD 配方取自 InferenceX
main 的 `single_node/.../vllm/mi355x-fp4-mtp/agentic.yaml`（override_dep8_*）、#5383 `disagg-variants.yaml`（dc2d8cb2）、
vllm#71891 recipe、vllm 分支 dsv41f-amd-kernels @ 8a136163 源码（`docs/features/amd_kernels.md`、`mega_moe.py`）。只准备了文件，未提交作业。

## 0. 先说清楚：DEP2 能测什么、不能测什么

- **EP2 不减少每卡专家权重。** DP2+TP2-MoE：每卡持有全部 384 个专家的一半（每层 3.61 GB，共 ~155 GB）；EP2：每卡持有 192 个完整专家，
  同样每层 3.61 GB、~155 GB。D 步中"读专家权重"的 ~25 ms 下限和 D 的 KV 空间都不变。
- 所以 **x(DEP2) 只反映 kernel / 通信 / 路由的差异**：MegaMoE（dispatch + 两段 GEMM + combine 一次 launch，替代 TP2 的 AG/RS ~6–8 ms）
  + amd_kernels 逐 rank 路由（≤1024 行，门限内每步约 −1.3…−2 ms），减去我们放弃的 D 补丁（a4w4 + fp4 dispatch、combine overlap、
  top-k 单 kernel、sparse-MLA FlyDSL）。预期 **x(DEP2) ≈ 0.95–1.15**。
- EP 带来的主体收益（DEP4：每卡读权重减半 ~−12 ms/步、KV +~70%）**在 4 卡 P2D2 上无法直接测**，只能用 DEP2 的实测 + D trace 中 MoE 占比外推（§4）。
- `fused_ep8`（主体 kernel）要求 EP=8；S49 放置是 EP8 计划（`world_size` 必须等于 EP），DEP2 都用不上。

## 1. 镜像：`infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616`

`w/scripts/build_image_8a13616.sh`（计算节点上运行；`build_image_8a13616.sbatch` 或 queue K/005 调用）：
1. `pull_image`（timeout 1800 + 匿名 DOCKER_CONFIG 重试）拉 8a13616 和 rust 镜像，记录 digest，构建时以 `tag@sha256` 固定 base；
2. `git archive 054985cc1e03`（本地 full clone，无网络）作为构建上下文。kit 从 054985cc1e03 到 HEAD 没有改动镜像相关路径；
3. `docker build -f deploy/docker/Dockerfile.vllm.dsv41 --build-arg VLLM_BASE_IMAGE=<8a13616@digest>`，与 kit `build_image.sh` 相同，只是 base 改为 build-arg；
4. GPU 自检 `verify_vllm_dsv41_image.sh`：检查 3 个 Mooncake 补丁、GEM 分配器、Mooncake dma-buf、UMBP server、router、infera import，
   以及 P/D 两侧连接器栈都声明 canonical KV；
5. instr import 探针：只写日志，不阻断；
6. `docker save` 到 `/shared_nfs/liyingli/images/infera-vllm-dsv41_054985cc1e03-dsv41f-8a13616.tar`，同时写 `.sitepkg`（site-packages 路径）和 `.info`。

### Infera 层与 8a13616 的兼容性（已对照源码核对）

| 项 | 结论 |
|---|---|
| kit 的 3 个 vLLM 补丁（send_kv_on_stopped / zmq_max_sockets / packed_rocm_tail） | 8a13616 的 `mooncake_connector.py` 中，3 个锚点各恰好出现 1 次，**可以应用** |
| canonical_kv | 8a13616 base 类有 `only_restores_canonical_kv`；MultiConnector 对成员取 AND；UMBPStoreConnector 自己声明；Infera `gem_mooncake.MooncakeConnector` 在 `"canonical_kv":true` 时声明 → **不需要 #71196**。#71862 只针对 SimpleCPUOffload（我们用 UMBP）；#72215 与 kit 的 zmq_max_sockets 补丁等价 → **三个 PR 都不做 overlay** |
| infera 的 vLLM import | `entrypoints.openai.cli_args` 已删除，但 args.py 先尝试 `entrypoints.common.cli_args`（存在）；没有 monkeypatch；DP engine LB 只是参数 → 兼容 |
| **Python 3.12 → 3.14** | ① 构建时 `pip_install_missing` 会从 PyPI 补装缺失的依赖，如果缺 cp314 wheel，构建会在这一步失败；② instr 挂载目录写死为 python3.12 → `pipeline_cr.sh` 改为 `SP=${SP:-...}`，arm 从 `.sitepkg` 读取；③ instr 尚未在 3.14 上运行过 |
| Mooncake | 改为 pip 包 `mooncake-transfer-engine-rocm==0.3.14`。GEM 模式需要 `ibv_reg_dmabuf_mr` 和 `MC_DISABLE_HIP`，自检会检查；如果缺，要用 kit 的 `build_mooncake_rocm.sh` 重建 |
| MoRI / UMBP / ROCm | MoRI 同为 1.2.3.post1（UMBP standalone server 相同），ROCm 10.0 相同，Ubuntu 22.04 相同；instr 的 .so 只依赖 libc → 可用 |
| AgentX 客户端 | 新镜像（py3.14）中 aiperf 依赖未知 → arm 设 `CLIENT_IMAGE=` 旧镜像，两臂客户端一致 |

## 2. 引擎配置（`w/arms/k60-dep2-8a13616.sh`）

**D = DEP2**（完全替换 k45 的 D 覆盖）：`--enable-expert-parallel --all2all-backend mori --moe-backend aiter_mega_moe`，
`--kernel-config {"amd_kernels":{"enabled":true,"disabled_routes":["fused_ep8"],"serving_transient_gib":4}}`，
`MORI_SHMEM_HEAP_SIZE=16G`（与 #5383 decode 相同），`VLLM_RPC_TIMEOUT=600000`，`VLLM_RANDOMIZE_DP_DUMMY_INPUTS` 取默认 0（与 #5383 相同）。
与 AMD 配方不同、保留我们设置的项：
- TP1×DP2；
- KV `fp8_e4m3`（与 AMD 相同）；
- DSpark k=2，golden AL 2.43（AMD 用 k=5）；
- Engram 仍为 `cpu_offload`：按 DP 切表时 DP2 每卡约 95 GiB，而 EP2 一点 HBM 也没腾出来；
- D 调度外壳不变：max-num-seqs 512、MNBT 4096、建图到 2304 + FULL_DECODE_ONLY、D_PSI 2、classic HIP graph + abrt；
- D_GMU 0.93（AMD 为 0.88；k45 为 0.945 + cushion）。如果启动失败，pipeline 会自动降 0.03 重试；
- 不设 `expert_perm`（S49 只适用于 EP8）。

**P** = k45 的 P，加 `--kernel-config {"amd_kernels":{"enabled":false}}`（与 AMD 非 DEP 点相同）。instr 处理如下：

| instr | 目标代码在 9c1d45c2..8a136163 中的改动 | 处理 |
|---|---|---|
| p_fp4_passthrough、p_fp8_combine、mxfp4_quant_rt | naive_dp_ep / rocm_aiter_moe / all2all 均 0 个提交；mxfp4_quant_rt 改写的是 aiter 源码（.29 → .29.post1） | 保留，在 smoke 中核对补丁日志 |
| p_moe_chunk3（shexp window） | modular_kernel 1 个提交（Quark 重构），shared_experts 0 个 | 保留 |
| p_spf | `v1/core/sched/scheduler.py` 18 个提交（含 prefill hold） | **停用** |
| p_smla_rope | `deepseek_v41/amd/rocm.py` 4 个提交（#67364、#67365、amd_kernels），vendored aiter7997 早于 .post1 | **停用** |
| D 的全部 instr（d_a4w4_dispatch、fp8_combine_g、d_moe_overlap、d_fp8_dispatch、d_topk_single、d_smla_flydsl、d_alloc_cushion、dmoe 表） | MegaMoE 不走 naive_dp_ep / TP-MoE 路径；amd_kernels 覆盖 top-k / sparse-MLA | **全部停用** |
| vpd_steplog | model_runner 2 个提交；`dispatch_cg_and_sync_dp` 改为从 dp_utils import，但调用点仍走模块全局名 → 补丁仍生效 | 保留（smoke 中检查 steplog-d 文件数） |
| thp_off、uva_vmm、aux_prio | buffer_utils、torch_utils 0 个提交 | 保留 |
| dp_never_pause | engine/core.py 12 个提交（DP sync 改为三元组） | 不用（`_c30.inc` 已设 0） |

`K60_P=min` 时，P 侧再去掉 4 个 MoE instr（作为 smoke 的回退）。

## 3. 队列 K（`w/queue/K/`，未启动）与提交命令

| 条目 | 内容 | 预计（min） |
|---|---|---|
| 005-build-image-8a13616 | tar 不存在时构建 | 75 |
| 010-k60-smoke | STOP_AFTER_SMOKE；把 D 的 routes / MegaMoE / KV 行和 P instr 行写入 summary.log；通过则写 `.k60-smoke-ok` | 70 |
| 015-k60-smoke-pmin | 仅在 010 失败时运行，用 K60_P=min，区分 P 失败还是 D 失败；**burst 上结束后创建 `queue/K/PAUSE`** | 70 |
| 020-k60-c1152-formal | GATE=1（gsm8k 门禁） | 240 |
| 030-k45-c1152-formal | 同节点基线（DMOE_A4_TAG=a4map4096to2048s） | 200 |
| 040-k60-c768-formal | 约 250–280 请求/rank，约 750–850 行/步，落在路由门限内；PROFILE_AT=3000，取 D trace | 240 |
| 050-k45-c768-formal | 同节点基线，同样 PROFILE_AT | 200 |

```bash
cd /shared_nfs/liyingli/vllm-pd-dpsk/w
# 1) burst：prep → 构建 → smoke（→ 回退 smoke）→ PAUSE
sbatch -A amd-hyperloom -q amd-burst-qos -t 6:00:00 -J lyl-dsv41-q-K -x "$(paste -sd, exclude_nodes.txt)" \
    --export=ALL,QUEUE=K run_queue.sbatch
# 2) smoke 通过后：正式的同节点对比（4 轮约 15 h）
rm queue/K/PAUSE
sbatch -A amd-agentx -q amd-agentx-qos -t 2-00:00:00 -J lyl-dsv41-q-K -x "$(paste -sd, exclude_nodes.txt)" \
    --export=ALL,QUEUE=K run_queue.sbatch
# （可选）只构建：sbatch -A amd-hyperloom -q amd-burst-qos -t 3:00:00 -x "$(paste -sd, exclude_nodes.txt)" scripts/build_image_8a13616.sbatch
```
开始之前：在 COORDINATION.md 中认领 crusoe 行（进行中），并用 `scripts/commit_push.sh` 提交（同步 arms / scripts / queue）。

## 4. 对比方法与 x 的判定规则

对比项（同节点，k60 对 k45）：
1. **D 步长按 running reqs/rank 分箱**（主指标）：
   `python3 scripts/d_step_bins.py --bin 25 k45=logs/<030 run> k60=logs/<020 run>`（c768 同理）。
   - 只统计纯 decode 步，取打分窗口 1200–2400 s；
   - 每箱 x_bin = dt(k45) / dt(k60)，再按步数加权平均得到 x_DEP2；
   - 同一请求数下，每卡输出 ∝ 1/dt。脚本同时给出 reqs×AL/dt（每 D 卡输出 tok/s）。
2. **D KV 容量**：decode.log 中的 `GPU KV cache size`（预期与 k45 持平或略少，因为 MoRI 堆 16G 和 transient 4G）；平均 / 峰值 KV 使用率；墙前的最大 running。
3. **每 D 卡输出 tok/s**：AgentX 总输出 tok/s ÷ 2，与 steplog 的 reqs×AL/dt 互相核对；整机 tok/s/GPU 和 P90 交互只作参考，因为 P 也变了，D 负载分布不同。
4. **gsm8k 门禁**：k60 的 accuracy ≥ 0.95（pipeline 默认 GSM8K_MIN），否则 x 无效。
5. **路由 / MegaMoE 是否生效**：启动日志中的 `amd_kernels routes:` / `route X disabled:`；c1152 下超过 1024 行的步占比；c768 的 D trace 中 MoE（MegaMoE launch）每步耗时 T_moe。

外推与决策：
- DEP4 估算：T_DEP4(n) ≈ T_k60(n) − 0.5 × T_moe,weights(n)；T_moe,weights 取 c768 trace 中 MegaMoE 的耗时（读权重主导）。x_DEP4 ≈ T_k45(n) / T_DEP4(n)。
  另外 DEP4 每卡释放约 78 GB 给 KV，墙前 running 上限约 +70%。
- **规则**：
  - gsm8k 不过，或 x_DEP2 < 0.90：先停，诊断 EP2 MegaMoE（见风险 1），不申请大拓扑；
  - x_DEP4 ≥ 1.4：按 roofline 文档申请 8 卡整节点，做 P4（2×DP2）+ D4（DEP4）与 P2D2 的同口径对比；
  - 1.2 ≤ x_DEP4 < 1.4：先在 4 卡上做 DEP4 decode-only 微基准（agg 服务，AgentX 级别上下文、长输出，按 running 分箱测步长），确认后再申请；
  - x_DEP4 < 1.2：留在 P2D2，只把 amd_kernels 中门限内收益明显的路由回移植到 k45 的 D。

## 5. 主要风险

1. **EP2 MegaMoE 未调优**：AITER 的 MegaMoE profile 按每 rank 48 个专家（EP8）调，EP2 是每 rank 192 个，可能走启发式 / 无 fixed-slot 路径，甚至不支持；旧镜像上 P EP2 MegaMoE 实测 −35%（R2）。这是 x_DEP2 < 1 最可能的原因。如果发生，要在 trace 里把 MegaMoE 和其余部分分开看。
2. **c1152 时 D 每步约 1280 行（k45 rep：p50 417 请求/rank）**，超过路由的 1024 行门限，大部分路由回退到 stock；c768 才能看到路由收益。
3. MORI 堆 16G 是估计值（MegaMoE 容量 = next_pow2(MNBT 4096)）。如果初始化报堆不足，设 `K60_MORI_HEAP=32G`（会占用 KV）。
4. DP2 lockstep 死锁的规避（classic graph）与 MegaMoE 集合通信叠加，尚未验证；hang_watch 照常运行。
5. 新镜像上 P 也不同：stock 部分有 #67364 / #67365 / #67906，同时停用了 p_spf / p_smla_rope。P 变慢时 D 负载降低 → 所以只按分箱比较 D。
6. Python 3.14 和 pip 依赖、Mooncake 0.3.14 wheel 的 dma-buf 支持：构建和自检会直接失败并给出原因，不会静默通过。
