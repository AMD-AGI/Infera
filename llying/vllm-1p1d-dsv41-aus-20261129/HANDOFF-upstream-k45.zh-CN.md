# 交接：把 k45 recipe 上游化（新窗口任务，2026-12-07）

## 0. 任务（用户 12-07 确认的理解）
目标：在**最新的 vLLM** 上重建当前最佳吞吐 recipe **k45**（crusoe 正式 841,193 / 837,316 tok/s/GPU @ c1152，AUS 同 recipe 未复现；AUS 上 k39 820,846），且**端到端测试跑的代码 = 我们提出去的 PR 代码**，不再有只存在于我们这边的 monkey-patch。

1. **镜像**：基于最新的 vLLM nightly（rocm）镜像，再把其中的 vLLM 换成 **vllm-project/vllm main 最新 commit**；通过 kit 的 `build_image.sh` 构建，可复现（镜像 tag 记录 base nightly + vLLM main commit + 打上的 PR 列表）。
2. **把 k45 用到的每项改动按新版本适配**：
   - **Infera 自身的改动**（kit 脚本、router、UMBP / Mooncake 集成、启动参数等）→ 直接改 Infera 对应代码位置。
   - **vLLM 侧改动，上游已有 PR**：已合入 main 的直接用；未合入的 **cherry-pick 该 PR 的 commit** 作为 patch。
   - **vLLM 侧改动，上游没有 PR** → 按上游规范提 **vllm-project/vllm 官方仓库的 draft PR**；Infera 里的 patch 就是 cherry-pick 这个 PR 的 commit。
   - aiter 侧同理（ROCm/aiter），见清单。
   - 原则：Infera 里打的每个 vLLM / aiter patch 都对应一个上游 PR 的 commit；`w/instr/*.py`（运行时 monkey-patch）全部被替代。
3. **recipe 更新到 Infera 分支 `llying/example/vllm_1p1d_dsv41_flash`**（`examples/vllm_1p1d_dsv41_flash`）：镜像构建（base nightly、vLLM main commit、cherry-pick 的 PR 列表）、启动配置（k45 参数）、Infera 代码改动。别人拿到分支能构建镜像、拉起 1P1D、复现 k45。
4. **端到端验证**：新镜像上 AgentX @ c1152（GATE=1：gsm8k ≥0.95、needle 16k/64k/128k 全对），吞吐对齐 k45；对不齐时逐项定位是哪个 patch 适配后丢了效果。
5. **过程与实验记录**放在 Infera 分支 `dev/pd_opt/vllm_dsv41_agentx`（建议新目录，如 `llying/vllm-1p1d-dsv41-upstream-<日期>/`），提交方式同现有（`git commit -s` + Co-Authored-By，推送前 `git pull --rebase`，不强推）。

## 1. 可复用的东西
| 资产 | 位置 |
|---|---|
| AUS 环境要求、节点检查、故障签名 | skill `dsv41-pd-aus-env`（`/perf_apps/liyingli/bench_agentx/.claude/skills/dsv41-pd-aus-env/`，含 `node_check.sh`；仓库备份 `llying/vllm-1p1d-dsv41-aus-20261129/skills/`） |
| k45 的 arms / instr / tune（已换成 AUS 路径，dry-source 通过） | `/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w-crusoe-k45/`（源：仓库 `llying/vllm-1p1d-dsv41-crusoe-20261202/w/`，crusoe 12-07 03:30 推送） |
| AUS 运行脚本（pipeline、arm 机制、汇总分析） | `/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/scripts/`（`pipeline_aus.sh`、`run_aus.sh`、`cluster.aus.sh`、`env.sh`、`node_prime.sh`、`node_bench.sh`、`auto_resume.sh`、`sync_repo.sh`） |
| 各改动的动机、测量、单项收益 | 仓库 `llying/vllm-1p1d-dsv41-aus-20261129/analysis/*.zh-CN.md`、`LOG.zh-CN.md`（crusoe 与 AUS 共用）、`LOG-AUS-1202.zh-CN.md` |
| 单测脚本 | `w/scripts/*_test.py|sh`、`w-crusoe-k45` 对应的 crusoe scripts（仓库 `crusoe-20261202/w/scripts/`） |
| 复盘 | `RETRO-AUS-1129-1207.zh-CN.md` |

## 2. k45 的改动清单（上游化的工作单元）
k45 = k43 + P 共享专家窗口；k43 = k39 + D combine / GEMM2 重叠；k39 = k38 + k27 P 侧；k38 = k24 + D a4w4；k24 = k23 + k=2；k23 = k11 + max-num-seqs 512 + cushion；k11 = k10 + k=3；k10 = k09 + k08；k09 = k05 + k07；k05 = k01 + k02；k07 = c32 + c33；k01 / k02 / k08 / c32 基于 c30；c30 = b5 + D shexp aux 流 + D FP8 通信 + P FP4 直通 + P MoE 分块 + P 关图 + k=4→… + 分段执行器 + ROCPROFILER_REGISTER_ENABLED=0 + D max-num-batched-tokens 4096。

下表"上游状态"是 12-02~12-05 各 instr 头注释里的记录，**新窗口第一步要逐项在 vLLM / aiter main 上核实**（可能已合入 / 已改名 / 已过时）。

| # | 改动 | 腿 | 现在的实现（instr / env / 参数） | 上游状态（待核实） | 上游化方式 |
|---|---|---|---|---|---|
| 1 | P MoE dispatch 走 MXFP4 all-gather，a4w4 专家直接消费（无 dequant→requant 往返；修了 b3 起 code 3 解成 2.0 的 FP4 解码 bug） | P | `p_fp4_passthrough` + `VPD_P_FP4_PASSTHROUGH=1`，`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` | 无 PR | 提 vLLM draft PR |
| 2 | aiter `dynamic_mxfp4_quant` 的 M 改为运行时参数（原 constexpr，每个行数重编译，P 空等 ~16%） | P / D | `mxfp4_quant_rt` | 无 PR | 提 ROCm/aiter PR（或 vLLM 侧换 kernel） |
| 3 | P MoE combine 改 FP8 交换（替代 bf16 reduce-scatter） | P | `p_fp8_combine` + `VPD_P_FP8_COMBINE=1` | 无 PR | vLLM draft PR |
| 4 | D MoE combine 改 FP8 交换且可进 CUDA graph | D | `fp8_combine_g` + `VPD_FP8_COMBINE_G=1` | 无 PR | 与 #3 合成一个 PR |
| 5 | D MoE dispatch 走 MXFP8 all-gather（a8w4）可进图 | D | `d_fp8_dispatch`（k38 起被 a4w4 取代、arm 中移除其 env） | — | k45 不需要 |
| 6 | P MoE 分块流水 v3（K=3）+ 共享专家放进 AG / RS 窗口（k45 新增） | P | `p_moe_chunk3` + `VPD_P_MOE_CHUNKS=3 VPD_P_MOE_CHUNK3=1 VPD_P_MOE_SHEXP_WINDOW=1` | 无 PR | vLLM draft PR |
| 7 | P 最短 prefill 优先调度 + UMBP 前瞻查询 | P | `p_spf` + `VPD_P_SPF=1 VPD_P_SPF_LOOKAHEAD=1` | **vllm#66705**（open，`--scheduling-policy shortest_prefill_first`）；UMBP 前瞻部分是我们加的 | cherry-pick #66705；UMBP 前瞻部分并入 UMBP connector 或另提 PR |
| 8 | P sparse MLA 吃 raw bf16 Q、自己做 RoPE + fp8 | P | `p_smla_rope` + vendor aiter7997 | **vllm#67800**（open）+ **ROCm/aiter#7997**（open） | cherry-pick 两者 |
| 9 | D DSV4 路由 top-k 用单 launch Triton `dsv4_topk`（gfx950） | D | `d_topk_single` + `VPD_D_TOPK1=1` | **vllm#65742（11-25 已合入）** | main 应已带，核实 gfx950 是否启用 |
| 10 | D sparse MLA 用 aiter FlyDSL kernel | D | `d_smla_flydsl` + vendor aiter8366 | **vllm#68996**（open draft）+ **ROCm/aiter#8366**（11-21 未合入关闭） | cherry-pick #68996；aiter 侧需重开 / 新 PR |
| 11 | D a4w4 MoE + MXFP4 all-gather 直通（含 draft MoE） | D | `d_a4w4_dispatch` + `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VPD_D_A4W4_DISPATCH=1 VPD_D_A4W4_MIN_TOKENS=513 VPD_D_A4W4_QUANT=triton` | 无 PR | vLLM draft PR（可与 #1 同一系列） |
| 12 | D a4w4 MoE 调优表（4096 桶用 2048 行等） | D | `AITER_CONFIG_FMOE=tune/dmoe/a4map4096to2048s/tuned_fmoe.csv` | 无 | 提 ROCm/aiter 调优表 PR，或放进 Infera recipe 作为配置文件 |
| 13 | D MoE combine 与 GEMM2 重叠（GEMM2 按列切 2 份） | D | `d_moe_overlap` + `VPD_D_MOE_OVERLAP=1 _K=2 _MIN_TOKENS=1024 _KICK=1` | 无 PR | vLLM draft PR |
| 14 | D 采样器内存碎片 cushion（6 GiB 预留块，防 max-num-seqs 512 时 OOM） | D | `d_alloc_cushion` + `VPD_D_CUSHION_GIB=6` | 无 PR | 先查 main 是否已修采样器 warm-up 行数问题；否则提 PR |
| 15 | D 共享专家 aux 流高优先级 | D | `AUX_STREAM_PRIORITY=1`（`aux_prio` instr，pipeline `AUX_PRIO=1`） | 无 | 小 PR 或 Infera 配置 |
| 16 | `ROCPROFILER_REGISTER_ENABLED=0`（修分段 HIP graph 执行器死锁 + 流优先级失效） | P / D | env | 镜像环境问题 | Infera recipe 的 env（并向镜像 / ROCm 报告） |
| 17 | UVA buffer 用 HIP VMM 主机内存 | P / D | `uva_vmm` instr（pipeline `UVA_VMM`） | 无 | 视新版本 UvaBuffer 是否仍有 KFD 迁移问题决定 |
| 18 | UMBP 服务端池用 HIP VMM 主机内存 | P | `umbp_vmm_pool.so`（LD_PRELOAD，pipeline `UMBP_POOL=vmm`） | MORI / UMBP 侧 | 进 Infera 的 UMBP 启动或 MORI 上游 |
| 19 | router listen backlog 4096 | router | `listen_backlog.so` | Infera router | 直接改 Infera router 代码 |
| 20 | Engram 主机表 HIP VMM、DP 共享 | P / D | `VLLM_ROCM_ENGRAM_HIP_VMM=1`、engram config | vLLM 已有选项 | Infera 启动参数 |
| 21 | 启动参数 | P / D | P：`--compilation-config {"cudagraph_mode":"NONE"} --max-num-batched-tokens 32768`，GMU 0.93；D：`FULL_DECODE_ONLY`、`--max-cudagraph-capture-size 2304`、`--max-num-batched-tokens 4096`、`--max-num-seqs 512`，GMU 0.945，`D_PSI=2`；DSpark `SPEC_K=2`、golden AL 2.43；UMBP 800 GB、`SESSION_AFFINITY=off`、`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536` | — | Infera recipe 配置 |

调试 / 观测用、不进 recipe：`abrt_bt.so`、`hostalloc_log`、`p_replay_count`、`umbp_xfer_timing` 等。被放弃、不进 recipe：p_gemm2_variant、umbp_early_load、umbp lazy、OffloadingConnector、umbp_swa_window、umbp_store_dedup、umbp_load_pool、k42 / k44（P 48k）、k47（wq_b fp8-q）、k48（cushion 4）。

## 3. 建议步骤
1. 读本文件、skill `dsv41-pd-aus-env`、`RETRO-AUS-1129-1207.zh-CN.md`、k45 相关 analysis（k39-step-breakdown、d-moe-overlap、p-smla-rope、decode-kernel-backports 等）。
2. 拉 vLLM main、ROCm/aiter main，逐项核实第 2 节"上游状态"，写成表（改动 → main 是否已有 / PR 号 / 状态 / 需要的适配）。
3. 定镜像方案：最新 rocm nightly 基础镜像 + vLLM main commit（+ 需要的 aiter 版本），改 kit `build_image.sh`；先构建"纯 main"镜像，在 AUS 上用 k45 的启动参数跑一轮基线（不带任何 patch），得到起点。
4. 按收益从大到小逐项上游化（参考 LOG 里的单项收益：D FP8 通信、P FP4 直通、k=2/a4w4、D graph cap、D combine 重叠、P 分块 / 共享专家窗口、SPF、sparse MLA 系列…）；每项：适配 → 单测（复用 instr 的单测思路）→ 提 draft PR / cherry-pick → 加进镜像 → 端到端确认收益仍在。
5. 全部叠完后 k45 等价配置 @ c1152 正式跑，GATE=1；同节点交替对照（A/B/A/B），对齐 k45。
6. 更新 `llying/example/vllm_1p1d_dsv41_flash` 的 recipe 与 README；过程记录写到 `dev/pd_opt/vllm_dsv41_agentx`。

## 4. 注意事项（来自本轮经验）
- 节点：AUS `Compute-DCPT` / `emad` / `batch`，可被抢占；hold 整机 + `srun --overlap`；不要 `--begin`；提前排下一个作业。登录节点不做构建 / 拉镜像 / 测试。
- 镜像构建在计算节点做；Docker Hub 需匿名拉取（`DOCKER_CONFIG=$(mktemp -d)`）。
- 同一节点前几个小时性能会漂（基线 812k → 829k），A/B 必须交替；同节点噪声 ~0.4%。
- 运行中的脚本不要原地改（NFS 上 Stale file handle）；`pkill -f` 会杀掉自己的 shell。
- 计划 / 汇报前先 `git pull` 并读 crusoe 的最新 LOG / COORDINATION。
- vLLM PR 提到 vllm-project/vllm 官方仓库，draft；提交信息用 `git commit -s`；PR 描述末尾按会话 system reminder 的署名要求。

## 5. 新窗口启动 prompt（可直接粘贴）
```
你接手 DeepSeek-V4.1-Flash 1P1D（Infera + vLLM，AUS 集群 MI355X，P DP2 + D DP2 同节点）的 upstream 任务。
先读：/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/HANDOFF-upstream-k45.zh-CN.md（任务定义、k45 改动清单、步骤、注意事项），
skill dsv41-pd-aus-env（AUS 环境与节点检查），以及 RETRO-AUS-1129-1207.zh-CN.md。
目标：基于最新 vLLM rocm nightly 镜像、并把其中 vLLM 换成 vllm-project/vllm main 最新版本，把 k45 recipe 的全部改动按新版本适配：
Infera 自身改动直接改 Infera 代码；vLLM/aiter 侧改动若上游已有 PR 就 cherry-pick 该 PR 的 commit，没有就提 vllm-project/vllm（或 ROCm/aiter）的 draft PR，Infera 里的 patch 就 cherry-pick 这个 PR——端到端测试代码必须与提出的 PR 一致，不再用 monkey-patch instr。
适配后在 AUS 上跑端到端 AgentX @ c1152（GATE=1）对齐 k45（crusoe 841,193 tok/s/GPU）。recipe 更新到 Infera 分支 llying/example/vllm_1p1d_dsv41_flash；过程与实验记录放在 dev/pd_opt/vllm_dsv41_agentx 分支（新目录）。
第一步：逐项核实改动清单在 vLLM / aiter main 上的状态，给我一张表，并提出镜像方案，等我确认后再开始改代码和提 PR。
```
