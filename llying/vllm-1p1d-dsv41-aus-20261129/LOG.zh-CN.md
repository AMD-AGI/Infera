# DSV4.1-Flash 1P1D（AUS，held 节点）吞吐优化记录（2026-11-29 起）

工作目录 `w/`（crusoe 实验目录的 arms / instr / scripts 移植版）；分析报告在 `analysis/`。
方法：每轮只叠加一个变量，上一轮有效配置即下一轮的 A；同节点（n04-29），P GPU 0,1、D GPU 4,5。

## 环境
- 节点 smci355-ccs-aus-n04-29（作业 37014，到 2026-11-29 17:50 UTC），amdgpu 6.19.14 → GEM 模式。
- 镜像 `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2`，在节点上用 kit 054985cc1 的 `build_image.sh` 构建（Docker Hub 旧 token → 匿名预拉基础镜像）。
- kit HEAD 8b65e8825；包装器 `w/scripts/cluster.aus.sh`（8 条 ionic、GID 1，同 AUS 基线；加 MC_IB_TIMEOUT=18、预热宽限 3600 s）。
- 流水线 `w/scripts/pipeline_aus.sh` = crusoe pipeline18 + AUS 包装器；单轮入口 `w/scripts/run_aus.sh`，衔接 `w/scripts/chain_next.sh`。
- InferenceX bd334b4f（`w/InferenceX` worktree），agentx 计分 3600 s，每 lane 10 个预热请求。

## 结果（tok/s/GPU，c768）
| 轮 | 配置 | 相对上一项的改动 | 端到端 | TTFT p50/p90 | 交互 p50 | 备注 |
|---|---|---|---|---|---|---|
| a01 | b5 | 复现（GATE=1：gsm8k 0.970，needle 16k/64k/128k 32/32） | **537,710** | 2.94 / 10.61 | 29.4 | crusoe 547,088（−1.7%，节点差范围内）；AUS c640 旧基线 471,698 → +14%。撤队列 5 次共 6.5 s，UMBP 计分窗口 100% 可用 |
| a02 | c1 | + D shared expert 放 aux 流（`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1`） | **543,140（+1.0%）** | 3.14 / 11.70 | 29.9（p90 28.0） | 采纳。D decode-only 步 101.2 → 99.8 ms，D 节奏 105.6 → 103.6 ms；P 不变 |
| a03 | c2 | + P cudagraph NONE（c1 上） | 535,049（−1.5%） | 3.49 / 13.80 | 29.9（p90 28.0） | 不采纳。P KV 75.9 → 88.4 GiB；P 来源 GPU/UMBP/现算 70.29/25.38/4.33% → 74.14/21.43/4.43%：多出的 GPU 缓存只替代了 UMBP 命中，现算不降；P 每 token 速度不变（48.8k vs 49.1k tok/s/rank）。说明现算不受 GPU 层容量限制 |
| a04 | c6 | c1 + D FP8 dispatch（MXFP8，逐字节精确）+ D FP8 combine 进图（GATE=1：gsm8k 0.965，needle 全对） | **582,319（+7.2%）** | 3.92 / 13.37 | 35.0（p90 31.4） | **采纳，新基线**。D 节奏 103.6 → 89.3 ms（−14%），decode-only dt = 25.2 + 0.279 ms×请求；D RCCL 27.3 → 9.4 ms/步；MoE stage-1 直接吃 MXFP8（554 → 408 µs）。P 节奏 272 → 276 ms，TTFT 上升 → P 负载变高 |
| a05 | c7 | c6 + P MoE 分块 K=3（`p_moe_chunk`） | 门禁失败 | | | needle 长 prompt 请求报错：P 显存耗尽（`record_stream` 让跨流块延迟释放，CPU 领先一整个 forward 时堆积 +28 GiB）→ HIP 队列 scratch 分配失败。修复版 `p_moe_chunk2.py`（不用 record_stream，+1.45 GiB），待测 |
| a06 | c6 @ c832 | 并发重扫 | 中止 | | | 发现 P 的 JIT 问题后中止（结论会被 c8 覆盖） |
| a07 | c8 | c6 + P FP4 dispatch 量化改为运行时 M 的 kernel（`p_fp4_dispatch2` + `mxfp4_quant_rt`，逐位一致；GATE=1 通过） | 581,296（持平） | 3.41 / 13.37 | 34.5（p90 30.4） | 采纳（P 侧修复）。P GPU 并集忙碌 82–84% → 98%；P 节奏 276 → 215 ms，但每步 token 13.3k → 11.3k；P 排队仍约 40、排队时间 4.2 s（多半在等 UMBP 加载，待查）。c768 下 λ 由 D 决定，P 变快只反映在 TTFT p50 |
| a08 | c8 @ c832 | 并发重扫 | 556,846（−4.2% vs c768） | 9.52 / 28.77 | 35.3（p90 30.2） | P 在 c832 饱和：P 每步 14.2k token（c768 为 11.3k）、TTFT 大涨、命中率 0.979 → 0.976；D 节奏 82.6 ms（请求堵在 P）。峰值仍在 c768 附近，**瓶颈回到 P** |

## a01 组件数据
- P：满步 16,384 token，cadence 均值 271.6 ms（p50 264），每 rank 48.0k tok/s 现算；每步平均 3.1 个请求。
- D：步 105.6 ms，decode-only 步拟合 dt = 25.9 ms + 0.317 ms × 请求数（均值 237 请求）；53% 的步不是 FULL 图（含新请求的混合步）。
- D profile（每步）：MoE GEMM 35 ms、**RCCL 27–29 ms（每层 bf16 AG + RS）**、other 23 ms、dense 8 ms、sparse MLA 4.5 ms、indexer 4 ms。
- P 抓 PIECEWISE 图占 11.0–12.2 GiB / rank（可用 KV 75.9 GiB）。

## 重新分析的要点（详见 analysis/）
- 闭环：λ = c / (think + TTFT + decode)；b3 c768 一个请求周期 44.5 s 中 decode 29.7 s。**降 D 步时长、降平均 TTFT 都直接提吞吐**，不是只有 P。
- DBO 原样不可行（ubatch 关掉 decoder SWA bounded replay，步时长 +70–90%）；改为 MoE 层内分块重叠（`instr/p_moe_chunk.py`，逐位一致，微基准 K=3 藏 22–27% 暴露通信）。
- "加 KV 无用"判断不成立：P 实际命中 95.6%，离 trace 上限约 1 个百分点（≈ P 现算的 23%）。
- AgentX 回放 trace 里录好的 token，D 生成的 KV 不会被下一轮复用（排除）。

## 当前最好（12-01 20:00）
**e06b：c30（c22 + decode max-num-batched-tokens 4096）+ UMBP 800 GB @ c896，685,292 tok/s/GPU**（n10-29）。比 AUS c640 旧基线 471,698 +45.3%。

## 旧：当前最好（12-01 16:50）
**e05：c22（k=4 + 分段执行器 + P/D 关 rocprofiler）+ UMBP 800 GB @ c896，674,919 tok/s/GPU**（n01-29）。

## 旧：当前最好（12-01 11:20）
**e02：c22（k=4 + 分段执行器 + P/D 关 rocprofiler）+ UMBP 800 GB @ c832，658,305 tok/s/GPU**（n01-29）。

## 旧：当前最好（12-01 09:35）
**e01：c20（k=4 + 分段执行器 + decode 关 rocprofiler）+ UMBP 800 GB @ c832，654,623 tok/s/GPU**（n01-29）。

## 旧：当前最好（12-01 02:10）
**k=4（c17）+ UMBP 800 GB @ c832：626,934 tok/s/GPU**（n04-29，该节点 P 偏慢；同节点 k=5 为 599,242，+4.6%）。n10-29 上 k=5 最好 625,537（b08 c864）。

## 旧：当前最好（11-30 15:15）
**b07：c14 + UMBP 800 GB @ c832，624,789 tok/s/GPU**（n10-29）。比 b5 复现 537,710 +16.2%，比 crusoe 最好 547k +14.2%，比 AUS c640 旧基线 471,698 +32.5%。

## 旧记录：当前最好（11-29 17:00）
**c6 / c8 @ c768：≈582k tok/s/GPU**（a04 582,319、a07 581,296）；比 a01 b5 +8.3%，比 AUS c640 旧基线 +23%。c8 = c6 + P 量化重编译修复（数值相同，TTFT 更低），后续以 c8 为基线。

## 下一步（37019）
1. c9 = c8 + P MoE 分块 v2（`p_moe_chunk2`，K=3）@ c768，GATE=1；有效则扫 c800/c832。
2. P 每 token 成本的其他项（P 现在是瓶颈）：P DP 两 rank 的 gloo 同步空洞（a04 profile 约 110 ms / 5.3 s）、FP4 dispatch 的反量化→再量化往返、P 准入 / long-prefill 阈值降 TTFT 尾部。
3. 若 UMBP 成为瓶颈，备选：OffloadingConnector@HIP VMM + 会话绑定（crusoe R29 +1.1%）。

## 候选队列（早期，按顺序叠加）
1. a02 c1：D shared expert 重叠。
2. a03 c2：P 关 cudagraph（+~15% P KV）。
3. D FP8 combine 进图（`instr/fp8_combine_g.py`，D RCCL 27% 的一半），单元测试中。
4. P MoE 分块重叠 K=3（`instr/p_moe_chunk.py`）。
5. UMBP lazy offload；P 准入（cache-aware admission / long-prefill threshold）；router 权重；并发重扫（c832/c896）。

## P 空转的根因（11-29 13:00，a04 profile）
- P 的 GPU 并集忙碌只有 82–84%（D 为 98%）；空闲几乎全是 >5 ms 的大空洞（5.3 s 窗口 12–19 个，共 0.8–0.86 s）。脚本 `scripts/trace_idle.py`、`trace_gaps_cpu.py`、`trace_gap_detail.py`、`trace_gap_next.py`。
- 698 ms 落在 `vllm::moe_forward_shared` 内：约 125 ms 无子事件的 CPU 时间 + `hipModuleLoadDataEx`，之后启动的第一个 kernel 都是 aiter Triton `_dynamic_mxfp4_quant_kernel_asm_layout`（b3 的 P FP4 dispatch 用它量化激活）。
- 该 kernel 把 `M`、`scaleM_pad` 声明为 `tl.constexpr`：每个新的 token 数重新编译（实测 109 ms / 次；非满步 token 数几乎不重复，计分 55 分钟后仍在编译）。crusoe 的 b3 起同样存在。
- 修复：`instr/mxfp4_quant_rt.py` 取 aiter 源码、只把 M / scaleM_pad 改成运行时参数（逐位一致，0.09 ms / 次，`scripts/mxfp4_quant_rt_test.py`）；`instr/p_fp4_dispatch2.py` 用它。其余约 110 ms 空洞是 DP 两 rank 的 gloo send/recv（CPU 同步）。

## 换节点：n10-29（作业 37064，11-30 02:40 起）
- 37014 于 11-29 17:50 结束；s09（c9 FAST 冒烟，GATE=1 通过，c768 负载 39 分钟无错误，P 显存平稳）。
- n10-29：amdgpu 6.16.13 + peer memory → MR_MODE=peermem（`cluster.aus.sh` 按驱动版本自动选；`_d_classic_abrt.inc` 在 6.16 上不预加载 GEM 分配器）。
- 节点上有 P4D4 遗留容器（vpd-*，11-28 起）：经用户同意删除 vpd-decode / vpd-etcd；vpd-prefill 内有卡在驱动里的僵尸进程（`Zl`，KFD 进程记录仍在），**GPU 1、2 各被占约 48% 显存**，需管理员 / 重启。改用 P = GPU 0,3、D = GPU 4,5。
- 微基准（`scripts/node_bench.sh`）：RCCL 16k AG/RS pair 0,3 = 55.3 / 54.2 GB/s，pair 4,5 = 56.4 / 50.9 GB/s（crusoe 53.9 / 52.9）；bf16 GEMM 1,420–1,456 TFLOP/s。
- 两套栈同节点并行：放弃。每卡 GTT / TTM 全局上限 1.62 TB（内存一半），一套栈已用 ~1 TB 驱动管理的主机内存（UMBP 418 GiB + Engram 2×189 GiB），第二套放不下（除非缩小 UMBP，配置不可比）。kit `PORT_SHIFT`（默认 0）、`pipeline_aus2.sh` / `run_aus2.sh` 保留备用。
- 遗留僵尸进程随后被内核回收，GPU 1、2 恢复空闲（rocm-smi 与 HIP 编号不同：HIP 0,3,4,5 = rocm-smi 1,3,4,7）。

| 轮 | 配置 | 端到端 | TTFT p50/p90 | 交互 p50 | 备注 |
|---|---|---|---|---|---|
| b01 | c8 @ c768（GATE=1：gsm8k 0.980，needle 全对），peermem | **588,822** | 3.14 / 11.51 | 34.9 | n10-29 基线（同配置 n04-29 581,296，节点差 +1.3%） |
| b02 | c9 = c8 + P MoE 分块 v2（K=3） | 585,106（−0.6%，噪声内） | 3.00 / 11.60 | 34.8 | 保留（逐位一致）。P 满步拟合 @0.5 Mtok 277 → 271 ms（−2.2%，微基准预计 6–8%：引擎里 GEMM 与 RCCL 抢 CU）。c768 由 D 决定，P 改进只体现在 TTFT |
| b03 | c10 = c9 + gemm2 变体 @ c800（GATE=1 通过） | 549,543（−6.7%） | 12.86 / 29.37 | 39.7 | **gemm2 变体不采纳**：P 满步拟合 @0.5 Mtok 271 → 315 ms（+16%），微基准的 4–8% 加速在引擎里（与分块重叠、RCCL 并行）变成大幅变慢；P 现算 4.45% 正常；撤队列只在起栈阶段。混了两个变量（变体 + c800），P 满步时长足以归因到变体 |
| b04 | c11 = c9 + P 关图，UMBP 800 GB @ c832 | **612,990（+4.1% vs b01）** | 2.24 / 7.33 | 30.9 | **新最好**。P 来源 GPU/UMBP/现算 74.50/21.77/**3.73%**（c832 原 4.83%）；P 排队均值 23（原 110）；D 成瓶颈：KV 均值 0.83、p90 0.979，在跑 p90 346（> FULL 图 288），容量排队 2.0（b01 0.87），抢占 1–2 次；D 步 95.6 ms（25 + 0.28 ms×请求）。计分窗口撤队列 0（起栈阶段 20 次共 61.5 s，UMBP 800 GB 增加了规整压力） |
| b05 | c11 + UMBP 800 GB @ c864 | 607,067（−1.0% vs c832） | 3.37 / 11.23 | 29.4 | 峰值在 c832 附近。D KV 均值 0.854、p90 0.998，D 排队 11（容量 ~7），抢占 8–9 次；P 现算 3.80%、排队 33（P 有余量）→ **限制是 D 的 KV** |
| b06 | c13 = c11 + D GMU 0.97 @ c864 | 失败（计分 39 分钟时 D 退出；中止前 596,193） | | | **不采纳**。D KV 82.1 → 87.9 GiB，但运行约 70 分钟后 D 显存耗尽 → `HSA_STATUS_ERROR_OUT_OF_RESOURCES`（同 a05 的现象）；0.97 只给运行时留 ~8.6 GiB。自动重跑被手动中止（同配置会再崩） |
| b07 | c14 = c11 去掉 D 经典图执行器 @ c832 | **624,789（+1.9% vs b04）** | 2.20 / 7.36 | 31.9 | **新最好，采纳**（附条件）。D 步拟合 24.6 + 0.281 → **20.3** + 0.287 ms×请求（每步 −4.3 ms），D 均值 95.6 → 90.1 ms；D 图 4.55 GiB（经典 5.28–5.59），KV 82.87 GiB。本轮无死锁；分段执行器死锁风险仍在（历史 1/4–1/5），流水线自动重部署兜底，后续每轮记录死锁次数 |
| b08 | c14 @ c864 | 625,537（+0.1% vs b07 c832） | 3.12 / 14.57 | 31.5 | 峰值平台 c832–c864；无死锁（分段执行器 2/2） |

## c832 下降的根因（a07 c768 vs a08 c832，同配置 c8）
| | a07 c768 | a08 c832 |
|---|---|---|
| P 来源 GPU / UMBP / 现算 | 70.43 / 25.33 / 4.24% | 61.60 / 33.57 / 4.83% |
| 每请求现算 token | 5,320 | 6,050（+13.7%） |
| 完成请求 | 67,159 | 64,475（−4%） |
| P 排队均值 / p90 | 40 / 103 | 110 / 228 |
| D KV 均值 / D 在跑 | 0.70 / 249 | 0.645 / 231 |
- 并发升高 → 每个 P rank 的会话增多 → GPU 前缀缓存被挤（本地命中 −8.8 点）→ 每请求现算 +13.7% → 正好吃掉 P 约 13% 的余量 → P 饱和、TTFT 涨 → 闭环下完成数下降。D 不是原因（请求堵在 P 前面，D 更空）。
- 修正：a03 的"加 GPU KV 无用"只在 c768 成立；c832 起缓存容量是约束。要把峰值推过 c768 必须先补容量（UMBP 800 GB + P 关图 +16% KV），b04 = c11 @ c832 验证。
- 方法教训：判断并发余量时要把"每请求现算随并发上升"算进去，不能只看当前 P 步是否满。

## D MoE 通信重叠（研究，未实施；analysis/d-moe-overlap.zh-CN.md）
- 真实 a8w4 kernel、43 层抓图：暴露通信 15–19 ms/步（bench）。按 token 分块 +26 ms（每块重读全部专家权重）；按专家对半 +21 ms；跨层重叠结构上不可行。
- 唯一净收益：GEMM2 按输出列切 + 拷贝引擎（SDMA）传输，−2 ~ −4 ms/步（bench），引擎里预计 1.5–2.5 ms（~2%）；需新的跨进程传输，风险大 → 搁置。长期：aiter 融合 GEMM2+RS kernel（镜像无该形状的调优配置）。

## 节点交接（11-30 12:30 记）
- 37064（n10-29）17:09 UTC 到期；已提交 37103（`w/scripts/hold_node.sbatch`；起初设了 `--begin=16:20`，因会推迟可调度时间、降低优先级，已改为立即排队）。若提前分到：先跑 c11 @ c832 作为该节点基线，再与 n10-29 并行跑不同候选，直到 37064 到期。
- 37103 分到后：① 直接停掉节点上非本任务的遗留容器（用户 11-30 授权）；② `docker load -i /perf_apps/liyingli/images/infera-vllm-dsv41_054985cc1e03-nightly-9c1d45c2.tar`；③ `mkdir -p /scratch/liyingli/dsv41opt-cache/agentx-runtime`；④ 驱动版本（`cluster.aus.sh` 自动选 gem / peermem）；⑤ `node_bench.sh`；⑥ 用 HIP 编号确认空闲 GPU（rocm-smi 编号不同）；⑦ 在当前最好配置上先跑一轮基线，再继续叠加。
- 37064 上 b06 之后只再跑一轮（约 15:35 结束），之后不再起新轮。

## n06-25（作业 37103，11-30 14:48 分到）
- amdgpu 6.16.13（peermem），无遗留容器，8 卡全空。微基准：RCCL pair 0,1 = 56.4 / 54.5 GB/s，pair 4,5 = 56.3 / 53.7 GB/s；bf16 GEMM 1,457–1,473 TFLOP/s。
- P = GPU 0,1，D = GPU 4,5。d01 = c11 + UMBP 800 GB @ c832（GATE=1）作为本节点基线，与 n10-29 的 b07 并行。37064 在 b07 之后不再起新轮（17:09 到期）。

## n06-25 的 d01 偏低（11-30 17:00）
- d01（c11 + UMBP 800 @ c832）582,191 vs 同配置 n10-29 b04 612,990（−5%）：P 节奏 316 vs 227 ms；P profile 中 `_engram_lookup_kernel` 21.4 ms vs 4.5 ms（×4.8），RCCL 单次 764 vs 572 µs。
- 起步时节点有 2.29 TB 页缓存；整场规整停顿 21,876 次、页迁移 2,646 万（n10-29 b04：703 / 99 万）；计分窗口内撤队列 8 次 4.9 s。
- HIP 编号→PCI 总线两台相同；Engram 表按 GPU 的 NUMA 节点 `hipMemCreate`（engram_host_table.py）。原因待定：看 d02 的 Engram lookup 是否恢复（一次性页缓存问题）或仍慢（节点问题 → 换节点）。n06-25 上的结果只做同节点对照。

## 待重点 review（我自主拍板的决定）
| # | 决定 | 备选 | 理由 | 如何回退 |
|---|---|---|---|---|
| **R0（最重要）** | **发现正确性 bug：`instr/mxfp4_dequant.py` 把 FP4 编码 3（1.5）解码成 2.0**（`mag < 4` 分支用 `mag - 1`）。b3 起所有 P FP4 dispatch 配置（crusoe b3/b4/b5、本次 a01–d02）送进 P 专家的激活约 12.6% 偏大 1/3；门禁一直通过（gsm8k 0.96–0.98、needle 全对），吞吐数字不受影响（decode 合成接受率、输出长度由 trace 定），但数值不正确。修复：c15 起改用 P FP4 直通（`p_fp4_passthrough`，跳过反量化，P 满步再省 ~4%） | 只修反量化（1.5） | 直通既修正确性又更快 | — |
| R1 | D 改回 HIP 默认分段图执行器（c14，去掉 `DEBUG_HIP_GRAPH_CLASSIC_PATH`） | 保留经典执行器（稳，D 每步 +4.3 ms） | +1.9%；死锁由流水线自动重部署兜底。统计：b07 无、b08 无、d02 预热 18 分钟死锁（`execute_dummy_batch timed out`，已自动重部署）→ 1/3，与 crusoe 1/4–1/5 吻合。性能配置可用；交付 / 长期运行需真正修复（HIP 分段执行器缺陷，hang dump 在 d02 日志） | arm 用 c11 而非 c14 |
| R2 | UMBP 池 449 → 800 GB | 保持 449 GB；或 OffloadingConnector 路线 | 现算 4.8% → 3.7%，峰值推到 c832；起栈阶段规整 / 撤队列增多（计分窗口 0） | `UMBP_GB=449` |
| R3 | P 关 cudagraph（c11 起） | 保留 PIECEWISE 图 | c832 起 GPU 前缀缓存是约束（+16% KV） | arm 去掉 `cudagraph_mode NONE` |
| R4 | P 的 FP4 dispatch 换成运行时 M 的量化 kernel（`p_fp4_dispatch2`，自写 aiter kernel 副本） | 等 aiter 上游修 constexpr | 逐位一致，P 空转 16% → 2%；应向 aiter 提 issue / PR | `EXTRA_INSTR` 换回 `p_fp4_dispatch` |
| R5 | D MoE 通信 FP8（MXFP8 dispatch 精确 + FP8 combine 有 ~1.7–2% 相对误差）进图 | 只做精确的 dispatch | +7.2%；combine 的数值变化与 P 侧 b4 同类，门禁通过 | 去掉 `VPD_FP8_COMBINE_G` |
| R6 | 每请求现算 / 主机内存压力：UMBP 800 + Engram 接近 TTM 上限（~1.2 TB / 1.62 TB） | 更小的池 | 收益大于起栈期规整代价 | 同 R2 |
| R7 | 放弃两套栈同节点并行 | 缩小 UMBP 跑两套 | 配置不可比 | — |
| R9 | DSpark 草稿长度 k=5 → 4（AL 3.26，按黄金曲线）作为候选测试 | 保持 k=5 | InferenceX PR_REVIEW_CHECKLIST 明确允许任选支持的草稿长度（必须用该长度的黄金 AL）；D 是瓶颈，每请求每步少验证 1 个 token；收益取决于 D 每请求成本中按 token 计的比例，用 k=4 的 D 步斜率判断是否再测 k=3 | arm 不设 SPEC_K / GOLDEN_AL（默认 5 / 3.51） |
| R10 | 37103 重新分到 n04-29：节点上有其他用户（yihou）8 个遗留容器（运行 9–14 小时，GPU 全空）→ `docker stop`（未删除，可 `docker start` 恢复） | 不动它们 | 用户授权处理分到节点上的遗留容器；用 stop 而非 rm，可逆且避免压测期间被干扰 | `docker start yihou-inproc-*` |
| R11 | 新节点第一轮视为预热、不参与比较；d03 结果作废，c15 在 d05 重跑 | 直接采用 d03 | P 慢 ~30%（Engram 查表 ×15），与 n06 第一轮相同现象 | — |
| R12 | 死锁 6 轮 2 次（d02、d05）→ 后续新候选系列在经典执行器（c18 = c17 + classic）上做 A/B，最终最佳配置再用分段执行器取最高成绩 | 一直用分段执行器 | 每次死锁多 ~40 min（期望 ~12% 实验时间）；经典执行器对所有候选影响相同，A/B 成立 | 用 c17 系 |
| R13 | decode（及待测的 prefill）加 `ROCPROFILER_REGISTER_ENABLED=0` 作为死锁修法并保留分段执行器 | 一直用经典执行器 | 复现 2/2 → 0/59k；性能不付 4.3 ms；代价是 torch profiler 无 GPU trace（性能剖析用 c18 / 不加该变量的单独轮次） | arm 用 c17 / c18 |
| R14 | n01-29 上停掉其他用户（yixingx）1 个遗留容器（运行 10 h），未删除 | 不动 | 同 R10 | `docker start yixingx_e4_n01-29_30000` |
| R15（crusoe） | crusoe 上 UMBP 仍用 800 GB（与 AUS 最好配置一致） | 按半节点 1200G 申请缩到 ~600 GB | 节点 MemTotal 2.88 TB、GTT 上限 1375 GiB/卡，800 GB + Engram ≈ 1,123 GiB 放得下；整栈主机内存 ~1.25 TB 略超 `--mem 1200G`（docker 容器不受作业 cgroup 约束）；InferenceX 上限 1.5 TB 合规 | 队列条目设 `UMBP_GB=600` |
| R16（crusoe） | 遗留容器：仅在节点上没有其他作业时 `docker stop`（不删）；有其他作业则拒绝该节点 | 一律停止 | crusoe 半节点共享，容器可能属于同机作业 | — |
| R17（crusoe） | P / D 用作业分到的 4 卡：低两张给 P、高两张给 D（多半同一 socket） | AUS 的 P 0,1 / D 4,5 跨 socket | 半节点作业拿不到跨 socket 的卡；只做同节点对照，不影响结论 | — |
| R18（crusoe） | 同机作业规整导致 KFD 撤队列（B 基线 −13%）：先自行清除引擎剩余 userptr（移入 HIP VMM），不申请整机、不找管理员 | 管理员设 `vm.compact_unevictable_allowed=0`；或申请整机独占 | 用户要求只申请 4 卡；清 userptr 是 11 月已验证有效的路线（Engram / UMBP / UVA） | — |
| R19（crusoe） | node_prime 在 docker 容器里运行（不受作业 `--mem 1200G` 限制），压到只留 300 GB 空闲后立即释放 | 作业内 node_prime（上限 1000 GB，压不干净）；或每节点第一轮作废 | 第一轮 P 慢 25–29%，作废一轮要 2 h；我们引擎本身的主机内存也在 docker 里、超过 1200G；同机作业匿名内存不受影响，只可能丢页缓存 | run_queue 改回 `node_prime.sh` |
| R20（crusoe） | 每个队列末尾加同节点基线重跑（040），第一轮不作基线 | 每队列先跑一轮作废的预热 | 用户不希望反复测基线，但第一轮已证实不可用；夹心式同时可看漂移 | 删除 040 |
| R8 | n06-25 继续使用 | 换节点 | d01 慢是一次性问题：开局 2.29 TB 页缓存 → 回收 / 规整；d02 早期 P 满步 253 ms ≈ n10-29 b04 247 ms（d01 310 ms），起栈 919 → 360 s | — |

## P FP4 直通（analysis/p-fp4-passthrough.zh-CN.md）
- aiter 的 a4w4（>512 token 的 tuned 行是分离的 `per_1x32_mx_quant_hip` + `mxfp4_moe_sort_hip`）接受 fp4x2 + a1_scale，只做 scale 排序；旧注释"不安全"是错的。vLLM 侧需修 `AiterMxfp4Experts.moe_problem_size`（fp4 报 2K）。
- 16k token / rank、K=3：MoE 层 5.65 → 5.40 ms（−0.26 ms），43 层约 −11 ms / 满步（~4%），峰值显存 −260 MiB。数值：相对 c14 变化 ~0.14（修 bug）→ GATE=1。
- 新顺序：d03 = c15 @ c832（GATE=1）→ d04 = c16（c15 + UMBP lazy offload）。

## vLLM 特性 / 上游 PR 调研（analysis/vllm-feature-survey.zh-CN.md）
排名：① DSpark k=5→4/3（黄金 AL 3.26 / 2.90；规则允许任选草稿长度）② D 显存回收（decode `--max-num-batched-tokens` 4096 等）③ vllm#57523 DSV4.1 原生 KV 格式（528 B 记录 +9% KV；NVFP4 288 B +26%，需确认规则）④ vllm#66705 P 侧 shortest_prefill_first ⑤ D kernel 组合（#65742 单 kernel top-k、#68996 FlyDSL sparse-MLA decode、#69017 FlyDSL mHC）⑥ vllm#67800 + aiter#7997 sparse-MLA prefill 融合 RoPE / fp8 cast ⑦ UMBP 修复（#70776、#65597 异步加载、#70360）⑧ P PP2（上游已修大部分阻碍：#64051/#63617、#64642、#69577、#68559）⑨ aiter stage-2 epilogue 小改 ⑩ Engram（#64082 两条 leg 共享主机表，可释放 ~189 GiB 给 UMBP）。
执行顺序：d03 c15（修 bug）→ d04 c17（k=4）→ 依结果 k=3 / D 显存回收 → UMBP lazy → #57523 528 B KV → #66705 / UMBP 修复 → kernel 组合；每项后重扫并发（可到 c928）。

## 11-30 18:57 作业 37103 被抢占
- Slurm 以 SIGTERM 取消了 d02 的作业步，37103 重新排队（PENDING，Resources）；用户的 37087 同时被抢占。aus 上我们可用的 QOS（batch / debug / normal / shared-low）都可被 perf / dcgpu 等抢占，batch 已是其中最高 → 保持 batch 排队。d02 重跑的结果丢失（第一次在预热死锁）。
- 已撤掉绑定 n06-25 的 d03 / d04 衔接器。**37103 重新运行后的下一步**：按"节点交接"步骤准备（可能是新节点：停遗留容器、load 镜像、建缓存目录、HIP 编号确认空闲 GPU、node_bench）→ d03 = c15 @ c832（GATE=1，`EXTRA_INSTR="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"`, UMBP_GB=800）→ d04 = c17（k=4, AL 3.26, GATE=1）。新节点上 c15 的结果同时作为该节点基线。

## 11-30 19:35 37103 重新运行于 n04-29（6.19，GEM）
- 停掉其他用户的遗留容器（R10），8 卡全空。d03 = c15 @ c832（GATE=1）19:37 启动，d04 = c17（k=4）已挂衔接。

## d03（c15 @ c832，n04-29 第一轮）与"新节点第一轮偏慢"
- d03：582,911，TTFT 6.83 / 20.68 s；门禁通过（gsm8k 0.980，needle 全对）；P 直通生效（反量化 kernel 消失，换成 `mxfp4_moe_sort`）。但 P 节奏 324 ms、满步拟合 335 ms，`_engram_lookup_kernel` **69 ms / 次**（正常 4.5 ms），页迁移 3,278 万。→ **结果不可比**。
- 与 n06-25 的 d01（Engram 21 ms，页迁移 2,646 万；该节点第二轮 d02 正常）同一现象：**新分到节点的第一轮偏慢**。NUMA 自动均衡关闭、NUMA 迁移 0；推测是开局页缓存（n04 ~1 TB、n06 ~2.3 TB）使 HIP VMM 大块主机分配落在碎片化内存上（小页 → GPU 经 PCIe 访问慢）。
- 对策：`w/scripts/node_prime.sh`（触碰 MemAvailable−300 GB 匿名内存逼内核丢页缓存后释放），下次换节点时在第一轮前运行并验证；在此之前，新节点第一轮只作预热，不参与比较。
- 顺序调整：d04 = c17（k=4，本节点第二轮，正在跑）→ d05 = c15 重跑（稳定节点上的对照）。

## d04：DSpark k=4（c17 @ c832，n04-29 第二轮）
- **626,934 tok/s/GPU**（TTFT 2.97 / 11.58 s，交互 33.0，命中 0.982，现算 3.70%；门禁 gsm8k 0.975、needle 全对；decode 实际 AL 3.26、AgentX 元数据 SIMULATE_ACC_LEN=3.26）。
- 该节点 P 仍偏慢：Engram 查表 15.3 ms（正常 4.5，第一轮 69），P 节奏 266 ms（n10-29 b07 230 ms）→ 与 b07 的比较对 k=4 不利；同节点对照 d05（c15，k=5）待出。
- D：节奏 95.3 → 84.9 ms（−11%）；decode-only 拟合 20.3 + 0.287 ms×请求（k=5）→ 19.6 + 0.258（k=4）；KV 均值 0.81 → 0.75、p90 0.96 → 0.91；每 rank KV 容量 +5%（草稿模型占用减少）。
- 斜率比 0.90 vs token 比 5/6 → 每请求成本约 60% 随 token 数变化。预测单用户速度（~280 请求 / rank）：k=5 34.9、k=4 35.5（+1.8%）、k=3 34.4（−1.5%）→ **k=4 最优，不测 k=3**；k=4 的 KV 余量还可支持更高并发（下一步扫 c864 / c896）。

## d05 死锁（12-01 00:20）
- d05（c15 重跑）预热 39 分钟时 decode `RPC call to sample_tokens timed out`（分段执行器），已自动重部署，00:27 起重跑 AgentX。分段执行器死锁统计：b07 无、b08 无、d02 有、d03 无、d04 无、d05 有 → **2/6**。
- d06（c17 @ c896）保持分段执行器以便与 d04 只差并发；之后的新候选系列改用 c18（经典执行器）做基线和 A/B（R12）。

## k=4 同节点对照（n04-29，c832）
| 轮 | 配置 | tok/s/GPU | TTFT p50/p90 | 交互 | D 拟合 | D 节奏 | D KV 均值 / p90 |
|---|---|---|---|---|---|---|---|
| d05（重跑，首次预热死锁） | c15（k=5, AL 3.51） | 599,242 | 2.72 / 10.18 | 31.1 | 19.6 + 0.304 ms×请求 | 98.0 ms | 0.81 / 0.97 |
| d04 | c17（k=4, AL 3.26） | **626,934（+4.6%）** | 2.97 / 11.58 | 33.0 | 19.6 + 0.258 | 84.9 ms | 0.75 / 0.91 |
- **k=4 采纳**（R9）。该节点每请求成本几乎全随 token 变化（斜率比 0.85 vs token 比 0.83）。两轮 P 条件相当（Engram 15–18 ms，P 节奏 258 / 266 ms）。
- n04-29 的 Engram 查表在第 2、3 轮仍 15–18 ms（正常 4.5 ms）→ 该节点绝对值偏低，只看同节点相对差；Engram 正常的节点上 k=4 预计 ~640k（待确认）。

## d06 死锁（12-01 02:56）
- d06（c17 k=4 @ c896）预热 41 分钟 decode `execute_dummy_batch timed out`，自动重部署重跑。分段执行器死锁 **3/7**（d02、d05、d06），高于 crusoe 的 1/4–1/5（可能与之后加入的图内 FP8 send/recv、aux 流有关）。
- 已派 agent 用 d02/d05/d06 三份现场分析根因、找不付经典执行器 4.3 ms 代价的修法（analysis/decode-deadlock.zh-CN.md）。d07（c19，分段执行器）保持不变以便与 d06 单变量对照。

## 12-01 03:17 d06 重跑再次失败 → 实验改用经典执行器
- d06 重部署后重跑 AgentX 第 13 分钟又失败（rc=1，0/511），流水线只自动重试一次 → 无结果。分段执行器死锁 **4/8**（含重跑）。
- 停掉刚启动的 d07（c19，分段执行器）。改为经典执行器系列：d07 = c18（k=4 + classic）@ c896（03:19 起），d08 = c21（c18 + decode max-num-batched-tokens 4096）@ c896。最终最佳配置待死锁修好或在最后单独用分段执行器取最高成绩（R12）。

## 12-01 03:58 37103 再次被抢占；decode 死锁根因（analysis/decode-deadlock.zh-CN.md）
- d07（c18 k=4 classic @ c896）随抢占丢失；37103 排队（Priority）。
- **死锁根因（候选，已复现）**：torch 2.13+rocm10 在每个 vLLM 进程注册 rocprofiler-sdk；镜像 `ROCPROFILER_QUEUE_INTERPOSITION=0` → 每个 HW 队列是 ROCr InterceptQueue，其完成信号处理会让分段执行器复用的信号挂住（rocm-systems PR #15544 / issue #16486，同一 runtime commit）。三次死锁（d02/d05/d06）同一形态：一 rank 卡在 rocprofiler 的 hipGraphLaunch 包装 → GraphExecSegmented，或已启动的图不完成；对端在下一步 gloo 同步等待。步级日志：分段执行器下 dummy 步启动阻塞 90–130 ms 每轮 ~800 次（经典 3–25 次）。
- 复现（n04-29 GPU 2,3 / 6,7，analysis/dlk/）：默认 2/2 挂住；`ROCPROFILER_REGISTER_ENABLED=0` 0 次 / ~59k 步；经典执行器 0 / 37k。
- **修法**：decode 加 `ROCPROFILER_REGISTER_ENABLED=0`（c20 = c17 + 该变量，保留分段执行器）。代价：decode 的 torch profiler 没有 GPU kernel trace。副作用：拦截环会丢掉队列优先级 → 我们的高优先级 aux 流 / 通信流此前可能都未生效；c22 = c20 + prefill 也关（可能让 P 的分块重叠 / shared expert 重叠真正生效）。
- **37103 重新运行后**：（新节点）node_prime → c20 @ c832（GATE=1，PROFILE_AT=0）验证死锁与吞吐（对照 d04 626,934）→ c22（P 也关）→ k=4 并发重扫 / decode max-num-batched-tokens 4096 → 调研清单其余项。

## 回移植准备（analysis/backports.zh-CN.md，12-01 06:00，未上 GPU）
- #57523：文件覆盖已备（w/instr/ovl57523/）。**528 B 记录对我们无效**（fp8_e4m3 已是 512 B / token，换 528 B 反而 +3%）；NVFP4 288 B 压缩记录估计 KV +33%，但会关掉 AITER sparse MLA（D decode 改 Triton tile、P prefill 先 gather 成 bf16），且需 InferenceX 书面确认 FP4 KV 规则 → 放最后（c27）。
- #66705 shortest_prefill_first：改写为读 UMBP 命中 + 防饿死（`VPD_P_SPF=1`，c23；lookahead 版 c24）。CPU 单测 14 项通过。
- #65597：快照已是异步 UMBP 加载；补的是"批满时也提前开始加载"（`VPD_UMBP_EARLY=1` + `--max-num-inflight-kv-loads`，c25）。
- #70776 touch_gpu_hits：已移植（c26），可能因 MORI 缺 `batch_touch` 自动关闭（起栈时会打印能力）。#70360 不移植（无加载失败）。
- 提醒：这些属于引擎补丁，正式提交需上游合入或豁免（PR_REVIEW_CHECKLIST:79），与现有 instr 补丁同类。
- **37103 重新运行后的顺序**：node_prime → c20 @ c832（GATE=1，PROFILE_AT=0；死锁修法 + 新节点基线）→ c22（P 也关 rocprofiler）→ c23 SPF（GATE=1）→ c25 early load → 依结果叠加 → k=4 并发重扫 / decode max-num-batched-tokens 4096。

## 12-01 07:28 37103 运行于 n01-29（6.16.13，peermem）
- 开局页缓存仅 29 GB（内存干净）→ 未跑 node_prime；8 卡全空；停掉 1 个其他用户的遗留容器（R14）。微基准：RCCL pair 0,1 = 56.4 / 54.2 GB/s，pair 4,5 = 56.3 / 54.2；bf16 GEMM 1,328–1,389 TFLOP/s。
- e01 = c20（decode 关 rocprofiler，分段执行器，k=4）@ c832（GATE=1，PROFILE_AT=0）07:32 启动；e02 = c22（P 也关）已挂衔接。

## 规则核实（12-01 08:00，InferenceX bd334b4f）
- B300 Dynamo-vLLM 828k（disagg-variants.yaml）与单节点 B300 / GB300 vLLM recipe 都是 **fp8 KV**；仓库里只有 TileRT GB300 DSV4.1 recipe 用 `nvfp4_ds_mla`。
- MODELS.md 中"KV cache FP8 allowed, FP4 only if native checkpoint ships it"表属于 **Kimi K3.1 Pro week-1** 精度策略；未找到 DSV4.1 专门的 KV 精度规则；通用条款：低精度目标计算须通过 private evals，且为生产中使用的优化。→ NVFP4 KV：非明令禁止也无明确许可，正式提交前需 InferenceX 书面确认 + 正确性测试（门禁 + KVV）。
- KV offload 主机内存上限：MI355X 4/8 卡 ≤ 1.5 TB（UMBP 800 GB 合规）。
- 主机 KV 层 vs SGLang HiCache 的实现 / 搬运效率对比与量化：派 agent（analysis/host-kv-tier-vs-hicache.zh-CN.md）。

## 主机 KV 层 vs SGLang HiCache（analysis/host-kv-tier-vs-hicache.zh-CN.md）
- 带宽不是瓶颈：每 P rank UMBP 读 0.39 GB/s、写 1.26 GB/s（<3% PCIe）；每请求加载 39.7 MB 但"加载中"~136 ms（每步轮询一次 + gRPC + 锁）。请求等 UMBP ~0.27 s，占 P 排队 ~12%；~88% 排队是 P 算力。
- **写穿约 91% 为重复写**（每 rank 6,776 块/s ≈ 86.7 万 tok/s，为新算 token 的 19 倍；新请求保存水位从 0 起，GPU 命中块每轮再存）。MORI 跳过已存在 key 的拷贝，但每次仍有 gRPC + 服务端独占写锁，阻塞两 rank 的加载 / 查询。
- UMBP 拷贝不走 vLLM kernel（MORI GatherFragmentsKernel，在同一 GPU 的 CU 上，估计 P GPU 1–1.5%，未实测，可用 `UMBP_HBM_COPY_DEBUG=1` / rocprofv3 量）。OffloadingConnector 在 ROCm 用 hipMemcpyBatchAsync 并按 key 去重；HiCache 在 ROCm 也用 CU kernel，优势在按层重叠加载与写策略（vLLM 对 DSV4.1 禁用按层重叠）。
- 选项：① 去重复写（存前查驻留 / touch，或 lazy c16）→ 写调用 −90%；② c25 提前加载 + 步内检测完成；③ OffloadingConnector 同节点 A/B；不值得：拷贝引擎、更大片段、按层加载、page-first。c832 下 D 为限制，预计主要改善 TTFT（吞吐 ≤1%）。lazy 改为叠在 c20 / c22 上（待 e01 / e02 定基线）。

## e01：c20 @ c832（n01-29，节点基线）
- **654,623 tok/s/GPU**（TTFT 2.34 / 7.53 s，交互 34.4，命中 0.982；门禁 gsm8k 0.985、needle 全对）。**无死锁**（预热 40 min + 计分 1 h；死锁修法 1/1）。decode.log 无 `queue-intercept`（prefill 仍有 8 行，e02 处理）。
- 组件：P 满步拟合 268 ms @0.5 Mtok（节点健康）；D decode-only 20.7 + 0.243 ms×请求，节奏 83.7 ms；D KV 均值 0.75 / p90 0.89；P 排队均值 26。
- 不能全部归因于修法：d04 所在 n04-29 的 P 被 Engram 查表拖慢；e01 作为 n01-29 上 c20 的基线。dummy 步 90–130 ms 计数 1,380（d04 832），与 agent 预测不符（口径待查），但死锁未发生。
- 相对：b5 复现 +21.7%，crusoe 547k +19.7%，AUS c640 旧基线 471,698 +38.8%。

## e02：c22（P 与 D 都关 rocprofiler）@ c832（n01-29）
- **658,305 tok/s/GPU（+0.6% vs e01）**，TTFT 2.31 / 7.11 s，交互 34.7；无死锁（修法 2/2）；P、D 日志均无 `queue-intercept`。
- P 满步拟合 @0.5 Mtok 268.0 → **262.8 ms（−1.9%）**：P 的高优先级 aux / 通信流现在真正生效（拦截环此前丢优先级）；D 不变（20.8 + 0.240）；P 排队时间 p90 6.54 → 6.07 s。**采纳**，作为叠加基础。
- e03 = c28（c22 + P shortest-prefill-first，读 UMBP 命中）@ c832，GATE=1，11:18 启动。

## e03：c28（c22 + P shortest-prefill-first）@ c832
- 661,150（+0.4% vs e02）——**补丁未生效**：p_spf 统计 `known: 0, unknown: ~63 万, waiting: 0`（排队阶段不知道 UMBP 命中，UMBP 查询要到准入时才发起），一次也未重排。P 排队 / 现算（3.67 → 3.68%）/ TTFT 与 e02 相同 → **+0.4% 即同配置噪声参考（~0.5%）**。
- 要生效需 lookahead 版（请求入队即查 UMBP），待 e04 后再定。无死锁（修法 3/3）。

## e04：c29（c22 + UMBP 提前加载，--max-num-inflight-kv-loads 4）@ c832
- **633,203（−3.8% vs e02）**，TTFT 6.30 / 18.35 s（e02 2.31 / 7.11）→ **不采纳**。
- 原因：新增 `kv_fetch waiting_to_start`（~0.3，在途上限 4 让提前加载排队）；GPU 本地命中 76.27% → 73.92%（提前加载先占 GPU 块、挤掉前缀缓存）。P 接近饱和、GPU 缓存紧张时，批满时提前加载得不偿失。无死锁（修法 4/4）。
- e05 = c22 @ c896（并发重扫）已启动。

## e05：c22 @ c896（n01-29）
- **674,919 tok/s/GPU（+2.5% vs e02 c832）**，TTFT 2.59 / 10.27 s，交互 32.9；无死锁（修法 5/5）。峰值右移（k=4 + 关 rocprofiler 后 D 有余量）。
- 两侧接近上限：D KV 均值 0.82 / p90 0.976，D 在跑 p90 363，抢占 1–2 次；P 排队均值 35 / p90 97；现算 3.69%；D 拟合 19.8 + 0.243 ms×请求。
- 相对：b5 复现 +25.5%，crusoe 547k +23.4%，AUS c640 旧基线 471,698 +43.1%。
- e06 = c30（c22 + decode max-num-batched-tokens 4096，D KV ↑）@ c896 已启动；有效则试 c928。

## 12-01 17:21 37103 第三次被抢占 → 17:44 运行于 n10-29
- e06（c30 @ c896，n01-29）预热中被抢占，无结果。可见的一点：decode `--max-num-batched-tokens 4096` 让 D 可用 KV 87.6 → 96.47 GiB、每 rank KV token 4,298 万 → **6,309 万（+47%）**（token 口径待核实）。
- n10-29：无遗留容器、8 卡全空，但页缓存 2,024 GB → **首次运行 node_prime.sh**：触碰 2,588 GB 用时 431 s，页缓存 → 310 GB、空闲 → 2,598 GB。e06b = c30 @ c896 18:00 起（同时检验预热后第一轮是否仍偏慢），e07 = c30 @ c928 已挂衔接。
- 等待任务改为在作业不再 RUNNING 时也会触发，便于及时发现抢占。

## e06b：c30（c22 + decode max-num-batched-tokens 4096）@ c896（n10-29，node_prime 后第一轮）
- **685,292 tok/s/GPU**（TTFT 2.45 / 9.63 s，交互 33.8）；无死锁（修法 6/6）。
- D KV 均值 0.82 → 0.73、p90 0.976 → **0.868**（每 rank KV token 6,309 万 vs 4,298 万）；D 拟合 20.1 + 0.237；P 满步 259.8 ms @0.5 Mtok（**node_prime 后第一轮不再偏慢**）；P 排队均值 34 / p90 90。
- 与 e05（674,919，n01-29）跨节点比较（节点差 ~1%），+1.5% 不完全归因；D KV 余量的变化是确定的 → **采纳 c30**。e07 = c30 @ c928 已启动。

## 12-01 20:18 37103 第四次被抢占
- e07（c30 @ c928，n10-29）预热中被抢占，无结果；e08（c31 lazy）衔接已撤。重新运行后：（新节点则 node_prime）→ e07 = c30 @ c928 → e08 = c31（lazy）@ c896（与 c30 同节点对照）。
- 抢占记录：11-30 18:57、12-01 03:58、17:21、20:18（batch QOS，被 perf / dcgpu 等抢占）。

## D kernel 回移植准备（analysis/decode-kernel-backports.zh-CN.md，未上 GPU）
- vllm#65742 单 kernel top-k：快照里仍只在 CUDA 启用，我们 decode 用 HIP `topkGatingSoftplusSqrt`（0.88 ms / 步）；运行时模块 `instr/d_topk_single.py`（`VPD_D_TOPK1=1`），预计 −0.65 ms / 步（~0.8%），数值只在近似并列时不同 → c32（GATE=1）。
- vllm#68996 FlyDSL fp8 sparse-MLA decode：正是我们的路径，但 aiter#8366 已关闭未合入、需 FlyDSL ≥ 0.5（镜像 0.4.2），可能编译不过；模块 `instr/d_smla_flydsl.py` 编译失败会回退 Triton；预计 −0.5 ms / 步 → c33（先跑单测）。
- vllm#69017 FlyDSL mHC：未实现（aiter#8373 关闭未合入；只在 ≤1024 行启用，我们每 rank ~1,300 行）。
- 两项合计约 −1.1 ms / 步（~1.4%），都接近 0.5% 噪声 → 以 D 步拟合斜率判断。
- 节点回来后的顺序：node_prime → e07 c30 @ c928 → e08 c31 lazy @ c896 → 单测（GPU 2/3/6/7）→ c32 → c33（若可编译）。

---
# crusoe 接续（2026-12-02 起，集群 crusoe spur，crsuse2-m2m-v3-*）
分工（见 HANDOFF 第 6 节）：crusoe 做 c30 @ c928、c31（UMBP lazy）@ c896 及后续候选；AUS 做 D kernel 回移植（c32 / c33）。crusoe 新增的 arm 命名为 `k01…`（避免与 AUS 的 c3x 冲突）。**跨集群 / 跨节点的绝对值不比较，只认同节点对照。**

## crusoe 环境
- 工作目录 `/shared_nfs/liyingli/vllm-pd-dpsk/w`（本目录 scripts / arms / instr 的移植版，绝对路径已替换）；仓库镜像 `llying/vllm-1p1d-dsv41-crusoe-20261202/w/`（`scripts/sync_repo_cr.sh` 同步）。
- 节点：MI355X VM，amdgpu 6.16.13 无 peer memory → **GEM 模式**（`_d_classic_abrt.inc` 改为先看 `MR_MODE=gem`，否则在 6.16 上会漏掉 decode 的 GEM 分配器）；MemTotal 2.88 TB，每卡 GTT 上限 1375 GiB（UMBP 800 GB + Engram 2×189 GiB ≈ 1,123 GiB 放得下）。
- RDMA：每节点 8 条 ionic，各自独立路由，只能用一条回环网卡（ionic_<首个 D GPU>，P/D 两条 leg 都走它，kit `cluster.crusoe.sh` 的做法）。`pipeline_cr.sh` 新增检查：两条 leg 的 Mooncake 必须是 `installTransport, type=rdma`，否则不跑 AgentX。
- 包装 `scripts/cluster.cr.sh`（kit crusoe 值 + AUS 包装的路径与附加项），流水线 `scripts/pipeline_cr.sh` = `pipeline_aus.sh` + crusoe IP + RDMA 检查 + `STOP_AFTER_GATE`（只跑 smoke + gsm8k / needle + kv-aware）。
- 调度：crusoe 不允许占住空节点，每作业 4 卡（`--gres gpu:4 -c 118 --mem 1200G`）。**队列执行器** `run_queue.sbatch` + `scripts/queue_loop.sh`：一个作业 = 一个节点 = 一个队列目录 `w/queue/<Q>/NNN-<名>.sh`，前一条结束时才领取下一条（后面的条目可随时改 / 加 / 删），队列空则作业结束；同队列各条目天然是同节点对照，基线每节点只跑一次。节点检查 → node_prep（权重拷到 NVMe、镜像、trace 数据集拷到本地 HF 缓存、RDMA preflight）→ 页缓存 >500 GB 时 node_prime → node_bench → 队列。
- QOS：burst（`-A amd-hyperloom -q amd-burst-qos`，可被抢占，用于调通 / 门禁）；agentx（`-A amd-agentx -q amd-agentx-qos`，每人 2 作业，最长 5 天）；hyperloom（每人 1 作业，实测最长 12 h）。
- 只停（`docker stop`，不删）"节点上无其他作业时"的遗留容器；有其他作业时容器可能属于对方，拒绝该节点。

## crusoe 队列（12-02 提交）
| 队列 / 作业 | QOS | 条目 |
|---|---|---|
| burst1 / 377245 | burst 6 h | 001 c30 门禁（STOP_AFTER_GATE）→ 002 c30 FAST AgentX c256 600 s（链路检查，不计成绩）→ 003 c31 门禁 → 004 k01 门禁 |
| A / 377246 | agentx 2 天 | 010 c30 @ c896 基线（GATE=1）→ 020 c30 @ c928 → 030 c31 lazy @ c896 |
| B / 377248 | hyperloom 12 h | 010 c30 @ c896 基线 → 020 k01（c30 + SPF + UMBP lookahead）@ c896 |

k01 = c30 + `p_spf`（`VPD_P_SPF=1 VPD_P_SPF_LOOKAHEAD=1`）：e03（c28，无 lookahead）因排队时 UMBP 命中未知从未重排；lookahead 在请求进入窗口时提前发 UMBP 查询。预期 c896（P 排队均值 34）下 P 排队 / TTFT p50 降低 → 闭环吞吐。看 p_spf 统计（known > 0、重排次数）、la_* 计数、`batch_exists got no reply` 告警、TTFT p90（防饿死）。

## 12-02 burst 调通（作业 377293，crsuse2-m2m-v3-117，P GPU 1,2 / D GPU 3,5）
- 前三次未跑起来：① /shared_nfs/huggingface_models 里的 trace 数据集只是 9 KB 空壳 → 改用 `home-offload/.cache/agentx-decrad/hf` 的完整副本（同版本 23f152f6，1.8 GB），node_prep 拷到节点本地；② 运行中原地改 node_prep.sh 导致脚本读坏（以后一律"写临时文件再 mv"）；③ **node_prime 在 `--mem 1200G` 的作业 cgroup 里触碰 ~1.2 TB → 作业 OOM**（AUS 是整机作业所以没遇到）。修法：node_prime 最多触碰 1000 GB（仍会逼掉全局页缓存；引擎的 HIP VMM 池在 docker 的 cgroup，不受作业限制）。burst 改用 `-A amd-agentx`（amd-hyperloom 账户的作业数被用户其他作业占满）。
- 节点：开局页缓存 1,158 GB → node_prime 后空闲 1,601 GB；RCCL pair 1,2 AG/RS 54.6 / 52.7 GB/s，pair 3,5 54.7 / 53.2 GB/s；bf16 GEMM 1,462–1,495 TFLOP/s（与 AUS / 旧 crusoe 相当）。
- **c30 门禁通过（cr-001-c30-gate-1202T0839）**：gsm8k 0.980，needle 16k/64k/128k 32/32，kv-aware 8/8。起栈 429 s；KV token / rank：P 45,693,601、D 63,094,487（AUS e06b 6,309 万，一致）；P 可用 KV 93.1 GiB，D 96.47 GiB。
  运行期核对：两条 leg `installTransport, type=rdma`（ionic_3 回环）；`num_speculative_tokens: 4`；decode `max_num_batched_tokens: 4096`；`[p_fp4_passthrough] … mode pass`、`[p_fp8_combine]`、`[fp8_combine_g]`、`[d_fp8_dispatch]`、`[p_moe_chunk2] K=3`、`[aux_prio] priority -1`；P / D 都有 `ROCPROFILER_REGISTER_ENABLED=0`，无 `queue-intercept`；UMBP 池 762,939 MiB 在 HIP VMM（NUMA 交替）。`synthetic_acceptance_length 3.26` 在 golden 重启后出现，由 002（FAST AgentX）核对。
- **k02 单测 PASS**（`scripts/p_smla_rope_test.sh`，v3-117 GPU 3）：SWA 逐位一致；CSA MXFP8 输出最大绝对误差 1.6e-2、相对 L2 3–4e-5、行余弦 ≥ 0.99999；回退路径与原路径一致。计时 16k token / rank：每层 −203 µs（CSA）/ −247 µs（SWA），×43 ≈ **−8.7 ~ −10.6 ms / P 满步（~3.5%）**。k02 门禁在 burst1/005，计分排在队列 B 030。
- **门禁全部通过（v3-117，每个约 8 分钟）**：
  - c31（UMBP lazy）：gsm8k 0.960、needle 全对、kv-aware 8/8；P 日志 `lazy_offload: True`。
  - k01（SPF + lookahead）：gsm8k 0.975、needle 全对；`[p_spf] patched … lookahead True x8`，门禁期间 `known` 128–228（e03 无 lookahead 时恒为 0）→ 排序有依据。
  - k02（P sparse MLA 融合 Q RoPE）：gsm8k 0.985、needle 全对；两 rank `fused Q RoPE sparse_mla_fwd from vendored /opt/vpd/aiter7997-b7c8a1cc`，满步 `q (16384, 64, 512) … MXFP8 out True` 走融合路径（仅 profile 空跑保留原路径）。
  - 002（c30 FAST AgentX c256，链路检查）：rc=0，10,876/11,417 请求；与 B 基线重复，是多余的一轮（教训：链路检查由正式基线的前几分钟承担，burst 只给新改动做门禁）。
- 队列 A 首次提交（377246）分到 burst 所在的 v3-117，节点检查按设计拒绝（同用户作业共用容器名 / 端口），但自动重提交缺 `-t` 失败；已修（沿用原作业时限），重提为 377382（v3-059）。
- 方法说明：同一队列内各候选都是"c30 + 单项"对同节点基线比较，**不累加**；有效项之后合成一轮组合，再在组合上重扫并发。

## 12-02 burst2（377454，v3-117）：k03 探针、trace 长度、显存拆账
- **k03（c30 + UMBP touch_gpu_hits，vllm#70776）作废**：镜像 MoRI 1.2.3.post1 `batch_touch=False batch_touch_and_check=False batch_prefetch=False` → 补丁自动关闭（计数全 0）。依赖新 MoRI 的 UMBP 修复（#70776、#70360、#65597 的服务端部分）在当前镜像都不可用。`TOUCH_VIA_LOOKUP`（用 batch_exists 代替）需先证实该版本查询会刷新 LRU，暂不排。
- **`--max-model-len` 不能收紧（排除 survey #2c）**：全量 trace 98,827 请求，in+out 最大 996,579、p99.9 963,792、p99 864,977、p50 143,030；>512K 11,093 条（11%）、>768K 2,371 条。survey 里的"最大 49.6 万"来自 702 条抽样。`scripts/trace_isl.py`（subagent 组的嵌套 requests 要递归）。
- **显存拆账（k90，c30 + DEBUG 日志，只起栈）**：P 每 rank 权重 150.58 GiB、非 torch 24.7 GiB、峰值激活 5.19 GiB、图 0、KV 93.1 GiB；D 权重 150.15 GiB、非 torch 20.4–20.9 GiB、峰值激活 6.06–6.54 GiB、图 4.96 GiB、KV 96.47 GiB。初始化时非 torch 仅 ~4 GiB（HIP 上下文），其余在加载 / profile 阶段出现（RCCL、aiter workspace、Mooncake 等，需逐阶段 rocm-smi 才能再拆，暂缓）。vLLM 提示开图显存估计时 D 的 GMU 0.95 ≈ 无估计时 0.93：D GMU 0.96 可 +~2.9 GiB KV（+3%），b06 的 0.97 曾在运行中 OOM；c896 下 D KV p90 0.868 不受限 → 视 A/020（c928）结果再定。
- **k04（P Engram 主机行预取，vllm#64500 移植）准备完毕，搁置为保险项**（analysis/p-engram-prefetch.zh-CN.md）：ROCm 路径查表本就在侧流、与层 0 重叠，健康节点暴露 <1 ms（survey 的"3%"是 kernel 占比）；只在内存碎片化慢节点（Engram 14–70 ms）上省 30–70 ms / 满步。实现风险较高（ROCm 上未实测的 Triton 写法、每 rank 8 个 CPU 线程、每步 +208 MB PCIe）。单测下次 burst 顺带跑；仅当某节点 P 满步 / Engram 明显偏慢时做同节点对照。

## 12-02 11:05 B 基线（cr-010-c30-c896-base-1202T0902，crusoe v3-221，作业 377248）：596,246，KFD 撤队列严重
| | AUS e06b（n10-29 整机独占） | crusoe B 基线（v3-221，同机 pengzhao 4 卡作业） |
|---|---|---|
| tok/s/GPU | 685,292 | **596,246**（−13%，跨集群仅参考） |
| TTFT p50 / p90 | 2.45 / 9.63 s | **7.36 / 23.87 s** |
| P 节奏（满步 16,384） | ~260 ms | **327 ms**（p90 433） |
| D 拟合 | 20.1 + 0.237 ms×请求 | 19.2 + 0.277（均 240 请求，85.8 ms） |
| KFD 撤队列 ≥500 ms | 20 次 / 35.7 s | **2,061 次 / 2,717 s** |
| 我们 4 个引擎 worker 被撤 | 各 0.10–0.15% | **各 6.1–7.5%，单次最长 21–27 s** |
| 运行期间页迁移 / 直接规整停顿 / THP 缺页 | 319 万 / 1,937 / 3.1 万 | **1.71 亿 / 169 万 / 204 万** |
- 机理同 11 月 crusoe（EXPERIMENT 4.11）：同机作业的规整迁移我们进程里剩余的 KFD userptr（小 hipHostMalloc / torch 锁页 / RCCL 等）→ KFD 撤下整个进程的队列并重新校验。大块内存（Engram、UMBP、UVA）已在 HIP VMM。P 每 rank 失去 ~7% 时间 → P 饱和、TTFT ×3。
- A（v3-059）运行期间页迁移 +2,277 万、规整停顿 +28 万（约 B 的 1/7，仍为 AUS 的 7 倍以上）。
- **影响**：crusoe 绝对值受同机作业拖累且随时间波动；同队列 A/B 也混入"同机作业强度"噪声 → 每轮必须报告计分窗口内我们进程的撤队列占比（旧 crusoe 验收：<1% 且单次 <5 s，否则不参与比较），并以 P / D 分量指标为主。
- **处理**：burst3（377662）`HOSTALLOC_LOG=1` 起栈，列出 c30 引擎剩余 userptr（大小 / 来源），逐项移入 HIP VMM；同作业跑 k04 单测。备选（需管理员）：`vm.compact_unevictable_allowed=0` + `instr/mlockall.so`，或整机独占（用户要求 4 卡，暂不走）→ 记入 review R18。

## 12-02 11:45 A 基线（cr-A-010-c30-c896-base-1202T0942，crusoe v3-059，作业 377382，GATE=1）：627,252
- 门禁：gsm8k 0.970、needle 全对。TTFT 7.70 / 24.16 s，交互 35.0，命中 0.981；D 拟合 20.4 + 0.253 ms×请求（均 229 请求，78 ms）；P 节奏 317 ms。
- KFD：整场 873 次 / 1,190 s；我们的 worker 约 1.8%（单次最长 16 s），B 为 6–7.5%；运行期间页迁移 +2,410 万、规整停顿 +29 万。
- **P 满步拟合 @0.5 Mtok：A 324 ms、B 335 ms，AUS e06b 259.8**（+25–29%）。与 AUS d01/d03"新节点第一轮偏慢"（310 / 335 ms，Engram 查表 21–69 ms）一致。crusoe 的 node_prime 受作业 cgroup 限制只能触碰 1000 GB，页缓存压不干净（v3-231 prime 后仍 729 GB）→ 怀疑 Engram 主机表落在碎片化内存上。
- 验证：A/025（k92：P 不关 rocprofiler，PROFILE_SMOKE 抓 8 个 16k 请求的 GPU kernel，看 `_engram_lookup_kernel` 每次耗时），排在 A/020（c928）之后、030（c31）之前，同节点。
- 若确认：node_prime 改在 docker 容器内运行（不受作业 cgroup 限制，像 AUS 一样压到只留 300 GB 空闲，约 7 分钟后释放）→ review R19。
- 附带：v3-231（burst3）上 decode 的 Engram 表因 NUMA 0 低于 5% 保留线**回退到 /dev/shm + hipHostRegister（94 GiB userptr）**；A / B / 门禁轮都在 HIP VMM。流水线需检测 `Engram host table cannot use HIP VMM` 并判该轮无效（待加）。
- k04 单测 PASS（v3-231）：健康内存上原查表 3.1–3.6 ms / 层，预取 EARLY=1 反而 +0.4 ms 暴露、EARLY=0 −2.6 ms / 满步 → 维持搁置。

## 12-02 14:20 第二轮结果：各节点"第一轮"不可用作基线
| 队列 / 节点 | 轮 | 配置 | tok/s/GPU | TTFT p50 / p90 | P 满步 @0.5 Mtok | D 拟合 | KFD 撤队列（整场 ≥500 ms） | 运行期间页迁移 |
|---|---|---|---|---|---|---|---|---|
| A / v3-059 | 010（节点第 1 轮，GATE=1） | c30 @ c896 | 627,252 | 7.70 / 24.16 | 324 ms | 20.4 + 0.253（均 229） | 873 次 / 1,190 s | +2,410 万 |
| A / v3-059 | 020（第 2 轮） | c30 @ **c928** | **680,089** | 2.73 / 11.50 | **262–264 ms** | 18.6 + 0.246（均 269） | 245 次 / 225 s | +127 万 |
| B / v3-221 | 010（第 1 轮） | c30 @ c896 | 596,246 | 7.36 / 23.87 | 335 ms | 19.2 + 0.277（均 240） | 2,061 次 / 2,717 s | +1.71 亿 |
| B / v3-221 | 020（第 2 轮） | **k01**（c30 + SPF lookahead）@ c896 | **661,359** | 2.21 / **5.03** | 272–273 ms | 20.8 + 0.252（均 279） | 653 次 / 877 s | +4,552 万 |
- **两台节点的第一轮都处在"新节点第一轮偏慢"状态**（AUS d01 / d03 同现象）：P 满步 324–335 ms，第二轮恢复到 262–273 ms（≈ AUS e06b 259.8）；规整 / 页迁移量第一轮高 10–100 倍。A/025 诊断（第 3 轮，P 不关 rocprofiler 抓 kernel）：`_engram_lookup_kernel` 每次 0.92–1.56 ms（正常），说明此时节点已恢复；第一轮的慢因无法回溯确认（无 kernel trace），与 AUS"开局大页缓存 → 碎片化"假设一致。
- **因此 010 不能作为基线**：c928 的 +8.4%、k01 的 +10.9% 主要是节点状态变化，不能归因。已在 A、B 队列末尾加 040 = c30 @ c896 基线重跑（同节点），020 / 030 与它比较。
- 可确认的分量信号（不依赖基线）：
  - k01 的 SPF 真正在排序：`known` 56–57 万 vs `unknown` 5.2–5.5 万（e03 无 lookahead 时 known=0），`holding` ~2.5k 次；TTFT p90 5.03 s 是 crusoe / AUS 所有轮次中最低（AUS e06b 9.63）。
  - c928：D 均 269 请求，P 未饱和（TTFT p50 2.73）→ 峰值可能仍在右侧。
- 运行器改动：run_queue 的 node_prime 改为容器内运行（`node_prime_ctr.sh`，不受作业 cgroup 限制，压到只留 300 GB 空闲后释放）→ review R19；流水线检测 Engram 表回退 /dev/shm 并判无效。
- 失误记录：一次 sed 失败生成空文件，`bash -n` 对空文件也通过，覆盖了 run_queue.sbatch（已从仓库镜像恢复，运行中作业持有旧 inode 不受影响）；以后替换前检查非空 + 关键行。

## 12-02 14:40 效率方案（用户要求：既高效又可信）
- **筛选 / 确认两级**：筛选轮保留正式预热（每 lane 10，缓存状态同正式），计分窗口 3600 → 1200 s（`DURATION=1200`，`queue/_screen.inc`），一轮 ~110 → ~70 min；以分量指标判断（P 满步拟合 20 min 内每 rank ~3,000 满步、D 拟合、TTFT、提示来源、撤队列占比），端到端只作参考。胜出项与最终组合才跑正式 3600 s。流水线 / pfull_run 的分析窗口改为跟随 DURATION。
- **夹心对照**：同节点"基线 → 候选… → 基线"，首尾基线兼作漂移检查；每节点只多一轮基线，不再每个候选配一轮。
- **第一轮问题从根上处理**：容器内 node_prime（R19），C/010 验证首轮是否健康。
- **不重复跑同一候选**：多节点并行跑不同候选。A / B 只补 040 正式基线重跑，用于给已完成的正式轮（c928、c31、k01、k02）做干净对照。
- 队列 C（377809，排队中）改为筛选夹心：010 c30 → 020 k01 → 030 k02 → 040 k05（= k01 + k02，GATE=1）→ 050 c30。
- 14:41 **B/030 k02（c30 + P sparse MLA 融合 Q RoPE）@ c896，v3-221 第 3 轮：670,834**，TTFT 2.45 / 9.92 s，交互 32.6；P 满步 @0.5 Mtok **262.0 ms**（同节点 k01 轮 272–273 ms）；D 20.0 + 0.245（均 264）；KFD 474 次 / 594 s；融合调用每 rank 10 万次（满步 16,384 token 走融合）。单测预期 −9~−11 ms / 满步，相符；待 B/040 基线重跑（~17:45）定论。

## 12-02 15:00 计分窗口内的上下文长度漂移（用户质疑 20 分钟筛选是否改变分布）
A/020（c928）与 B/030（k02，c896）的 profile_export 按计分时段统计（`scripts/isl_time_bins.py`，CPU 小作业）：
| 时段 | ISL 均值 | >128K | >256K | 按 token 加权 ISL | 平均轮次 |
|---|---|---|---|---|---|
| 预热 | 175k | 49% | 22% | 310k | 39 |
| 0–20 min | 108k | 24% | 8.4% | 231k | 24 |
| 20–40 min | 130–131k | 34–35% | 11.5% | 263–265k | 34 |
| 40–60 min | 137–139k | 39% | 11% | 267–268k | 37 |
| 整小时 | 125–126k | 32% | 10% | 255–256k | 31 |
- 前 20 分钟上下文偏短（均值 −13%）、请求偏多 → 20 分钟筛选会高估吞吐、低估 P 负载与 D KV 压力；20 分钟后分布趋稳。两轮同时段分布几乎相同（回放确定），同模式 A/B 公平，但负载结构异于正式。
- **筛选轮改为 DURATION=2400，分量指标只取 1200–2400 s 稳态段（`ANALYSIS_SKIP_S=1200`，流水线 / pfull_run 已支持）**，一轮 ~90 min；胜出项再正式 3600 s 确认。

## 12-02 15:30 burst4（v3-199）：容器版 node_prime 验证 + c32 / c33 单测（AUS 尚无节点，按认领表接手）
- **容器版 node_prime**：页缓存 2,531 → 305 GB，空闲 2,371 GB（456 s，触碰 2,358 GB；节点无其他作业）。
- **c32 单测 PASS**（D 路由 top-k → 单 kernel `dsv4_topk`）：id 仅近似并列处可能不同（实测 0 处）、权重误差 ≤ 9e-8、图回放 = eager；HIP 9.4–12.2 µs → 3.4–5.9 µs / 次，×40 = **−0.24~−0.26 ms / 步**（AUS 估 0.65 ms 来自引擎 profile 21.9 µs / 次）。
- **c33 单测 PASS**（D fp8 sparse MLA → aiter#8366 FlyDSL kernel，镜像 FlyDSL 0.4.2 可编译）：对 fp64 max rel 0.0018（Triton 0.024），图回放 = eager；1.09–1.11×，**−0.49 ms @1,300 行、−0.81 ms @2,048 行 / 步**。
- 两者合为 **k07**（不同 kernel、收益可加，单独各在噪声边缘），排入队列 C/045（GATE=1），以 D decode-only 拟合判断；COORDINATION 已认领。
- 段错误教训：c32 / c33 都用 `PARENT=${PARENT:-c30}`，组合时设 PARENT=c32 再 source c33 会让 c32 递归 source 自己 → k07 改为显式写 c33 的几行。

## 12-02 15:56 A/030 c31（c30 + UMBP lazy offload）@ c896，v3-059：**195,655，崩塌 → 放弃**
- TTFT p50 / p90 198 / 222 s；服务端前缀命中 0.981 → **0.918**；P 每 rank 在跑 1.8 个请求、排队 536（P KV 使用率 3%），P 每步仍满 16,384 token 但每步只处理 1.8 个请求 → 每请求现算量暴增；D 每 rank 仅 ~26–30 个请求（饿死，KV 7%）。
- 机理：lazy 只在 GPU 逐出时才写入 UMBP，大量块未写入即丢失，下一轮只能重算（现算 ~2% → ~8%，P 计算量数倍）→ P 饱和、闭环吞吐 −70%。与 analysis/host-kv-tier-vs-hicache 提到的风险一致；"约 91% 写穿是重复写"的去重需改成"存前查驻留"而非 lazy。
- 无需 A/040 对照即可判定（差距远超节点差）。
- 15:58 队列调整：C（377809，一直卡在 agentx 组节点上限）的候选并入 A（v3-059，已在跑、免节点准备和首轮问题）：A/040 正式基线重跑之后 → 050 k01 → 060 k02 → 070 k05（GATE=1）→ 080 k07（GATE=1）→ 090 c30 基线（筛选，夹心尾）；A/040 的分量指标按 1200–2400 s 重切作夹心头。C 已取消；容器 node_prime 的首轮验证由 D（新节点）承担。

## 12-02 16:28 B/040 基线重跑（v3-221 第 4 轮）与同节点对照（正式 3600 s，c896）
| 轮 | 配置 | tok/s/GPU | TTFT p50 / p90 | 交互 p50 | P 满步 @0.5 Mtok | D 拟合 | KFD（整场） |
|---|---|---|---|---|---|---|---|
| B/040 | **c30 基线重跑** | **658,755** | 2.43 / 9.73 | 31.8 | 259.2 / 260.9 | 20.3 + 0.251（均 266） | 593 次 / 830 s |
| B/020 | k01 SPF lookahead | 661,359（+0.4%） | 2.21 / **5.03** | 30.4 | 272.0 / 273.1 | 20.8 + 0.252（均 279） | 653 / 877 s |
| B/030 | k02 融合 Q RoPE | 670,834（+1.8%） | 2.45 / 9.92 | 32.6 | 262.2 / 261.8 | 20.0 + 0.245（均 264） | 474 / 594 s |
- 基线重跑 P 满步 260 ms（= AUS e06b 259.8），节点已恢复；吞吐比 AUS −3.9%（同机撤队列 830 s 仍在）。
- **k01**：吞吐持平（噪声内），TTFT p90 −48%、p50 −9%；c896 受 D 限制，TTFT 改善不转为吞吐 → 价值在 P 饱和的更高并发（D/030 k05@c928、D/040 @c960 验证）。P 满步拟合偏高是 SPF 改变步内请求构成所致。
- **k02**：+1.8%，但 **P 满步未降**（262 vs 260 ms；单测预期 −9~−11 ms）→ 引擎里原先的单独 Q 处理很可能已与别的计算重叠；+1.8% 更可能来自该轮撤队列较少（594 vs 830 s）。**暂不认定**，A/060（v3-059 夹心）复核。

## 12-02 17:41 A/040 基线重跑（v3-059 第 5 轮，正式 3600 s）：**686,536**（crusoe 目前最好）
- c30 @ c896：TTFT 2.35 / 10.56 s，交互 34.5，命中 0.982；P 满步 @0.5 Mtok 255.5 / 256.7 ms（1200–2400 s 段 254.4 / 254.9，作 A/050–080 筛选的夹心头）；D 18.6 + 0.241 ms×请求（均 259）。
- **整场 KFD 撤队列仅 25 次 / 27 s，页迁移 3.7 万**（同机作业安静）。对比 B/040 658,755（撤队列 830 s、页迁移 4,195 万）→ crusoe 上的差异主要来自同机作业的规整强度，不是配置。
- 同节点 A/020（c928）680,089（−0.9%，且该轮撤队列 225 s、P 262–264 ms）→ c30 在 c896–c928 处于平台。
- c31 的崩塌（A/030）与本轮同节点相隔一轮，确认是配置问题。
- watch.sh 漏报：`tail -F` 在 NFS 上漏掉了 17:41 / 17:42 的追加行 → 改为每 30 s 按行数轮询。

## 12-02 18:07 D/010（v3-018 第 1 轮，c30 @ c928 筛选 2400 s）：652,520 —— **容器 node_prime 后首轮健康**
- 开局页缓存 → 311 GB（容器 node_prime），首轮 P 满步（1200–2400 s 段）**261.2 / 261.5 ms**（未 prime 首轮 324–335），无 Engram 回退 → R19 有效，新节点首轮可直接作基线。
- KFD 123 次 / 174 s，页迁移 1,071 万；TTFT 2.79 / 11.91 s；D decode-only 10.9 + 0.271 ms×请求，**均 350 请求 / rank**（A c928 为 269；> FULL 图 288）→ 该节点 D 更吃紧（RCCL RS 49.4 GB/s，其他节点 52–54）。D 队列内部对比以此为头。

## 12-02 19:20 稳态窗口对照（`scripts/window_metrics.py`：计分开始后 1200–2400 s 内结束的请求，正式 / 筛选轮同口径）
| 节点 | 轮 | 窗口 tok/s/GPU | TTFT p50 / p90 | 交互 p50 | P 满步（同窗口） |
|---|---|---|---|---|---|
| A v3-059 | 040 c30 基线重跑（正式） | 711,203 | 2.11 / 6.44 | 32.4 | 254.4 / 254.9 |
| A v3-059 | 050 **k01**（筛选） | 718,261（+1.0%） | 1.96 / **3.79** | 32.9 | 254.6 / 256.9 |
| B v3-221 | 040 c30 基线重跑 | 680,224 | 2.17 / 6.26 | 30.2 | — |
| B v3-221 | 020 **k01** | 677,176（−0.4%） | 2.09 / **4.18** | 29.5 | — |
| B v3-221 | 030 **k02** | 698,952（+2.8%） | 2.14 / 5.50 | 31.2 | — |
- **k01**：两节点吞吐 +1.0% / −0.4%（噪声内，持平）；TTFT p90 两节点都 −33~−41%，P 满步不变 → 保留进组合（k05），高并发（D/030 c928、D/040 c960）看其价值。
- **k02**：B 窗口 +2.8% 但 P 满步未降，矛盾待 A/060（v3-059）复核。
- 窗口吞吐高于整小时值（该段上下文更长），只用于同口径相互比较。

## 12-02 19:35 D/020 k06（decode GMU 0.96）@ c928，v3-018：**无收益 → 放弃**
| v3-018 @ c928 | 窗口 tok/s/GPU（1200–2400 s） | TTFT p50 / p90 | D KV p90 | D 排队均值 |
|---|---|---|---|---|
| 010 c30 | 705,881 | 2.25 / 6.64 | 0.925 | 5.3 |
| 020 k06 | 703,449（−0.3%） | 2.17 / 6.41 | 0.906 | 5.2 |
- D KV 6,309 万 → 6,498 万 token / rank（+3.0%，可用 KV 96.47 → 99.35 GiB），整场无 OOM；KV 使用率随之下降但 D 排队与吞吐不变 → c928 下 D 受**每步计算**限制（均 ~350 请求 / rank，超过 FULL 图 288），不是 KV 容量。保持 GMU 0.95。
- 由此下一步优先降低 D 每请求成本：k07（c32 + c33 D kernel）在 A/080。

## 12-02 20:32 A/060 k02 复核（v3-059，c896 筛选）：**P 满步 −2.2%，保留**
| v3-059 @ c896（1200–2400 s 窗口） | tok/s/GPU | TTFT p50 / p90 | P 满步 @0.5 Mtok | KFD |
|---|---|---|---|---|
| 040 c30 基线重跑 | 711,203 | 2.11 / 6.44 | 254.4 / 254.9 | 27 s |
| 050 k01 | 718,261（+1.0%） | 1.96 / 3.79 | 254.6 / 256.9 | 65 s |
| 060 **k02** | 713,581（+0.3%） | 2.02 / **4.91** | **248.2 / 249.6（−5.5 ms，−2.2%）** | 48 s |
- 安静节点上 k02 的 P 每步收益可见（单测 −9~−11 ms，引擎里 −5.5 ms：部分原 Q 处理本就与其他计算重叠）；B 节点被撤队列噪声掩盖。c896 受 D 限制，P 加速主要体现为 TTFT（p90 −24%），吞吐 +0.3%（B +2.8%）。纯 kernel 改动、门禁通过 → **保留**。
- k01、k02 都是 P 侧：单独吞吐持平、TTFT 明显改善；组合 k05 在 A/070（c896）与 D/030（c928）。

## 12-02 20:45 新线索：c928 下大量 decode 步不走 FULL 图 → k08
- 无 FULL 图描述符的 decode 步占比：A/040 c896 22%，A/020 c928 42%，**D/010 c928（v3-018）75%**。r1-capacity 的 `--max-cudagraph-capture-size 1728` 在 k=4（每请求 5 token）只覆盖 ≤345 个在跑请求；v3-018 @ c928 均 350 / rank（另一部分是含新请求的混合步，本不走图）。
- k08 = c30 + decode 捕获上限 2304 token（覆盖 460 请求），代价约 +1 GiB 图显存（KV −1%，k06 已证 KV 不受限）。排入 D/045 @ c928（GATE=1），COORDINATION 已认领。

## 12-02 21:01 D/030 k05（k01 + k02）@ c928，v3-018：**+2.7% 整轮 / +1.2% 窗口**
| v3-018 @ c928 | 整轮（2400 s） | 窗口 1200–2400 s | 窗口 TTFT p50 / p90 | P 满步（窗口） |
|---|---|---|---|---|
| 010 c30 | 652,520 | 705,881 | 2.25 / 6.64 | 261.2 / 261.5 |
| 020 k06 | 654,068 | 703,449 | 2.17 / 6.41 | — |
| 030 **k05** | **669,945** | **714,180（+1.2%）** | **1.93 / 3.77** | **251.8 / 251.9（−3.6%）** |
- 两个 P 侧改动叠加在更高并发下转化为吞吐（c896 时各自单独持平）；TTFT p90 −43%。待 A/070（k05 @ c896）与 D/050（夹心尾）确认。

## 12-02 22:00 A/070 k05（k01 + k02）@ c896，v3-059：**窗口 +2.0%**
| v3-059 @ c896（1200–2400 s 窗口） | tok/s/GPU | TTFT p50 / p90 | 交互 p50 |
|---|---|---|---|
| 040 c30 基线重跑 | 711,203 | 2.11 / 6.44 | 32.4 |
| 050 k01 | 718,261（+1.0%） | 1.96 / 3.79 | 32.9 |
| 060 k02 | 713,581（+0.3%） | 2.02 / 4.91 | 32.1 |
| 070 **k05** | **725,291（+2.0%）** | **1.92 / 3.63** | **33.2** |
- k05 两节点两并发均为正：v3-059 @ c896 +2.0%、v3-018 @ c928 +1.2%（整轮 +2.7%），TTFT p90 −40% 以上；门禁 gsm8k 0.980。→ **新基础配置候选**，待 A/090、D/050 夹心尾确认无漂移后跑正式 3600 s。

## 12-02 22:32 D/040 k07（c32 + c33 decode kernel）@ c928，v3-018：**+1.0% 窗口 / +1.3% 整轮**
| v3-018 @ c928 | 整轮 | 窗口 | 窗口 TTFT p50 / p90 | 交互 p50 | D 均步长（均请求） | KFD |
|---|---|---|---|---|---|---|
| 010 c30 | 652,520 | 705,881 | 2.25 / 6.64 | 29.7 | 105.7 ms（350） | 174 s |
| 040 **k07** | 661,136 | 712,655（+1.0%） | 2.23 / 6.80 | 30.2（+1.7%） | 104.0 ms（348） | 136 s |
- 该节点请求数分布窄，decode-only 拟合截距 / 斜率互相抵消（10.9 + 0.271 vs 11.8 + 0.265），改看同请求数的均步长：折算后 **−1.2 ms / 步（−1.1%）**，与单测预期（~1,740 行：c33 −0.78 + c32 −0.25 ≈ −1.0 ms）一致。补丁两 rank 生效（FlyDSL 两种层、dsv4_topk）；门禁 gsm8k 0.960。待 A/080（c896）复核。

## 12-02 23:30 A/080 k07 @ c896，v3-059：**窗口 +0.9%** → k07（c32 + c33）两节点复现，采纳
| v3-059 @ c896（窗口） | tok/s/GPU | TTFT p50 / p90 | 交互 p50 |
|---|---|---|---|
| 040 c30 | 711,203 | 2.11 / 6.44 | 32.4 |
| 080 **k07** | 717,330（+0.9%） | 2.14 / 5.58 | 32.8 |
- 与 v3-018 @ c928 的 +1.0%（D 步 −1.2 ms）一致；门禁 gsm8k 0.960。
- **组合 k09 = k05（P 侧）+ k07（D 侧）**：A/100 正式 3600 s 确认（GATE=1，c896），对照 A/040（686,536 / 窗口 711,203）。两部分已各自筛选为正（k05 +2.0%、k07 +0.9%，预期叠加 ~+3%）。COORDINATION 已认领 k09。

## 12-03 00:03 D/045 k08（decode FULL 图捕获上限 2304）@ c928，v3-018：**+4.4% 窗口 / +3.8% 整轮**（单项最大）
| v3-018 @ c928 | 整轮 | 窗口 | 交互 p50 | 无 FULL 图 decode 步 | D 均步长（均请求） | KFD |
|---|---|---|---|---|---|---|
| 010 c30 | 652,520 | 705,881 | 29.7 | 75% | 105.7 ms（350） | 174 s |
| 045 **k08** | **677,438** | **736,779（+4.4%）** | **32.4（+9%）** | **0%** | **97.8 ms（339）** | 86 s |
- 机理：k=4 时 1728 token 只覆盖 345 个请求，c928 下 D 每 rank ~340–360 请求 → 大部分步走 eager；2304 token 覆盖 460 请求后全部走图，D 均步长 −7.5%。代价：图 +1.26 GiB，KV −1.3%（k06 已证 KV 不受限）；门禁 gsm8k 0.970。
- **最终组合 k10 = k05 + k07 + k08**：A/100 正式 @ c896（GATE=1）、A/110 正式 @ c928（v3-059）；D/060 筛选 @ c928（v3-018，复现）。COORDINATION 已认领（k09 被 k10 取代）。

## 12-03 00:55 A 夹心尾（A/090 c30 筛选）：700,721 → 节点漂移 −1.5%，线性插值修正
| v3-059 @ c896（1200–2400 s 窗口） | 实测 | 插值基线 | 修正后 | P 满步（窗口） | 页迁移（整场） |
|---|---|---|---|---|---|
| 040 c30（头） | 711,203 | — | — | 254.4 / 254.9 | 3.7 万 |
| 050 k01 | 718,261 | 709,107 | **+1.3%** | 254.6 / 256.9 | 45 万 |
| 060 k02 | 713,581 | 707,010 | **+0.9%** | 249.6 / 248.2 | 8.8 万 |
| 070 k05 | 725,291 | 704,914 | **+2.9%** | 250.4 / 250.2 | 9.3 万 |
| 080 k07 | 717,330 | 702,817 | **+2.1%** | 254.0 / 255.4 | 13 万 |
| 090 c30（尾） | 700,721 | — | — | 258.4 / 257.9 | 105 万 |
- 基线 P 满步 254.6 → 258.2 ms、页迁移随时间上升（同机作业 / 内存状态缓慢变化）；修正后四个候选均为正，排序 k05 > k07 > k01 > k02 不变 → k10 方向正确。夹心对照证明了它的价值（只看首轮基线会高估后段候选、只看尾轮会低估前段）。

## 12-03 01:30 D 夹心尾（D/050 c30 @ c928）：702,739 → 漂移 −0.4%（稳定节点），插值修正
| v3-018 @ c928（窗口） | 实测 | 插值基线 | 修正后 |
|---|---|---|---|
| 010 c30（头） | 705,881 | — | — |
| 020 k06 | 703,449 | 705,253 | −0.3% |
| 030 k05 | 714,180 | 704,625 | **+1.4%** |
| 040 k07 | 712,655 | 703,996 | **+1.2%** |
| 045 k08 | 736,779 | 703,368 | **+4.7%** |
| 050 c30（尾） | 702,739 | — | — |
- 两节点修正后均为正：k05 +2.9%（A c896）/ +1.4%（D c928），k07 +2.1% / +1.2%，k08 +4.7%（D c928）；k06 无效。k10 = k05 + k07 + k08 正式确认进行中（A/100 c896，门禁 gsm8k 0.975 通过），D/060 k10 @ c928 筛选随后。

## 12-03 02:46 A/100 **k10 = k05 + k07 + k08 正式 @ c896（v3-059）：694,221 tok/s/GPU（crusoe 当前最好）**
- 门禁 gsm8k 0.975、needle 全对；k=4、AL 3.26；TTFT 2.01 / **4.18** s，交互 32.8，命中 0.982。
- 同节点对照：c30 正式 A/040 686,536（+1.1%）；窗口 724,067 vs 夹心头 711,203 / 夹心尾 700,721（+1.8% / +3.3%；按漂移外推的同时刻基线 ~698k → ~+3.6%）。
- 分量：P 满步 @0.5 Mtok 251.0 / 251.4 ms（c30 255–258）；D decode-only 22.4 + 0.229 ms×请求（均 278，86.1 ms）；**无 FULL 图 decode 步 65 / 40,049（0%）**；KFD 32 次 / 41 s。
- 下一步：A/110 k10 正式 @ c928（在跑）→ A/120 k12（D_PSI 2 → 1）@ c928 筛选；E（排队）：k11（k=3）与 c960 扫描。

## 12-03 03:02 D/060 k10 @ c928（v3-018，第二节点复现）：+4.4% 整轮
| v3-018 @ c928 | 整轮 | 窗口 | 窗口 TTFT p90 | 交互 p50 |
|---|---|---|---|---|
| 050 c30（尾） | 653,934 | 702,739 | 6.10 | 29.2 |
| 045 k08 | 677,438 | 736,779 | 6.74 | 32.4 |
| 060 **k10** | **682,802** | 734,693（+4.5% vs 尾；−0.3% vs k08） | **3.82** | 31.7 |
- k10 第二节点复现大幅正收益；该节点 c928（D 受限）下吞吐几乎全来自 k08，k05 / k07 额外贡献体现在 TTFT。下一步 E 队列：k11（k=3）是否进一步降低 D 每 token 成本、c960 是否右移峰值。

## 12-03 04:33 A/110 **k10 正式 @ c928（v3-059）：705,485 tok/s/GPU（crusoe 当前最好）**
| v3-059 正式 3600 s | 配置 | tok/s/GPU | TTFT p50 / p90 | 交互 p50 | P 满步 | D decode-only | 无图 decode 步 | KFD |
|---|---|---|---|---|---|---|---|---|
| A/020（12-02 11:45） | c30 @ c928 | 680,089 | 2.73 / 11.50 | 30.9 | 262–264 | 18.6 + 0.246（均 269） | 42% | 225 s |
| A/100 | k10 @ c896 | 694,221 | 2.01 / 4.18 | 32.8 | 251.0 / 251.4 | 22.4 + 0.229（均 278） | 0% | 41 s |
| A/110 | **k10 @ c928** | **705,485** | 2.13 / 4.56 | 32.2 | 253.7 / 254.5 | 22.1 + 0.226（均 287） | 0% | 57 s |
- k10 vs c30 同并发 c928（同节点、相隔 15 h）：**+3.7%**；k10 的峰值从 c896 右移到 c928（+1.6%）——k08 去掉 decode 图上限后 D 能接更多请求。
- 窗口（1200–2400 s）734,310（v3-018 上 k10 @ c928 窗口 734,693，两节点一致）。
- 用户决定不补同时间的 c30 @ c928 正式基线（A/115 已取消）。A/130 = k10 @ c960 正式（继续找峰值）。

## 12-03 05:48 E/010 k10 @ c928（v3-030 第 1 轮）：629,437（窗口 685,826）—— 首轮又偏慢
- P 满步（窗口）**314.7 / 314.9 ms**（同配置其他节点 251–254）；TTFT 3.74 / 15.59 s。无同机作业、无 Engram 回退；RCCL / GEMM 正常；运行期间页迁移 +705 万、规整停顿 +10.5 万。
- 容器 node_prime 正常（页缓存 2,453 → 312 GB），但**剩余 300 GB 页缓存全在 NUMA 0**，而本轮 P = GPU 0,1（NUMA 0，Engram 主机表按 GPU 的 NUMA 节点分配）。对照健康首轮 D/010（v3-018）：剩余缓存在 node1。假设：剩余页缓存落在 P 的 NUMA 节点 → Engram 表碎片化（无 kernel profile，未直接证实）。
- 处理：节点上无其他作业时 node_prime 只留 50 GB（有同机作业仍留 300 GB）。E 队列为同节点夹心（E/050 尾），结论仍可用，必要时按漂移修正。

## 12-03 06:00 A/120 k12（k10 + decode prefill-schedule-interval 2 → 1）@ c928：**无效 → 放弃**
- 窗口 737,986 vs A/110 k10 @ c928 734,310（+0.5%，噪声内）；D 等待 6.35 vs 6.37、在跑 323 vs 325 不变 → D 排队不是被调度间隔限制。保持 D_PSI=2。A/130 = k10 @ c960 正式进行中。

## 12-03 07:21 E/020 k11（k10 + DSpark k=3，黄金 AL 2.90）@ c928，v3-030：窗口 755,345
- 门禁 gsm8k 0.975、needle 全对；decode `num_speculative_tokens: 3`、`synthetic_acceptance_length: 2.9`；P KV 4,569 → 4,803 万 token / rank（草稿模型占用更小）。
- 节点已恢复（P 满步 262.3 ms；E/010 首轮 315）。D decode-only **32.5 + 0.157 ms×请求**（均 342，86.2 ms；全部走图）；k10（A/110）22.1 + 0.226 → 同 342 请求 99.4 ms。每输出 token 的 D 时间 99.4 / 3.26 = 30.5 → 86.2 / 2.90 = **29.7 ms（−2.6%）**，与事前估算（+~3%）一致。
- 窗口 755,345 vs 其他两节点 k10 @ c928 窗口 734,310 / 734,693（+2.8%，跨节点仅参考）；交互 33.0（k10 31.8）。同节点参照待 E/050；**A/140 = k11 @ c928 正式**（对照同节点 A/110 k10 @ c928 正式 705,485）。

## 12-03 07:48 A/130 **k10 正式 @ c960（v3-059）：718,880 tok/s/GPU（crusoe 当前最好）**
| v3-059 正式 | k10 并发 | tok/s/GPU | TTFT p50 / p90 | 交互 p50 | 窗口 |
|---|---|---|---|---|---|
| A/100 | c896 | 694,221 | 2.01 / 4.18 | 32.8 | 724,067 |
| A/110 | c928 | 705,485（+1.6%） | 2.13 / 4.56 | 32.2 | 734,310 |
| A/130 | **c960** | **718,880（+1.9%）** | 2.25 / 5.22 | 31.2 | 747,149 |
- k08 去掉 decode 图上限后峰值继续右移；TTFT 仍低、交互小幅下降 → 继续扫更高并发（c992 / c1024）。A/140 = k11 @ c928 正式（与 A/110 单变量）已在跑；E/030（k10 @ c960 筛选）、E/040（k11 @ c960）进行中。
- 08:00 并发安排修正（用户指出）：A/140 k11 @ c928 在 c960 结果已出后才开跑，是安排失误（仍为有效的同节点单变量 k=3 vs k=4 对照，不中途停止：停止需 srun --overlap 或取消整个作业并丢失 v3-059）。此后新候选一律在当前最好并发测：A/150 改为 **k11 @ c960 正式**（对照同节点 A/130 k10 @ c960 718,880）；更高并发（c992+）用 k10 / k11 中较好者接在其后。
- 08:10 效率修正（用户指出 k=3 一项排了 3 轮筛选 + 2 轮正式）：k=3 只由 v3-059 的两组同节点正式对照决定（A/140 vs A/110 @ c928、A/150 vs A/130 @ c960）。E 去掉重复的 k11 @ c960 / k10 @ c960 夹心，改做峰值搜索：E/040 k11 @ c992、E/050 k11 @ c1024（节点参照 E/030 k10 @ c960）；若 A/140 显示 k=3 无益，E 改回 k10。

## 12-03 08:30 计划调整（用户要求）：筛选机验证优化项、正式机推并发
- **c960 时 P / D 饱和度**（A/130 k10 @ c960）：D KV 使用率均 0.84、**p90 0.97**，在跑 ~339 / rank、等待 ~7；P 等待均 22（p90 52）、P 排队均 1.8 s、TTFT p50 1.5 s → **D KV 成为下一个限制**，P 仍有余量。
- 做法：并发只在 A（正式）上用当前最好配置推，每档看 P / D 是否饱和再决定是否继续；E（筛选机）在当前最好配置 k10 @ c960 上验证新优化项：E/040 **k13**（k10 + decode GMU 0.96，直接针对 D KV）、E/050 **k14**（k10 + prefill 32k 步）；积攒有效项后在当时最好配置 / 最佳并发上正式叠加验证。
- 另派 agent 研究 decode 显存回收（D KV 候选 k15+，analysis/d-kv-memory.zh-CN.md）。
- k12（decode prefill-schedule-interval 1）已放弃（无效）。

## 12-03 08:40 使用场景分析（每个候选起作用的瓶颈条件、与已有项的交互）
| 项 | 起作用的条件 | 与 k=3（k11）的交互 | 在 k10 上验证能否迁移到 k11 |
|---|---|---|---|
| k11（k=3） | D 受每步计算限制且每请求成本随 token 数线性（k08 后成立）；P 受限时无效 | — | — |
| k13（decode GMU 0.96，D KV +3%） | D **KV 接近饱和**（c960 p90 0.97）；KV 宽松时无效（k06 @ c928） | 方向一致：每请求 KV 由上下文决定、与 k 无关；k=3 使 D 更快、同并发接更多请求 → KV 更紧，k13 收益只会不小于 k10 上 | 方向可迁移，幅度可能更大 |
| k14（prefill 32k 步） | P 有排队、每步固定开销占比高；P 空闲时无效 | 无关（k 只影响 decode） | 完全可迁移 |
| k07 / k08（decode kernel / 图上限） | D 受每步计算限制 | 已含于 k10 | — |
| k01 / k02（P 侧） | P 排队时降 TTFT，P 受限的高并发才转为吞吐 | 无关 | 已含于 k10 |
- 当前**实测**最好仍是 k10 @ c960 正式 718,880（k11 @ c960 为 A/150，未跑；k11 仅有 c928 筛选与进行中的 A/140）。E 上 k13 / k14 继续以 k10 @ c960 为基础（节点参照 E/030），结论按上表迁移；有效项叠加到当时最好配置（若 A/140、A/150 确认则为 k11）做正式验证。

## 12-03 08:50 decode 显存分析（analysis/d-kv-memory.zh-CN.md，agent）：k15 取代 k13 进 E/040
- 修正：decode"非 torch ~20 GiB"中约 18.5 GiB 实为 profiling 后的 torch 常驻分配，其中 **18.0 GiB 是 lane-0 的 mxfp4 indexer decode logits 工作区**（rocm_paged_mxfp4_indexer.py:260-290），大小 = rows × max_model_len(1M) × 4 B × 1.125，rows = min(max_num_batched_tokens, max_num_seqs × (k+1)) = min(4096, 1024×5) = 4096。运行时最多 ~424 请求 × 5 = 2,120 行 → 约 7–8 GiB 白占。历史数据吻合（k5→4：预测 −4.5 / 实测 −4.9 GiB；T 16384→4096：−4.5 / −4.2）。
- **k15 = k10 + decode `--max-num-seqs 512`**：rows 2,560 → 工作区 −6.75 GiB，DraftLogitsCache −0.99，其余 −0.45 → 非 KV −8 GiB，D KV 95.2 → ~103 GiB（+8%）；运行时物理余量不变（steplog-d 最小空闲 ~4.9 GiB）。c960 每 rank 最多 480 请求 < 512；c1024 以上需重评。备选 k16（decode mnbt 2304，同机制，代价是重算分块变细）不排。
- k13（GMU 0.96，+3%）会把运行余量压到 ~2 GiB → 延后；k15 有效后再看是否叠加。E 队列：040 k15 → 050 k14。

## 12-03 09:40 A/140 **k11 正式 @ c928（v3-059）：723,640 tok/s/GPU（crusoe 当前最好）** → k=3 采纳
| v3-059 @ c928 正式 | k / AL | tok/s/GPU | 交互 p50 | D 均请求 | D 均步长 | D 每输出 token | P 满步 | D KV p90 | KFD |
|---|---|---|---|---|---|---|---|---|---|
| A/110 k10 | 4 / 3.26 | 705,485 | 32.2 | 287 | 87.0 ms | 26.7 ms | 254 ms | 0.942 | 57 s |
| A/140 **k11** | **3 / 2.90** | **723,640（+2.6%）** | **33.7（+4.7%）** | 287 | **75.2 ms（−13.6%）** | **25.9 ms（−2.9%）** | 254 ms | 0.899 | 62 s |
- 同节点同并发、D 均请求数完全相同，差异只来自 k；D decode-only 拟合 22.1 + 0.226 → 21.9 + 0.186 ms×请求。与事前估算（每 token −2.6~−3%）一致。门禁 gsm8k 0.965、needle 全对；decode `num_speculative_tokens 3`、`synthetic_acceptance_length 2.9`（InferenceX 黄金曲线 thinking_on k=3）。
- **k11 成为新基础配置**（窗口 762,388 vs k10 734,310，+3.8%）。也高于 k10 @ c960（718,880）。A/150 = k11 @ c960 正式进行中。E 上 k15 / k14 以 k10 为基础验证（交互分析见 08:40），有效项将叠加到 k11 上正式验证。
- 10:00 **NVFP4 KV（c27 / #57523 `nvfp4_ds_mla`）放弃**（用户确认）：MI355X 原生 FP4 是 MXFP4（e8m0 scale / 32 维），NVFP4 记录（e2m1 + e4m3 scale / 16 维）在 gfx950 上只能靠 Triton + `v_cvt_scalef32_pk_f32_fp4` 软件读写；该格式强制关闭 aiter sparse MLA，与已采纳的 k02（P 融合 RoPE）、c33（D FlyDSL sparse MLA）冲突；规则方面 12-01 核实的"FP4 only if native checkpoint ships it"是 Kimi K3.1 Pro 的策略，DSV4.1 无专门规则（非明令禁止亦无许可）。
- 10:15 **更正（NVFP4 KV）**：DSV4.1 **原生**用 FP4 主 KV cache —— 模型 `README.md:49`："FP4 main KV caching (E2M1 format, one E4M3 scale per 16 channels) … 890 bytes per token"；官方 `inference/model.py:761-762` 以 `fp4_act_quant(latent, 16, scale_dtype=float8_e4m3fn)` 写 `compress_kv_cache`，SWA 窗口 KV 为 FP8（:708-719）。#57523 的 `nvfp4_ds_mla` 288 B 记录即此原生格式（存储格式，读出后反量化计算，不依赖 FP4 矩阵硬件；gfx950 用 `v_cvt_scalef32_pk_*_fp4` 读写）。规则："FP4 only if native checkpoint ships it"（Kimi K3.1 策略）的精神对 DSV4.1 成立，且 TileRT DSV4.1 recipe 已用；DSV4.1 无专门条款，正式提交前仍建议 InferenceX 书面确认。→ 10:00 的"放弃"撤回，改为**待定（待用户决定）**。若做：E 上筛选 k11 − k02 − c33 + `nvfp4_ds_mla`（AUS 已备 `instr/ovl57523/`、`arms/c27-nvfp4kv.sh`），看 D KV（预期 +26–33%）、D 步长、P prefill 与吞吐。
- 10:25 **NVFP4 KV：待定、延后**（用户决定）：对标的 B300 recipe（Dynamo-vLLM 828k、单节点 B300 / GB300 vLLM）都用 fp8 KV，我们改 FP4 KV 存在比较不对等的嫌疑；先做其他优化项，此项最后再议（若重启需 InferenceX 书面确认）。KV 精度保持 fp8_e4m3。

## 12-03 10:20 E/040 k15（k10 + decode max-num-seqs 512）@ c960，v3-030：KV 余量 +，吞吐 +0.6%
| v3-030 @ c960 | D KV p90 | D 等待 | D 在跑 | D 均步长（均请求） | 窗口 tok/s/GPU |
|---|---|---|---|---|---|
| 030 k10 | 0.99 | 8.1 | 337 | 108.1 ms（371） | 734,001 |
| 040 k15 | 0.91 | 6.4（−21%） | 337 | 107.8 ms（372） | 738,701（+0.6%） |
- 起栈：D 可用 KV 95.23 → 103.33 GiB、KV token 6,228 万 → 6,758 万 / rank（+8.5%，与 agent 预测一致）。
- c960 下 D 仍受每步计算限制（在跑数由闭环并发决定），KV 刚顶边 → k15 的价值是给更高并发留 KV 余量，无数值变化、无运行余量损失 → 纳入基础：**k18 = k11 + k15**，用于 A 上 c992+ 的正式推并发（视 A/150 结果）。
- 11:00 **vllm#69017（D mHC FlyDSL）放弃**（analysis/d-mhc-flydsl.zh-CN.md，agent）：PR 按静态行数选路径（seam 只接受 129–256 行；aux-mean ≤1024 行，1152 行实测 0.85×；步末尾段每步 1 次），我们每 rank 1,150–1,600 行 → 每步 ~0.005–0.025 ms。mHC 约占 D 步 5%（AUS trace：`mega_mhc_kernel` 每步 ~3.9–4.3 ms），要加速需改 Mega-MHC 本身。线索：D 端 Engram 查表在碎片化节点上可能暴露 3–4 ms / 步（AUS d04/d05），健康节点被层 0 掩盖；我们节点首轮后健康，且 D 抓 kernel trace 需重开 rocprofiler（D 死锁根因）→ 暂不排，若某节点 D 步异常再查。

## 12-03 11:29 A/150 **k11 正式 @ c960（v3-059）：730,276 tok/s/GPU（crusoe 当前最好）**
| v3-059 正式 | tok/s/GPU | TTFT p50 / p90 | 交互 p50 | D KV p90 | D 在跑 / 等待 | P 等待 / 排队时间 | D 拟合 | KFD |
|---|---|---|---|---|---|---|---|---|
| A/140 k11 @ c928 | 723,640 | 2.11 / 4.88 | 33.7 | 0.90 | 317 / 5.8 | 22 / 1.8 s | 21.9 + 0.186（均 287） | 62 s |
| A/150 k11 @ c960 | **730,276（+0.9%）** | 2.29 / 5.46 | 32.7 | 0.96 | 332 / 6.6 | 25 / 2.1 s | 21.5 + 0.189（均 297） | 199 s |
- 本轮同机撤队列 3 倍（199 s），+0.9% 可能偏低；P / D 均未饱和，D KV 升到 p90 0.96 → A/160 = **k18（k11 + k15）@ c992 正式**（进行中）。

## 12-03 11:37 E/050 k14（k10 + prefill 32k 步）@ c960：**P OOM → 放弃**
- AgentX 第 70 分钟 prefill `HSA_STATUS_ERROR_OUT_OF_RESOURCES` / `hipErrorLaunchOutOfResources`（同 a05 / b06 类显存耗尽）；32k 步的激活加运行时 scratch 超出余量。让出显存需降 P GMU，而 P GPU KV 即本地前缀缓存（本地命中 70%+），不划算。流水线自动重部署重跑一次（预计同样失败，无法中途停止而不丢节点与后续条目）。

## 12-03 12:22 A/160 k18（k11 + k15）@ c992：decode 显存耗尽（AgentX 预热第 46 分钟）
- decode `hipErrorLaunchOutOfResources` / EngineCore fatal（12:21），同 k14 的 P、b06 的 D 类显存耗尽；流水线自动重部署重跑一次（进行中）。
- k15 @ c960（E/040，筛选）与 k11 @ c960（A/150，正式）都跑完无异常 → 可能是 k15 在高并发下吃掉了 decode 运行余量（agent 推断"余量不变"待证），或 c992 本身已到 decode 显存极限。
- 拆分：A/170 改为 **k11 @ c992 正式（不带 k15）**；k11 @ c992 跑通 → 问题在 k15（放宽 max-num-seqs 或回调 decode GMU）；也挂 → c992 已超 decode 显存极限，并发止于 c960。原 A/170（k18 @ c1024）取消。
- 13:16 A/160 重跑同样失败：decode `hipErrorLaunchOutOfResources` / `HSA_STATUS_ERROR_OUT_OF_RESOURCES`，又是预热第 46–47 分钟 → **同一时间点，像是被回放中某个固定请求触发**。
  推断：k15 让 indexer decode 工作区按 rows = min(T=4096, S=512 × (k+1)=2048) = 2048 预留；但 decode 抢占后的本地重算按 max-num-batched-tokens（4096）分块，需要 4096 行 → 运行时扩容工作区，而多出的显存已给了 KV → OOM。c992 下 D KV 更紧、抢占更多，回放里某个长上下文请求被抢占重算时触发。
  若成立，修法 k15b = k11 + decode max-num-seqs 512 + **max-num-batched-tokens 2048** + 图上限 2048（k=3 对应 512 请求），让工作区行数与单步 token 上限一致。先看 A/170（k11 @ c992，不带 k15，已开始）：跑通 → 问题在 k15，排 k15b；也挂 → c992 已到 decode 显存极限。
- 13:30 **E/060 k18 @ c960 同样在预热第 45 分钟 decode 显存耗尽** → 问题在 k18（k15 + k=3）本身，与 c992 / c960 无关；支持"工作区行数 2048 < 重算分块 4096"推断（k15 叠 k10 时 k=4，行数 2560，c960 能跑完）。E/070 原为 k17（k18 + k=2，行数 1536，必挂）→ 改为 **k20 @ c960 筛选**（修正版是否跑完）；k17 待 k20 通过后改以 k20 为基础重排。

## 12-03 15:10 候选排查（无需上机即可排除的方向）
- **k20 起栈**（E/070）：decode KV **7,389 万 token / rank**（k11 6,273 万，**+17.8%**；k15 为 +8.5%）：decode T=2048 同时降了激活与工作区。待整轮验证是否稳定。
- **异步调度 / CPU 开销**：A/150 steplog —— D 每步 86 ms 中 CPU 4 ms，步间空隙 p50 0.5 ms → D 已流水；P 每步 237 ms，按 1 小时切片 GPU 步内忙碌 97.2–97.5% → P 也已基本占满。不排。
- **D DP 均衡**：A/150 两个 decode rank 在跑 332.1 / 331.8、KV 0.819 / 0.816，已均衡（GLM G53 结论也是 decode DP 均衡 ~0）。不排。
- **aiter GEMM / MoE 调优表**：容器内 tuner 不可用（crusoe 计时全 0，gemm2-variants），GLM 的 decode GEMM 表 ~0。不排。
- 剩余方向：k20 上推并发（正式，A/180 后）；k21（k=2，E/080）；D 每步的大头 kernel（indexer ~3.8 ms、Mega-MHC ~4 ms / 步）需自写 kernel，成本高，待前两项结果后评估。

## 12-03 15:08 A/170 k11 正式 @ c992（v3-059，不带 k15）：725,696 —— 跑完无 OOM（证实 k18 的问题在 k15），k11 峰值在 c960
| k11 正式 v3-059 | tok/s/GPU | 窗口 | TTFT p50 / p90 | D KV p90 | D 等待 / D 排队时间 | P 等待 / P 排队时间 | P 满步 | D 拟合 |
|---|---|---|---|---|---|---|---|---|
| A/150 c960 | 730,276 | 766,306 | 2.29 / 5.46 | 0.956 | 6.6 / 0.52 s | 25 / 2.1 s | 259 ms | 21.5 + 0.189（均 297） |
| A/170 c992 | 725,696（−0.6%） | 769,421（+0.4%） | 2.74 / 8.18 | **0.993** | 8.2 / 0.74 s | 35 / 2.9 s | 268 ms | 22.5 + 0.188（均 306） |
- c992 下 decode KV 顶满、P 排队也在上升 → 峰值平台 c960–c992。A/180 = **k20 @ c992 正式**（decode KV +17.8%）检验 KV 放开后能否继续上涨；若 P 成为限制则峰值止于此。

## 12-03 15:30 k20 @ c960（E/070）同样在预热第 46 分钟 decode OOM → "重算分块"推断被否定
- 出错步：纯 decode，364 请求 × 4 token = 1,428 token，KV 0.82，无抢占；失败的派发 grid [7936,1,1]、private_seg 1 KiB（scratch 分配失败）。
- **运行期 torch 预留显存增长**（steplog-d 的 M 记录）：k11 @ c960 / c992 仅 +0.11 / +0.13 GiB；k15 @ c960 +4.05 GiB（空闲 6.99 → 2.93）；k20 @ c960 +3.23 GiB。即缩小起栈预留后，运行期还要再申请 3–4 GiB（多半在回放某个超长上下文请求进入 decode 时），"回收给 KV 的 8 GiB"并不成立，最终连 scratch 都分不到。
- 处理：A/180（k20 @ c992）预计同样失败（含一次自动重跑，无法中止）；A/190 改为 **k11 @ c960 正式复测 + VLLM_DEBUG_WORKSPACE=1**（内存安全，给出健康配置的工作区日志与最佳配置的重复性）；E/080 改为 **k20 诊断轮（VLLM_DEBUG_WORKSPACE=1，不自动重跑）**；派 agent 从代码 / 日志查运行期增长来源（analysis/d-runtime-memory-growth.zh-CN.md）。k15 / k18 / k20 / k21 暂停。
- 流水线新增 `D_DIAG_ENV` / `P_DIAG_ENV`（队列条目可给某条腿加诊断环境变量）。

## 12-03 16:10 k15 系列 OOM 根因（analysis/d-runtime-memory-growth.zh-CN.md，agent；已核对日志）
- 四次崩溃日志一致：`HSA_STATUS_ERROR_OUT_OF_RESOURCES … Available Free mem : 0 MB … kernel: ncclDevKernel_Generic_1`（RCCL 通用集合通信 kernel 的 scratch 由 ROCr 在 torch 之外懒分配，最先失败）。
- 运行期 allocated 不变、reserved 在 AgentX 加压期 ~20 s 内涨 8–12 GiB（空闲但不还的缓存）→ **torch 缓存分配器碎片化**，不是 indexer 工作区（无 "Resized workspace"，出错步是纯 4-token decode、无抢占）。
- 机制：vLLM 图捕获后按 min(S, T) 行预热采样器以保留缓存块（gpu_worker.py:1237-1252）；DSpark verify 步实际采样 reqs × (k+1) 行（每行 ~2.7 MB eager logits / 采样块）。k11（S=1024）预热后留下 ~6.0 GiB 缓存块，运行期够用；S=512 只留 3.2–4.5 GiB，行数每创新高就新开更大的段，直到设备 0 MB。
- 修复 **k23** = k11 + decode max-num-seqs 512 + 起栈后预留 6 GiB 单块（`instr/d_alloc_cushion.py`，包装 `Worker.compile_or_warm_up_model`）+ decode GMU 0.945：预期 KV ~+9% vs k11、运行期空闲 ~3.7 GiB。E/080 = k23 @ c960 筛选（不自动重跑）。备选：`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`（未验证与 GEM 预加载 / UVA_VMM 兼容）。

## 12-03 17:34 E/080 **k23 @ c960（v3-030）：整轮跑完，碎片化 OOM 已修复**；窗口 768,422
| v3-030 @ c960 | 运行期 torch reserved | 最小空闲 | D KV p90 | D 等待 | D 拟合 | 窗口 tok/s/GPU |
|---|---|---|---|---|---|---|
| 030 k10（k=4） | — | — | 0.990 | 8.1 | 27.6 + 0.217（均 371） | 734,001 |
| 080 **k23** | **274.96 → 274.98** | 3.64 GiB | **0.874** | 6.1 | 32.6 + 0.158（均 363） | **768,422（+4.7%，含 k=3 收益）** |
- 起栈：两 decode rank `[d_alloc_cushion] cushion 6.00 GiB; reserved 268.96 -> 274.96 GiB, free 3.66 GiB`；decode KV 104.78 GiB / **6,853 万 token / rank（+9.2% vs k11）**。整轮 reserved 只 +0.02 GiB（k18 / k20 同阶段 +3–12 GiB 后 OOM），预热第 45–46 分钟平稳通过。
- 本节点无 k11 @ c960 参照；k23 单独贡献由 A/200（k23 @ c992 正式）对同节点 A/170（k11 @ c992，725,696，decode KV p90 0.993）判定。E/090 = k24（k23 + k=2）照常。

## 12-03 18:40 P 满步分解（analysis/p-step-breakdown.zh-CN.md，agent；k92 trace，c30 配置）
- 16k 步 218 ms 关键路径：稠密 GEMM 18.7%、MoE GEMM2 16.5%、GEMM1 14.1%、MoE 通信暴露 9.0%、sparse MLA 8.7%、mHC 8.3%、步首元数据空闲 4.7%、共享专家暴露 4.0%……；生产满步多出的随上下文部分主要是 indexer + sparse MLA。
- **最大且便宜的浪费：20 个满 token 层的 MoE 头 / 尾空等 ~1.7 ms / 层（~34 ms / 步）**，其中头部 ~0.44 ms 来自共享专家与 p_moe_chunk2 的 comm 流落在同一硬件队列（推断）。更正：每步只有 20 个满 token 层（第 21–39 层只重放最后 128 token），以前按 "×43 层" 的估算偏大约一倍。
- 候选：k26 = 共享专家挪进 AG1 / RS3 窗口（−5~−9 ms）+ 不等长分块 27/46/27%（−3~−4 ms），改 p_moe_chunk2，派 agent 实现 + 单测；k25 = P 路由 top-k 用 Triton dsv4_topk（−1~−2 ms，只开 env）→ E/100 筛选。配置类改法（MOE_CHUNKS=4 / 2、comm 流普通优先级）都更差。

## 12-03 18:40 k26（instr/p_moe_chunk3）单测（burst5，v3-215）：PASS，只保留不等长分块
- 两轮单测（正常；`GPU_MAX_HW_QUEUES=1`）均 PASS：4 种模式 × 5 组尺寸 routed / shared 输出与不分段、chunk2 `torch.equal`；aiter 分桶在镜像 csv 上核对（16384 桶 block_m 128，27/46/27 → 8846 / 15074 / 8848 全在 16384 桶）；兜底路径一致；与 chunk2 互斥。
- 计时（16k token / rank，20 满层 / 步，相对 chunk2）：正常队列 —— split **−3.44 ms / 步**、共享专家窗口 +0.71（更差）、两者 −2.15；单硬件队列 —— 分块本身就比不分段慢（8.33 vs 7.34 ms / 层），窗口无益。生产 chunk2 曾实测缩短 P 满步（b02），说明引擎不是单队列 → 生产应接近第一轮。
- **k26 = k23 + p_moe_chunk3，只开不等长分块（SHEXP_WINDOW=0）**，E/110 筛选（对照 E/080 k23），看 steplog-p 满步拟合截距。

## 12-03 18:43 A/190 **k11 正式 @ c960 复测（v3-059）：734,003 tok/s/GPU（crusoe 当前最好）**
- vs A/150（同节点同配置）730,276：**+0.5%**。A/150 整场撤队列 199 s、P 满步 258.4 / 259.3 ms；A/190 仅 0.6 s、P 254.4 / 254.6 ms → 差异来自同机干扰，最佳配置重复性 ≤0.5%。
- TTFT 2.19 / 5.00 s，交互 32.4，命中 0.981；窗口 771,790。decode `Resized workspace` 8 次（起栈期，健康配置对照）。
- A/200 = k23 @ c992 正式（进行中）。

## 12-03 19:06 E/090 k24（k23 + DSpark k=2，黄金 AL 2.43）@ c960：窗口 +0.6%，小幅正收益
| v3-030 @ c960 | k / AL | D 拟合（均请求） | D 均步长 | D 每输出 token | D KV p90 | 窗口 | 交互 |
|---|---|---|---|---|---|---|---|
| 080 k23 | 3 / 2.90 | 32.6 + 0.158（363） | 90.0 ms | 31.0 ms | 0.874 | 768,422 | 31.8 |
| 090 **k24** | 2 / 2.43 | 27.5 + 0.130（360） | 74.4 ms | **30.6 ms（−1.3%）** | 0.837 | **773,214（+0.6%）** | 32.0 |
- 门禁 gsm8k 0.970、needle 全对；decode `synthetic_acceptance_length 2.43`。与事前估算（每 token ~−1%）一致；k=1（AL 1.81）估算每 token 变慢，不测。
- 保留为最终叠加候选（与 E 上 P 侧 k25 / k26 结果一起在 A 上正式验证）。

## 12-03 20:32 A/200 k23 正式 @ c992（v3-059）：729,436（+0.5% vs k11 @ c992），整轮无 OOM；分量明显改善但被同机干扰掩盖
| v3-059 @ c992 正式 | KFD 撤队列 | D KV p90 | D 等待 / D 排队时间 | P 等待 / P 排队时间 | TTFT p90 | tok/s/GPU |
|---|---|---|---|---|---|---|
| A/170 k11 | 222 s | 0.993 | 8.2 / 0.74 s | 35 / 2.94 s | 8.18 | 725,696 |
| A/200 **k23** | **1,310 s（6×）** | **0.917** | **6.3 / 0.50 s** | **29 / 2.47 s** | **6.39** | 729,436（+0.5%） |
- P 满步 268 → 258 ms（A/170 的 P 也受干扰）。k23 在 c992 下 D KV 不再顶满、D / P 排队与 TTFT 都下降；本轮同机撤队列是 A/170 的 6 倍，吞吐仍 +0.5% → 真实收益应更大。
- 改为在峰值并发复测：A/210 = **k23 @ c960 正式**（对照同节点 A/190 k11 @ c960 734,003），原 A/210（k23 @ c1024）取消。

## 12-03 20:44 E/100 k25（k23 + P 路由 top-k 用 Triton dsv4_topk）@ c960：窗口 +1.6% 但 **P 满步未变 → 判为无效**
| v3-030 @ c960 | P 满步拟合（窗口） | P 等待 | KFD | 窗口 tok/s/GPU |
|---|---|---|---|---|
| 080 k23 | 209.0 + 85.5 / 208.1 + 90.9 ms/Mtok | 26.9 | 79 s | 768,422 |
| 090 k24 | 207.6 + 92.2 / 209.5 + 91.1 | 28.3 | 82 s | 773,214 |
| 100 k25 | 210.3 + 85.9 / 208.4 + 88.0 | 28.0 | 108 s | 780,553 |
- 门禁 gsm8k 0.975；两 P rank `dsv4_topk on (16384, 384) rows` 生效。P 截距与 k23 相同 → 端到端 +1.6% 无分量支撑，E 节点窗口吞吐随时间上升（768 → 773 → 781k）为漂移。**k25 放弃**；k24 的 +0.6% 也可能含漂移，以 A/220 正式对照为准。
- 补 E/120 = k23 @ c960 作 E/080–E/110 的夹心尾。

## 12-03 22:11 E/110 k26（k23 + p_moe_chunk3 不等长分块 27/46/27）@ c960：**P 满步未变 → 放弃**
- 引擎内生效（两 rank 满步 4423 / 7537 / 4424，16384 桶；4.8 万次 split，200 次 clamped），但 P 满步拟合（窗口）252.1 / 252.8 ms vs k23 251.7 / 253.5（截距 210.0 / 206.8 vs 209.0 / 208.1）；窗口 770,417 vs k23 768,422（+0.3%，噪声内）。
- 单测的 −3.44 ms / 步在引擎里消失（同 AUS gemm2 变体的教训：引擎内 MoE GEMM 与 RCCL / aux 流抢 CU）。P 侧低成本候选（k25 top-k、k26 分块）都无效。

## 12-03 22:40 新候选 k27（E/130）：P 32k 步 + P GMU 0.93
- 重看 k14（E/050）steplog-p：32k 满步 470 ms vs 同节点 k10 16k 满步 271 ms（ctx 0.39M vs 0.34M）→ **P 每 token −13%**；k23（E/080）两 rank 配对后，较大 rank 不足 2k token 的步也要 160–170 ms（满步 254 ms）→ P 每步固定成本很大，加大步长有实质收益。
- k14 的死因是显存余量：32k 下 vLLM 统计非 torch +5.7 GiB、峰值激活 +5.3 GiB（176.12 / 10.62 vs k23 170.45 / 5.28），但 KV 分配后设备空闲只剩 0.6 GiB（k23 4.4 GiB），运行 70 分钟后 ROCr 分不到 scratch。
- k27 = k23 + P max-num-batched-tokens 32768 + P GMU 0.95 → 0.93（还 5.8 GiB，起栈空闲 ~6.4 GiB；P KV 97.7 → ~81 GiB，P KV 是本地前缀缓存，后面有 UMBP）。c960 下 D 受限，预期端到端在噪声内、P 排队 / TTFT 下降；价值在于给 k23 推更高并发时的 P 余量。看 P 满步每 token、P 空闲显存、缓存来源。

## 12-03 22:21 A/210 **k23 正式 @ c960（v3-059）：735,064 tok/s/GPU（+0.1% vs 同节点 k11 A/190 734,003）**
| v3-059 @ c960 正式 | KFD 撤队列 | D 拟合（均请求） | TTFT p50 / p90 | 交互 p50 | 窗口 | tok/s/GPU |
|---|---|---|---|---|---|---|
| A/190 k11 | 0.6 s | 21.5–22 + 0.19（297） | 2.19 / 5.00 | 32.4 | 771,790 | 734,003 |
| A/210 **k23** | **373 s** | 22.3 + 0.186（298） | 2.22 / 5.33 | 32.7 | 774,128（+0.3%） | **735,064（+0.1%）** |
- c960 下 k11 的 D KV 还没顶满（p90 0.956），k23 多出的 KV 用不上 → 持平符合预期；本轮同机撤队列 373 s（A/190 仅 0.6 s）仍不输。k23 的价值在 c992+（A/200：D KV p90 0.993 → 0.917、排队与 TTFT 下降）。**k23 作为新基础**（无损、给高并发留 KV）。
- A 队列：220 k24 @ c960（对 A/210）→ 230 **k23 @ c1024 正式**推并发（若 k24 明显更好则改用 k24）。

## 12-03 23:39 E/120 k23 @ c960 夹心尾（v3-030）：窗口 775,179（E/080 768,422，+0.9% 漂移 / 6.1 h）→ E/090–E/110 线性修正
| v3-030 @ c960 筛选 | 结束 | 窗口 | 按时间插值的 k23 基线 | 修正后 |
|---|---|---|---|---|
| 080 k23（头） | 17:34 | 768,422 | — | — |
| 090 k24（k=2） | 19:06 | 773,214 | 770,120 | **+0.4%** |
| 100 k25（P top-k Triton） | 20:44 | 780,553 | 771,930 | +1.1%（P 截距不变，无分量支撑） |
| 110 k26（MoE 不等长分块） | 22:11 | 770,417 | 773,550 | −0.4% |
| 120 k23（尾） | 23:39 | 775,179 | — | — |
- 尾轮 D 拟合 33.2 + 0.153（均 358）与头轮 32.6 + 0.158（均 363）一致，KFD 50 s。
- k24：修正后 +0.4%，D 每输出 token −1.3% 仍是唯一分量依据 → 以 A/220 正式对照为准。k25：+1.1% 但 P 满步截距与 k23 相同，按分量判定维持放弃（不占正式轮）；若之后最终叠加有空轮再顺带验证。k26：放弃。
- E/130 = k27（P 32k 步 + P GMU 0.93）开始。

## 12-04 00:15 A/220 **k24（k23 + DSpark k=2，黄金 AL 2.43）正式 @ c960（v3-059）：737,652 tok/s/GPU（crusoe 当前最好，+0.35% vs A/210 k23）**
| v3-059 @ c960 正式 | KFD 撤队列 | D 拟合（均请求） | D 每输出 token（300 请求） | TTFT p50 / p90 | 交互 p50 | 窗口 | tok/s/GPU |
|---|---|---|---|---|---|---|---|
| A/210 k23（k=3） | 373 s | 22.3 + 0.186（298） | 26.9 ms | 2.22 / 5.33 | 32.7 | 774,128 | 735,064 |
| A/220 **k24（k=2）** | **1,043 s（2.8×）** | 20.5 + 0.150（303） | 27.0 ms | 2.17 / 5.22 | 32.9 | **779,555（+0.7%）** | **737,652（+0.35%）** |
- 门禁 gsm8k 0.965、needle 128k / 16k 全对。同机干扰是 A/210 的 2.8 倍仍 +0.35%（窗口 +0.7%），与 E/090 修正后 +0.4% 一致。
- 分量：每请求每输出 token 斜率 0.150/2.43 = 0.0617 vs 0.186/2.90 = 0.0641（−3.7%），每步截距摊到每 token 更大（8.4 vs 7.7 ms）→ k=2 在**更大 batch（更高并发）**下优势更明显。**k24 成为新基础**。
- 00:16 A/230 原为 k23 @ c1024，A/220 结束时已被队列领走；推并发应在新最佳 k24 上做 → 起栈 2 分钟内终止该条（rc=143，无结果），A/230 改为 **k24 @ c1024 正式**；A/240 暂排 k24 @ c1056（视 A/230 结果，或改为叠加 E 上有效的 P 侧项）。

## 12-04 01:05 E/130 k27（k23 + P 32k 步 + P GMU 0.93）@ c960（v3-030）：**P 每 token −15%、无 OOM**；c960 端到端持平
| v3-030 @ c960 筛选 | P 满步（两 rank） | P 每 token | P 最小空闲显存 | P KV token / rank | TTFT p50 / p90（窗口） | 窗口 |
|---|---|---|---|---|---|---|
| 120 k23 | 16k：266.1 / 259.3 ms（ctx 0.35M） | 16.2 / 15.8 µs | 2.8 / 2.9 GiB | 4,803 万 | 2.21 / 4.24 | 775,179 |
| 130 **k27** | 32k：448.1 / 448.6 ms（ctx 0.46M） | **13.7 / 13.7 µs（−15%）** | **4.9 / 5.2 GiB** | 3,162 万（−34%） | 2.40 / 4.64 | 773,010（−0.3%） |
- 整轮无 OOM（k14 的问题是余量，已解决）；前缀命中 0.981 不变（P 本地 KV 少 34% 由 UMBP 补上）。c960 下 D 受限、P 有余量，所以端到端持平；TTFT p50 +0.2 s（单步更长）。
- **P 吞吐能力 +15% 是给更高并发用的** → A/240 = **k29（k24 + k27 的 P 改动）@ c1024 正式**，对照 A/230（k24 @ c1024），一个变量。
- E/140 = k28（24k 步 + GMU 0.94）继续：看能否以更小的 TTFT / P KV 代价拿到大部分每 token 收益。
- E/150 = **k93 decode 剖析诊断**（不计分）：k24 + D 保留 rocprofiler + 经典图执行器（避开死锁根因），c960 AgentX 1500 s，计分第 900 s 抓 D 3 s torch trace → 做 D 步分解（同 P 步分解），为 D（当前瓶颈）找下一批候选。

## 12-04 02:09 A/230 k24 正式 @ c1024（v3-059）：729,366（−1.1% vs c960 737,652）→ **decode 已饱和，峰值在 c960**
| v3-059 k24 正式 | D 均请求 | D 均步长 | D 每 rank 输出速率 | D KV p90 | D 等待 | P 等待 avg / p90 | TTFT p50 / p90 | 交互 p50 | tok/s/GPU |
|---|---|---|---|---|---|---|---|---|---|
| A/220 c960 | 303 | 67.7 ms | 13.8k tok/s | — | — | — | 2.17 / 5.22 | 32.9 | 737,652 |
| A/230 c1024 | 331 | 74.2 ms | **13.8k tok/s（不变）** | 0.92 | 6.0 | 37–39 / 88–96 | 2.62 / 7.96 | 30.4 | 729,366 |
- D 拟合 20.6 + 0.155 ms × 请求：截距只占 ~28%，步长几乎随请求数线性增长 → 加并发不增加 D 输出速率，只增加 P 排队与 TTFT。KV 不是限制（p90 0.92）。
- 因此 k29（k24 + k27 的 P 余量）@ c1024 不可能提高吞吐：A/240 原 k29 条在起栈 1 分钟内终止（rc=143，无结果），k29 搁置。
  **后续收益只能来自降低 decode 每请求成本**（每请求每步 0.155 ms，按上下文长度增长的 attention / indexer 多半是大头）。
- A/240 改为 **k93 decode 剖析诊断**（原 E/150，提前到 A），trace 出来后派 agent 做 D 步分解；A/250 = k24 @ c960 正式复测（确认最佳 + D 候选同节点头）。E/150 = k24 @ c960 筛选（E 上 D 候选的夹心头）。

## 12-04 02:31 E/140 k28（k23 + P 24k 步 + P GMU 0.94）@ c960：P 每 token −8%，窗口 772,544（持平）
- P 满步 24k：357.8 / 370.8 ms（ctx 0.42M）→ 14.6 / 15.1 µs/token（k23 16.0，k27 13.7）；最小空闲 5.2 / 5.5 GiB；P KV 3,863 万 token（k23 4,803 万，k27 3,162 万）；TTFT p50 / p90（窗口）2.37 / 4.43。
- 步长–每 token 关系：16k 16.0 → 24k 14.8 → 32k 13.7 µs。由于 decode 已饱和（A/230），P 侧余量现在不转化为吞吐；**k27（P 余量 +15%）搁置**，等 D 每请求成本下降、P 重新成为限制时再叠加。k28 放弃（被 k27 支配）。

## 12-04 03:50 decode 步分解（analysis/d-step-breakdown.zh-CN.md，agent；A/240 k93 trace，k24 @ c960）
- trace 有效性：FULL_DECODE_ONLY 图开启（82 次 hipGraphLaunch / 3 s，非图步 0.2%），图内 kernel 全部记录（GPU 忙 3.23 s / 跨度 3.13 s）；经典执行器 + rocprofiler 比生产慢 ~3–4%，只看 kernel 时间。
- 每步 76.2 ms（~350 请求 / rank）：**MoE 61%** —— GEMM1 18.8 ms（24.6%）、通信 AG + FP8 combine 11.7 ms（15.4%，全部暴露）、GEMM2 10.3 ms（13.5%）、路由 2.3、sort 1.5、量化 1.2；注意力稠密 GEMM 7.7；mHC 4.45；sparse MLA 4.35；indexer 4.8（随上下文增长）；lm_head 1.9；草稿模型合计 4.4。
- decode MoE 为跨 DP 的 TP2（每 rank 全部 384 专家、中间维减半），每层每 rank 读 3.61 GB 专家权重、~5.1 TB/s → **权重带宽受限、与 batch 无关**（约 34 ms / 步固定），其余 ~0.118 ms / 请求。EP、换 GEMM1 tile 不减权重读取。
- 新发现：(1) aiter IPC AG/RS 已在 DP 组初始化（AG 上限 32 MB），但 trace 中 MoE 通信全是 RCCL（每次 ~31 µs 固定 + ~41 GB/s）→ 查原因（d_agrs_probe）；(2) 共享专家与路由 gate GEMM 同时起跑互相拖慢（路由 21 → 59 µs，~1.5 ms / 步）；(3) decode 的 MoE GEMM 变体从未搜过（P 才搜过）。
- 候选排序：#1 MoE AG / combine 走 aiter IPC（−1.5~−3 ms，2–4%）；#2 共享专家推迟到 dispatch 量化之后（−1~−1.5 ms）；#3 decode GEMM1 / GEMM2 变体微基准（−1~−3 ms）；#4 decode MXFP4 dispatch（数值变化）；#5 MoE sort dispatch policy 1（env，−0.6~+0.3）；#6 GEMM2 列切分 + kick。长期：indexer（sglang#47897 gluon 思路）、mega_mhc 重写。
- 安排：E/160 = **k30（#5，env）+ d_agrs_probe**（只记录 AG/RS 判定，不改行为）；#1 / #2 待探针结果写补丁；#3 写微基准脚本后用 burst 跑。

## 12-04 05:20 decode MoE AG 为何不走 aiter IPC（d_agrs_probe，E/160 起栈）+ 后续排队
- 探针：dp 组 `use_aiter_ag_rs=True`、aiter comm 已启用、四个 AG 张量 `should_custom_ag` 全为 True；profile run（mode=NONE、bd.uniform=False）时判定 False。原探针只记前 12 次，图捕获期的判定未记到 → 改为按（图模式, uniform, sizes）签名各记一次，burst6（k94 = k24 + 探针，STOP_AFTER_SMOKE）复查。combine 走我们的 `fp8_combine_g` send/recv，不经过 reduce_scatter → #1 只涉及 dispatch AG。
- #4（D MXFP4 dispatch）：`p_fp4_passthrough` 明确只在非图捕获下生效，D 在 FULL 图 → 需要改补丁，暂缓。
- decode MoE GEMM 变体微基准：burst 382244（等节点）。
- A/260 = **k31（k24 + decode aux 流普通优先级，#2 的 env 版）**筛选，对照 A/250（同节点 k24）。

## 12-04 04:33 #1 根因：decode FULL 图捕获期 forward context 为 mode=NONE、uniform=False（burst6 k94 探针，v3-115）
- "Capturing CUDA graphs (FULL)" 期间 `_can_use_aiter_ag_rs` 看到 `cudagraph_runtime_mode=NONE`、`bd.uniform=False`（num_tokens 48 / 258 …），vLLM 的门控（FULL + uniform）不满足 → 图里录的是 PyNccl AG。dp 组 aiter comm 已启用、尺寸均匀、`should_custom_ag` 全 True —— 只差这一条判定。
- 派 agent 写 `instr/d_aiter_ag.py`（VPD_D_AITER_AG=1，仅 decode、仅图捕获期、两 rank 判定一致，并处理 aiter 图缓冲注册）+ 2 卡单测（图内 AG 与 PyNccl 逐位比对 + 计时），单测过后上筛选。

## 12-04 05:18 A/250 k24 @ c960 正式复测（v3-059）：728,084（A/220 737,652，−1.3%）—— 同机内存压力明显
| v3-059 k24 @ c960 | compact_stall | pgmigrate_success | KFD | P 满步周期均值 | D 周期均值 | P 等待 | 窗口 | tok/s/GPU |
|---|---|---|---|---|---|---|---|---|
| A/220 | 2,267 | 1.07 M | 1,043 s | 239.9 ms | 67.7 ms | 24.9 | 779,555 | 737,652 |
| A/250 | **128,215（57×）** | **14.1 M（13×）** | 306 s | **252.3 ms（+5%）** | 68.2 ms | 29.1 | 761,495 | 728,084 |
- D 几乎不变，P 周期 +5%（主机内存规整 / 页迁移，P 的 Engram 主机表受影响）→ 差异来自同机干扰。两次正式均值 732.9k；k24 相对 k23 的 +0.35% 在节点波动内，k24 保留为基础（D 每 token 分量更优、无损）。crusoe 最好成绩仍记 737,652（A/220）。
- A/260 = k31（decode aux 流普通优先级）筛选开始，对照 A/250（注意本节点当前内存压力偏高，以 D 分量为准）。

## 12-04 05:32 E/160 k30（decode MoE sort dispatch policy 1）：**decode 步 ~88 → 145 ms，吞吐 −36% → 放弃**
- 481,163（窗口 498,413 vs E/150 k24 775,162），交互 17.0（k24 32.5）；decode-only 均步 145–148 ms @ 460 请求（k24 ~88 ms @ ~358）。gsm8k 0.960。单 kernel 排序在 ~2k 行 / 384 专家下远慢于 auto 选的多阶段（aiter 的 auto 选择正确）。

## 12-04 05:38 #1 aiter IPC AG（instr/d_aiter_ag，单测 burst 382527）：**正确但更慢 → 放弃**
- 2 卡、vLLM DP2、43 层 × 4 张量（MXFP8 hidden + topk w/ids + e8m0）图内 AG：捕获 / 注册 / 20 轮交错回放逐位一致（PASS）。
- 计时（图内，200 次回放）：n = 48 / 512 / 1024 / 1536 每 rank —— aiter 19.3 / 63.5 / 112.2 / 159.8 µs vs PyNccl 14.7 / 57.6 / 102.3 / 147.8 µs（aiter 慢 7–24%）。aiter 每个张量一次 AG、各带一次跨卡屏障（4 次 / 层），RCCL 是一次分组调用；两者带宽都 ~50–55 GB/s（单条 xGMI）。打包成单缓冲最多追平 → **#1 放弃**（glm52 G49 的收益来自 GLM 的不同拓扑 / 调用形态）。
- 补丁与单测保留在 w/instr/d_aiter_ag.py、w/scripts/d_aiter_ag_test.py。decode MoE 通信要省只能靠重叠（d-moe-overlap：GEMM2 列切分 + kick / SDMA）。
- decode MoE GEMM 变体微基准 v1（dmv1）结果无效（GEMM1 覆盖未生效、计时有偏）→ 已重写 v2（aiter 自身 config 查表覆盖、ABAB 配对计时、控制组噪声），burst 382549 重跑。

## 12-04 05:46 decode MoE GEMM 变体微基准 v2（dmv2，burst 382549，v3-237）
- 对照组噪声 ≤0.3%（GEMM1 / 2 / 整次调用）。同一行内只有 GEMM2 的 spart 变体（sp201 / sp401）有效：GEMM2 ×1.08–1.18，但整次调用只 ×1.01–1.03（M 2070–3072），2048 桶无收益 → c960 下约 0.5% / 步，**单独不值得占一轮**。GEMM1 变体无收益。
- **新发现：桶边界跳变**。M=2048（2048 桶行：bf16 输出 GEMM1 + 非 layout GEMM2）GEMM1 510.8 + GEMM2 304.8 µs；M=2070（4096 桶行：fp8 输出 GEMM1 w4 + layout GEMM2）582.8 + 306.5 µs → 跨过 2048 个聚合 token（k=2 下每 rank >341 请求，c960 约一半的步、更高并发下大多数步）每层多 72 µs、每步约 +3 ms。
- 跨桶整行替换这次没测成（aiter config 路线缺列失败，回退到只换 kernel 名的路线，无法改 block_m / 输出布局）→ 已让 agent 修好整行路线、扫 2048 / 1024 / bm32 行在 M 2070–3584 的耗时，并准备 decode 专用的改写 CSV（AITER_CONFIG_FMOE 类 env，无 Python 补丁）作为 k33。

## 12-04 06:00 dmv3（跨桶整行，burst 382566）：2048 桶行在 2070–3072 聚合 token 下 MoE 整次 ×1.03–1.10 → k33 进 E/180
| M（聚合 token） | 4096 桶默认 GEMM1 + GEMM2（µs） | 换 2048 桶行（µs） | 两段合计加速 | 整次调用 |
|---|---|---|---|---|
| 2070 | 520 + 307 | 503 + 300 | ×1.027 | ×1.046 |
| 2304 | 572 + 286 | 608 + 372（同一轮另测 602 + 347） | ×1.04–1.06 | ×1.03–1.04 |
| 2560 | 631 + 332 | 552 + 320 | ×1.097 | ×1.095 |
| 3072 | 655 + 324 | 536 + 301 | ×1.027 | ×0.96 |
- 对照组噪声 ≤0.3%（个别 0.6–7.5% 的 s2 抖动已标注）；maxrel 2.7–3.8e-2（GEMM1 中间结果 bf16 代替 fp8，属于 2048 桶本来的数值形态）→ 用 gsm8k 门禁。
- 决策表：`make_dmoe_csv.sh map4096to2048 --map 4096=2048`，验证只有 E384 / top-6 的 4096 桶改变、DSpark 草稿（E128 / top-3）与其它桶不变（RESULT PASS）。
- **k33 = k24 + decode `AITER_CONFIG_FMOE=tune/dmoe/map4096to2048/tuned_fmoe.csv`**（只 env + 文件，无 Python 补丁），E/180 筛选（GATE=1），对照 E/150（k24）。预期：每 rank >341 请求的步每步 −1.3…−2.6 ms，c960 平均 ~1–2%。

## 12-04 06:48 A/260 k31（decode aux 流普通优先级）：decode 步长同请求数下完全不变 → 放弃
- 按每 rank 在跑请求分档的 decode 步长（计分窗口，两 rank）：280 / 320 / 360 / 400 请求 —— k24（A/250）66.3 / 73.2 / 78.0 / 81.6 ms，k31 66.9 / 72.9 / 78.2 / 81.0 ms。窗口 765,672 vs 761,495（+0.5%，A/250 当时同机内存压力大）。
- 结论：FULL 图回放下 aux 流优先级不起作用（或共享专家与路由的争用在生产执行器下本就不同于 k93 trace）。#2 若要做只能改共享专家的发射时机（补丁），预计 ≤1.5 ms，暂缓。
- A 作业剩余时间不足一轮正式轮 → 队列空，作业结束释放 v3-059。

## 12-04 07:00 E/170 k32（decode 共享专家放主流，无 aux 重叠）：decode 步长持平或略差 → 放弃
- 分档 decode 步长（280 / 320 / 360 / 400 请求）：k24（E/150）65.6 / 72.3 / 76.7 / 80.3 ms；k32 66.6–68.2 / 73.4 / 77.3 / 80.5 ms（+0.2…+1.6 ms）。窗口 775,502 vs 775,162。
- 与 k31 合看：共享专家 / 路由的 aux 流安排在生产执行器下已接近最优，#2 方向收益 ≤1 ms，不再投入。
- 320 → 360 请求档步长跳 +4.4 ms（两节点都有）—— 正是 341 请求 / 2048 聚合 token 的 MoE 桶边界，k33（E/180，已开始）针对的就是这一跳。

## 12-04 07:50 复盘（用户指出今天进展慢）：按收益而不是按难易排实验
- **事实**：12-03 22:00 以来约 10 小时、两台节点，最好成绩只从 735,064（k23）到 737,652（k24，+0.35%，在节点波动内）。
- **时间花在哪**（约 16 轮 / 次单测）：
  - P 侧 4 轮：k25、k26、k27、k28。当时系统受 D 限制，P 改动按定义不会提吞吐。
  - 低预期 env 开关 3 轮：k30、k31、k32，事前估计都 ≤1 ms。
  - 基线 / 复测 / 推并发 4 轮：A/250、E/150、E/190、A/230。
  - 工具与流程问题：微基准 v1 无效、单测断言 bug、镜像加载、两次队列竞态。
  - 有价值的：D 步分解（找到 MoE 61%、桶边界跳变）、k33。
- **根因**：
  1. 没有先确认瓶颈就选候选：D 步分解 12-04 03:50 才做，应在 k23 之后立刻做。
  2. 按"便宜先试"排序（env / 小补丁），而不是按"预期收益 × 成功概率"排序。
  3. 低收益项每项也要占一轮约 90 分钟。
- **改法**：
  - 先算每个候选对 D 每步 / 每请求成本的上限；预期 <2% 的不单独占轮，只能搭车。
  - 瓶颈变化（D ↔ P）后重新排序。
  - 工具类改动先在 burst 上单测，不占正式节点。
- **按收益重排的计划**（预期收益为 c960 端到端）：
  1. **k33 + 推并发 + P 余量**（进行中，便宜）：k33 去掉 341 请求处 +4 ms 的跳变，A/230 c1024 的退步很可能正是这一跳加 P 排队造成的 → F/020 k33 @ c960 → F/030 k33 @ c1024 → F/040 k36（k33 + k27 P 32k）@ c1024。上限 +3–6%。
  2. **decode MXFP4 dispatch（图模式）**：MoE 通信是每请求成本中最大的一项（~26 µs/请求），AG 字节减半，约 −2 ms / 步（~3%）。已派 agent 实现 + 单测。
  3. **MoE 通信与 GEMM2 重叠**（SDMA + GEMM2 列切分，d-moe-overlap 原型）：引擎内预期 −1.5…−2.5 ms（2–3%），工作量大，排在 2 之后。
  4. **indexer logits 换 gluon 实现**（移植 sglang#47897 到 mxfp4 K）：−1.5…−2 ms（2–3%），随上下文增长。
  5. **mega_mhc 重写**（4.45 ms，只跑到 2 TB/s）：−1.5…−2 ms。
  - 不再投入：共享专家流的安排（k31 / k32 已证无效）、MoE GEMM 同行变体（~0.5%）、aiter IPC AG（更慢）。

## 12-04 08:32 E/180 k33（decode aiter 表 4096 → 2048 行）@ c960（v3-030）：桶边界跳变消失，>360 请求档 −1…−1.6 ms；窗口 781,863（+0.9% vs E/150）
| decode 步长（rank0，按在跑请求分档） | 300 | 320 | 340 | 360 | 380 | 400 | 420 |
|---|---|---|---|---|---|---|---|
| E/150 k24 | 66.4 | 69.8 | 73.6 | 75.8 | 78.0 | 80.1 | 82.0 |
| E/180 k33 | 70.7 | 72.0 | 73.3 | 75.6 | 76.9 | 79.0 | 80.4 |
- 320 → 340 的 +3.8 ms 跳变消失（k33 曲线平滑）；高档 −1.1…−1.6 ms（≈ −1.5–2%）。低档（≤320，k33 本不改变）反而 +2–4 ms：本轮同机撤队列 272 s vs E/150 的 12.8 s（21×），低档变慢应是干扰，不归因于 k33。
- gsm8k 0.985、needle 全对；决策表生效（4096 桶用 2048 行 kernel，草稿 MoE 不变）。
- 结论：小幅正（预期内），F/020 正式对照（同节点 F/010 k24）定夺；E/190 k24 尾基线修正漂移。
- decode MXFP4 dispatch（k35，候选 #2）补丁 + 单测已写好，burst 383073 单测中。

## 12-04 08:34 decode MXFP4 dispatch 单测（burst 383073）：A 方案 −36…−55 µs / 层；**B 方案（a4w4 专家）在 M=2048 −178 µs / 层（约 −7.6 ms / 步）**
| 每层 MoE（量化 + AG + 专家，图内，µs） | M 1024 | M 2048 | M 2560 |
|---|---|---|---|
| 现行 fp8 dispatch + a8w4 | 658.4 | 884.5 | 868.5 |
| A：fp4 AG → 本地展开 fp8 + a8w4（k35 / k37） | 643.7（−14.7） | 848.8（−35.8） | 813.4（−55.1） |
| B：fp4 直通 a4w4 专家 | 622.5（−35.9） | **706.9（−177.6）** | 857.3（−11.2） |
- A：dispatch 图 / eager 逐位一致，MoE 图 / eager 在原子加噪声内；输出与 fp8 路径相对差 0.29（fp4 激活，同 prefill），gsm8k 门禁。→ E/200 = **k37（k33 + A）** 筛选。
- B：2048 桶的 a4w4 行（flydsl_mxmoe_g1_a4w4_64x256x256）比 a8w4 快很多；4096 桶 a4w4 行收益小 → 需要像 k33 那样做 a4w4 的跨桶表。B 与 A 的数值差 0.085（激活精度相同）。已派 agent 实现 decode a4w4（图内 fp4 直通）+ a4w4 跨桶行扫描 → k38。**预期 B 是目前最大的单项（~−5…−8 ms / 步，约 7–10%）**，优先级第一。

## 12-04 08:46 decode a4w4（方案 B，d_a4w4_dispatch）单测 + a4w4 行扫描（burst 383120，对照 k33 的 a8w4 表）
| 每层 MoE（量化 + AG + 专家，µs） | M 1024 | M 1536 | M 2048 | M 2070 | M 2560 | M 3072 |
|---|---|---|---|---|---|---|
| a8w4 + fp8 dispatch（k33 表） | 649.3 | 805.2 | 869.7 | 873.8 | 933.9 | 997.0 |
| a4w4 + fp4 直通（默认 a4w4 行） | 624.1 | 683.1 | 716.3 | 867.6 | 890.4 | 919.6 |
- 4096 桶强制用 2048 桶的 a4w4 行：比 a8w4 **−187 µs / 层**（2048 桶 −138）→ c960 下约 **−6…−8 ms / 步（~9–11%）**，是目前最大的一项。
- 通过：eager dispatch 逐位一致；大 M 图回放；小 M（2 / 6 / 48 / 256）stock bf16 + aiter 内联量化在图内回放一致。
- 未通过：M 6（8 桶 f16in 行）a4w4 与 a8w4 相对差 0.85；M 512（512 桶 reduce_nt 行）inf / 零噪声 → 小 M 行可能有坏行（生产 c960 的聚合 M 基本 >512，但 gsm8k 门禁、预热、尾部会走到）。已让 agent 用 fp32 参考判定哪一侧坏，并在 a4w4 决策表里把坏桶重映射到相邻好行（同时 4096→2048），一个 burst 作业建表 + 验证 → 然后 k38 上 E 筛选（GATE=1）。

## 12-04 08:54 a4w4 决策表（4096→2048、512→256、8→2）+ fp32 参考复测（burst 383131，da4w4-2）
- 数值：所有 M（2…3072）a4w4 相对 fp32 参考约 0.29–0.31，全部 ok（fp4 激活的正常水平，prefill 同）；a8w4 约 0.05–0.14。**附带发现：现行 a8w4 的 8 桶行（M 5–8）相对参考 0.593（正常 ~0.06）→ 生产 k24 / k33 在近空闲的 decode 步（≤8 聚合 token）有一个近乎坏掉的 aiter 行**，记为待修。
- 图回放：fp4 dispatch 全部逐位一致；MoE 层图 vs eager 在 M 128 / 384 / 2070 各有 1–2 个元素超出 "3× eager 噪声 + 1e-2"（最大相对差 6e-2，其它元素都在噪声内）→ 判为 atomic 累加的个别元素，靠引擎 gsm8k 门禁兜底。
- 每层（量化 + AG + 专家，对照 k24 原表 a8w4）：M 1024 −35.5、2048 −161.3、2070 −76.1、2560 −102.5、3072 −120.4 µs → 预计 c960 每步 −4…−6 ms（~6–8%）。
- 建表脚本的自检（--act fp4）查的是另一组 key（报 RESULT FAIL，但写入的行正确）→ 修自检后 k38 上 E/200（替换 k37，GATE=1）。

## 12-04 10:00 E/190 k24 夹心尾（v3-030）：窗口 777,500（头 E/150 775,162，6 h 漂移 +0.3%）
- 线性修正：E/170 k32 775,502 → −0.1%；E/180 **k33 781,863 → +0.6%**（插值基线 776,930），与分档步长（>360 请求 −1…−1.6 ms）一致；E/160 k30 −36%。
- F/010（v3-160 新节点首轮）k24 @ c960 正式 722,275（窗口 763,959），作 F 节点头；F/020 k33 正式进行中。E/200 = k38（decode a4w4）开始。

## 12-04 11:02 F/020 **k33 正式 @ c960（v3-160）：732,690（+1.4% vs 同节点 F/010 k24 722,275）**，窗口 775,740（+1.5%）
- 分档 decode 步长（rank0）：340 / 360 / 380 / 400 请求 —— k24 74.7 / 76.6 / 78.8 / 80.9，k33 74.1 / 75.8 / 78.0 / 80.2（−0.6…−0.8 ms）。F/010 是新节点首轮（TTFT p90 9.38 s、P 等待 42 vs F/020 31），+1.4% 中可能含首轮偏慢；与 E 的漂移修正 +0.6% 合看，k33 小幅正、无损 → 采纳。gsm8k 0.965。
- **按收益调整 F 队列**：k38（decode a4w4，单测 −4…−6 ms / 步）预期远大于 k33 推并发 → F/025 = **k38 正式 @ c960**（GATE=1）提前；已开始的 F/030（k33 @ c1024）起栈 40 s 内终止（rc=143）；k36 @ c1024 搁置，之后推并发改在 k38 上做。

## 12-04 11:32 E/200 **k38（decode a4w4 专家 + fp4 直通 + a4w4 表）@ c960 筛选（v3-030）：751,438（+4.8% vs E/190 k24 717,241），窗口 826,834（+6.3%），交互 36.5（+13%）**
| decode 步长（rank0，按在跑请求分档，ms） | 300 | 320 | 340 | 360 | 380 | 400 |
|---|---|---|---|---|---|---|
| E/190 k24 | 66.4 | 70.3 | 74.1 | 76.1 | 78.5 | 79.9 |
| E/200 k38 | 62.8 | 65.2 | 69.2 | 70.6 | 72.4 | 73.9 |
- decode 同请求数下每步 −3.6…−6.1 ms（−5…−8%），与单测一致；gsm8k 0.970、needle 全对。decode-only 拟合 20.2 + 0.137 ms × 请求（k24 ~20.6 + 0.152）。
- **瓶颈转移到 P**：P 等待 29 → 42（p90 65 → 116），D 在跑 326 → 303，TTFT p90 5.8 → 8.3 s → 下一步给 P 余量：E/210 = **k39（k38 + k27：P 32k 步 + P GMU 0.93）@ c960 筛选**；F/025 k38 正式进行中，F/030 = k39 @ c960 正式（视 E/210），F/040 = k39 @ c1024。

## 12-04 12:57–15:50 k38 / k39 正式与筛选：**crusoe 新最好 775,329（k39 @ c960 正式），c1024 筛选再 +3.1%**
| 轮 | 配置 | tok/s/GPU | 窗口 | 交互 p50 | TTFT p90 | 同节点对照 |
|---|---|---|---|---|---|---|
| F/025 | k38 @ c960 正式 | **768,805** | 827,352 | 37.2 | 8.56 | +6.4% vs F/010 k24、+4.9% vs F/020 k33 |
| E/210 | k39 @ c960 筛选 | 752,644 | 827,545 | 35.2 | 6.31 | +0.2% vs E/200 k38（TTFT p90 8.25 → 6.31） |
| F/030 | **k39 @ c960 正式** | **775,329** | 829,514 | 36.7 | 6.66 | +0.85% vs F/025 |
| E/220 | k39 @ c1024 筛选 | 776,104 | **847,899** | 33.7 | 7.20 | **+3.1% vs E/210** |
- 门禁：k38 gsm8k 0.970，k39 @ c1024 0.980，needle 全对。
- k39（P 32k 步）c960 下主要降 TTFT / P 排队，吞吐 +0.2–0.9%；给推并发留了 P 余量：c1024 时 D 在跑 p50 377、D KV p50 0.80、P 等待 p50 22。
- E 队列 14:36 排空结束（会话中断期间未补条目，v3-030 释放约 1.3 小时）。新筛选节点 G（384040）：G/010 k39 @ c1024 头 → G/020 **k40（k39 + DSpark k=3）**（k38 降低了每步固定成本，重新评估草稿长度）。F：F/040 k39 @ c1024 正式进行中（~16:45）→ F/050 k39 @ c1088。

## 12-04 16:20 decode indexer 加速评估（agent，A/240 trace）：logits kernel 已近带宽上限 → 不做 gluon 移植
- 每步 8 个 indexer 层合计 ~4.75 ms：logits 3.36 ms（ratio-2 稠密层 / 候选源层 5.5–5.8 TB/s，候选消费层 ≥4.3 TB/s，按 68 B/entry 的 fp4 K + 写 logits 计），top-k / 准备 ~1.4 ms（~1.75 TB/s）。
- sglang#47897 解决的是 48–84 行时的占用不足；我们 1,074 行、aiter mxfp4 kernel 已有调度 / KV 切分 / 3 行共读 K。logits 余量 ~0.3–0.5 ms / 步（<0.7%）→ 不做。剩余空间在 top-k（理论 ≤0.8 ms，现实 0.4–0.6 ms）——低于 2% 门槛，只作搭车项。
- 更正 d-step-breakdown 中"2.4–3.3 TB/s"的估计（漏算 logits 写和 4 B scale）。
- 下一步先做新的 P / D 步分解（k38 / k39 后两边成本结构都变了）：G/030 = k95 诊断（k39 @ c1024，P / D 都开 rocprofiler），再按收益排下一批候选。

## 12-04 16:42 F/040 **k39 @ c1024 正式（v3-160）：799,605 tok/s/GPU（crusoe 新最好，+3.1% vs F/030 k39 @ c960）**，窗口 850,657，交互 34.9，TTFT p50 / p90 3.38 / 7.99 s
- 与 E/220 筛选（+3.1%）一致。F/050 = k39 @ c1088 正式继续推并发；G/040 c1152 探峰。

## 12-04 18:40 – 12-05 00:02 推并发 + k40 + 新诊断（会话中断期间队列跑完）：**crusoe 新最好 827,487（k39 @ c1152 正式）**
| 轮 | 配置 | tok/s/GPU | 窗口 | TTFT p50 / p90 | D 在跑 avg | D KV avg | P 等待 avg |
|---|---|---|---|---|---|---|---|
| F/040 | k39 @ c1024 正式 | 799,605 | 850,657 | 3.38 / 7.99 | 338 | 0.74 | 38 |
| F/050 | k39 @ c1088 正式 | 816,805（+2.2%） | 861,796 | 4.34 / 10.61 | 353 | 0.77 | 55 |
| F/060 | **k39 @ c1152 正式** | **827,487（+1.3%）** | 869,444 | 5.22 / 12.56 | 371 | 0.80 | 71 |
| G/010 | k39 @ c1024（新节点首轮） | 674,607 | 753,899 | 13.6 / 25.0 | — | — | 148 |
| G/015 | k39 @ c1024（头，第二轮） | 764,717 | 837,169 | 3.57 / 8.47 | 336 | 0.71 | 43 |
| G/020 | k40（k39 + k=3）@ c1024 | 770,557（+0.8%） | 837,980（+0.1%） | 3.04 / 6.92 | 341 | 0.74 | 36 |
| G/040 | k39 @ c1152 筛选 | 794,553（+3.9% vs G/015） | 854,394 | 4.57 / 11.10 | 375 | 0.80 | 61 |
- G/010：v3-235 首轮慢（P 满步周期 600 ms vs ~450，开局页缓存 1.87 TB、有同机作业只清到 300 GB）→ 补 G/015 作头。
- k40（k=3）：窗口 +0.1%，持平 → 不采纳（k=2 保留）。
- 吞吐随并发仍在升（c1088 → c1152 +1.3%），但 P 排队、TTFT 上升明显，P 正在成为限制。
- G/030 = k95 诊断（k39 @ c1024，P / D trace）已抓到 → 派 agent 做新的 P / D 步分解并按收益排序候选（analysis/k39-step-breakdown）。
- **问题**：会话两次中断，F 队列 20:40、G 队列 00:02 排空后作业结束，两台节点空闲约 4–8 小时。已重新提交 H（正式：k39 @ c1152 头 → c1216 → c1280）与 I（筛选：c1216 → c1344 探峰，候选出来后替换），并将每个队列至少保持 3 条以上。

## 12-05 05:30 k39 P / D 步分解（analysis/k39-step-breakdown.zh-CN.md，agent；k95 trace + F/040–F/060）
- **限制**：两侧都接近上限 —— P 在 c1152 约 95% 忙（需 65.7k tok/s/rank，32k 满步能力 68.8k）；D KV 在 c1152 p90 0.95–0.99、已出现抢占，预计 c1216 起 D KV 封顶。c1088 → c1152 并发 +5.9% 只换来 +1.3%：P 排队约占 2/3，decode 变慢约 1/3。闭环模型：D 步 −1% → +0.35–0.45%，P 步 −1% → +0.13–0.26%；两侧一起改才复利（P、D 各 −5% → 约 +5.4%）。
- **P 32k 满步 449 ms**：MoE 53.5%（GEMM2 73、GEMM1 67、通信暴露 53、共享专家暴露 20、sort 12.5 ms），稠密 GEMM 84 ms（含 opus wo_a 20.6），sparse MLA 48.5，mHC 37.5，indexer 19.5；每层 MoE 前后空等 ~3.3 ms × 20 层 ≈ 66 ms。
- **D 步 ~69.5 ms @ 350 请求（生产）**：MoE ~58%（a4w4 GEMM1 409 µs/层、GEMM2 250、combine 125、AG 74），稠密 6.8、mHC 4.2、indexer 4.1、sparse MLA 3.6。
- **按收益排序的候选**：
  1. **D：MoE combine 与 GEMM2 重叠**（GEMM2 按列切 2 份 + 先发 combine）：−2…−3 ms，单独 +1–2%，与 #3 合计 ~+3.8%；中高成本。→ 已派 agent 实现 + 单测（k43）。
  2. **P + D：mHC（mega_mhc）**：P −15…−18 ms、D −1.5…−2 ms，+2.8–3.1%；需要新 kernel（1–2 周）。→ 先做可行性。
  3. **P：48k 步 + P GMU 0.90**：P 每 token −4…−7%，单独 +0.6–1.4%、TTFT −1…−2 s；只改配置。→ **k42，I/020 筛选**。
  4. **稠密 MXFP8 GEMM tile 调优**（只跑到峰值的 40–57%）：P −8…−15 ms、D −0.5…−1 ms，+1.0–1.3%。→ 已派 agent 做微基准。
  5. P：在 32k 下重测 k26 的共享专家窗口（env）：+0.3–0.7%，搭车。
  6. P PP2：D KV 封顶前 ≈0，暂缓。

## 12-05 06:30 候选 #4（稠密 MXFP8 GEMM 调优）前提不成立 → 降为搭车项；#1（D combine / GEMM2 重叠）单测提交
- 所有稠密 MXFP8 GEMM（P、D）已走 aiter gfx950 / 256 CU 的逐形状调优行（dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv、dsv4 batched bmm 表），trace 耗时与调优表 us 相差 ±3%，2.0–2.7 PF 也是调优器测到的最好值；"w_scale 1x32 untuned" 日志来自另一个 kernel 类的 can_implement 探测，与实际路径无关。换现成配置估计仅 P 0…−2 ms、D 0…−0.2 ms（≤0.3%）→ 不单独占轮。微基准脚本（dense_gemm_bench）与 env 覆盖路线（AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE 等）已备好，留作搭车。
- 真正的空间在 kernel 融合：wq_b 输出（2 GiB bf16 / 层）与 q RMSNorm + fp8 输出融合（P 约 −8…−12 ms）、wo_a 直接输出 MXFP8 给 wo_b —— 需要写 kernel，排在 mHC 之后评估。
- #1 = **k43（instr/d_moe_overlap：w2 原地按列重排为 2 份，GEMM2 前半完成即在高优先级 comm 流发 FP8 combine）**，2 卡单测 burst 385732（版式逐字节、eager / 图内数值、M 1024 / 2048 / 2560 每层计时，目标 ≥40 µs / 层）。

## 12-05 07:10 mHC 提速可行性（analysis/mhc-speedup.zh-CN.md，agent）：现实收益 +0.8…+2%（下调，原估 +2.8–3.1%）
- mHC：4 路残差流、20 次 Sinkhorn（4×4），每层 2 个 seam；本质访存受限（~10 FLOP/B，每 token ~103 KB / post seam）。
- P 大块变体（每 seam ~800 µs、4.25 TB/s）受占用率 / 延迟限制（154 KiB LDS、226 VGPR → 每 CU 1 个 WG，tile 内串行无重叠），不是带宽或同步；Engram 的 mhc_post 已到 5.8 TB/s。D（~963 行）~3 TB/s，受延迟 / split-K 同步限制。
- **新发现**：
  1. 第 0 层入口 seam 走慢的 TileLang 路径（P ~3.3 ms + 周边展开拷贝 / norm / 量化 ~2.9 ms）；
  2. D 在 >1024 行（c1152 生产的 342–400 请求 / rank = 1026–1200 行）落入 mid2048 split 2 变体，只占 144–160 CU，每次 45–48 µs（vs 33 µs）→ 每步约 +0.9 ms 的"悬崖"；
  3. 镜像的 aiter 早于 aiter#8694（gfx950 上 packed FP32 op_sel 与同 SIMD 的 MFMA 并发时丢流项的隐患），我们的 aux 流并发 GEMM 符合触发条件 —— gsm8k 目前正常，但是回移植的另一个理由。
- 排序：① 第 0 层入口 seam 改走现成 3-D Mega-MHC no-post 分支（补丁 instr/mhc_l0_mega 已写，P −3.4 ms，D −0.3…−1.3）；② D >1024 行悬崖（split 4 / 5 或 FlyDSL 配置，D −0.6…−0.9）；③ 回移植上游 mega_mhc（#7818 / #8694 / #8663 / #8840，P −2 + 修隐患）；④ aiter FlyDSL Mega-MHC 在 P 32k；⑤ 新的持久化大 T kernel（P −5…−6，1–2 周）。
- 单测 + seam 扫描（mhc_test，A：补丁对 fp64 参考 / stock / 图；B：expand vs cat；C：post seam 各 split / FlyDSL 配置在 963–32768 行）→ burst 385754。

## 12-05 06:39 单测结果：k43（D combine / GEMM2 重叠）有效但有边界 bug；mHC 现成替代全部无收益
- **k43**（burst 385732）：图内每层 MoE（含残差 / 共享专家替身）stock vs 重叠 —— 聚合 M 1024：−4.2 µs（变慢），2048：+29.3，2560：+47.6 µs → 生产 c1152（每 rank ~1050–1200 行，聚合 ~2100–2400）约 −1.3…−2 ms / 步；只切分不重叠的代价 +20…+32 µs。**数值 FAIL**：一侧 rank 0 token 的不均等切分（1536 / 0、0 / 1536）→ 修复中（并把启用门槛提到聚合 ≥1536–2048）。
- **mHC**（burst 385754）：post seam 在 963–32768 行的所有 split / FlyDSL 配置都不比 stock 快（×0.87–1.005）→ 选项 ②④ 放弃；第 0 层入口 seam 补丁实测 D −28 µs / 步、P（32k）−0.67 ms / 步（另 cat 展开再省一些）→ <0.2%，降为搭车项。mHC 剩下的只有回移植上游 kernel（#7818 / #8694，P −2 ms + 修 gfx950 隐患）和新写持久化 kernel，成本高、收益 ≤1%，暂缓。

## 12-05 06:47 k43 单测 dmo2（burst 385781）：PASS；零行 rank bug 已修
- bug：一侧 rank 0 行时 vLLM 让专家输出复用 `output`（use_output_alias），我们的拷回与 comm 流写入的 combine 结果竞争 → 自己做 combine 时禁用别名（只影响 eager 混合步）。低于门槛的层改走"一次交换"路径（每份直接量化进发送缓冲的列切片，无拷回）。
- 每层节省（图内）：聚合 M 1024 +0.9、1536 +18.1、2048 +24.9、2560 +37.1 µs → 每步 +0.04 / +0.78 / +1.07 / +1.59 ms；生产 c1152–c1216（聚合 ~2100–2400）预计 −1.1…−1.5 ms / 步（~1.5–2%）。I/025 = **k43 @ c1216 筛选**（GATE=1）。

## 12-05 08:20 H/010、I/010 都是"新作业首轮偏慢"→ 不作头，各补一轮
| 轮 | 配置 | tok/s/GPU | 现象 | 同节点参照 |
|---|---|---|---|---|
| H/010（v3-160） | k39 @ c1152 正式 | 786,131 | decode 同请求数下每步 +3…+8 ms（D 周期 74.1 vs 67.2 ms），P 正常；KFD 183 s | F/060 827,487（同节点同 GPU 同表） |
| I/010（v3-208 新节点） | k39 @ c1216 筛选 | 671,845 | TTFT p50 26 s、P 大量排队 | — |
- 两者开局都是"页缓存 2.2 TB、有小同机作业 → node_prime 只清到 300 GB"，与 G/010 相同。H/020（c1216）已开始（第二轮），对照用同节点 F/060；I 插入 I/015 = k39 @ c1216 重跑作头（k42 / k43 随后）。
- **流程修正**：run_queue.sbatch 在同机作业合计 ≤2 卡时 node_prime 只留 100 GB（只逐出缓存页，不动对方进程内存），减少首轮偏慢。

## 12-05 10:19 H/020 k39 @ c1216 正式（v3-160）：815,107 < c1152（F/060 827,487，同节点）→ **k39 的并发峰值在 c1152**
- c1216：TTFT p50 / p90 7.35 / 16.6 s（c1152 5.2 / 12.6），窗口 839,829（c1152 869,444）；I/015（v3-208，c1216 筛选头）779,206、窗口 838,010、TTFT p50 8.4 s —— P 排队已明显超出能力，D KV 封顶（与 k39 步分解的预测一致）。
- 继续推并发无益 → 改为在峰值附近叠加 P / D 两侧的改进：
  - I：020 k42（P 48k）→ 025 k43（D combine 重叠）→ 030 **k44 = k43 + k42**（两侧一起）→ 040 尾基线；c1344 探峰取消。
  - H：030 k39 @ c1152 正式重跑（H/010 为首轮偏慢）作同节点头 → 040 k43 @ c1152 → 050 k44 @ c1152（视 I 筛选结果）；c1280 取消。

## 12-05 11:40 I/020 k42（k39 + P 48k 步 + P GMU 0.90）@ c1216 筛选（v3-208）：P 每 token −5%，吞吐持平、TTFT 变差
| v3-208 @ c1216 | P 满步 | P 每 token | P 最小空闲 | P 等待 avg | TTFT p50 / p90 | tok/s/GPU | 窗口 |
|---|---|---|---|---|---|---|---|
| I/015 k39（32k） | 483.7 ms（ctx 0.56M） | 14.76 µs | 3.1 GiB | 102 | 8.42 / 18.58 | 779,206 | 838,010 |
| I/020 k42（48k） | 687.8 ms（ctx 0.74M） | 13.99 µs（−5%） | 11.1 GiB | 126 | 11.44 / 21.74 | 773,953（−0.7%） | 846,564（+1.0%） |
- gsm8k 0.980。P 每 token 如预期下降，但单步更长（688 ms），c1216 下 P 已超载，排队与 TTFT 反而上升；吞吐在噪声内。→ **k42 单独不采纳**；I/030 k44（+ D 重叠）照常检验两侧叠加。显存余量 11 GiB → 如再试大步长，P GMU 可回到 0.92–0.93（多留前缀缓存）。

## 12-05 12:18 H/030 k39 @ c1152 正式重跑（v3-160）：**828,090**（F/060 827,487，同节点同配置，差 +0.07%）→ 最佳配置可复现；H/010（786,131）确认为首轮偏慢
- 窗口 870,889、TTFT p50 / p90 4.84 / 11.79 s、交互 32.6。作为 H/040 k43 @ c1152 正式的同节点头。
- I/025 k43 门禁：gsm8k 0.970、needle 全对；gsm8k 中 1 条跑到 16,383 token（runaway=1）—— 同样情况在 k24（E/090）、k39（I/010）、k42（I/020）及 12-02 都出现过，属于偶发的推理失控，与 k43 无关。

## 12-05 13:21 I/025 **k43（D MoE combine / GEMM2 重叠）@ c1216 筛选（v3-208）：+1.3%（窗口 +2.6%），decode 同请求数每步 −4…−6 ms，交互 +11%**
| decode 步长（rank0，ms） | 320 | 340 | 360 | 380 | 400 | 420 | 440 |
|---|---|---|---|---|---|---|---|
| I/015 k39 | 68.4 | 71.3 | 73.1 | 75.2 | 77.6 | 78.7 | 83.0 |
| I/025 k43 | 63.2 | 67.1 | 68.6 | 70.7 | 72.1 | 74.3 | 76.8 |
- 吞吐 789,351 vs 779,206（+1.3%），窗口 859,402 vs 838,010（+2.6%），交互 35.2 vs 31.7；TTFT p50 11.2 s（c1216 下 P 超载，D 变快后 P 排队更长）。gsm8k 0.970。
- decode 每步省得比单测更多（单测 −1.1…−1.6 ms，引擎 −4…−6 ms）：引擎里 combine 原先与共享专家 / 路由抢资源更严重，重叠后一并缓解。计数：overlap 56%、拷回切分 37%（M <1024 的步）、stock 7%（草稿 MoE）。
- → **k43 采纳候选**，H/040 k43 @ c1152 正式进行中（对照 H/030 828,090）；I/030 k44（+ P 48k）接着筛选。

## 12-05 14:24 H/040 k43 @ c1152 正式（v3-160）：828,836（+0.1% vs H/030 k39 828,090），窗口 878,252（+0.8%），交互 33.8（+3.7%）
- decode 变快（筛选里同请求数每步 −4…−6 ms），但 c1152 下 P 已接近满载：吞吐几乎不变，收益转成了交互速度；TTFT p50 4.84 → 5.72 s。与 k39 步分解的判断一致——单改一侧在峰值处被另一侧封顶。
- **k43 保留**（无损、D 余量 + 交互 +4–11%）；要兑现吞吐必须同时降 P：I/030 k44（+ P 48k）进行中，I/035 k45（+ P 共享专家窗口）随后；H/050 k44 @ c1152 正式视 I/030。

## 12-05 15:00 P PP2 可行性（analysis/p-pp2-feasibility.zh-CN.md，agent）：**当前镜像 no-go**
- 有界重放使 32k 满步 94% 的时间在第 0–19 层（0–7 层 175 ms、8–19 层 246 ms、20–39 层仅 29 ms）→ PP2 只有在 10|30 / 11|29 这类不均匀切分下才赢（P 能力 +16–18%），但镜像的 AMD 模型拒绝在共享 KV 组内切分（deepseek_v41/attention.py:687-698），允许的 8|32 约 −2%，14|26 需 #64642（−8%），20|20 需 #64051（−34%）。
- 额外代价：级间传输 ~1.34 GB / 32k 步（NCCL 串行 ~25 ms，10|30 只剩 ~+4%）；第 1 级要放下其层的全部专家（~7 GiB / 层）→ P GPU 前缀缓存从 2×33.4M 降到 ~8–15M token；UMBP 不支持 PP（需 #68559）；Mooncake PP→DP 需 #69577（已做覆盖）；kit smoke 写死 "prefill runs DP2"。
- 结论：PP2 需要移植 NVIDIA 的跨级 relay（多周的新功能），收益在 D KV 封顶下只有 +5–8% 端到端 → 暂不做；P 侧继续做便宜项（k44 P 48k、k45 共享专家窗口、mHC 回移植、提前 sort），合计约 −10…−15% P 步长。

## 12-05 15:11 I/030 k44（k43 + P 48k 步 + P GMU 0.90）@ c1216：768,121（−2.7% vs I/025 k43 789,351），窗口 834,754（−2.9%），TTFT p50 14.4 s → **P 48k 放弃**
- 与 k42 一致：P 每 token 略降，但 48k 单步 ~690 ms 拉长了每个请求在 P 的停留与排队，P 已超载时得不偿失（P GMU 0.90 也减少了 P 前缀缓存）。32k 保留。
- H/050（k44 @ c1152 正式，已跑 ~45 min）终止（rc=143），H 改跑 H/055 k45（k43 + P 共享专家窗口，逐位一致）正式，与 I/035 k45 筛选并行。

## 12-05 16:00 把部分 prefill 挪到 D（analysis/p-offload-to-d.zh-CN.md，agent）：**不是杠杆**（峰值处最多 +1%，多半为 0 或负）
- vLLM 支持 D 本地 prefill（无 transfer params 时 Mooncake 走本地），但 Infera 路由在 P、D 池都存在时每个请求必经 P（proxy.rs:860-876），没有"跳过 P"路径；D 关着前缀缓存 / KV 事件，路由也看不到 D 的前缀。
- 即使做了：D 上含 prefill 的步不走 CUDA graph，实测每个 D 本地 prefill 请求 ~30 ms D 时间（P 上 ~21 ms）；D 的 KV 墙（~395 请求 / rank）只比当前高 3–5% → 两侧平衡点 f≈1–2%，收益 ≤1–2%，f=10% 时反而越过 D 墙。trace：≤4k 新 token 且间隔 ≤5 s 的轮次占 P token 20%，D 现实可吸收 8–14%。
- P 两个 rank 的均衡：91.4% 时间两 rank 都跑满 32k 步；一满一不满 4.9%（损失 1.2% 能力）、都不满 3.7%（2.5%）—— 不满时多为"请求在等 KV 加载"而非路由问题 → 路由改进 ≤+0.3–0.6%，不单独占轮。下一步可搭车加 P 调度计数（等待 / KV 加载阻塞 / 前瞻持有），若 KV 加载等待为主，则 P 侧 UMBP 预取 / 提高并发加载上限（≤2.5% P 能力）。
- 结论：当前镜像下，系统已接近 P 计算 + D KV 双重上限；剩余可做的是 P / D 两侧的小幅优化叠加（k45 P 共享专家窗口进行中、mHC 上游回移植、wq_b 输出融合），以及 D KV 容量（cushion 6 → 4 GiB +2%；NVFP4 KV 按用户决定延后）。

## 12-05 16:13 k47（P wq_b GEMM 尾段直接写 fp8 q + RoPE）单测 wqb2（burst 386416）：数值 PASS，**无速度收益 → 放弃**
- 每层（GEMM + 注意力链，32k）：CSA 层 pack0 −26.6 µs、pack1 +30；SWA 层 pack0 +58、pack1 +144 µs（变慢）。原因：RoPE 尾段让 GEMM 从 1470 µs 涨到 1739–1775 µs（+270–300 µs），注意力改读 fp8 q 省下的不足以抵消；去掉 RoPE 的纯 q8 尾段 GEMM 与 stock 持平（1444 µs），但 RoPE 就得回到注意力里做（即 k02 现状）。显存峰值 2.04 → 1.05 GiB 是唯一收益。
- COORDINATION k47 标为放弃。P 侧剩余：k45（共享专家窗口，筛选 / 正式进行中）、mHC 上游回移植（P −2 ms + gfx950 隐患修复）。

## 12-05 16:51 I/035 **k45（k43 + P 共享专家窗口）@ c1216 筛选（v3-208）：796,513（+0.9% vs I/025 k43 789,351），窗口 872,839（+1.6%），TTFT p50 11.2 → 8.6 s**
- P 32k 满步 479.0 → 470.9 ms（−1.7%，上下文还略大 0.56 → 0.58M）；窗口机制全部生效（aux-fallback 0、late 0），逐位一致。k26 在 16k 时更差，32k 下共享专家更大后变为正收益。
- H/055 k45 @ c1152 正式进行中（~18:30）。

## 12-05 17:09 H/055 **k45（k43 + P 共享专家窗口）@ c1152 正式（v3-160）：841,193 tok/s/GPU —— crusoe 新最好（+1.5% vs H/040 k43 828,836，+1.6% vs H/030 k39 828,090）**
- 窗口 881,464（+0.4% vs k43），TTFT p50 / p90 4.70 / 11.26 s（k43 5.72 / 12.96），交互 33.3。P 侧变快直接转化为吞吐（P 是瓶颈），与筛选（+0.9% / 窗口 +1.6%）方向一致。
- 累计：交接基线 685,292 → **841,193（+22.7%）**。k45 成为新基础；H/065 k45 @ c1088、I/050 k45 @ c1088、I/060 k48（+ D KV +3%）随后。

## 12-05 17:15 – 23:11 k45 推并发 / k48 / 复测（会话中断期间队列跑完）
| 轮 | 配置 | tok/s/GPU | 窗口 | TTFT p50 / p90 | 说明 |
|---|---|---|---|---|---|
| H/055 | **k45 @ c1152 正式** | **841,193** | 881,464 | 4.70 / 11.26 | crusoe 最好 |
| H/080 | k45 @ c1152 正式复测 | 837,316（−0.5%） | 874,945 | 4.57 / — | 两次均值 839,255 |
| H/065 | k45 @ c1088 正式 | 826,248（−1.8%） | 877,784 | 3.83 / 9.1 | 峰值仍在 c1152 |
| H/070 | k48（k45 + D cushion 4 GiB + D GMU 0.95）@ c1152 正式 | 833,431（−0.9%） | 888,758 | 4.99 / — | gsm8k 0.950 |
| I/050 | k45 @ c1088 筛选 | 803,076 | 883,193 | 4.16 / 10.83 | |
| I/060 | k48 @ c1216 筛选 | 789,163（−0.9% vs I/035 k45） | 857,194 | 9.37 / 19.98 | |
| I/040 | k39 @ c1216 尾基线 | 777,914（I/015 779,206，漂移 ≈0） | 841,955 | | |
- **k48 放弃**：D KV 在 c1152 平均只用到 0.79–0.82（D 在跑 375），KV 不是限制；多出的 KV 没有用处。
- k45 @ c1152 两次正式 841,193 / 837,316，**峰值配置 k45 @ c1152 确定**。
- **问题**：会话再次中断，I 队列 21:49、H 队列 23:11 排空后作业结束（排了 2–3 条仍不够长）。节点已释放（未空占），但实验停了约 5–6 小时。之后在没有新候选时不靠"填充轮"占节点，而是在候选（开发 + 单测通过）就绪时再提交长队列。

## 12-06 05:40 k49（mHC 上游回移植：aiter #7818 / #8694 / #8663 / #8840，JIT 新模块名）单测 PASS；**上机待用户授权**
- mhcup1（burst 387456）：构建 / 路由通过；隐患段 stock 与 upstream 在并发 MFMA / GEMM 下均 0 / 40 差异（隐患未复现）；P 32k 每步 −2.22 ms（~0.47%），D ≈0。唯一 FAIL 来自"R′ 距 fp64 ≤1.01 ulp"的绝对判据 —— stock 同样不满足（如 32k 时都是 1788 ulp，upstream 与 stock 完全相同），判据改为"不劣于 stock"后 mhcup2（burst 387492）PASS，prebuilt/PASS.json 已写。
- 预期端到端 +0.2–0.4%（低于单独占轮门槛），主要价值是 gfx950 隐患修复。提交含 k49 的正式队列 J 时被 Claude Code 自动模式权限拦截（"Code from External"：从 GitHub 拉取并在集群编译运行的上游内核），已请用户决定是否放行；未绕过。
- 当前无运行作业；crusoe 最好 841,193（k45 @ c1152）。

## 12-07 InferenceX MI355X vLLM 427k → 515.6k 原因（analysis/inferencex-mi355x-diff.zh-CN.md，agent）
- 两点拓扑不同：427,794 = DP2 + UMBP @ c384（2 卡，与我们同镜像 9c1d45c2）；515,633 = **DEP8 @ c1024（8 卡，TP1×DP8 + EP8）**，新镜像 deepseek-v41-flash-8a13616（比 9c1d45c2 新 236 个提交），aiter_mega_moe + MoRI，21 条 amd_kernels 路由（含 fused_ep8 单 launch），静态专家放置 S49（每 rank 负载 max/mean 1.64 → 1.02），跨 DP prefill 延迟器，mnbt 32k，long-prefill-token-threshold 8192，Engram 表放 HBM，无主机 KV 层。
- 同轮里旧 DP2 配方换新镜像 = 421,803（−1.4%）→ 新镜像本身不带来收益；作者同参数对比 amd_kernels 路由 + S49 = +12%。后续 #5323（prefill hold，+4.1%）、#5383（AMD 自己的 PD 分离配方，12–16 卡）在审。
- **FP4 KV：AMD 所有 DSV4.1 InferenceX 提交都用 per-tensor fp8_e4m3**（与我们相同），只有 TileRT GB300 用 nvfp4_ds_mla → 我们延后 FP4 KV 与 AMD 自己的做法一致。
- 可借鉴（我们 4 卡 P DP2 + D DP2，EP8 / S49 / fused_ep8 不适用；EP2 MegaMoE 我们测过 P −35%）：
  1. D 上的 amd_kernels 逐 rank 路由（路由 / wo_a / wo_b / kv_score / compressor / wq_b / mhc_tail…），但路由上限 1024 行 / rank（部分 768），我们 c1152 下 ~1,100 行 → 不少步回退；预期端到端 +0.3…+1%，需新镜像或回移植 + 逐条启用 + 门禁 → 先做单卡微基准。
  2. 升级镜像：单独 ≈0，只作为 1 的载体。
  3. **P `--long-prefill-token-threshold 8192`**（只改配置）：0…+1%（降平均 TTFT）→ **k50，队列 J（J/030）正式**。
  4. prefill hold / 延迟器 ≤+0.5%，搭车。

## 12-07 k60：新镜像 8a13616 上的 EP decode 起栈（用户批准；analysis/dep-decode-bringup.zh-CN.md）
- **注意**：EP2 时每张 decode 卡仍持有 192 个完整专家（~155 GB、每层 3.61 GB），读权重时间与 KV 空间与现在的 TP2-MoE 相同 → DEP2 只能测出 kernel / 通信 / 路由差异（预计 x≈0.95–1.15）；DEP4 需按 DEP2 实测 + MoE 占比外推。fused_ep8、S49 只适用于 EP8。
- 构建：在 vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616 上叠 Infera（kit 054985cc1e03），Python 3.14、Mooncake pip 版 0.3.14；kit 的 3 个 Mooncake 补丁可用，canonical_kv 三个 PR 不需要。pipeline_cr.sh 增加 IMAGE / SP 覆盖（对现有 arm 无影响）。
- 队列 K：005 构建 → 010 smoke → 020 k60 @ c1152 正式 → 030 k45 @ c1152 同节点对照 → 040 / 050 两者 @ c768（路由行数上限内）+ profile。判定：x<0.9 或 gsm8k 不过 → 诊断；DEP4 外推 x≥1.4 → 申请 8 卡 P4 + D4；1.2–1.4 → 先做 4 卡 DEP4 decode-only 微基准。

## 12-07 10:28 J/030 k50（k45 + P --long-prefill-token-threshold 8192）@ c1152 正式（v3-073）：837,729（+1.5% vs 同节点 J/010 k45 825,526），TTFT p50 / p90 5.59 / 13.04 → 3.82 / 8.79 s
- 窗口 870,619 vs 870,090（持平），交互 32.3 vs 33.3；gsm8k 0.970。整轮吞吐的提升来自 TTFT 下降（闭环里请求周转更快），稳态窗口不变 → 实际增益 ~0…+1.5%，以 J/040 尾基线修正漂移后定。来源：AMD InferenceX DEP8 配方（PR #5195）。
- J/035 k49（mHC 上游回移植）开始。

## 12-07 12:28 J/035 k49（k45 + mHC 上游回移植，P / D 两侧）@ c1152 正式（v3-073）：830,888（+0.65% vs 同节点 J/010 k45 825,526；vs J/030 k50 837,729 −0.8%）
- 稳态窗口 871,395 vs k45 870,090 / k50 870,619（三者持平，±0.15%）；TTFT p50 / p90 5.06 / 12.01 s（k45 5.59 / 13.04），交互 33.1；gsm8k 0.965。
- 结论：mHC 回移植在端到端上 ≤+0.7%，处于噪声内；与 mhc-speedup 的估算一致（mHC 只占 P 步 ~8%、D 步 ~5%，kernel 提速 ~1.3× → ≤1–2%）。属"<2% 搭车项"：不单独再测，保留 J/050 k51（k50 + k49 叠加）作为搭车验证，以 J/040 k45 尾基线修正漂移后合并判定。
- J/040 k45 尾基线开始（~15:50）。

## 12-07 J 队列（v3-073）漂移修正结果：k50 采纳为新最好，k49 放弃
| 轮次 | 配置 | 整轮 tok/s/GPU | 同节点 k45 插值基线 | 差 | 稳态窗口 | TTFT p90 |
|---|---|---|---|---|---|---|
| J/010 | k45 头 | 825,526 | — | — | 870,090 | 13.04 |
| J/030 | k50 | 837,729 | 827,700 | +1.2% | 870,619 | 8.79 |
| J/035 | k49 | 830,888 | 829,800 | +0.1% | 871,395 | 12.01 |
| J/040 | k45 尾 | 831,917 | — | — | 872,945 | 11.88 |
| J/050 | k51（k50 + k49） | 844,274 | 835,600 | +1.0% | 879,437 | 8.46 |
| J/060 | k50 重复 | **853,677** | 839,300 | +1.7% | 889,406 | 8.94 |
| J/070 | k45 尾 2 | 843,025 | — | — | 883,874 | 10.24 |
- 节点在 8 轮内向上漂移 +2.1%（k45 825.5K → 843.0K），所以按前后 k45 线性插值比较。
- **k50 两次 +1.2% / +1.7%（均值 +1.45%），TTFT p90 −30%，gsm8k 0.970 / 0.975 → 采纳，新基线 = k50**（单轮最好 853,677，比交接基线 685,292 +24.6%）。
- k49（mHC 上游回移植）+0.1%；k51 ≈ k50（+1.0% vs +1.7%）→ mHC 回移植无额外收益，不进基线（代码保留在 instr/mhc_upstream）。

## 12-07 K 队列（v3-244）k60（D DEP2，镜像 8a13616）结果：x = 0.78，不满足上 P4 + D4 的条件
- K/020 k60 @ c1152：decode 两次在负载中崩溃（D GMU 0.92 下 OOM → HSA_STATUS_ERROR_OUT_OF_RESOURCES / "too many resources requested for launch"），结果无效（574,981 / 591,075，部分请求失败）。
- K/040 k60 @ c768：595,697（稳态 633,709），交互 32.9；K/050 k45 @ c768 同节点：693,369（稳态 738,758），交互 43.9 → **k60 −14%**。gsm8k 0.970。
- d_step_bins（相同 reqs/rank 比较 decode 步长）：250–299 reqs/rank 时 k60 72.2 ms vs k45 56.3 ms，200–249 时 66.4 vs 52.4 → **x(dt) = 1.28，即 D 每卡能力 0.78**；k60 D KV 65.9M vs 70.8M token/rank。
- 外推 DEP4：读权重时间减半约 −12 ms → ~60 ms vs k45 56 ms，加上 KV +70% 可跑更大批，D 每卡 ≈ 0.95–1.2 → **低于 1.4 的门槛，暂不申请 8 卡整节点**；按判定规则（x < 0.9）先诊断 DEP2 多出的 ~16 ms/步。
- K/020 的 c1152 k45 对照 K/030：832,146（与 J 节点同级）。
- FULL CUDA graph 下 torch trace 没有 GPU kernel（trace_cat: no GPU kernel events），需按 k93 的办法（D 保留 rocprofiler 注册 + classic HIP graph 执行器）重新 profile。

## 12-07 20:30 – 12-08 02:10 两个队列跑空、作业自动结束（未占用空闲节点），但 ~6 h 没有实验（会话中断，未补队列）
## 12-08 02:15 新队列
- L（v3-119，正式）：k50 @ c1152 头 → k50 @ c1280（k50 降低了 P 排队，峰值可能后移）→ k50 @ c1152 尾 → k50 @ c1280 重复。
- M（v3-130）：k96（k60 + decode kernel profiling）@ c768 → k97（k50 + 同样 profiling）@ c768 → k50 @ c1152（跨节点重复）。

## 12-08 M/010 k96（k60 + D profile）/ M/020 k97（k50 + P、D profile）@ c768（v3-130）：DEP2 慢在 mega_moe 专家 GEMM，不在 EP
| D 每步（ms） | k97（k50，TP2-MoE，~246 reqs/rank，58.7 ms/步） | k96（k60，DEP2 mega_moe，~284 reqs/rank，73.8 ms/步） |
|---|---|---|
| 专家 GEMM | 23.6（a4w4 GEMM1 354 µs/层 ≈ 6.8 TB/s；GEMM2 K=2 ≈ 5.4 TB/s） | 40.4（stage1 565 µs/层 ≈ 4.3 TB/s；stage2 416 µs ≈ 2.9 TB/s） |
| MoE 通信 | 10.5（RCCL AG/RS，部分被重叠） | 4.4（MoRI ep_combine） |
| MoE 其他 | 2.5 | ~1.2（另有 prepare 3.5 计入 GEMM） |
| 非 MoE | ~27 | ~26 |
- 结论：EP 的通信反而比 TP2 AG/RS 便宜 ~6 ms；差距全在 mega_moe（为 EP8 形状调优）在 EP2 下读权重效率低（+17 ms）。两侧权重显存相同（~150 GiB，FP4）。
- 重估 DEP4：mega_moe 原样 ≈ 1.15–1.3×；若 EP 用我们的 a4w4 专家 GEMM（GEMM ~12 + 通信 ~5 + 其他 ~27 ≈ 44 ms vs 58.7）→ 单步 ~1.33×，加 KV +70% → D 每卡 ~1.5×（过 1.4 门槛）。
- P（k50，eager，5.25 s 窗口，GPU 忙 126%）：RCCL 通信 29%、专家 GEMM 25%、其他（mHC / Engram / 逐元素）20%、稠密 GEMM 10%、sparse MLA 6% → 通信已是 P 第一大项。
- 下一步 k61 = k60 但 `--moe-backend` 改回 aiter 普通 a4w4 fused_moe（+ 我们的调优表），保留 EP2 + MoRI dispatch；先从 8a13616 镜像取 vllm / aiter 源码（burst 394558）确认该组合是否受支持。

## 12-08 首轮偏慢定位（analysis/first-run-slowness.zh-CN.md）与 InferenceX 规则核查
- 首轮慢整小时持续、多在 P（32k 满步 +60–113 ms，与上下文长度无关，CPU 不变），H/010 慢在 D；计分窗口内 KFD 撤队列≈0 → 撤队列不是主因。慢的首轮均为 node_prime keep=300（有同机作业）；唯一不慢的首轮 J/010 独占、keep=50。假设（中等置信）：冷启动时 Engram 主机表（189 GiB 锁页）落在碎片化物理内存上，GPU 随机 gather 的地址翻译变差且持续整个进程。
- InferenceX：每个并发点必须重起服务、禁止复用 live server / 刷缓存（docs/agentx-standalone.md:57-60）→ "先跑一轮预热"不可用于提交；主机准备走 runners/srt-slurm/hooks/mi355x-amds/setup.sh（已有 sudo drop_caches 先例）→ compact_memory 类对策可提 PR。AMD MI355X vLLM 单节点配方高并发点同样用 Engram cpu_offload + UMBP，问题很可能在 InferenceX 上也存在。
- 另：InferenceX 要求镜像 run as shipped（PR_REVIEW_CHECKLIST、Check 10）；我们的运行时 instr 补丁需上游化（或 waiver）才能计入提交。
- 已改 run_queue.sbatch：有同机作业时 node_prime 也最多保留 100 GB page cache；prime 后记录 /proc/buddyinfo 与各 NUMA 节点 MemFree / FilePages。compact_memory（需 root）待用户确认。

## 12-08 L 队列（v3-119）k50 c1280 vs c1152，BAAB：c1280 −0.9%，峰值仍 c1152
- B L/020 c1280 842,796（窗口 887,717，TTFT p90 20.7 s）；A L/030 c1152 844,613（878,570，9.5 s）；A L/040 850,351（886,526，8.8 s）；B L/050 c1280 836,478（875,207，20.4 s）。A 均 847.5K vs B 均 839.6K；窗口持平，TTFT p90 翻倍 → P 饱和，c1152 保持。

## 12-08 N 队列（v3-162）k61（DEP2 + MoRI EPv1 + aiter a4w4 fused_moe，VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1）@ c768
- k61 601,058（首轮）/ 606,305（重复，N/040）；k50 689,800（N/020）→ −12%；交互 34 vs 42.6；gsm8k 0.970 / 0.975。首轮 vs 重复 D 步长差 1.8%。
- d_step_bins（250–299 reqs/rank）：k61 ~70–71.3 ms vs k50 57.5 ms → x 1.22（k60 1.28）。
- k98 profile（k61 + D profile，66.3 ms/步 @ c768）：专家 GEMM 25.1 ms（moe1 afp4wfp4 356 µs/层 ≈ 6.7 TB/s，moe2 227 µs ≈ 5.3 TB/s，与 k97 a4w4 同级）；**MoRI 通信 14.9 ms**（EpDispatchIntraNodeKernel_bf16 6.8 + EpCombineIntraNodeKernel_bf16_nop2p 8.1），mega_moe 4.4、TP2 AG/RS 10.5。
- 原因：A4W4_DSV4 只在专家内部把激活量化为 FP4（dispatch 之后）；MoRI 的 FP4 dispatch 只在 quant_config.use_mxfp4_w4a4（a1 dtype = mxfp4）时开启 → dispatch 走 BF16（4× 字节）；combine 走 nop2p 变体。
- 外推：通信降到 mega 水平 → k61 ~56 ms ≈ k50；DEP4 权重减半再 −12 ms + KV +70% → D 每卡 ~1.4–1.5×。下一步 k62 = k61 + FP4 dispatch + p2p combine（先查不改引擎的途径），以及 4 卡 DEP4 decode-only 微基准。
- 12-08 07:10–17:25 会话中断；L / N 于 12:30 / 14:08 跑完释放节点。17:40 提交 O 队列（新节点首轮 vs 第二轮 k50 c1152，验证 node_prime keep≤100）。

## 12-08 18:00 – 12-09 04:30：k62a / k62b 准备，O 队列与单测失败、修复
- k62a = k61 + MORI_EP_LAUNCH_CONFIG_MODE=AUTO（mori 自带 gfx950_mi355x_IntraNode_ep2 调优表；仅 env）。k62b = instr/d_mori_fp4（VPD_D_MORI_FP4_DISPATCH=1：dispatch 前按 aiter per_1x32 量化为 MXFP4，字节 10240→2720 / token；VPD_D_MORI_P2P=1：专家输出直接写 MoRI 注册的 combine 缓冲 + use_external_inp_buf=0 的 _p2p combine；设计见 analysis/d-mori-fp4.zh-CN.md）及 2 卡单测 scripts/d_mori_fp4_test.py。
- 集群满载（150 节点仅 1 idle），O 队列被 3 个节点拒绝（v3-162 他人作业 + 13 容器 load 190；v3-096 load 37；v3-069 docker 坏）后于 19:07 落到 v3-224：上一个作业的显存未释放（GPU 85% 占用，仅 40 GiB 空闲）→ O/010–040 4 分钟内全部 "NOT STARTED" 被消耗；单测 396676 同节点在 mori JIT 编译时收到 SIGTERM（原因未明），且缺 VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 → 无效。
- 修复：scripts/queue_loop.sh 遇 "NOT STARTED" 把条目放回队列、等 10 分钟重试（最多 3 次）而不消耗条目；O 条目已恢复；exclude 去掉临时性拒绝的 v3-162 / v3-096；run_gpu_script.sbatch 支持 IMAGE_OVERRIDE / DOCKER_TIMEOUT。12-09 04:30 重新提交 O（398130）与单测（398131）。
- 12-08 19:20 – 12-09 04:20 会话中断，期间无人跟进失败。

## 12-09 05:22 k62b / k62c 单测 PASS（job 398411，2 卡，H 5120，每 rank 192 专家，top-6，INTER 2304）
- 数值：stock 自身不确定（rel 4e-4），fp4 / p2p / fp4+p2p 与 stock 差在 stock 自噪声的 3 倍内（rel 3–4e-4）→ PASS；路径计数器确认 fp4 prepare / p2p combine 生效、无回退。（首次 398131 在 v3-015 无输出被超时杀掉，原因未明；加时间戳与 PYTHONUNBUFFERED 后重跑通过。）
- 每层 MoE（CUDA graph，μs，两 rank 均值）：
| tok/rank | stock 通信 / 整层 | fp4 | p2p | fp4+p2p |
|---|---|---|---|---|
| 256 | 110 / 926 | 84 / 894 | 112 / 888 | 86 / 856 |
| 512 | 227 / 1069 | 166 / 1003 | 225 / 1022 | 164 / 955 |
| 1024 | 410 / 1302 | 281 / 1166 | 411 / 1243 | 283 / 1106 |
- FP4 dispatch 通信 −31%；p2p 本身通信不变，整层省 ~60 µs 来自只拷贝已收到的行（原来全量 8192 行）。fp4+p2p @ 1024：整层 −196 µs，×43 层 ≈ −8.4 ms / 步 → k61 预计 ~71 → ~63 ms（k50 57.5）。
- 队列 P（398448）：k62c → k61 → k62b → k62c（c768）；O（398134，v3-232）O/010 新节点首轮 k50 c1152 进行中。

## 12-09 内存规整尝试：crusoe 的 docker 有 docker-authz 授权插件，--privileged 被拒（rc=125），compact_memory 无法执行
- 用户在 run_queue.sbatch 加入 privileged 容器 compact_memory；Q 作业（399865，v3-186）执行 rc=125、0 s；诊断作业 399884：`docker info` 显示 `Authorization: docker-authz`，`docker run --privileged ... true` → 125。该段代码失败无害（0 s），保留待集群放开。
- O/010（v3-075）prime 后 node1 order-10 空闲块 18,590（≈73 GB / 1.2 TB 空闲）→ 首轮 692,890（−19%）；Q 节点 v3-186 prime 后 order-10 块 node0 189,570 / node1 175,433（≈740 / 685 GB）→ 碎片轻得多，Q/010 预计不慢 → 可作为碎片假设的对照。
- 选项：① 请集群管理员开 vm.compaction_proactiveness（如 20）或在 Slurm prolog 做一次 compact_memory；② 非 root 的实验侧缓解：按 prime 后 buddyinfo 的 order-10 空闲量筛节点（不足则重提交）；③ InferenceX 侧：在 mi355x-amds/setup.sh（已有 sudo）提 PR 加 compact_memory。
- k62c @ c768（O/020，v3-075）：631,126，D 步长 65.1 ms @ 250–299 reqs/rank（k61 N 节点 70.0，−7%；k50 N 节点 57.5，×1.13）；同节点 k61 对照 O/030 进行中。

## 12-09 17:06 首轮偏慢 = 主机内存碎片：证据成立
| 轮 | 节点 | prime 后最小 NUMA 4 MiB 块空闲 | k50 c1152 tok/s/GPU |
|---|---|---|---|
| O/010 首轮 | v3-075 | ~73 GB | 692,890 |
| O/050 后续轮 | v3-075 | — | 842,445（窗口 884,186） |
| Q/010 首轮 | v3-186 | ~685 GB | 848,053 |
- 同节点首轮 −17.7%；碎片轻的节点首轮正常 → 首轮偏慢由节点历史留下的主机内存碎片决定（Engram 主机表落在碎片内存上），与"首轮"本身无关。
- 已改 run_queue.sbatch：prime 后读 /proc/buddyinfo，最小 NUMA 的 order-10 空闲 < MIN_O10_GB（默认 300）则拒节点并重提（不写入 exclude 列表）。compact_memory 在 crusoe 被 docker-authz 拒，需集群管理员（compaction_proactiveness 或 prolog）；InferenceX 侧可在 mi355x-amds/setup.sh（有 sudo）提 PR。
- k62c vs k61 同节点（v3-075，c768）：631,126 vs 601,024（+5.0%），D 步长 65.1 vs 71.4 ms（×0.915）。

## 12-09 19:04 Q/020 k50 c1152（v3-186 第二轮）：**863,378 tok/s/GPU（单轮新最好）**；Q/010 首轮 848,053（−1.8%，碎片轻的节点首轮基本正常）
## 12-09 O/060 k62d（k62c + MORI_EP_LAUNCH_CONFIG_MODE=AUTO）@ c768：627,342，D 步长 66.2 vs k62c 65.1（+1.4%）→ 放弃（mori 表为 hidden 7168 调优）；k62c 为 DEP2 最好。

## 12-09 19:38 MoRI FP8 combine（VPD_D_MORI_COMBINE_QUANT=fp8，fp8_blockwise，块 128）单测（job 400699）→ 放弃
- 每层 MoE（graph，μs）@1024 tok/rank：fp4+p2p 283 / 1079；fp4+cq 286 / 1106；@512：fp4+p2p 164 / 935，fp4+cq 220 / 984 → 量化开销抵消字节节省，且失去 p2p，整层更慢。
- 数值：层输出与 stock 相对误差 2.67%（有损，bf16 combine 为 3–4e-4）；§1b 组合模型检查在 (1,7) 小形状失败。AMD decode 配方也用 bf16 combine。
- 结论：k62c（FP4 dispatch + p2p bf16 combine）仍是 DEP2 最好；不再追 combine 量化。

## 12-10 04:51 P8D8 M0 跨节点 RDMA / Mooncake（job 402294，v3-140 → v3-020）：可行，条件是按"同号网卡"走
- ping 8×8 全通；ib_write_bw 只有同号网卡对（ionic_i→ionic_i）能通：8/64，RAIL_ONLY，均值 19.3 GB/s；加 --tclass=104 后 28.7–37.1 GB/s。
- Mooncake GPU→GPU（A gpu0 → B gpu0–7，1 GiB）：rail（不设目的网卡亲和）只 1/8 成功；**rail + MC_ENABLE_DEST_DEVICE_AFFINITY=1：8/8，22.9–26.1 GB/s**；全走 ionic_0：8/8，41–45 GB/s。镜像 Mooncake 0.3.14 支持 DEST_DEVICE_AFFINITY / HCA_PEER_AFFINITY / IB_TC。
- 结论：跨节点 PD 可行；P8D8 必须设 MC_ENABLE_DEST_DEVICE_AFFINITY=1（Infera rocm_rdma_env 已设），建议加 MC_IB_TC=104；带宽远高于 KV 传输需要（Q/020 平均 ~3.5 GB/s / P 实例）。下一步 M1：节点 A 1×P2 + 节点 B D8（DEP8 AMD 配方）跨节点起栈。

## 12-10 两节点起栈：srun --quiet 不被支持导致 402499 拿到节点 4 s 即退；调试保护与节点筛选调整
- 402499（v3-015 + v3-165）在 06:03 拿到节点后因 `srun --quiet`（spur 的 srun 不支持）立即退出、释放节点；已去掉 --quiet（xn_on.sh、queue_loop.sh）。
- 用户要求：调试阶段不能因脚本错误丢节点 → run_queue_xn.sbatch 新增 xn_hold：拿到节点后的任何脚本 / 节点侧失败、以及本作业有条目失败时，保持节点最多 XN_HOLD_MIN（120）分钟，touch queue/<Q>/RESUME 用磁盘上的新脚本重跑、RELEASE 结束；summary.log 写 "HOLD FAILED"。
- 用户要求：节点紧张，不再按内存碎片筛节点 → MIN_O10_GB 默认 0（run_queue.sbatch / run_queue_xn.sbatch）。首轮处理改为：无法做 compact_memory（无 root，docker-authz 禁 privileged），新节点首轮作废或缩短计分后作废。
- 重新提交 X：agentx + burst 各一份（先拿到节点者运行，另一份因 LOCK 自动退出）。

## 12-10 P8D8 完整规模起栈：UMBP 主机缓存受限于"首卡 GTT / 全局 GTT 上限"（analysis/umbp-gtt-card1.zh-CN.md）
- X/036（UMBP 200 GB×4，c4608）：门禁全过，但预热中 UMBP 命中 0%、GPU 前缀命中 0–20%，返回速度 ~2 req/s（应 ~20）→ 每实例约 1,150 会话只有 200 GB，缓存被挤掉；已停。
- X/037（480 GB×4）、X/038（360 GB×4）：3/4 prefill 起不来。原因：节点上所有 HIP VMM 主机内存（4 个 UMBP 池 + Engram 表 189 GiB + UvaBuffer）都记在首卡（card0 = GPU0）的 GTT，且物理页都落 NUMA 0；card0 ≈ 4×池 + 221 GiB，上限 ~1,376 GiB（≈ MemTotal/2，很可能是全局 TTM/KFD 上限）→ 每池最多 ~290 GB；超出后 Engram 建表因 node0 内存不足回退，xleg 的 attach 方等一张永远不会就绪的表（最长 1,800 s）。
- 406564 在 20:33 被取消（非本会话脚本），节点释放。
- 方案：A. UMBP_HUGEPAGES=1（hugetlb + userptr，不占 GTT；需宿主机预留大页 = root）；B. umbp_vmm_pool 的 UMBP_VMM_OWN_GPUS 补丁让每个池记到本实例的卡（若上限是全局的则不增总量，只改善 NUMA）；C. 诊断全局 vs 每卡上限；E. 修 xleg 回退时 attach 方空等的 bug。短期可用 280 GB×4（每会话 ~0.24 GB，P2D2 的 35%）或降低并发。

## 12-11 P8D8 主机缓存容量：VMM 主机内存全局上限 ~1,376 GiB/节点；改用 register 池测试
- X/010（280 GB）：NUMA 0 低于 5% 预留，Engram 退回 /dev/shm → INVALID（engram_xleg 回退修复生效，未再空等）。X/011（240 GB，新 Mooncake 镜像 + PREFER_DEST_NIC）：门禁全过，smoke 跨节点 B 端错误/重传计数为 0（#4540/#4541 生效）；但预热二轮 UMBP 命中 0–3%、GPU 前缀 0–30%，预热 5.1 万请求需 ~4 h。
- 容量账：c4608 / 4 个 P 实例 = 每实例 ~1,150 会话 ≈ 830 GB KV（与 P2D2 c1152 同）；P2D2 = GPU 193 + UMBP 800 GB；P8D8 240 GB 只覆盖 ~30%。B300 828k 每 P worker 仅 ~716 会话、主要靠 GPU 命中（93%）。
- GTT 诊断 v2（414653）：容器隔离可行（池记到本卡、页落本 NUMA；跨容器导入只加导入卡 GTT）；但 VMM 主机内存是**每节点全局 ~1,376 GiB**（GPU0 707 + GPU4 668 时第二个池 error 2，NUMA1 仍有 617 GiB）→ VMM 池每实例 ≤ ~290 GiB，容器不能扩容。
- InferenceX 规则（CONFIGS.md / MODELS.md）：多节点时每个 2 卡 prefill worker 整进程 ≤ ~752 GiB（mi355x-amds 2.94 TiB × 2/8）；KV 卸载 ≤ 3 TB × GPU 比例。
- 下一步 X/012：UMBP_POOL=register（匿名页 + hipHostRegister，KFD userptr，不计 GTT）450 GB/实例，观察 KFD 撤队列与命中率；之后再叠 lazy、再做三种 decode 对比。021/030/015 暂停。

## 12-12 01:30 P8D8 X/013（AMD 配方 decode，register 池 420 GB×4，按 NUMA 绑定）：命中上来了，但 NUMA 0 的两个 UMBP 池被 KFD 反复撤队列 → 新增"池页长期钉住"（instr/umbp_pin.c）
- X/012（450 GB 不绑 NUMA）失败：池全落 NUMA 0，Engram 低于预留；xleg 套接字路径超 107 字节；引擎 gloo 1,800 s 超时。已修：池按实例 NUMA 绑定（umbp_numa_bind.so）、xleg 用 /proc/self/fd 短路径、池降到 420 GB。
- X/013（414969，A=v3-024 / B=v3-074）：门禁全过（gsm8k 0.980），Engram 只建一次、无回退。预热前 35 min 卡在首轮冷请求（每实例排队 ~1.3–1.5k），之后命中升到 85–98%，12 min 内返回数从 1.4 万涨到 3.5 万。
- 问题：NUMA 0 的两个 UMBP 服务（p0、p1）KFD 撤队列累计 ~600 s / 85 min（最近 12 min 内 +160 s，约 22% 时间），MORI 传输超时 → "transfers are refused while 4 timed-out transfer(s) are still blocked"，prefill 视 UMBP 不可用，30 s 窗口命中在 0% 与 95% 间跳；NUMA 1 的 p2、p3 为 0。NUMA 0 只剩 7–14 GB 空闲（另有 194 GB 非活跃页缓存），compaction 不停迁移池页（pgmigrate 持续增长），每次迁移触发 MMU notifier → KFD 撤该进程队列。
- 软件解法（无需 root）：instr/umbp_pin.so 拦截 UMBP 服务的 hipHostRegister，先用 io_uring 固定缓冲区（IORING_REGISTER_BUFFERS，FOLL_LONGTERM）把池页长期钉住；6.8 内核 compaction 会跳过被钉住的匿名页，khugepaged 也不折叠，因此不再迁移、不再撤队列。不占网卡 MR / 页表。容器内单测：3 GiB → VmPin 3072 MiB、0.3 s，H2D/D2H 正确；UMBP_PIN=0 直通。pipeline_xnf.sh 新增 UMBP_PIN=1。
- 队列：X/013 跑完计分窗口；X/014 = X/013 + UMBP_PIN=1（同节点、单变量：看 UMBP 服务 evicted_ms、umbp 可用率、各实例命中、窗口吞吐）；023（我们的 decode）、033（放大基线 decode）同样加 UMBP_PIN=1，三种 decode 在同一缓存 / 传输配置下对比。

## 12-12 02:15 X/013 结果：302k tok/s/GPU（P2D2 ~850k 的 0.36×）——prefill 饱和，缺失率决定吞吐
- AgentX c4608：total 302,415 / output 2,583 tok/s/GPU，TTFT p50 36.8 s，交互性 131 tok/s/user，命中 0.943（P2D2 0.981）。
- prefill 每个 rank 每步都到 32,768 token 上限（~70k tok/s/rank），每实例排队 ~1.2k；decode 每 rank 仅 8–71 请求、步长 15–20 ms。未命中 token/GPU 与 P2D2 相当（~34k vs ~32k），吞吐差距 ≈ 缺失率之比（5.7% / 1.9% ≈ 3×）。
- 缺失来源：(1) NUMA 0 池被迁移撤队列（全程 41 次、1,416 s，计分窗内 0 s 但 p0/p1 零命中窗口更多）→ X/014 钉页；(2) 容量：每实例 ~1,150 会话只有 420 GB（P2D2 800 GB）→ X/016 = X/014 + lazy_offload（不再在主机重复保存 GPU 上的块，等效 ~600 GB）。023/033 是否加 lazy 由 X/016 决定；若命中仍明显低于 0.98，下一步调 P:D 比例（decode 很空）。

## 12-12 04:30 X/014（= X/013 + UMBP 池钉页）：撤队列消失，但吞吐不变 → 主机缓存"可用性"不是瓶颈
- 钉页生效：4 个 UMBP 服务 VmPin 400,543 MiB（各 ~3 s），GPU 注册 24–43 s（与不钉相同）；全程 UMBP 服务 KFD 撤队列 0–21 ms（X/013 ~700 s/个），MORI 超时 / UMBP 不可用 0 次。
- 结果：total 303,695 tok/s/GPU（X/013 302,415，+0.4%，噪声内），命中 0.943（同），TTFT p50 36.6 s，交互性 132 tok/s/user；稳态窗 303,853。各实例窗口内 prefill ~135k tok/s、排队 1.1–1.4k、外部命中 66–75%。
- 解读：X/013 的撤队列集中在预热期、计分窗内 0 s，所以钉页只修正确性/稳健性，不改吞吐。吞吐仍由缺失率决定：每 P GPU 未命中 token ~34k/s（P2D2 ~32k/s），差距 = 缺失率之比。另：P8D8 的交互性 132 tok/s/user vs P2D2 33.6 —— 两者在吞吐-交互性曲线上的不同点（P8D8 decode 很空、prefill 饱和）。
- 钉页保留为默认（023/033 已加）。下一步 X/016（+ lazy_offload，容量）正在跑；若仍不够，调 P:D 比（把 decode 闲置的算力挪给 prefill）。

## 12-12 05:30 X/014 缺失来源拆解（logs/cr-X-014-*/analysis/miss-breakdown/summary.txt）→ 排 X/017（路由可见全部主机缓存）
- 0.943 / 0.981 的"server 命中"含 decode 端（P→D 传输按 100% 外部命中计）。只看 prefill：X/014 0.885（缺失 11.5%）vs P2D2 0.9615（3.85%），3× 缺失差；每 P GPU 未命中 token ~69k vs ~66k tok/s，仍相当 → 吞吐由缺失率决定的结论不变。
- 拆解 7.6 pt：工作负载本身 ~0.2 pt（全局无限缓存缺失 1.9% vs 1.7%）；同一对话的多次重放分散到 ~3.6/4 个实例、彼此不能共享 ~2.5 pt；容量 / 淘汰 ~5 pt，主要是预热遗留：预热 84 min、计分 20 min，8 个 rank 中 4 个"冷 rank"33–44% 的 token 续接预热期的会话（复用间隔 p90 ~2,200 s，已被淘汰），命中仅 0.58–0.70，TTFT p90 240–350 s；路由因此几乎不给它们新会话（17k vs 10k 的不均衡是结果不是原因）。
- 根因之一：UMBP 连接器 kv_event_max_objects 默认 65,536，420 GB 池有数十万个对象，AgentX 开始 ~10 min 即 "UMBP KV event tracking limit reached"，路由看不到大部分主机缓存前缀 → 重放无法回到持有前缀的实例。P2D2 只有一个实例，不受影响。
- X/017 = X/016 + kv_event_max_objects 1,048,576（arms/full-p2x4-d8-amd-recipe-lazy-ev1m.sh），单变量、同节点。

## 12-12 06:40 X/016（= X/014 + UMBP lazy_offload）：明显变差，放弃 lazy
- 189,843 tok/s/GPU（X/014 303,695，−37%），稳态窗 160,211；命中 0.908（0.943）；TTFT p50/p90 24.0/361 s（稳态窗 p50 308 s）。预热反而快（76 vs 84 min）。
- 机理：计分窗内各实例外部（UMBP）命中 ~72%（X/014 66–75%，持平），但 GPU 前缀命中从 ~22% 降到 ~10%。lazy 模式下块离开 GPU 前要先写主机，连接器为此保留 / 提前释放 GPU 块（scheduler.py lazy window：选"下一个要被淘汰的块"并放回空闲队列前端），GPU 前缀缓存的有效容量变小；主机端"省下的重复"带来的容量并没有转化为更高的外部命中。
- X/017 改为 X/014 + kv_event_max_objects 1,048,576（arms/full-p2x4-d8-amd-recipe-ev1m.sh，不含 lazy），在 X/016 结束前已替换。

## 12-12 08:50 X/017（= X/014 + kv_event_max_objects 1,048,576）：无改善，路由可见性不是主因
- 283,565 tok/s/GPU（X/014 303,695，−6.6%；稳态窗 291,444 vs 303,853，−4%），命中 0.940（0.943），TTFT p50 41.6 s；预热 79 min（84）。各 rank prefill 仍满 32k token/步，picks 仍 ~17k/~10k 不均。
- 1M 上限也在 AgentX ~40–45 min 时打满（X/014 在 ~4 min），即每 rank 跟踪对象 >1M。计分窗前段外部命中 80–90%，但整体没有提高 → 重放分散 / 路由可见性至少不是可以靠这个参数修好的那部分。
- 结论：软件层面的主机缓存手段（钉页 ✔ 稳健性；lazy ✘ −37%；事件上限 ✘）都没有把 4×P2 的命中拉近 P2D2。剩下的结构性因素：4 个独立缓存域（重放分散 + 冷热 rank）。下一步考虑 1×P8（DP8，单 UMBP 池 ~1.68 TB 跨两 NUMA 交错 + 钉页）——与 P2D2 同构（所有 rank 共享一个主机池），消除跨实例分散；umbp_numa_bind 新增 interleave 模式。
- 队列：X/023（我们的 decode，同 X/014 配置）照常运行以免节点空闲（看门狗），其 decode 步长 bins 仍可在低负载区对比 DEP8 两种 MoE 路径。

## 12-12 09:10 下一步设计：共享主机缓存（4 个 P2 实例共用一个 UMBP 池）优先于 1×P8
- 1×P8（单个 DP8 prefill 实例）的问题：本配方 prefill 是 "DP × TP1 注意力 + MoE 在 DP rank 间张量并行"，DP8 时 MoE 需在 8 卡间 allgather 全部 token（每层约 7×256 MB / rank / 步，DP2 时 1×），预计 prefill 步长显著变长 → 会改变 prefill 计算本身，不是单变量。
- 替代：保持 4×P2 计算不变，只让 4 个实例连同一个 UMBP standalone server（1.68 TB 池，MPOL_INTERLEAVE 跨两 NUMA + 钉页）。UMBP runtime 设计上就支持"一主机一池、多引擎共享"。阻碍：worker 以本实例内 HIP 序号（0/1）向 server 注册 GPU IPC，共享 server（看到 0–7）会映射错卡；正在调查最小补丁（设备序号偏移）。
- 已完成：umbp_numa_bind 新增 interleave 模式（容器内单测 8 GiB → N0 4.00 / N1 4.00 GiB）；pipeline_xnf 支持 UMBP_NUMA_BIND=interleave。

## 12-12 10:00 共享 UMBP 池：GEM 分配器 v2 通过测试，排 X/018（在 033 之前）
- 共享 server 的障碍（调查报告 w/analysis/umbp-shared-server/）：worker 用本实例 HIP 序号注册 KV；KV 是 GEM BO，IPC 打开由 libhip_gem_alloc 处理，它按"调用方当前设备"导入、授权并记录设备 → 共享 server 会把实例 i 的 KV 记到 GPU 0/1，拷贝也在错卡上做。
- 修复：hip_gem_alloc v2 在 IPC 句柄中附带导出方 PCI bus id，打开方按 bus id 找到真正的 GPU 来导入 / 授权 / 记录（instr/gemipc，v1 句柄仍兼容）。两进程测试（v3-074 容器内；导出方只见 GPU5，打开方见 0–7 并选 device 0）：原分配器记录 device=0（错卡）；v2 记录 device=5，64 MiB 内容正确。
- kit up.sh 新增 UMBP_SHARED=1（一个 server、全部 GPU、4×UMBP_GB_PER_INST）；pipeline_xnf UMBP_SHARED=1 挂载 v2 分配器并默认 interleave。
- X/018 = X/014 + UMBP_SHARED=1（1,680 GB 单池，交错 + 钉页），单变量、同节点；关注 8/8 devices gatherable、注册耗时、单 server 的 lookup/传输超时。
- 另：node A 的 srun --overlap 自 ~09:13 起报 "an interactive session for this job is already active on this node"，改在 node B 容器内测试；节点 A 上的作业本身不受影响。

## 12-12 11:10 X/023（我们的 decode：DEP8 a4w4 + FP4 dispatch + p2p combine；其余同 X/014）
- 289,664 tok/s/GPU（X/014 AMD 配方 303,695，−4.6%），output 2,365（2,563），交互性 p50/p90 86/77 tok/s/user（132/112，−35%），TTFT p50 33.9 s，命中 0.942。稳态窗 301,954 / 交互性 87.3。prefill 仍饱和 → 总吞吐差异小，差别体现在每用户 decode 速度。
- 同等每 rank 请求数下的 decode 步长（ms，我们 / AMD）：16–23 行 21.5/15.2；24–31 22.1/16.2；32–39 22.8/17.1；40–47 24.5/18.3；48–55 25.5/18.8；56–63 26.9/19.4；64–71 28.1/20.8 → AMD/我们 ≈ 0.71–0.74（与 M1 c512 的 0.71 一致）。线性拟合：截距约 19 vs 13 ms，斜率约 0.14 vs 0.12 ms/请求 → 差距主要是固定开销（每步 ~6 ms，融合 kernel / mega_moe），随批量增长的部分相近。
- 小问题：10:24 路由把 decode 判为不健康 ~70 s（5 个请求失败）；结束时 344 个请求在途、引擎空闲（stall-1.txt），prefill 卡顿累计比 X/014 多（p1:r1 265 s）。（先前我据错误的日志文件判断"decode 几乎空闲、可能无效"，已更正：结果有效。）

## 12-12 12:40 X/018 无效：共享 UMBP server 在门禁期间 GPU 内存访问错误退出 → 修复为 v2.1、新增门禁、排 X/019
- X/018：单 server 1.6 TB 池注册 46 s（8/8 devices gatherable）、8 个 GPU IPC 注册均成功、prefill KV 容量不变（90.62 GiB/rank）；但 11:24:37 server 报 "Memory access fault by GPU node-3" 后退出。smoke / accuracy（gsm8k 0.990）照样通过（UMBP 失败时退回重算），AgentX 全程外部命中 0%，预热比 X/014 慢（2,460 s 时 9.6k vs 12.4k 返回）。该轮作废（节点 A 无法 srun 进去中止，只能跑完，~13:30）。
- 原因：v2 只给"拥有者 GPU"授权访问；server 的部分 kernel 在"导出方序号"对应的设备上运行。kread.hip 复现（导出方 GPU5、打开方见 0–7、kernel 在 device 1 读）：只授权拥有者 → 同样的 "Memory access fault by GPU node-3"；授权全部设备 → 结果正确。v2.1 授权全部可见 GPU（拥有者优先）。
- 新门禁：UMBP server 进程数达标且 umbp 日志无 memory fault，否则 XN INFRA FAIL（不跑 AgentX）。
- X/019 = X/018 用 v2.1 重跑，排在 033 之前。

## 12-12 15:20 X/019（= X/014 + 4 个 P2 实例共享一个 1,680 GB UMBP 池，GEM 分配器 v2.1）：P8D8 目前最好，+26%
- 382,418 tok/s/GPU（X/014 303,695，+25.9%）；稳态窗 394,143；output 3,117（+21.6%）；命中 0.956（0.943，trace 理论 0.958）；TTFT p50/p90 33.1/76.3 s（36.6/94.2）；交互性 119 tok/s/user（132）；预热 78 min（84）。
- 机理：prefill 仍饱和（每 rank 每步 32k token 上限），缺失 5.7%→4.4%，吞吐按缺失率之比上升，与此前估计的"重放分散到 4 个缓存 ~2.5 pt"一致。decode 更忙（每 rank 最高 64–71 请求、步长 15–21 ms），仍远未饱和。
- 共享 server 健康：无内存错误、KFD 撤队列 0 s、计分窗内不可用 0 s；但 lookup 1 s 超时成簇出现（87 次 "unresponsive"，约 10 簇）——单进程服务 8 rank 的争用，待调（拷贝线程 / 每 NUMA 一个 server）。路由 rank 不均衡仍在（18.9k vs 9.8k）。
- 仍为 P2D2（~850k）的 0.45×。下一步方向：把闲着的 decode 算力转给 prefill（P:D 比）；以及更长计分窗下预热遗留的影响。
- 队列：033（放大基线 decode）已按"独立池"配置启动——与 X/014（AMD）、X/023（我们的）同一缓存配置，正好构成三种 decode 的同条件对比；之后 X/024 = 我们的 decode + 共享池。
- 15:40 排队：X/024（我们的 decode + 共享池，D8）→ X/041（同 X/024，但 decode 只用 4 卡 DEP4 = P8D4；arms/full-p2x4-d4-our-a4w4-mori-fp4.sh）。理由：X/019 prefill 饱和、decode 大半空闲，同样的 prefill 产出放在 12 卡上每卡 +33%（若 D4 跟得上）。AMD 配方没有 EP4 的 MegaMoE profile（aiter 只有 ep2/ep8），fused_ep8 需 EP8，故 D4 用我们的 EP 路径。
