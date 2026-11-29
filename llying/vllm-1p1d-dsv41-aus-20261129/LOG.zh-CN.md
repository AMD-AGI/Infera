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

## 候选队列（按顺序叠加）
1. a02 c1：D shared expert 重叠。
2. a03 c2：P 关 cudagraph（+~15% P KV）。
3. D FP8 combine 进图（`instr/fp8_combine_g.py`，D RCCL 27% 的一半），单元测试中。
4. P MoE 分块重叠 K=3（`instr/p_moe_chunk.py`）。
5. UMBP lazy offload；P 准入（cache-aware admission / long-prefill threshold）；router 权重；并发重扫（c832/c896）。
