# P2D2 roofline 估算与更大拓扑（P4D4 / P8D8 / 非对称）的空间（12-07，crusoe）

依据：analysis/k39-step-breakdown（k95 trace + F/040–F/060）、d-step-breakdown、p-pp2-feasibility、mhc-speedup、
dense-gemm-tuning、inferencex-mi355x-diff（AMD DEP8 / PD 配方）及 k43 / k45 实测。**全部为估算**，用于排方向，不是承诺值。

## 1. 现状（k45 @ c1152，841,193 tok/s/GPU，P90 交互 ~31–33 tok/s/user）
- P（DP2，MoE 跨 DP 做 TP2）：32k 满步 ~470 ms，~95% 忙，平均排队 58–64。
- D（DP2，MoE TP2，a4w4 + fp4 dispatch + combine 重叠）：~66–70 ms / 步 @ 350–375 请求 / rank；D KV 平均 ~0.8，墙约 395–470 请求 / rank（fp8 KV）。
- 两侧同时接近上限：单侧变快只会转成另一侧的排队或交互速度（k43、k48 已验证）。

## 2. P2D2 roofline（当前精度 / 架构下）
### P（32k 满步）
| 部分 | 现在 ms | 实际可达 ms | 说明 |
|---|---|---|---|
| MoE GEMM1 + GEMM2 | ~140 | ~110 | 32k 下算力受限，~50% → 60–70% 峰值 |
| 稠密 GEMM | ~84 | ~60 | 已是调优表最优（2.0–2.7 PF），需新 kernel |
| MoE 通信暴露 + 头尾空等 | ~53 + 尾 | ~10–20 | TP2 结构性，难以全藏 |
| 共享专家暴露 | ~10（k45 后） | ~5 | |
| sparse MLA + indexer | ~68 | ~60 | indexer 已近带宽 |
| mHC | ~37 | ~25–30 | 4.25 → ~6 TB/s |
| 合计 | ~470 | ~315–370 | **P 余量 1.27–1.5×** |
- 硬件视角：仅 0–19 层满 token（有界重放），~15 GFLOP / 新 token，~56k tok/s/卡 ≈ 0.8 PFLOPS ≈ FP8/FP4 峰值的 10–17%。差距来自 TP2 通信、访存型算子（mHC / norm / 量化）、注意力与 GEMM 效率。
### D（~350 请求 / rank）
| 部分 | 现在 ms | 实际可达 ms | 说明 |
|---|---|---|---|
| MoE 专家 GEMM（读权重） | ~26 | ~24–25 | 每层 3.61 GB / rank，GEMM1 已 5.9 TB/s，基本到顶 |
| MoE 通信（AG fp4 + combine） | ~6–8 | ~3–4 | TP2 结构性 |
| 稠密 / mHC / sparse MLA / indexer / 其他 | ~30 | ~20–22 | mHC >1024 行悬崖、1024 行路由 |
| 合计 | ~66–70 | ~47–52 | **D 余量 1.3–1.4×** |
### 系统
- 两侧都到"实际可达"：~841K × 1.25–1.4 ≈ **1.05–1.15M tok/s/GPU**（每项都要新 kernel / 重构）。再加 P PP2（不均匀切分，P +16–18%，需移植跨级 relay）与 NVFP4 KV（D KV +26–33%，暂缓）→ ~1.2–1.3M。
- **P2D2 的根本限制**：D 的 MoE 是 TP2，每个 GPU 每层都要读一半的全部专家权重（3.61 GB），D 步长下限 ~25 ms 只花在读权重上；这决定了 D 的交互速度上限（~30–40 tok/s/user @ 高并发）和每卡 KV 空间（~155 GB 专家权重占显存）。

## 3. 更大拓扑：空间在哪里
关键变量是 **D 的专家并行度（EP）**：
| D 布局 | 每卡每层读专家权重 | 每卡专家权重显存 | MoE 读权重 ms / 步（43 层） | D KV / 卡 |
|---|---|---|---|---|
| DP2，TP2-MoE（现在） | 3.61 GB | ~155 GB | ~25 | ~105 GB |
| DEP4（EP4） | ~1.8 GB | ~78 GB | ~13 | ~180 GB（+70%） |
| DEP8（EP8，AMD 配方） | ~0.9 GB | ~39 GB | ~6.5 | ~215 GB（+100%） |
（EP 通信：每个 token 送到 ~3–4 个不同 rank，字节量与 TP2 AG/RS 同量级，但走 xGMI 全互连的多条链路并行；AMD DEP8 用 MoRI + fused_ep8 把 dispatch / 专家 GEMM / combine 合成一次 launch。）

由此：
- **D 每卡能力**：DEP4 约 +40–70%，DEP8 约 +80–150%（步长更短 + KV 翻倍可跑更大批）。AMD #5383 的 D DEP8 在 ITL 4–9 ms 下仍有高吞吐，即此效应。
- **P 每卡能力**：EP 不减少 FLOPs，P 主要受算力 / TP2 通信限制；EP 释放的显存可放大 P 本地前缀缓存。我们旧镜像上 P EP2 MegaMoE 实测 −35%；AMD 的 prefill 仍用 N×DEP2，说明 P 侧 EP 收益不大。**预期 P 每卡 0…+10%**。

### 系统吞吐（tok/s/GPU）怎么变
设 P 每卡能力不变、D 每卡能力提升 x 倍，两侧平衡时 P 占 GPU 比例 f_P = x / (1 + x)，每卡吞吐 ∝ f_P（P 是计算瓶颈）：
| D 每卡能力 | 最优 P:D | 每卡吞吐 vs 现在（P2D2，f_P=0.5） |
|---|---|---|
| ×1（现在） | 1:1 | 1.00 |
| ×1.5（≈DEP4） | 3:2 | ~1.20 |
| ×2（≈DEP8） | 2:1 | ~1.33 |
| ×2.5 | 5:2 | ~1.43 |
- **结论 1：对称放大（P4D4、P8D8 保持 1:1）本身几乎不提高每卡峰值吞吐**——P 仍是瓶颈，D 多出的能力只会转成交互速度。
- **结论 2：放大的价值来自"D 用 EP 变得更省 GPU + 非对称地给 P 更多卡"**，在峰值吞吐口径下约 **+20–40%**（再叠加两侧 kernel 优化）。8 卡节点上可行的形态：P 6（3×DP2）+ D 2（不能 EP）≈ 不划算；**P 4（2×DP2）+ D 4（DEP4）**；16 卡：P 10–12 + D 4–6，或 AMD 式 P 4–8 + D DEP8。
- **结论 3：在 InferenceX 的"固定交互速度下的吞吐"口径下，差距更大**：~100 tok/s/user 需要 D 步长 ~25 ms，P2D2（TP2-MoE）做不到；DEP8 decode 才能在高交互下保持高吞吐（AMD #5383：103–235 tok/s/user 下 273–517K tok/s/GPU）。

## 4. 前提与风险
- **镜像**：EP decode 需要 aiter_mega_moe + MoRI + amd_kernels 路由，在 deepseek-v41-flash-8a13616 镜像里才有；我们的 ~20 个运行时补丁（a4w4 decode 表、d_moe_overlap、p_moe_chunk3、k02 等）大多按 DP2 / TP2-MoE 写，需要重做或弃用。
- **资源规则**：一直按"每作业 4 卡"跑；P4D4 = 整节点 8 卡，P8D8 = 2 节点（跨节点 RDMA KV 传输、ionic 多网卡），需要确认是否允许。
- **KV 传输与主机层**：EP decode 下每 rank 独立接收 KV；UMBP / OffloadingConnector 与 MoRI / Mooncake 的组合需验证（AMD PD 配方用 SimpleCPUOffload + Mooncake + 3 个上游补丁）。
- **路由**：多 P 组 + DEP decode 需要会话粘性路由（AMD 用 ATOMesh dp_sticky，比 vllm-router +5.1%、P90 TTFT −46%）。

## 5. 建议的路线
1. P2D2 继续收尾当前队列（k49 mHC 回移植、k50），随后 P2D2 只做低成本项。
2. **先用 8a13616 镜像在 4 卡上复现 D DEP2（EP2）+ amd_kernels 的 D 步长**（单节点、与现 D 同负载的 decode-only 微基准或 1P1D），量化 EP 对 D 每卡能力的真实提升 x —— 这是决定是否上更大拓扑的关键数字。
3. x ≥ 1.4 时：申请 8 卡整节点做 **P4（2×DP2）+ D4（DEP4）**，与 P2D2 同口径对比每卡吞吐与交互；再考虑 16 卡 P8–12 + D DEP8 的非对称布局。
