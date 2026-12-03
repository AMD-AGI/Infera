# vllm#69017 FlyDSL mHC 对 k11/k18 decode 的可行性（2026-12-03，crusoe，只读分析，未上 GPU）

前提：k11 = k10 + DSpark k=3；decode-only 步拟合 21.9 ms + 0.186 ms × 每 rank 请求数，约 290 请求 → 约 75 ms/步；每步都走 FULL CUDA graph；每请求 4 个 token → **每 rank 每步约 1,150–1,600 行**。

## 0. 结论：不做（收益远低于 0.5 ms/步的门槛）

| 项 | 结果 |
|---|---|
| 在我们行数下预计节省 | **≈ 0.005–0.025 ms/步（< 0.04%）**。只有每步 1 次的步末尾段会换；seam 与 DSpark aux 层在 1,150–1,600 行都按 aiter 自己的规则留在 Mega-MHC。 |
| 理论上限（假设每个 seam 都快 1.16×，与 aiter 实测相反） | 约 0.55 ms/步。aiter 在 ≥288 行实测 FlyDSL seam 更慢（带宽 37–39%，Mega-MHC 44–64%），所以拿不到。 |
| PR 状态 | vllm#69017 仍是草稿，只有 11-20 的两个提交；12-03 02:03 mergify 提示有合并冲突。aiter#8373 于 11-21 关闭、未合并。 |
| kernel 能否拿到 | 能。作者 fork `Fangzhou-Ai/aiter` 上可以读到 commit `dfd571296`（基于 aiter main `9569fb31a`，领先 3 个提交）：`aiter/ops/flydsl/kernels/mhc_post_pre_rmsnorm.py`（+863）、`kernels/mhc_post_collapse_rmsnorm.py`（+245）、`mhc_post_rmsnorm_kernels.py`（+690）、`__init__.py`（+37，vLLM 通过 `aiter.ops.flydsl.flydsl_mhc_pack_fn` 等属性取用，所以要么挂替换后的 `__init__`，要么在补丁里注入属性）。 |
| FlyDSL 0.4.2 能否编译 | 未知。PR 在 FlyDSL 0.5.0 上测；c33 的 aiter#8366 在 0.4.2 上能编译，说明"要求 ≥0.5"不一定是硬限制。但收益太小，不值得为此占一次 GPU 测试。 |
| 本次新建的文件 | 只有本文档。按任务第 3 条，**没有**写 `instr/d_mhc_flydsl.py`、vendor、单测和 `arms/k19-k18-dmhc.sh`。 |

## 1. PR 改了什么，碰到哪些代码

`VLLM_ROCM_USE_AITER_FLYDSL_MHC=1`（gfx950，hidden 5120，hc_mult 4）时有三处改动，全部在快照 `vllm/models/deepseek_v41/amd/` 中：

1. **seam**（`DeepseekV4DecoderLayer.forward` → `mhc_pre_delayed_flydsl`）：post-mix + gate 投影 + Sinkhorn + collapse + RMSNorm 合成一个 launch。前提是该层走 Mega-MHC（`use_mega_mhc`，快照 `amd/model.py:333-338`）、gate overlap 对这个行数关闭、并且 aiter 规则 `flydsl_mhc_post_pre_rmsnorm_preferred` 接受这个行数。**规则只接受 129–256 行**（PR 表格：160–256 行快 1.14–1.16×；128 行和 288 行两者持平，规则留给 Mega-MHC）。
2. **DSpark aux 层**（`_run_layers`，aux id 37/38/39）：把 `mhc_post` + `mean(dim=1)` 并进下一层 attention seam（`aux_mean` 变体，规则 **1–1024 行**）。128–256 行快 1.96–2.09×，384–1024 行快 1.46–1.83×；1152 行时 aiter 实测 0.85×（更慢），所以规则在 1024 行截止。
3. **步末尾段**（`DeepseekV4Model.forward` → `mhc_tail_flydsl`）：最后一次 post-mix + `hc_collapse_triton` + 最终 RMSNorm 合成一个 launch。开启 decoder replay（默认）时 residual 已经 post-mix，只剩 collapse + norm。这一项不受行数规则限制（PR 测了 16–1024 行）。

vLLM 侧改 `mhc.py` +253、`model.py` +162（`DeepseekV4DecoderLayer.forward`、`_run_layers`、`DeepseekV4Model.forward`、`process_weights_after_loading` 中的 pack + 预编译），每层多 3.9 MB 权重 pack（每 rank 约 169 MB）。所有分支都由静态行数和加载时状态决定，FULL graph 下每张图固定走一支，新路径不跑集合通信。

## 2. 在我们的 decode 里会不会生效

- Mega-MHC：gfx950、hc_mult 4、没有 DBO → `use_mega_mhc=True`。profile 里 `mega_mhc_kernel` 每步约 78 次（2 × 39 层），说明我们的 decode 确实走这条路。
- gate overlap：只在 FULL graph 捕获中且 ≤ `MHC_OVERLAP_MAX_TOKENS`（128）行时生效（`amd/model.py:415-422`），我们 ≥1,150 行，所以不生效。这一条不挡 PR。
- 行数：mHC 看到的是这个 rank 的静态（padding 后）token 数 = 捕获大小。k=3 约 290 请求 → 1,160 行，上限到 1,600 行以上：
  - seam：远超 129–256 → **0 次**替换。
  - aux-mean：超过 1024 → **0 次**替换。即使强行打开，1152 行也慢 15%。
  - 尾段：**每步 1 次**会换。
- 只有爬坡 / 收尾阶段、每 rank ≤256 请求（≤1024 行）的步才会让 aux-mean 生效。

## 3. 每步节省估计（用 PR 的数字）

| 路径 | 我们的行数 | 每次节省 | 每步次数 | ms/步 |
|---|---|---|---|---|
| seam（Mega-MHC → FlyDSL） | 1,150–1,600 | 0（规则不接受；≥288 行 FlyDSL 更慢） | 78 | 0 |
| aux 层 post + mean + seam | 1,150–1,600 | 0（规则截止 1024；1152 行 0.85×） | 3 | 0 |
| 尾段，只做 collapse + norm（decoder replay，默认） | 1,024 → 外推 1,600 | 13.66 → 9.31 µs = −4.4 µs；外推约 −5 到 −7 µs | 1 | ≈0.005–0.007 |
| 尾段，含 post-mix（没有 replay 时） | 1,024 → 外推 1,600 | 30.28 → 14.89 µs = −15 µs；外推约 −20 到 −24 µs | 1 | ≈0.015–0.025 |
| 对照：如果某步 ≤1024 行 | 1,024 | aux 每层 60.1 → 41.3 µs，× 3 层 + 尾段 | — | ≈0.06–0.07 |

合计 **≤ 0.025 ms/步**，是 75 ms 的 0.03%。同配置噪声约 0.5%（≈0.4 ms），所以测不出来。即使全部步都 ≤1024 行，也只有约 0.07 ms。

## 4. mHC 在我们 decode 步里占多少

crusoe 上还没有 decode kernel trace（k92 只抓了 P）。最新的 D trace 是 AUS 的 `raw/*/analysis/trace-trace-d-dp0_*.txt`（k=4/5，c768–c864，每 rank 约 1,100–1,300 行，和我们 k=3 的行数相近）：

| 轮次 | `mega_mhc_kernel` 每步 | 每次 | 其他 mHC |
|---|---|---|---|
| a01（c768） | 128.4 ms / 30 步 = 4.28 ms | 52.1 / 52.3 µs | — |
| b08（c14，c864） | 153 ms / 38 步 = 4.03 ms | — | — |
| d04（c17 k=4，c832） | 134.8 ms / 35 步 = **3.85 ms** | 48.7 / 49.6 µs × 78 次 | `hc_prenorm_gemm_block_m_tilelang_kernel` 554.7 µs × 1 次/步 |
| d01 / d03 / d05 | 4.0–4.2 ms | — | 同上，370–900 µs × 1 次/步（只出现在 d 系列） |

→ mHC 约 **3.8–4.3 ms/步，占 decode 步的 5% 左右**（尾段的 collapse / norm 只有约 10–30 µs）。它不小，但 #69017 只在 ≤256 行（seam）或 ≤1024 行（aux）时优于 Mega-MHC，正好错过我们的 1,150–1,600 行。在这个行数要加速 mHC，需要改 Mega-MHC 本身（aiter 的数据：Mega-MHC 在 768–4096 行只用到 HBM 带宽的 44–64%），而不是这个 PR。

`hc_prenorm_gemm_block_m_tilelang_kernel`（每步一次，0.37–0.9 ms）在 a/b 系列 trace 里没有，只在 d 系列（n04/n06）出现，来源未确认（可能是 DSpark 草稿或 replay 边界的 prenorm GEMM）。#69017 不碰它。

## 5. 下一个更值得做的 decode 每步节省（附证据）

**① 先抓一次 crusoe k18 的 D 端 kernel trace，重点看 Engram 查表在 decode 里有没有暴露。** 这是本次读 profile 发现的最大不确定项。
- Engram 层是第 1 层和第 14 层（`p-engram-prefetch.zh-CN.md:27`）。decode 时两层的主机表查询都在 forward 开始时放到侧流上（`common/engram.py:1870-1896`，ROCm 永不 inline）。第 1 层的 `_finish_prefetch` 要等它查完，而它前面只有第 0 层（约 1.5–2 ms）可以用来掩盖。
- AUS 的 D trace 里 `_engram_lookup_kernel` 每次 2 次/步，耗时在不同节点差别很大：a/b 系列（健康节点）236–860 µs；d01（n06）1.72 ms；d03 3.78 ms；d04 / d05（n04）**5.66 / 5.81 ms**。同时每步 2 次的 `elementwise_kernel_manual_unroll`（direct copy）从 0.2–0.43 ms 涨到 2.56–2.66 ms。d04 / d05 的 GPU busy 是 117%（a/b 系列 101–105%），"other" 37–38 ms/步（a/b 系列 16–23 ms/步）。
- 按"查表时间 − 第 0 层时间"估算，慢节点上每步会多出约 3–4 ms（≈5%）。健康节点上则基本被掩盖。crusoe 已经在 P 端看到"新节点第一轮 Engram 查表慢"（LOG 349 行），D 端从没测过。
- 代价：一次 D 端 profile（照 k92 的做法，只开 D 的 rocprofiler / torch profiler 抓几个步），不用改代码。如果确实暴露，可以试：D 端也跑 `node_prime`、检查 Engram VMM 的 NUMA 分布（LOG 339 行有过回退到 /dev/shm 的情况）、或把第 1 层的查表提前到上一步采样之后。

**② indexer（`_pa_mqa_logits_mxfp4` + `radix_topk_one_block_decode`）：d04 里 3.84 ms/步。** 比 mHC 剩下能省的多，但对应的 aiter#8369（MXFP4 indexer top-512，不物化 logits）同样 11-20 关闭、未合并，也没有 vLLM 接线 PR，需要自己写，成本高。

**③ `fusedDeepseekV4FullCacheKernel` 31.7 µs × 43 次 = 1.36 ms/步**：没有现成的上游 PR。

## 6. 如果以后要重新考虑

满足以下任一条件时再看：decode 每 rank 降到 ≤1024 行（例如 D 扩到更多 rank）；aiter 发布带 #8373 的版本、并把 seam 规则扩展到 ≥1,024 行；或者 vLLM main 合入 #69017。到时照 c33 的方式做（vendor 3 个 kernel 文件 + `__init__` 属性注入、加载后 pack + 捕获前预编译、FULL graph 下按静态行数选分支）。aux 隐状态会在 bf16 舍入级变化，要重测 DSpark AL，首跑 GATE=1。

## 来源

- `gh pr view 69017 --repo vllm-project/vllm`（12-03 取：草稿，提交 `9c242bde25`、`87d7d83147`，均为 11-20；mergify 12-03 提示冲突；PR 正文里的基准表）。
- `gh api repos/Fangzhou-Ai/aiter/compare/9569fb31a...dfd571296`（aiter#8373 head，6 个文件）。
- 快照 `vllm-9c1d45c2/vllm/models/deepseek_v41/amd/model.py:325-345, 410-470`；`common/engram.py:79-92, 1860-1935`。
- profile：`opt/llying/vllm-1p1d-dsv41-aus-20261129/raw/{a01..d05}/analysis/trace-trace-d-dp0_*.txt`。
- 先前分析：`analysis/decode-kernel-backports.zh-CN.md` 第 3 节（k=4、约 1,300 行时得到的结论相同）。
