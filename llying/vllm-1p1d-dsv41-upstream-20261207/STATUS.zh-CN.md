# k45 改动清单在 vLLM / aiter main 上的状态（2026-12-07 核实）

基准：vLLM main `8999434`（12-07 05:25 UTC），aiter main `d30a96e`，最新 rocm nightly `nightly-c0e35334`（12-06，main 落后 34 个提交）；旧镜像 nightly `9c1d45c2`（11-19）→ main 共 1,188 个提交。

## 1. 改动 → 上游状态 → 建议

| # | 改动 | main 是否已有 | 相关 PR / 状态 | 建议上游形式 | 工作量 |
|---|---|---|---|---|---|
| 9 | D dsv4_topk 单 kernel | **有**（dsv4_topk.py:15 gfx950；fused_topk_bias_router.py:172 在 aiter 分支前） | #65742 已合入 | 直接用 main，删 instr | 0 |
| 10 | D sparse MLA FlyDSL | **部分**：main 的 amd_kernels `sparse_mla` 路由（#69415，12-07 合入，akr_mla.py）是 aiter#8366 的后继 kernel，gfx950 默认开；只覆盖每 rank ≤768 行（vLLM 上限 1024），instr 覆盖 6..2048 | vllm#68996 / aiter#8366 均已关闭，被 amd-kernels 取代 | 用 main + amd-kernels（Dockerfile.rocm 钉 `v20261203.00+f439e0c`），不提 PR；769–2048 行回落 Triton，端到端测是否有损 | 低 |
| 12 | D a4w4 调优表 | **部分**：aiter main `dsv41_fp4_tuned_fmoe.csv` 与我们的表只差 3 个桶（8 / 512 / 4096 重映射） | 无 | recipe 配置文件（`AITER_CONFIG_FMOE`） | 低 |
| 1 + 11 | P / D MXFP4 all-gather 直通（a4w4，含草稿 MoE） | **无** | 我们的 #71277（同机制）不会在 DSV4.1 生效：门控要求 `use_mxfp4_w4a4`（DSV4.1 是 w4a16 + a4w4_dsv4 标志），窗口 129–2048 固定；DSV4.1 在 ≤512（草稿 ≤256）是 BM16 `_f16in` kernel，喂预量化 FP4 会非法地址。#63029（第三方，MoRI 专用）有同样的谓词 | 在 #71277 之上叠一个 draft PR：传输无关的谓词 + 按形状 / 模型的窗口（DSV4.1 ≥513、无上限）；量化用 hip per_1x32（与 #71277 一致、字节等价） | 小（代码）/ 中（验证） |
| 2 | aiter Triton MXFP4 quant 的 M constexpr | **无**（fp4_utils.py:412 仍 constexpr） | 无 | 若 1+11 改用 hip quant 则**不需要**；仅当 Triton 更快才提 aiter PR | 0 / 小 |
| 3 + 4 | P / D MoE combine FP8 交换（D 可进图） | **无**（all2all.py:183 仍 bf16 RS） | 无（#64235 为 MoRI FP4 combine 先例） | 新 vLLM draft PR（一个实现、可进图、opt-in、推广到 N rank；有损 → 附 GSM8K） | 中 |
| 6 | P MoE 分块 K=3 + 共享专家窗口 | **无** | **#70331**（第三方，open）：2 份等分 AG/RS 重叠，限 4 rank、gfx950、eager，DSV4.1 DP4 +5.8% | cherry-pick #70331 + 我们叠一个 draft PR（任意 world size、K 可配、不等长切分）；共享专家窗口另一个 PR | 大 |
| 13 | D combine 与 GEMM2 重叠 | **无** | aiter#9320（open）提供公开 stage-2 API；instr 现用 aiter 私有 `_stage2_override` | 新 vLLM draft PR，叠在 3+4 之上；依赖 aiter#9320 合入或 cherry-pick | 大 |
| 7 | P 最短 prefill 优先 + UMBP 前瞻 | **无**（SchedulerPolicy 仍只有 fcfs / priority） | #66705 作者 12-02 关闭（无说明）；#68846（UMBP 前缀提示，堆在 #66705 上）open；UMBP 侧 #67943 改了 lookup 接口（instr 的前瞻已失配） | 新 draft PR：SPF 策略（基于 #66705）；UMBP 前瞻另提 connector PR | 中–高 |
| 8 | P sparse MLA 吃 bf16 Q（RoPE + fp8 融合） | **无** | vllm#67800 作者 12-03 关闭；aiter#7997 open 但停滞且与 main 冲突（目标文件 11-16 / 11-23 被改），aiter#9239 改同一文件 | 重提 aiter PR（rebase #7997）+ vLLM draft PR（复活 #67800 ~60 行）。单项收益小（AgentX +0.8%，噪声内） | 中 |
| 14 | D 分配器 cushion 6 GiB | 根因仍在（gpu_worker.py:1215 采样器 warm-up 行数） | **#69230** open（verify 步 logits 按 num_reqs×(k+1) 行 profile） | cherry-pick #69230，验证 S=512/k=2 下 OOM 是否消失；不行再提 PR | 小 |
| 15 | aux 流高优先级 | main 不读 `AUX_STREAM_PRIORITY`（只有 instr 读） | 无 | D 侧 k31 已证无收益 → 删；P 侧先 A/B，有收益再提小 PR | 小 |
| 16 | `ROCPROFILER_REGISTER_ENABLED=0` | 触发条件仍在（Dockerfile.rocm_base:320） | — | kit `leg.sh` ENGINE_ENV（两腿），另报镜像问题 | 小 |
| 17 | UvaBuffer 用 HIP VMM | main 与 9c1d45c2 逐字节相同 | 无 | 新 vLLM draft PR（opt-in）；先 A/B 新镜像上是否仍需要 | 中 |
| 18 | UMBP 服务端池 HIP VMM | MORI 侧（nightly 已到 MORI v1.2.4） | 无 | 归 MORI / UMBP；暂留 kit LD_PRELOAD | 中–大 |
| 19 | router listen backlog 4096 | Infera main 仍 `TcpListener::bind`（rust/router/src/main.rs:211） | 无 | Infera 代码：TcpSocket + `--listen-backlog`（默认 4096） | 小 |
| 20 / 21 | Engram HIP VMM、启动参数 | 全部在 main 上语义不变 | — | recipe 配置 | 小 |
| — | THP 关闭（pipeline THP_OFF=1） | 非 vLLM 路径 | — | Infera worker 启动时 prctl（opt-in env） | 小 |
| — | dp_never_pause | k45 未启用（DP_NEVER_PAUSE=0） | — | 删 | 0 |
| — | kit 的 3 个 Mooncake 镜像补丁 | main 未修，锚点仍可用 | **#63998**（stopped）、**#72215**（zmq sockets）、**#71195**（ROCm 填充尾）均 open | 改为 cherry-pick 这三个 PR | 小 |
| — | decode DP engine LB（`INFERA_VLLM_DP_ENGINE_LB=1`） | Infera#250 已关闭未合入，维护者选了 router 侧 `--decode-request-weight`（#213） | — | 换成 router 侧方案并 A/B，或保留 cherry-pick | 小 |

## 2. 镜像要点
- nightly-c0e35334：ROCm SDK 10.1.0、Python 3.14、torch 2.14、aiter v0.1.30.post2、MORI v1.2.4、amd-kernels v20261201.00+f59db57；构建历史中没有看到 Mooncake（待在节点上确认）。
- main 比 nightly 多 34 个提交，其中包括 amd-kernels 路由 #69415（我们第 10 项依赖它）和 #67560；csrc 改动只有 octave（RDNA）+ CMakeLists。main 的 Dockerfile.rocm 钉 amd-kernels `v20261203.00+f439e0c`。

## 3. InferenceX 规则核对（origin/main 8a4bef40，12-07）
- 不打补丁（`inferencex-e2e/docs/PR_REVIEW_CHECKLIST.md:79`）：镜像必须 "run as shipped"，patch / monkey-patch / 覆盖容器文件 / 重建的引擎 wheel 都不行，除非有 `docs/waiver/<PR>.md`。→ 正式提交要求我们的改动已在官方 `vllm/vllm-openai-rocm` 镜像里（合入 main 或 Inferact 批准的分支镜像，`docs/MODELS.md` "Serving-image main-branch policy"）；我们自建的 nightly+main+cherry-pick 镜像只能用于开发 / 复现。
- 启动参数与 env 需写进已合入的 vLLM 官方 recipe（Check 3）。
- GSM8K ≥ 0.90（`infx/evals/thresholds.yaml` 默认）且不比同 cohort 显著差（Check 2b）。
- DSpark：任意草稿长度可选，必须用合成接受；但 recipe 不能写死 `synthetic_acceptance_length`，由 srt connector 注入黄金值（`AGENTS.md:90`、`infx/golden_al_distribution/README.md`）。k=2 thinking_on = 2.43。
- 主机 KV 层：4/8 GPU → 上限 1.5 TB，800 GB 合规（`docs/MODELS.md` KV offloading policy）。
- 精度：DSV4.1 没有专门的精度表；唯一的先例是 Kimi K3.1 week-1 表（`docs/MODELS.md`）：MoE A4W4 允许、dispatch MX 量化允许、**MoE combine 与 AG/RS 必须 BF16**（理由写的是 "AMD 没有 W4A8 MoE kernel"，DSV4.1 官方 recipe 用 CK a8w4）。
- 草稿精度（`CONTRIBUTING.md:38,112`）：草稿权重 / 激活 / 计算不得量化到出厂精度以下。我们的 a4w4（`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4`，d_a4w4_dispatch 头注释写明也作用于 DSpark 草稿 MoE E128 top3）会把草稿 MoE 激活量化到 FP4 → 高风险。

### 3.1 FP8 MoE combine（第 3 + 4 项）合规结论（12-07 逐条核对 origin/main 8a4bef40 原文）
结论：**按现行条文，DSV4.1 使用 FP8 MoE combine 不被禁止；条件是 Check 2 精度评测通过（gsm8k ≥ 0.90 且不比同 cohort 显著差），且功能在官方镜像中、写进已合入的 vLLM recipe。** 依据：
1. 唯一写明 "MoE combine: Must match native (BF16)" / "AllReduce / AG / RS: Must match native (BF16)" 的表，标题是 `### Kimi K3.1 Pro week-1 precision policy`（`inferencex-e2e/docs/MODELS.md:135-147`），首句 "Agreed by the vLLM and SGLang communities for week-1 official AgentX results"；DSV4.1 的模型行（MODELS.md:167）没有引用任何精度政策（Kimi 行引用了该表）。
2. 通用的通信精度条文只有 "## all-reduce policy"（MODELS.md:35-41）："New models must not use integer-quantized all-reduce, including INT4, INT6, and INT8."——只禁整数量化；FP8（e4m3 浮点）不在其列（verifier Check 8(c) 同义）。
3. `.github/codeowner-signoff-verify-prompt.md` Check 8（:424-430）："making the SAME computation run faster is fair game. Target/verifier FLOPs at lower precision are fine when evals pass under Check 2's cohort comparison"。
4. Check 2(b)（:186-196）：与最近 cohort 比，`reference_em_strict - candidate_em_strict > 2 * sqrt(se_candidate^2 + se_reference^2)` 即 FAIL；`infx/evals/thresholds.yaml` 无 DSV4.1 覆盖 → gsm8k 默认 0.90。
5. 另：Check 10（镜像原样运行，不得打补丁）与 Check 3（参数写进已合入的上游 recipe）同样适用于本项。
此前"按 Kimi 表很可能不合规"的说法不准确（把 Kimi 专属表套到了 DSV4.1），以本节为准。
