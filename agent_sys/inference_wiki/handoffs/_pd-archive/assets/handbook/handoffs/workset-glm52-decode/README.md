# GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset

## Purpose

Worked example of **operator extraction**: turning decode-loop profiles into an *operator workset* that a kernel
optimizer (a human, an agent, KernelForge) can work on one operator at a time. The workset holds, per operator: a
definition (axes, dtypes, inputs/outputs, a torch reference), the shapes it is called with at the live operating
point, how often per decode iteration, the probability of each shape, and the operator's share of the iteration.

Instance: GLM-5.2-MXFP4 decode leg of a PD deployment (TP4 / attention-DP4 / EP1, EAGLE MTP steps 5 / draft tokens 6 /
topk 1, DSA sparse
attention, fp8 KV, MI355X / gfx950), built 2026-10-15 (dataset) and measured 2026-10-19 (four batch-size support
points). Output: a FlashInfer-Trace ("fib", flashinfer-bench) dataset with **13 definitions / 80 workloads**, a
per-operator share table weighted over a batch distribution, and an expected decode iteration of **59.4 ms**
(TPOT ~16.4 ms at simulated accept length 3.61). It was the direct input (shapes, blobs, scored-case weights) of three
later KernelForge campaigns (handoff:kf-campaign-sparse-mla, handoff:kf-campaign-indexer, handoff:kf-campaign-moe-mxfp4);
the three after them (fused indexer, DCP sparse, DCP indexer) generated synthetic inputs inside their drivers instead.

Transferability: the 8-step recipe, the attribution method and the traps are model-agnostic [agnostic]; the
iteration structure (draft x4 -> verify -> draft-extend) is [arch:MTP]; the indexer / sparse-MLA definitions are
[arch:DSA]; the MXFP4 MoE reference is [arch:MoE, MXFP4]; the numbers are [specific].

Takeaway for a new model, in one paragraph: **time weights come from graph-ON profiles, shapes from an eager twin in
the same run, and the shape probabilities from the LIVE batch distribution at the target concurrency** — measure
that last one, do not assume it. GLM-5.2 got the first two right and the third wrong: the workset assumed ~9
requests per rank (N(9, 5/3), a stated assumption) and KF campaigns tuned bs 8-14; the live decode later ran
4.6-5.4 per rank with bs <= 8 in 88-93 % of samples, so much of the e2e gain must have come from shapes nobody scored
[inference: per-kernel in-model attribution was never measured]. Prove each reference equals production on real tensors
(the MoE reference scored 13.0 / 12.8 dB against the production aiter path of a later image), state
non-kernel shares explicitly (RCCL communication was 17.1 % — no kernel definition recovers it), and measure shares at
the distribution's support points (bs=4 shares did not carry to bs 8-14: indexer 5.1 % -> 12.4 %).

## Interface

What the workset is (layout = FlashInfer-Trace dataset; generator `items/codes/gen_workset.py`, stdlib only,
deterministic seed 20261015, ~117 MB peak RSS):

```
dataset/
  definitions/<op_type>/<name>.json        one operator: axes (const|var), inputs/outputs (shape by axis names,
                                           dtype), tags, constraints, torch `reference` with run(...)
  workloads/<op_type>/<name>.jsonl         one Trace line per workload: {"definition", "workload": {"uuid",
                                           "axes": {var axis values}, "inputs": {name: random|safetensors|scalar}},
                                           "solution": null, "evaluation": null}
  blob/workloads/<op_type>/<name>/*.safetensors   value-sensitive inputs (see below)
  glm52_workload_meta.json                 batch model, context model, and per workload uuid the list of "uses":
                                           {phase, bs_graph, probability, calls_per_iteration[, context]}
```

Examples (copied from the exported dataset): `items/codes/example_definition_sparse_mla.json` (unchanged),
`items/codes/example_workloads_sparse_mla.head.jsonl` (first two lines), `items/codes/glm52_workload_meta.excerpt.json`
(batch and context model complete, two workload entries).

Tags on every definition: `stage:decode`, `model:glm-5.2-mxfp4`, `tp:4`, `dp_attention:4`, `ep:1`, `gpu:mi355x`,
`framework:sglang-0.5.19.dev20260917+ga9fb1c3238`, `status:draft` (+ `phase:<target_verify|draft_extend|draft_decode>`
on phase-specific ops, `quantization:*`, `sparse:topk`, `fused` where relevant; the GEMM definitions carry no phase tag). Tag the parallel layout and the framework version:
the same op has different shapes per layout and different production kernels per image (Watch out 6).

Inputs are `random` unless values change the work or the numerics; these are **blobs**:

| input | why it cannot be random |
|---|---|
| DSA sparse-MLA `sparse_indices` | must be valid global slots inside each request's pages (gather pattern = cost) |
| DSA indexer `seq_lens`, `block_table` | context per row drives the indexer's cost; rows of a request have causal lengths L+1..L+6 |
| MoE `topk_ids`, `topk_weights` | routing decides which experts stream; column 8 is always the fused shared expert 256 (weight 1.0) |
| MXFP4 UE8M0 weight scales (76 MB blob, md5 `3619ef0f928df3d5a8ca72bd2f470b29`) | random int8 exponents give NaN / huge values; generated with exponents 2^-9..2^-1 |

Scripts (in `items/codes/`, desensitized copies, logic unchanged; provenance in `items/codes/POINTER.md`):

| script | role | CLI |
|---|---|---|
| `gen_workset.py` | batch model (Monte Carlo) + definitions + workloads + blobs + meta | `python3 gen_workset.py --out DIR [--mu 9 --sigma 1.667 --lo 4 --hi 14 --min-prob 0.005 --ctx-samples 2 --seed 20261015]` |
| `kernel_shapes.py` | graph-OFF trace -> per kernel: phase, launching op, Input Dims | `python3 kernel_shapes.py TRACE.json.gz --iterations N` |
| `analyze_sweep.py` | one measured point -> us/iteration per definition per phase | `python3 analyze_sweep.py RUN_DIR --json OUT.json` |
| `live_batch_hist.py` | NEW helper (not run on GLM-5.2): per-rank decode batch histogram from a live decode log | `python3 live_batch_hist.py decode.log [--since HH:MM:SS --until HH:MM:SS]` |
| `moe_mxfp4_oracle_fix.py` | the corrected MXFP4 activation-quant rule (aiter-exact) vs the workset's original | import |
| `fib_rocm_validate.sh` | fib structural validation + reference execution on ROCm (CUPTI stub) | `bash fib_rocm_validate.sh DATASET` |

Downstream contract: KernelForge does not read fib. Each definition was converted into a KF task (kernel file copied
from the image + protected `driver.py` + `graph_harness.py` + `data/` blobs from this workset + `program.md` + SNR
gate); see handoff:kf-campaign-sparse-mla and pdx:kf-decode-overlay. The workset supplies shapes, routing/index blobs,
scored-case weights (bs10 + bs12 = 91 % of mass were scored, bs8/bs14 timed but unscored) and in-model per-call
anchors.

## Boundary

| covered | not covered |
|---|---|
| decode leg only, one parallel layout (TP4 / attn-DP4 / EP1, DPA) | prefill (no prefill workset exists); DCP4 decode (different kernels: `triton_sparse_mla_decode_splitk`, EP4 MoE — the DPA definitions do not apply) |
| 13 kernel definitions = 75.1 % of attributed iteration kernel time | communication 17.1 %, glue 3.7 %, indexer prologue + projections 2.2 %, rope/qk-norm/kv-write 1.4 %, dense MLP + eh_proj 0.6 % |
| shapes exact for the matched deployment and image (sglang 0.5.19, v0519-based image) | later images route some shapes to other kernels (indexer rows <= 48 -> fused gfx950 indexer in the upstream v0.5.21 ROCm image and the 0.5.22 overlay [code read]) |
| references execute on every workload (80/80) | no reference was checked against production at export (checked later per KF task: MoE 13 dB); no baseline Solutions (production kernels wrapped as fib Solutions = TODO-3, not done) |
| structure validated by fib; references run through fib's evaluator | fib cannot time solutions on ROCm (CUPTI); KF does its own graph-replay timing |
| batch distribution: an assumption (user-specified "4-14, normal"); context: lognormal fitted to one reference log | the live distribution (measured later, 4.6-5.4 per rank) was never fed back into the workset |
| synthetic KV values, uniform-random routing in workloads | real routing imbalance; real index sets (captured only later, for the DCP indexer) |

## How to run

The 8-step recipe (model-agnostic shape; GLM-5.2 instance in the right column). `items/command` has the commands
with placeholders.

| # | step | output | GLM-5.2 instance | trap it guards |
|---|---|---|---|---|
| 1 | **Pin the deployment** from the running server's `server-info` JSON | layout, spec config, KV dtype/page, backends, captured graph bs list, `max_total_num_tokens` | TP4/DP4/EP1, EAGLE 5/6/1, fp8_e4m3 KV page 64, `attention_backend=dsa`, `dsa_{prefill,decode}_backend=triton`, `dsa_topk_backend=sgl-kernel`, `speculative_attention_mode=prefill`, `--disable-custom-all-reduce`, graph bs 1..8,10,12,...,64, 2,226,368 tokens/rank | requested != ran: read back resolved args, not the launch line |
| 2 | **Write the iteration structure** (which forwards one decode step pays, in which mode) | phases + calls/iteration per op | draft DECODE x4 (1 tok/req) -> TARGET_VERIFY (6 tok/req) -> DRAFT_EXTEND_V2 (6 tok/req); verify and extend take the **prefill** attention path (`deepseek_v2.py:dispatch_attn_forward_method`) | an MTP model's "decode" is mostly verify-phase prefill-like shapes |
| 3 | **Batch model -> kernel shapes** | per-rank B distribution -> bs_graph distribution -> rows per op | bs_graph = snap_up(max over DP ranks of B) (DP padding MAX_LEN + captured list); verify/extend T = 6 bs_graph; MoE/router rows G = 4 T (DP all-gather); draft decode T = bs_graph, G = 4 bs_graph | **measure B live** (Result 3): the assumed N(9, 5/3) was wrong |
| 4 | **Context model** for context-dependent ops only | per-request context samples | only the DSA indexer depends on context: lognormal median 236,928, p90 555,093, per-rank cap 2,169,216 (fitted to one decode log that later disappeared) | keep the source log with the workset |
| 5 | **Measure each bs_graph support point** with the in-process decode bench (pdx:tools; handoff:tool-inprocess-step-bench) | graph-ON profiler window (time) + eager window in the same run (launching op + Input Dims) + shape capture + DeviceTimer | 4 points s8/s10/s12/s14 + context control c12 + one repeat; 36 measured iterations, 5 warmup, graph-ON window iters 12-14, eager window 22-23, shape capture 23 | gate every point on `graph_execution_counts` (target = draft = draft_extend = 34 of 36 here), not on the flag |
| 6 | **Attribute kernels to definitions** (`analyze_sweep.py`) | us/iteration per (phase, definition) per point; weighted = sum_b P(b) value(b) | eager kernels classified by launching op + dims; graph-ON time split by eager proportions; draft decode (invisible in graph-ON traces) = eager split scaled to the DeviceTimer graph-ON median | audit unclassified / generic kernel names before trusting shares |
| 7 | **Generate the dataset** (`gen_workset.py`) | definitions + workloads + blobs + meta | 13 definitions / 80 workloads; regeneration byte-identical (56 files) | value-sensitive inputs as blobs |
| 8 | **Validate** | structure + every reference executes; then "reference == production" on real tensors | `flashinfer-bench validate --disable-gpu` 13/13 ok; references 80/80 ok (max 11.6 s / 54 GB per workload); reference-vs-production was done only later, per KF task | "reference executes" is not "reference is right" (Result 5) |

Cheap analysis before any GPU time (do these first; each can change what you measure):

1. **Live batch distribution.** From the target deployment's decode log or `/metrics`, histogram per-rank running
   requests at the target concurrency (`live_batch_hist.py`), then derive bs_graph (padding rule + captured list —
   read `DpPaddingMode` and the cuda-graph runner's max-DP-batch logic in the engine version you run). If the
   distribution's support is not where you would measure, nothing downstream is valid.
2. **Code path per op at each row count.** Read the dispatch for the op (serena/LSP: e.g. `Indexer.forward_cuda`
   in sglang) for thresholds that switch kernels by row count or mode. GLM-5.2: DECODE / TARGET_VERIFY calls with
   1..48 rows go to the gfx950 fused indexer (`gfx950_fused_indexer.py` `MAX_ROWS = 48`; gate
   `dsa_indexer.py` `_gfx950_fused_decode`, which also declines for draft-extend, forced-unfused top-k, CP, LoRA,
   page size != 64) and return before `_get_topk_paged` — a definition built on the paged path never sees them.
   Split a definition wherever the production kernel changes.
3. **Production numerics.** For each quantized op, read the production quantizer (aiter source) and write the
   reference from it; test bit-exactness on real tensors before export (`moe_mxfp4_oracle_fix.py`).
4. **Non-kernel share.** Read off the profile what is communication / glue and state it; decide whether a different
   lever (custom all-reduce, fusion, layout) is the better target than any kernel (pdx:decode-step-anatomy).
5. **Upstream.** Search flashinfer-bench for existing definitions of the op (the indexer definition follows upstream
   `dsa_topk_indexer_fp8_h64_d128_topk2048_ps64`, here with 32 heads), and the engine's issues/PRs for the op's
   kernel (GLM-5.2 examples, opened later: sglang #47278 sparse MLA, from the KF campaign that used this workset;
   #47276 gfx950 fused indexer, from a later campaign with synthetic driver inputs). Search:
   `gh pr list -R sgl-project/sglang --search "<kernel or op name> gfx950" --state all`.

Decision rule (guidance): an operator is worth a KF campaign when its weighted share at the **live** distribution
times a plausible speedup clears the e2e noise band (~3 % run/node spread on GLM-5.2 PD AgentX). The fused indexer
was picked by step-count share instead; its expected saving (~0.57 ms, ~1.4 % of a ~40 ms iteration) stayed below the
noise band and no e2e change was measurable (handoff:kf-campaign-fused-indexer).

## Result

### 1. Weighted iteration and TPOT (measured 2026-10-19; profiled single runs, rank 0) [experiment]

| bs_graph (per rank) | P (assumed model, renormalized) | t_iter median ms | point (global bs, ISL) |
|---|---|---|---|
| 8 | 2.0 % | 52.55 | s8 (32, 230000) |
| 10 | 42.3 % | 56.64 | s10 (40, 210000) |
| 12 | 48.7 % | 61.46 | s12 (48, 180000) |
| 14 | 6.9 % | 63.18 | s14 (56, 155000) |

E[t_iter] = **59.36 ms**; TPOT = E[t_iter] / accept length = **16.44 ms** at 3.61 (16.67 ms at the deployment's observed
3.56). Weighted per phase (us/iteration): target_verify 51782, draft_extend 2129, draft_decode 4827, draft_glue 44,
other 379 (sum 59161). Realized accept length in the bench 3.778 at every point (simulated acceptance). The deployment
being matched had ITL p50 13.3 ms.

Repeatability: one pair (c12 vs its smoke repeat, same settings, different jobs): t_iter 58.53 vs 58.72 ms (0.3 %),
target-verify ops within ~1 %, but all-phase communication 10.0 vs 11.0 ms. Treat single non-monotonic values (draft
bf16 MoE, draft lm_head, communication vs bs) as noise.

### 2. Per-operator time and share (us per iteration, all phases) [experiment]

| definition (or non-exported item) | bs 8 | bs 10 | bs 12 | bs 14 | weighted | share | bs 8->14 |
|---|---|---|---|---|---|---|---|
| `moe_mxfp4_routed_topk9_e257_h6144_i512` | 13453 | 14111 | 14914 | 15242 | 14568 | **24.6 %** | +13 % |
| communication (RCCL all-gather / reduce-scatter; not exported) | 8948 | 10411 | 9614 | 11892 | 10096 | **17.1 %** | +33 % |
| `dsa_sparse_mla_fp8_h64_ckv512_kpe64_topk2048_ps64` | 7035 | 7069 | 9086 | 9058 | 8189 | **13.8 %** | +29 % |
| `dsa_topk_indexer_fp8_h32_d128_topk2048_ps64` | 5893 | 7422 | 7350 | 7172 | 7339 | **12.4 %** | +22 % |
| `gemm_bf16_n6144_k16384` (o_proj) | 3718 | 4048 | 3999 | 4241 | 4031 | 6.8 % | +14 % |
| `mla_absorb_bmm_fp8w_h64` (W_UK + W_UV) | 2175 | 2519 | 2479 | 2589 | 2497 | 4.2 % | +19 % |
| glue: elementwise/cat/copy/argmax/sampling (not exported) | 2132 | 2057 | 2297 | 2166 | 2183 | 3.7 % | +2 % |
| `gemm_bf16_n16384_k2048` (q_b_proj) | 1490 | 1494 | 2249 | 2209 | 1911 | 3.2 % | +48 % |
| `moe_bf16_routed_topk9_e257_h6144_i512` (draft MTP layer) | 1568 | 1266 | 2318 | 1634 | 1810 | 3.1 % | +4 % |
| `gemm_bf16_n2624_k6144` (qkv_a) | 1064 | 1203 | 1413 | 1427 | 1318 | 2.2 % | +34 % |
| `gemm_bf16_n256_k6144` (router) | 651 | 692 | 988 | 996 | 857 | 1.4 % | +53 % |
| rope / qk-norm / kv-write (not exported) | 766 | 751 | 881 | 856 | 822 | 1.4 % | +12 % |
| `fused_add_rmsnorm_h6144` | 757 | 789 | 779 | 814 | 785 | 1.3 % | +8 % |
| indexer prologue (q/k quant, hadamard, k_norm, rope; not exported) | 724 | 733 | 716 | 766 | 727 | 1.2 % | +6 % |
| `moe_routing_sigmoid_bias_topk8_e256_shared1` | 715 | 716 | 733 | 716 | 724 | 1.2 % | +0 % |
| indexer projections (wq_b / wk / weights GEMM; not exported) | 552 | 557 | 567 | 567 | 562 | 1.0 % | +3 % |
| `gemm_bf16_n38720_k6144` (lm_head shard) | 371 | 289 | 557 | 323 | 423 | 0.7 % | -13 % |
| dense MLP layers 0-2 (not exported) | 214 | 198 | 216 | 253 | 211 | 0.4 % | +19 % |
| draft eh_proj GEMM (not exported) | 101 | 72 | 140 | 88 | 107 | 0.2 % | -13 % |

Exported definitions cover **75.1 %** of attributed iteration kernel time. Context control at bs 12: ISL 110K -> 180K
moved t_iter 58.53 -> 61.46 ms; the indexer +2784 us/iter accounts for nearly all of it (communication -409, draft bf16
MoE +212, MXFP4 MoE +125, glue +83, lm_head +59 — within noise).

### 3. The wrong batch model (assumed vs live) [experiment + code read]

| | source | per-rank decode bs | consequence |
|---|---|---|---|
| assumed (workset) | user-specified "running requests 4-14, normal"; modelled as round(N(9, 5/3)) clamped [4, 14], independent per rank | P(B) peaks at 9 (23.6 %); bs_graph 8 / 10 / 12 / 14 = 2.0 / 42.3 / 48.7 / 6.9 % | KF campaigns timed bs 8-14 (T = 48..84 rows; MoE M = 192..336) and scored only bs10 + bs12 |
| live, KF off (kfa1 decode log, 1 h window, sglang 0.5.22 same-node P4D4, AgentX C56) | 7158 samples | **mean 5.38**; bs <= 8 in **88.3 %**; hist 1:525 2:617 3:748 4:941 5:1016 6:954 7:893 8:630 9:364 10:208 11:118 12:60 ... | |
| live, KF on (kfb2) | 8468 samples | **mean 4.60**; bs <= 8 in **92.9 %**; hist 1:799 2:1127 3:1202 4:1293 5:1277 6:1036 7:703 8:431 9:271 ... | KF indexer engaged only for 60..120 rows (bs 10-20); MoE KF for gathered M 120..432; sparse MLA on all rows 6..144 |

The DPA e2e A/B still gave TPOT 14.7-15.3 -> 11.2-11.3 ms (-24 % mean, -32 % p90; crossed over two nodes). Since
sparse MLA engaged at every row count and MoE KF covered M 120..432 (bs_graph 5..18), the gain must have come largely
from small-bs shapes the campaigns did not score [inference; per-kernel in-model attribution was never measured,
handoff:kf-overlay-integration]. Rows <= 48 do not reach the paged indexer at all on the later images:
`Indexer.forward_cuda` sends DECODE / TARGET_VERIFY with 1..48 rows to `Gfx950FusedIndexer` (MAX_ROWS = 48) [code read
of the 0.5.22 overlay source and of the upstream v0.5.21 image; whether the v0519 image the workset matched has this
path was not checked] — the workset's indexer definition does not describe the dominant live path on those images. Caveat: the live numbers
come from a later stack (sglang 0.5.22, C56) than the deployment the workset matched (v0519, C40); the workset was never
regenerated with them.

What the workset's own padding rule would make of the live histograms [inference: computed here from the recorded
histograms, ranks drawn independently, snap_up(max of 4) on the captured list; not measured, and whether the 0.5.22
stack pads every rank to the max was not re-read]:

| live histogram | bs_graph <= 8 | 10 | 12 | >= 14 | vs assumed model |
|---|---|---|---|---|---|
| kfa1 (KF off) | 60.9 % | 25.2 % | 9.2 % | 4.6 % | assumed: 2.0 % / 42.3 % / 48.7 % / 6.9 % |
| kfb2 (KF on) | 74.5 % | 17.4 % | 5.3 % | 2.8 % | |

Even with padding to the max, the mass sits at bs_graph <= 8 — outside the scored cases (bs10 + bs12) of every KF
campaign. Values are exact (CDF^4) over the recorded histograms; `items/codes/live_batch_hist.py` does the same
computation by Monte Carlo from a decode log (expect +-0.1 point).

### 4. Shares do not carry across batch sizes [experiment]

| operator | phase 1: bs=4/rank, ISL 110K (38.4 ms iteration, one profiled run) | phase 2: weighted over bs 8-14 (59.4 ms) |
|---|---|---|
| MXFP4 MoE | 27.4 % | 24.6 % |
| communication | 13.7 % | 17.1 % |
| sparse MLA | 12.5 % | 13.8 % |
| o_proj | 9.1 % | 6.8 % |
| top-k indexer | 5.1 % | 12.4 % |
| exported coverage | ~73 % | 75.1 % |

The indexer's share more than doubled (context grew too: 110K vs 155-230K per point), o_proj's fell. The phase-1
HANDOFF had warned "do not extrapolate these shares to bs 10-14": M grows 2.5-3.5x, MoE tiles, hipBLASLt solutions and the
comm/compute balance all change with M. On a new model, measure each support point of the live distribution.

### 5. References and tolerances [experiment, by the downstream KF tasks]

"Production" here is the KF tasks' image (upstream sglang ROCm v0.5.21: sglang 11bfd868, aiter e7d2453), not the v0519
image the workset was built against; the tasks compared their own fp32 oracles (workset reference semantics, adapted
where stated) with a pristine copy of the production kernel that was first proven equal to the image's kernel.

| definition | workset reference | reference vs production | gate used downstream | pristine production vs gate |
|---|---|---|---|---|
| MXFP4 MoE | fp32 MoE on dequantized MXFP4 weights; activation quant `2^(floor(log2 amax) - 2)` | **No: 13.0 / 12.8 dB vs production** (bs10 / bs12). Fixed in the KF oracle: aiter HIP activation quant = `2^ceil(log2(amax/6))` + round-to-nearest-even — 100 % of 55,296 group scales and all 1,769,472 elements bit-exact | SNR >= 30 dB vs fixed fp32 oracle | 46.29-46.30 dB (bs8/10), 50.55-50.71 dB (bs12/14); output not bitwise reproducible (bf16 atomics; run-to-run 55-56 dB) |
| sparse MLA | fp32 gather + softmax over fp8 latent KV, -1 = padding | agrees only to production precision (see last column); not bitwise. (Driver per-call time matched the in-model profile, ~89 / 114 us — a timing anchor, not a numerics proof) | SNR >= 25 dB (default 30 would reject production) | production split-K path scores only 26.5-27 dB at bs8/10, 36.5 dB at bs12/14 |
| top-k indexer | fp32 relu(q K^T) weighted sum + topk per row | consistent: production scores 100-155 dB against it (oracle adapted: K dequantized from the same writer with `preshuffle=False`; scores compared, not index sets). Pristine copy == image kernel: logits bitwise equal over [0, L), top-k **sets** equal (order nondeterministic) | score-based SNR >= 60 dB (true top-2048 scores vs scores at returned tokens); 30 dB would admit recall ~0.85 | pristine 100-155 dB, recall 0.99996-1.0 |
| fused / DCP indexers (later tasks) | — | exact slot-set equality (+ identical K-write bytes for fused) | exact (100 dB), gate 60 | exact |
| GEMMs, absorb BMM, rmsnorm, routing | fp32 matmul / einsum / rmsnorm eps 1e-5 / biased sigmoid top-8 + shared append | not checked against production (no campaign) | — | — |

MoE oracle variants (end-to-end SNR vs production, activation rule fixed to the aiter rule, intermediate rule varied):
ceil(amax/6)+RNE 46.3 / 50.7 dB; Quark-even+RNE 21.1 / 21.3 dB; workset rule 16.9 / 16.8 dB; no quant 16.2 dB (bs10 /
bs12). Confirmed unchanged: low nibble = even element; gate rows first (up-first scores 2.0 dB); SiLU(gate)*up; top-k
weight after GEMM2; shared expert 256 as a normal expert. `routed_scaling_factor` 2.5 is excluded (applied outside the
kernel; placement not pinned on the aiter path). fib random weights are unscaled -> MoE outputs reach |x| ~1e5 (mxfp4) /
5e5 (bf16): use rtol / SNR, not atol.

### 6. Shape distribution per definition (assumed model; per rank) [code read of the generator]

| definition | var axis | bs_graph 8 / 10 / 12 / 14 | phase, calls per iteration | live (bs 1-8) would be |
|---|---|---|---|---|
| MXFP4 MoE, routing, router GEMM | seq_len / M = 24 b | 192 / 240 / 288 / 336 | verify, 75 (MoE layers) | 24..192 |
| draft bf16 MoE, lm_head shard | 24 b (extend), 4 b (draft decode) | 192..336; 32 / 40 / 48 / 56 | draft_extend 1; draft_decode 4 | 24..192; 4..32 |
| sparse MLA | num_tokens 6 b; 34,787 pages | 48 / 60 / 72 / 84 | verify 78, extend 1 | 6..48 |
| top-k indexer | rows 6 b, ctx sampled (2 draws per b) | 48 / 60 / 72 / 84 | verify 21 (layers 0,1,2,6,10,...,74), extend 1 | 6..48 (fused path on 0.5.22) |
| o_proj / q_b / qkv_a GEMMs | M 6 b; b in draft decode | 48..84; 8..14 | verify 78, extend 1, draft decode 4 | 6..48; 1..8 |
| absorb BMM W_UK (k192 n512), W_UV (k512 n256) | num_tokens 6 b | 48..84 | verify 78 each | 6..48 |
| fused add-rmsnorm h6144 | 6 b | 48..84 | verify 156 | 6..48 |

Structure facts read off the shape capture: indexer on 21 of 78 layers; MoE top-9 = 8 routed + fused shared id 256
(weight 1.0) over 257 experts; target MoE MXFP4 a4w4 (aiter `gemm1_a4w4` / `gemm2_a4w4`), draft MoE **bf16** (CK
`ck_moe_stage1/2`); attention linears bf16; MLA absorb weights fp8; sparse MLA triton split-K (KV_SPLITS 2);
`qk_scale 0.0902 = 0.0625 * log2(e)`; only the indexer's shapes depend on context.

### 7. Dataset validation [experiment]

fib 15618a67 in the production container: `validate --disable-gpu` 13/13 definitions ok (layout, definition, workload,
solution, trace), 80 workloads valid, only warning "no baseline solution". All 80 references executed through fib's own
evaluator path (`resolve_evaluator(def).build_baseline`, incl. the DSA-indexer evaluator's fp8 K-cache packing): outputs
finite and non-zero; indexer indices reachable (in block table, < seq_len), no duplicates, valid count = min(L, 2048);
max 11.6 s and 54 GB per workload.

## Environment

- Hardware: MI355X x8 (gfx950) burst nodes on `<cluster>`, GPUs 4-7 for a TP4 decode leg.
- `${IMAGE}`: SGLang v0.5.19-based ROCm image + local patches; sglang `0.5.19.dev20260917+ga9fb1c3238`, aiter
  `4ad99832823dde2315b361cbd3b54b1c5c12acd5`, torch `2.9.1+rocm7.2.0`, triton 3.7.0. flashinfer-bench 15618a67.
- `${MODEL_DIR}`: GLM-5.2-MXFP4 (408 GiB, 78 layers + 1 MTP layer).
- Bench: in-process decode bench fork (tool 3) with phase-2 additions: no-arg `initialize_*_config()`,
  `can_run_decode_cuda_graph` set in `prepare_dp_metadata` (else graphs captured but never replayed), opt-in shape
  capture, DeviceTimer per-call samples, `--eager-window START NUM`.
- Later stacks referenced in Result 3/5: sglang 0.5.22 overlay image (live batch, KF e2e), sglang 11bfd868 / aiter
  e7d2453 image (KF task validation).

## Watch out

1. **The batch model is the workset's foundation and it was an assumption.** Derive per-rank B from the live decode log
   at the target concurrency; re-derive after any stack change (MTP depth K5 -> K3 changes rows per request; decode
   mem fraction / max-running / admission policy change B).
2. **Reference executes != reference is right.** The MoE reference passed fib (80/80 executed) and still scored 13 dB
   against production (the aiter a4w4 path of the later v0.5.21 image). Prove pristine == production on real tensors (bitwise where possible) before scoring anything.
3. **Comm is a top item but not a kernel** (13.7 % at bs 4, 17.1 % weighted; the matched deployment ran
   `--disable-custom-all-reduce`, so collectives went through RCCL). Report it so KF is not expected to recover it.
4. **Profiled single runs.** Rank 0 only, profiler on, 36 iterations; not latency measurements. One repeat pair.
5. **Graph-ON traces miss the draft-decode graph's kernels** (hipGraphLaunch correlating to 0 kernels; cause not established;
   the ROCm graph packet-capture setting in Open directions is an untested candidate); that phase is DeviceTimer-scaled
   and the noisiest.
6. **Definitions are image-version specific.** The same op changed kernels between images (indexer rows <= 48 ->
   fused gfx950 path; DCP layout uses different sparse/indexer kernels). Tag `framework:` and re-check the dispatch
   per image before reusing a definition.
7. **Labels can mislead**: the analyzer calls the (N=38720, K=6144) GEMM "draft lm_head" in every phase; inside
   target_verify it is the target lm_head.
8. **Attribution is name-rule based** (`classify` in `analyze_sweep.py`): rules are model-specific; a teammate saw regex
   bucketing misattribute (`coop_topk_kernel` -> MoE). Audit "other gemm" / glue rows each time.
9. **fib on ROCm**: fib imports CUDA `flashinfer` only for CUPTI timing; a raising `flashinfer.testing` stub makes
   validate / reference execution work; timing solutions needs a CUDA-event timer (not built).
10. **Weight-load straggler** (TP0/TP3 ~2x TP1/TP2, 475-564 s vs 176-256 s, page-cached; cause not investigated) and
    first-point graph capture 260-271 s vs ~11 s warm: budget node time per point (10-16 min) accordingly.
11. Simulated acceptance: TPOT here is a speed number only, no correctness claim.

## Open directions

- **Regenerate the workset from the live distribution** (bs 1-8 dominant) and re-score the existing KF candidates on
  it; never done. Cheap first step: `live_batch_hist.py` on the base decode log + `gen_workset.py --mu/--sigma` (or
  replace the Normal model by the empirical histogram — the generator's `batch_distribution` is the only function to
  change).
- **Split definitions at kernel-switch thresholds** (fused indexer rows <= 48 vs paged path; MoE M ranges where aiter
  picks different tile configs). Read the dispatch code first (LSP/serena), then add one definition per path.
- **TODO-3: production kernels as fib baseline Solutions** + a ROCm (CUDA-event) timer for fib, so an optimizer starts
  from a measured per-workload baseline. Not started.
- **Per-kernel in-model profile after KF** (never taken; the post-KF decode iteration split is unknown). On ROCm 7.x a
  teammate saw 1,937 kernels per verify step with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (second-hand; overhead not A/B'd)
  — a candidate method for graph-ON live attribution.
- **Communication as a lever**, not a kernel: custom all-reduce on the decode leg, comm/compute overlap, or a layout
  with fewer collectives. Measure its share at the live distribution first.
- **Alternative extraction path**: the AKLR (formerly SIKL) repo's export (`AKLR_EXPORT=1`, `python -m aklr export`)
  records every call reaching an AKLR `@api` / proxied aiter entry point — exact shapes, but counts are Python dispatches
  (graph replays uncounted), so use it for the shape set and the profile for time weights (handoff:tool-perop-microbench).
- **Real routing / real indices**: capture real MoE routing and index sets from a live server (overlay dump hook with
  `--disable-cuda-graph`, as done later for the DCP indexer) — synthetic inputs hid a selector-cap overflow there.
- Flip conditions on a new model: if attention is dense (no indexer), context dependence moves to attention itself;
  without MTP the verify/extend phases vanish and decode rows = bs; with EP > 1 MoE rows per rank shrink and a2a
  dispatch/combine join "communication".

## Related

- handoff:profile-decode-side-prefill-shapes (phase 1: bs=4 profile this workset grew from)
- handoff:tool-inprocess-step-bench (the bench used in step 5), handoff:decode-bench-tools-overview
- handoff:kernel-profiling-overview
- handoff:kf-campaign-sparse-mla, handoff:kf-campaign-indexer, handoff:kf-campaign-moe-mxfp4 (consumers of this workset);
  handoff:kf-campaign-fused-indexer (synthetic inputs; the small-row path this workset missed), handoff:kf-overlay-integration
- handoff:tool-perop-microbench (AKLR export as an alternative shape source)
- pdx:decode-step-anatomy, pdx:kf-decode-overlay, pdx:kernels, pdx:model-intake, pdx:measurement-discipline,
  pdx:sim-acceptance-waiver, pdx:custom-ar-garble, pdx:mtp-depth

## Sources

- Phase-2 workset handoff (2026-10-15), §1-§8: deployment pin, batch/context model, phase-1 bs=4 table, TODO list.
- Pack-up decode-workset (2026-10-19): README, REPORT §1-§8, REPRODUCE §1-§5, notes.
- Generator and analyzer scripts of phase 2 (copied in items/codes).
- KF decode kernels e2e pack-up (2026-10-23): README, notes, results decode batch distribution and engagement.
- KF task validation records for moe_mxfp4 and indexer (2026-10-20), task program.md files (sparse_mla, moe_mxfp4).
- Research notes X-critic §1, T5 §1/§5/§6, T6 §2.3/§3.2, T4 I5.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).
