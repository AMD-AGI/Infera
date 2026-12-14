# Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only

Evidence class for this whole handoff: **code-read + second-hand**. We read the teammate's code, READMEs and
reports (four versions, 2026-08-26 .. 2026-10-30); we never ran this tool, and never on our v0.5.22 overlay stack.
Every number below is the teammate's record, copied exactly, with its source named in `## Sources`.

## Purpose

What it is. A **model-level micro-bench** that loads a model through SGLang's own `ModelRunner` (no server, no
scheduler, no HTTP), builds a synthetic decode (or prefill-chunk) batch, records every `nn.Module`'s *real* inputs
during one real forward via `register_forward_pre_hook(with_kwargs=True)`, then **replays each module standalone
inside its own CUDA graph**, times it, multiplies one representative layer per *layer kind* by the layer count, and
reconciles the sum ("roll-up") against a full-forward measurement: `ratio = roll-up / full forward`. Output is a
markdown report (Summary, Config, Versions, Memory, Hotspots, Per-layer-kind, Roll-up, Coverage, Not replayable,
and on DeepSeek-V4 / Kimi-K3 a Kineto "Top kernels" ranking with top-5 `target` marks).

It answers **"where inside a layer does the decode step go, per operator, with weights read cold, and which
operator shapes should a kernel author or KernelForge get"**. It does not answer "what does the serving stack
deliver" (use handoff:tool-fake-input-decode) or "what does a whole decode step with real MTP cost under
server-identical graphs" (use handoff:tool-inprocess-step-bench). Selection matrix: handoff:decode-bench-tools-overview.

Where it lives. Repo **AMD-AGI/SIKL, renamed AKLR on 2026-10-28 (PR #117)**; the GitHub name `AMD-AGI/SIKL`
still resolves. Path on main: `aklr/benchmarks/models/{glm52,kimi_k3,deepseekv4,muse_spark}/` + shared
`sglang_bench.py`, `kernel_breakdown.py`, `main.py`. The teammate feature branches that first carried it were
deleted on the remote (they survive only as stale `origin/*` refs in an older clone); the tool itself was merged to
main and moved twice (`benchmarks/models/glm52` -> `sikl/benchmarks/models/glm52` -> `aklr/benchmarks/models/glm52`).
Lesson [agnostic]: when a teammate's remote "looks deleted", check merged main under renamed paths and stale refs
in old clones first.

Transferability: method [agnostic]; layer tree, roll-up kinds, fake-state recipes [arch:MoE|DSA|MLA|MTP|hybrid-linear];
GLM-5.2 numbers [specific].

Takeaway for a new model: port it by writing one `<model>/model_bench.py` (layer kinds, op tree, ambient forward
state to re-scope, fake KV/state fill, memory accounting, server args) and copying the two `profile_*.py` entry
points; keep the shared plumbing. Then validate with **two** checks — `ratio` (catches missing work only) and the
server's **median ITL** at the same shape (catches mismeasured work) — before ranking any operator.

## Interface

Two CLI entry points per model (decode, prefill) plus a shared e2e entry, all run from the model's directory inside
an SGLang ROCm image; every SGLang `ServerArgs` flag passes through, the bench adds a few of its own; shapes are
exported through the AKLR recorder. Code pointer and copied key files: `items/codes/POINTER.md`; runnable sketch:
`items/command`.

### Entry points (AKLR main 33689332, 2026-10-30)

| file | role |
|---|---|
| `<model>/profile_decode.py` | one decode step: per-op graph timing, roll-up, report; `--full-step N`, `--trace`, `--export-only` (DeepSeek-V4) |
| `<model>/profile_prefill.py` | every chunk of one request's TTFT (chunk timeline from `--chunked-prefill-size` resolved by SGLang, / dp_size) |
| `<model>/model_bench.py` | per model: layer tree, input recording, batch/request setup, fake KV, memory section, server args |
| `sglang_bench.py` | shared: forward ctx, batch prep, `bench()` (graph), `bench_eager()`, `_capture`, seeded balanced MoE routing, lockstep checks, versions table |
| `kernel_breakdown.py` | shared: Kineto per-row kernel breakdown calibrated to graph time; `Ranking.targets()` top-5 |
| `main.py` | shared e2e stage: `python main.py <model> <decode|prefill> [flags] --result-json PATH` -> `{"tokens_per_s","latency_ms"}` (pinned real text, real chunked prefill, 256 teacher-forced decode steps) |

### Commands (verbatim from the teammate's READMEs; full set in `items/command`)

```bash
export PYTHONPATH=/sgl-workspace/aiter:/sgl-workspace/sglang/python   # require_aiter() fails on an empty namespace pkg
cd aklr/benchmarks/models/glm52          # required: the scripts `import model_bench`
python3 profile_decode.py  --model ${MODEL_DIR} --tp-size 8 --enable-dp-attention --dp-size 8 --ISL 100000 --CONC 64 --reps 20
python3 profile_prefill.py --model ${MODEL_DIR} --tp-size 8 --enable-dp-attention --dp-size 8 --ISL 100000 --reps 20 [--prefix-cache-hit 0.97]
# MTP (GLM-5.2 only): without SGLANG_SIMULATE_ACC_LEN throughput is "not reported"
SGLANG_SIMULATE_ACC_LEN=3.61 python3 profile_decode.py --model ${MODEL_DIR} --tp-size 8 --speculative-algorithm EAGLE \
  --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 --ISL 100000 --CONC 8 --reps 20
# shape export for kernel work
AKLR_EXPORT=1 AKLR_EXPORT_DIR=${WORK}/aklr_export python3 profile_decode.py ...   # then: python -m aklr export --language flydsl
```

### Flags (bench-own; every SGLang `ServerArgs` flag passes through)

| flag | default | script | meaning |
|---|---|---|---|
| `--ISL` | 4096 | both | input length per request |
| `--reps` | 50 | both | graph replays per operator |
| `--repeat` | 1 | both | timing passes, fastest wins |
| `--out` | auto | both | report path |
| `--CONC` | 1 | decode | **total** concurrency, split across `dp_size`, must divide evenly (DeepSeek-V4: several values in one load) |
| `--full-step N` | 0 | decode | time N whole steps under SGLang's own graphs and exit (CI uses 128) |
| `--trace` | off | decode | one eager step's kernels (top 35 printed) + chrome trace (rank 0, `--out` or `trace.json`) instead of op timing; gaps between kernels not real |
| `--export-only` | off | decode (DeepSeek-V4) | one eager forward per CONC to record AKLR Points; no timing |
| `--no-kernels` | off | decode (Kimi-K3) | skip the per-kernel breakdown under each hotspot row |
| `--prefix-cache-hit` | 0 | prefill | fraction of `--ISL` already cached |

Forced by the bench: `--disable-cuda-graph` (hooks need SGLang's graphs off; not under `--full-step`),
`--kv-cache-dtype auto` -> `fp8_e4m3`; Kimi-K3 adds `--trust-remote-code`; Kimi-K3 / DeepSeek-V4 refuse
`--speculative-algorithm`; `profile_prefill.py` refuses it on GLM-5.2 too.

### Shape / workload export (definitions for kernel authors)

| era | switch | output |
|---|---|---|
| SIKL (to 2026-10-27) | `SIKL_SCHEMA_DUMP=1`, `SIKL_SCHEMA_DUMP_DIR`, `SIKL_SCHEMA_DUMP_TENSORS=none|int|all`, `SIKL_SCHEMA_MAX_WORKLOADS`, `SIKL_SCHEMA_RANK_SUBDIR=1` | schema `Definition` + `Workload` per call through an `@sikl_api` entry point (`fused_moe`, `gemm_a16w16`) |
| AKLR (from 2026-10-28) | `AKLR_EXPORT=1`, `AKLR_EXPORT_DIR=<abs path outside checkout>` | `calls.pid<p>.<run>.jsonl`; then `python -m aklr export [--from] [--to] --language L` writes one `<op>/impls/<language>/<name>/<uuid>.json` per uncovered Point with `"sources": []` for an author to fill; `python -m aklr export check`; `python -m aklr validate --base origin/main` |

Definition = fixed op shape (n/k, experts, hidden fixed; token count m variable); workload = an m point
(13 points 1..4096 in the 2026-09-29 count). These files are the input of handoff:workset-glm52-decode-style work
and of KernelForge campaigns (handoff:kf-overlay-integration).

### Report rows (GLM-5.2; row = `kind|op`, summed as per-layer cost x layer count)

| row | contents |
|---|---|
| `attn.fused_qkv_a_proj_with_mqa` | q_a and kv_a as one GEMM, 6144 -> 2624 |
| `attn.q_b_proj`, `attn.o_proj` | dense BF16 GEMMs |
| `attn.kv_b_proj` | prefill only, dense-MHA chunks only |
| `attn.indexer` | 21 layers only (the rest reuse the previous layer's top-k) |
| `attn.<rest>` | qk_norm, rope, absorb bmms, kv write, attention kernel (tilelang by default on ROCm) |
| `mlp.gate`, `mlp.topk`, `mlp.experts`, `mlp.shared_experts`, `mlp.gate_up_proj`, `mlp.down_proj` | MoE/dense MLP parts; `mlp.experts` MXFP4, under an a2a = comms + expert GEMMs |
| `mlp.<rest>`, `layer.<rest>` | differences (act_fn, shared/routed add, post-expert all-reduce; LayerCommunicator collectives, residual adds) |
| `embed_tokens`, `norm`, `logits` | global, once per forward (`logits` hooks `LogitsProcessor`; an `lm_head` hook never fires) |
| `draft model` | MTP only, one row, outside the roll-up |

## Boundary

It measures each module's GPU time standalone in a CUDA graph on its recorded real inputs, over synthetic but
valid state, and the full forward as a cross-check; it does not measure the serving stack. Mechanism, the teammate's
equivalence evidence against the real server, and the blind spots follow.

### What it measures (mechanism, code-read)

| step | code (AKLR main 33689332 unless noted) | detail |
|---|---|---|
| load | `model_bench.setup` -> `sglang.benchmark.one_batch.load_model` | real `ModelRunner`, real weights by default (since 86795b01, #9); TP>1 = one `multiprocessing.Process` per rank (no torchrun); `_set_envs_and_config`, `PortArgs.init_new` |
| batch | `make_reqs` -> `ScheduleBatch.init_new` -> `prepare_for_extend()` -> `prepare_decode()` -> `ForwardBatch.init_new` | ISL pages reserved, page table filled; random `input_ids`; MLP-sync re-run so DP ranks do not gather an ISL-sized buffer |
| fake KV | `randomize_kv` / `_randomize_pool` | **no prefill forward** (it OOMs at long ISL: 26 GB at 8x100k on a DP rank); KV bytes random `< 0x7C` (no fp8 Inf/NaN); DSA index keys random + fp32 scales `uniform(0.5, 2.0)` so top-k selects on content |
| routing | `_balanced_forward` wrapping every `experts.forward` | routed `topk_ids` replaced by a seeded (`MOE_ROUTING_SEED = 1234`) uniform draw, fused shared-expert column kept; on every run, not only dummy |
| record | `record_inputs` | pre-hook per TREE module, first call wins; snapshots `get_forward().attn_inputs` and `MLP_FLAGS = (fuse_mlp_allreduce, mlp_reduce_scatter)`; `assert_lockstep` all-gathers op lists across ranks |
| replay | `make_call` | fresh `AttentionInputs` per call (a reused one caches its qkv latent and attention looks nearly free), MLP flags re-scoped |
| time | `bench()` / `_capture` | `inner` calls captured in one CUDA graph inside SGLang `graph_capture()` (custom-AR buffers registered); 3 eager warm calls first (torch.compile'd ops would otherwise compile inside capture and hang); warm 3 replays; `reps` replays; min over `--repeat`; ms/call = wall/reps/inner; graph pool freed per op. `GRAPH_REPS = 20` constant (same collective count on all ranks); prefill inner = `max(1, min(20, 16384 // extend_tokens))` |
| cold weights | `rotated_calls` | a 2-D weight smaller than the 256 MB MALL is copied into a `ROTATION_BYTES = 512 MB` ring (max 256 slots) and cycled inside the graph; weights > MALL (experts, lm_head) left alone; ring allocation `agreed()` across ranks |
| roll-up | `Layers`, `collect_ops`, `add_residuals`, `leaf_totals` | GLM-5.2: 78 layers = `dense+indexer` 3, `moe` 57, `moe+indexer` 18 (via `skip_topk`); one representative per kind; `<rest>` = parent minus children; leaves partition a layer, their sum is the roll-up exactly |
| reference | full forward | decode: whole model in one graph (`inner=1`); prefill: eager (`bench_eager`) — matching how the server runs each phase; MTP: each forward of the step timed in place under its own graph and summed |
| kernels | `kernel_breakdown.profile_call`, `Ranking.of/targets` (DeepSeek-V4, Kimi-K3 decode; **not** wired in glm52 `profile_decode.py` as of 33689332, which offers `--trace`) | one warm-up + one annotated eager replay under Kineto `with_stack=True`; children with own rows excluded via `record_function` ranges; each kernel attributed to its innermost aiter/sglang/torch frame by launch correlation; collectives by name marks; per-row Kineto ms scaled to graph ms (rows > 30 % collective clamped); targets = top 5 non-collective groups + ties within 10 % |

### Equivalence evidence against the real server (second-hand)

| check | shape | bench | server median ITL | delta | source |
|---|---|---|---|---|---|
| GLM-5.2 real weights | TP8+DP8, fp8_e4m3 KV, CONC 16, ISL 100k | 16.435 ms | 17.29 ms | +5.2 % | SIKL main 82dd439d glm52 README (the AKLR README keeps only "+5% to +7% is expected") |
| GLM-5.2 real weights | same, ISL 1M | 18.046 ms | 19.24 ms | +6.6 % | same |
| GLM-5.2 dummy weights | same shapes | — | — | +13 % / +143 % | same |
| GLM-5.2 EP (mori) | ISL 4096 | ratio 0.99 decode, 1.00 prefill every chunk | — | — | EP-era README (2fa9e2f8) |

Internal `ratio` on the 2026-09-03 GLM-5.2 MXFP4 reports (real weights, fp8 KV, 2 graph replays x 20 calls per op;
sglang `0.5.18.dev20260825+g0c7ff19e3b a1f9508dd4+dirty`, aiter `757caae5+dirty`, torch `2.11.0+rocm7.2`):

| report | step / TTFT | roll-up | ratio | throughput |
|---|---|---|---|---|
| decode ISL4096 CONC8 TP4 DP4 | 17.321 ms | 16.259 ms | 0.939 | 461.9 tok/s |
| decode ISL4096 CONC8 TP4 | 15.852 ms | 15.349 ms | 0.968 | 504.7 tok/s |
| decode ISL4096 CONC8 TP8 DP8 | 14.776 ms | 13.877 ms | 0.939 | 541.4 tok/s |
| decode ISL4096 CONC8 TP8 | 13.404 ms | 12.570 ms | 0.938 | 596.8 tok/s |
| decode ISL512 CONC1 TP4 | 10.811 ms | 10.085 ms | 0.933 | 92.5 tok/s |
| decode ISL512 CONC1 TP8 | 10.893 ms | 10.363 ms | 0.951 | 91.8 tok/s |
| prefill ISL2000 chunk16384 TP4 DP4 | 262.5 ms | 261.6 ms | 0.997 | — |
| prefill ISL2000 chunk16384 TP4 | 119.6 ms | 106.5 ms | 0.891 | — |
| prefill ISL2000 chunk16384 TP8 | 108.9 ms | 75.3 ms | 0.691 | — |

TP4 DP4 decode hotspots in that report: `mlp.experts` 5.416 ms 33.3 %, `attn.o_proj` 2.967 ms 18.2 %,
`attn.<rest>` 2.763 ms 17.0 %, `attn.q_b_proj` 1.210 ms 7.4 %, `attn.indexer` 1.014 ms 6.2 %.
The prefill TP8 ratio 0.691 means about 30 % of that TTFT is work no row covers. The report's own note says the
prefill reference forward runs eager while the ops run in graphs, "so anything an eager chunk spends between kernels
lands here as a shortfall" — the teammate's explanation, not isolated by an experiment here.
No server-ITL comparison for Kimi-K3 or DeepSeek-V4 was found in the copied sources; only GLM-5.2 has one.

### Design results recorded by the teammate (second-hand)

| item | value | note |
|---|---|---|
| dummy -> real weights, ISL 100k | `attn.indexer` share 24.1 % -> 9.5 %; step 19.531 -> 16.435 ms | dummy fills params `uniform(-1e-3, 1e-3)` incl. RMSNorm gains; indexer logits ~1e-12 vs ~1e2 real; DSA top-k falls into a full-row rescan; a dummy run read ratio 0.967 while overstating the step by 19 % (19.531 vs 16.435 ms) |
| dummy -> real weights, ISL 1M | 65.9 % -> 16.0 %; 46.752 -> 18.046 ms | dummy step 2.59x the real step |
| cold-weight rotation, CONC 16 | small-M dense GEMMs 1.12-1.32x slower when cold; GEMM rows 12.6 % -> 15.2 % of step; step unchanged | attribution changes, not total |
| reproducibility | step 0.05 %, measured rows 0.2-0.5 %, `layer.<rest>` 3 %, near-zero `mlp.<rest>` 52 % | do not rank small residual rows |
| unseeded routing | largest row moved 4.5 % between two runs | hence the seed |
| missing MLP flag restore | phantom all-reduce = 3x the real mlp cost under DP attention | hence `make_call` re-scoping |
| EP without `resolve_once()` | mori took the low-latency kernel for both impls: decode 5x slower, prefill faulted | harness that builds its own ServerArgs must run the launcher's resolution step |
| downstream: AKLR kernels vs image aiter (sglang v0.5.19, MI355X, 2026-09-29) | 260 points (20 op shapes x 13 m): gemm 208 pts 1.10x, moe 52 pts 1.13x, total 1.10x (new kernels 1.09x, newer aiter 1.01x); 10 points > 2 % slower | op-level, not e2e |
| export stats 2026-09-29 | GLM-5.2 21 definitions / 273 workloads / 20 solutions / 260 covered (gemm bf16 17 defs, fused_moe MXFP4 4); DeepSeek-V4.1 Flash 25 defs, 0 solutions; Kimi-K3 21 defs, 0 solutions | |

### What it does NOT measure

| blind spot | why | consequence |
|---|---|---|
| scheduler, sampling, HTTP, PD transfer | no server | expect bench < median ITL by ~5-7 % |
| real routing distribution | seeded uniform override | expert-imbalance effects (hot experts, EP skew) invisible; fixes bytes, not distribution |
| real KV content / acceptance | random bytes, `SGLANG_SIMULATE_ACC_LEN` | perf only, never correctness evidence |
| mis-attribution inside a layer | `<rest>` rows are subtractions | `ratio` balances anyway; teammate's own TODO: "a check that can catch a wrong per-operator row" |
| overlap between ops | each op replayed alone | under an a2a, `mlp.experts` alone waits out peer skew with no overlap -> ratio can exceed 1.0; read it as an upper bound (Kimi-K3 README) |
| fused paths that bypass modules | hooks fire on modules only | e.g. GLM-5.2 plain TP: fused all-reduce+residual+RMSNorm reads `layernorm.weight` directly, norm rows vanish into `layer.<rest>`; Kimi-K3: merged MoE-front GEMM and a one-kernel attention-residual aggregation remove 3 and 6 rows; listed in **Coverage** |
| ops that cannot replay alone | shape checks against ambient state | listed in **Not replayable** with where their cost landed; GLM-5.2 draft model: three ops not replayable (batch-size mismatch) |
| MTP | only GLM-5.2's port has it; draft = one row | Kimi-K3 / DeepSeek-V4 refuse `--speculative-algorithm` |
| export counts as weights | AKLR_EXPORT counts Python dispatches; graph replays never counted | decode shows its capture count; never use as time weights; only proxied/annotated entry points recorded |

## How to adapt to a new model

Shared plumbing stays; write `<new>/model_bench.py` and copy the two `profile_*.py`. Skeleton (not run, derived
from the glm52 / deepseekv4 ports): `items/codes/new_model_bench_skeleton.py`. Checklist, each item from a real port:

| # | what to write | GLM-5.2 | DeepSeek-V4 | Kimi-K3 |
|---|---|---|---|---|
| 1 | `layer_kind()` from the built model, not hard-coded | `dense|moe` + `+indexer` if not `skip_topk` -> 3 kinds | `moe` + `+hash` + `+c0|c4|c128` + `+indexer` on C4 | `moe+kda`, `moe+mla`, `dense+kda` (69 KDA + 24 MLA of 93) |
| 2 | position-dependent cost | none | none | residual snapshot every 12 layers: `layer` row timed per residual depth, 24 groups |
| 3 | `TREE` + `_ATTR` (module attribute paths), `RESIDUALS`, `GLOBAL_OPS` | `attn.fused_qkv_a_proj_with_mqa` ... | `attn.wqkv_a`, `attn.wq_b`, `attn.wo_b`, `attn.indexer` | KDA/MLA rows, `attn.o_norm` |
| 4 | ambient state to snapshot and re-scope in `record_inputs`/`make_call` | `AttentionInputs`, MLP flags | same + inputs recorded before in-place mutation | + module stash attrs (`_k3_onorm_gate`, ...), residual banks |
| 5 | fake state fill | latent KV + index K | 4 sub-pools (`swa`, `c4`, `c128`, `c4_indexer`) | MLA KV + KDA recurrent state pool |
| 6 | memory / capacity section and refusal | `--mem-fraction-static 0.6` without DPA at 100k (6.5 GB indexer score matrix) | `--swa-full-tokens-ratio`; `[BLOCKED_CAPACITY]` instead of shrinking | KV pool vs state pool split by `--mamba-full-memory-ratio`; names the short pool |
| 7 | explicit backends + env table | do not add `--attention-backend aiter` (silently disables DSA sparse attention) | `AITER_BF16_FP8_MOE_BOUND=16` | unset backend resolved `triton`: MLA decode 13.9 of 35.0 ms vs 2.4 of 23.0 ms under aiter (TP8, ISL 100k, CONC 8); `AITER_SITUV2_A8W4` printed as "Kernel environment"; `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1` needed or the recipe does not start |
| 8 | a2a / EP | mori only (`deepep` does not load on ROCm in the image); call `resolve_once()` | mori, dispatch cap 256, `--chunked-prefill-size 256` | mori cap 4096 -> step 4x slower (EP8); cap must be >= chunked prefill; EP8 batch of 1 = 8 padded rows |
| 9 | MTP | `_build_spec_worker` + `SGLANG_SIMULATE_ACC_LEN`; draft one row | refused | refused |
| 10 | known kernel holes | — | aiter `ck_moe_stage1` fails at M < 16 for several Pro/Flash layouts: skip, record | — |

Then: (a) run decode at the deployment's TP/DP/EP and CONC with real weights; (b) run the server at the same shape
and compare step time with **median** ITL (+5..7 % is the GLM-5.2 prior only, two points; a gap that grows with a
parameter is the signal); (c) read Coverage / Not replayable before ranking; (d) export shapes with `AKLR_EXPORT=1` (or our
workset path, handoff:workset-glm52-decode) for kernel work.

## Watch out

- **Dummy weights invert the ranking for value-dependent ops** (DSA top-k, routing); `ratio` does not catch it.
  Use real weights; a `dummy` report carries a banner and a filename tag.
- **Zero KV** makes DSA top-k select on tie-break order; fill random bytes below 0x7C.
- **Collapsed routing** (dummy hidden states) sends all tokens to 8 of 256 experts (GLM-5.2) / 16 of 896 (K3); the
  MoE then reads 2.3x too little HBM (GLM-5.2 note). Seeded override restores bytes, not distribution.
- **Per-rank counts must be derived, never measured** (token count / weight size), else ranks issue different
  numbers of collectives and hang; newest code asserts lockstep and `agreed()` before timing.
- **Warm torch.compile'd ops before `graph_capture`** or a dynamo compile calls `cudaStreamSynchronize` inside
  capture and hangs.
- **`<rest>` rows are differences**: can be negative (seen `mlp.<rest>` -0.118 ms); do not act on small ones.
- **Eager timings carry per-launch overhead** (teammate README: one launch "costs about 10 us on ROCm, longer than a
  layernorm itself"); Kineto ms must be calibrated to graph ms (kernel_breakdown does). `--trace` is eager too: its
  help says kernel durations are real but the gaps between them are not. `with_stack` recorded nothing on the 08-27 ROCm
  build; whether it works on v0.5.22 is not verified here.
- **`aiter` identity**: the bench times whichever `aiter` Python imports (the AKLR repo carries its own package);
  check the Versions table. CI image is the upstream SGLang ROCm v0.5.22 image with its bundled Triton 3.8.0; the
  PyPI Triton wheel crashes when imported after PyTorch.
- Prefill TP8 ratio 0.691 (2026-09-03): large uncovered work in that layout; do not trust its per-op split.
- Our stack (v0.5.22 overlay with DCP, index_share, idlefix patches) was never run through this tool; API drift
  (`runtime_context`, `publish`, `ATTN_TP_CONTEXT`) is the first expected break (inference from the code's
  compatibility shims, not tested).

## Open directions

- **Not done anywhere**: a per-row correctness check of attribution (teammate TODO); splitting `mlp.experts` into
  dispatch / experts / combine under an a2a (TODO); decomposing the draft-model row (TODO); wiring
  `kernel_breakdown` into glm52 `profile_decode.py` (only DeepSeek-V4 and Kimi-K3 use it).
- **Flip conditions on a new model**: heavy fusion (rows vanish into `<rest>`), hybrid/linear attention
  (position- or state-dependent cost), EP with real imbalance (seeded uniform routing understates skew), very long
  context where the attention kernel is grid-bound at low batch (K3 EP8 note) — each can make the per-op split
  misleading while `ratio` stays near 1.
- **Structural alternatives** if the per-op roll-up stalls: whole-step graph timing with real MTP
  (handoff:tool-inprocess-step-bench), `--full-step N` (same tool, step-level), server-side fake decode
  (handoff:tool-fake-input-decode), live-server profiling (handoff:profile-e2e-live-server).
- **Cheap analysis before the first GPU run**: (1) read the new model's decoder layer in SGLang via LSP/serena
  (`models/<model>.py`: which submodules are called vs which weights are read directly by fused kernels — that
  predicts Coverage gaps); (2) read `sglang/benchmark/one_batch.py` `load_model` and `ServerArgs` resolution on the
  target image (does `resolve_once`/`publish` exist?); (3) `gh search issues --repo sgl-project/sglang "<model> rocm"`
  and the model's cookbook recipe for backend/memory traps like K3's mem-fraction x 0.85; (4) compare the layer-kind
  counts printed by `Layers.describe()` with the HF config before timing. If (1) shows the hot path is one fused
  kernel per layer, per-op timing adds little: go straight to a kernel profile.
- Re-run the 2026-09-03 GLM-5.2 shapes on v0.5.22 with our overlay to see whether the hotspot ranking survives the
  version move (never done).

## Related

- handoff:decode-bench-tools-overview — selection matrix across tools 1-3
- handoff:tool-fake-input-decode — tool 1 (server-side fake decode)
- handoff:tool-inprocess-step-bench — tool 3 (in-process whole-step bench with real EAGLE)
- handoff:kernel-profiling-overview, handoff:profile-e2e-live-server
- handoff:workset-glm52-decode — operator workset extraction (our path; AKLR export is the alternative)
- handoff:kf-overlay-integration — bringing kernels back (AKLR/SIKL SGLang plugin is the teammate's alternative route)
- handoff:gemm-retune-decode — retune the dense small-M GEMMs this bench ranks
- pdx:decode-step-anatomy, pdx:kernels, pdx:tools, pdx:kf-decode-overlay, pdx:aiter-gemm-retune, pdx:model-intake,
  pdx:measurement-discipline

## Sources

- AKLR repo main 33689332 (2026-10-30): `aklr/benchmarks/models/{README.md, sglang_bench.py, kernel_breakdown.py,
  main.py, glm52/{README.md, model_bench.py, profile_decode.py, profile_prefill.py}, kimi_k3/{README.md,
  DEFINITIONS.md, model_bench.py}, deepseekv4/{README.md, model_bench.py, profile_decode.py}}`, `aklr/ops/README.md`,
  `aklr/benchmarks/README.md`.
- SIKL main 82dd439d (2026-09-09) `sikl/benchmarks/models/glm52/{README.md, common.py}`; first version b238e6fc;
  real-weights 86795b01; EP 2fa9e2f8; MTP-era aa014ba6; kernel-profile patch b0e9ed80.
- Nine GLM-5.2 reports dated 2026-09-03 (commit 87fe7864, later dropped in 679a8d8f).
- Teammate archive notes: op stats 2026-09-29, GLM-5.2 op result 2026-09-29, plugin handoff 2026-10-17.
- Research notes T1 (tool 2) and X-critic §2 (porting), this knowledge base.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).
