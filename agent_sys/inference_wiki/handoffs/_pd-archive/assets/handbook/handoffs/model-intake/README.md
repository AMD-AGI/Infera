# Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults)

## Purpose

What this is: a **method / checklist** to run once, before the first PD benchmark of a new model. It produces a one-page
"intake card" for the model: what precision every weight group really has, how many bytes one token of context costs
in every KV pool, where the per-layer compute goes and with which tensor shapes, which architecture features
(sparse-attention indexer, MLA, MTP/NextN draft, MoE with fused shared expert) run on which layers, and which model or
server defaults silently switch features on or off. Every later step of the tuning flow reads from this card: decode KV
capacity (requests that fit at the workload's ISL), memory accounting before choosing a parallel shape, the prefill and
decode step anatomy (which kernels to tune), and the list of quantization / fusion candidates.

Transferability: **[agnostic]** as a checklist (every item applies to any model served PD-disaggregated); the example
values are **[specific]** to GLM-5.2-MXFP4 (78 layers, MLA latent KV, DSA sparse-attention indexer, 1 NextN MTP layer,
256-expert MoE + 1 shared expert), and the DSA/MTP-specific items are **[arch:DSA]**, **[arch:MLA]**, **[arch:MTP]**,
**[arch:MoE]**.

Takeaway for a new model: on GLM-5.2 four facts that were only written down weeks into the campaign would each have
changed the plan on day one: (1) the checkpoint advertised as MXFP4 quantizes **only the target routed experts**; the
draft (MTP) experts, all attention linears, the indexer, the router, the dense MLP and the embedding are bf16, and the
bf16 GEMMs and the bf16 draft MoE later became tuning targets; (2) the per-token KV cell is **55,224 B** in the main
pool (MLA 576 B + sparse-attention index-K 132 B, x 78 layers) plus a separate **708 B** draft pool on decode, which turns
every pool size into "requests at ISL"; (3) the model's `config.json` had `index_share_for_mtp_iteration = true`, so an
empty override `'{}'` meant ON while every earlier run had forced it OFF; (4) the NextN draft class silently lost
shared-experts fusion (a class attribute was inherited, the gate returned a reason string, not an error). Do the intake
first, write the card, and prove every switch from the **running engine**, not from the launcher.

## Tree position

- Parent handoff: `methodology` (Methodology: tuning flow, measurement discipline, bottleneck localization).
- Ancestors: `methodology` -> `root`.
- Child handoffs: none.
- Sub-items covered inline: none are separate tree nodes; this handoff covers the whole checklist (sections C1-C8 in
  "How to run").
- Cross-links (edges from tree.final.json):
  - `feeds -> decode-kv-capacity` (KV cell -> requests that fit per decode rank)
  - `feeds -> prefill-step-anatomy` (per-layer prefill compute budget)
  - `feeds -> decode-step-anatomy` (decode module shapes, T and G)
  - `feeds -> memory-accounting` (checkpoint byte accounting per weight category)
  - `related -> index-share-for-mtp` (the silently-ON model default)
  - `related -> draft-quantization` (the bf16 draft MoE found by the dtype inventory)
  - `related -> moe-kernel-roofline` (MoE kernel shapes and shares)
  - `pointer -> dcp-on-pd-enablement` (for a DCP decode, run that porting checklist after this one)
  - `precedes -> tuning-flow` (intake is step 0 of the tuning flow)
- Incoming links: `tuning-flow` has `uses -> model-intake`; `dcp-on-pd-enablement` has `related -> model-intake`.

## How to run

`items/command` holds the commands for every step; `items/code/ckpt_inventory.py` is the header-only checkpoint
inventory tool. Collect the results in one intake card (a markdown file next to your run ledger) before run 1. The
table is guidance: fill the rows that matter for your next decision first; a row you cannot fill yet is an open item,
not a blocker.

| step | what to write down | how (source of truth) | GLM-5.2 value (see Result) |
|---|---|---|---|
| C1 | model config: layers, hidden, heads, latent/rope dims, experts / top-k / shared, MTP layers, sparse-attention params, every boolean feature flag | `config.json` (all keys, not only the ones you know) | 78 layers + 1 MTP, hidden 6144, 256 routed top-8 + 1 shared |
| C2 | per-weight-group dtype inventory, target vs draft | safetensors headers (dtype + shape, no tensor load) and the engine's own parameter dump on one rank | only target routed experts MXFP4; rest bf16; MLA absorb fp8 |
| C3 | checkpoint bytes per category, and per rank for each candidate EP/TP | header byte accounting (`ckpt_inventory.py`) | routed experts 358.59 GiB of the target |
| C4 | per-token KV cell for every pool (main, sparse index-K, draft) | arithmetic from C1 x KV dtype, then confirm with the `KV Cache is allocated` log line (pool bytes / tokens) | 55,224 B main + 708 B draft |
| C5 | which features run on which layers (dense vs MoE layers, indexer layers, MTP layer) | config + one shape capture | indexer on 21 of 78 layers |
| C6 | decode module shapes per rank: T and G | T = requests per attention-DP rank x tokens per request in verify; G = T x attention-DP size at the MoE | B=4: T=24, G=96 |
| C7 | per-layer compute budget, prefill and decode | one profiled step per leg, kernel table with shapes and achieved PFLOPS / TB/s | sparse MLA ~44 % of prefill step |
| C8 | silent defaults and silently disabled optimizations | startup-log greps on BOTH legs (target and draft), and the live server args (`/get_server_info`) | NextN lost shared-expert fusion; index_share ON by default |

Procedure (suggested order; steps 0-3 and 6 need no GPU, 4-5 cost GPU time):

0. **Cheap analysis first.** Before any profiled or shape-capture run (C6/C7), read the code paths and logs listed
   under "Open directions" (config rewrite of the draft class, fusion gates, KV-pool construction, the PD transfer's
   buffer-list matching) and the startup logs you already have. Spend GPU time on C6/C7 only for the questions that
   reading cannot answer (achieved kernel times, GPU-busy %, which kernel variant a shape selects).
1. **C1 config dump.** Print every key of `config.json`. Mark each boolean / enum that changes the forward path
   (GLM-5.2 examples: `index_share_for_mtp_iteration`, the indexer layer list, the number of MTP layers). For each one,
   write the checkpoint default AND the value your launcher passes (`--json-model-override-args`, later flag wins).
2. **C2/C3 header inventory.** Run `ckpt_inventory.py` on `${MODEL_DIR}` with category regexes for your model
   (routed experts, shared experts, router, attention, dense MLP, embedding/head, draft layers = layer index >=
   `num_hidden_layers`). It reads only the JSON headers (no GPU). Then confirm on the running engine: per-rank weight
   bytes from the `Load weight end` lines (target and draft separately) and, if possible, a parameter dump of one rank
   (module pattern -> dtype[shape]). The header gives the checkpoint; the engine dump gives what runs (packed / fused /
   repacked layouts differ: GLM-5.2's MXFP4 experts appear as uint8 with e8m0 scales, 257 experts after fusing the
   shared expert).
3. **C4 KV cell.** Per token: for each layer, latent KV bytes (`kv_lora_rank + qk_rope_head_dim` at the KV dtype; or
   2 x heads_kv x head_dim for plain GQA) plus any per-token side cache (sparse-attention index-K incl. its scale) plus
   the draft model's own pool. Multiply by layers. Check against `pool_bytes / max_total_num_tokens` from the
   `KV Cache is allocated` line of every leg. Then express capacity as requests: `pool_bytes / (cell x ISL_p50)` per
   rank, x decode DP ranks, and compare with your planned concurrency (see `decode-kv-capacity`).
4. **C5/C6 decode shapes.** Write down T and G for the decode shape you will run (under DP attention every GEMM / MoE
   shape on decode is a function of T and G; only the sparse-attention indexer logits and its block table scale with
   context). That holds for DSA / top-k sparse attention only [arch:DSA] (attention reads a fixed 2048 selected
   tokens); with full attention (MHA / GQA / dense MLA) decode attention reads every resident KV token each step and
   its share grows with context, so profile the decode step at the workload ISL and rank attention kernels / backend /
   KV dtype next to GEMMs (untested in this KB). If you can, capture one decode iteration with a module-shape recorder (an offline decode bench with the
   deployment's flags and synthetic KV) at the median running batch per rank and the request-median ISL, plus one
   variant at a longer ISL and one at the p90 batch.
5. **C7 compute budget.** One profiled steady-state step per leg (graph ON for decode; check the graph really replays).
   Build a per-layer op table: op, shape, kernel name, median time, share, achieved PFLOPS or TB/s. Rank tuning
   candidates by share x headroom. Kernel shares only apply to the GPU-busy part of a step: report GPU-busy % too.
6. **C8 silent switches.** Grep both legs' startup logs for every fusion / optimization "enabled" and "not support"
   line and compare target vs draft (the draft is a separate model class and may not inherit the target's overrides).
   Dump the live server args from each running leg and diff them against your intended config, resolving empty
   overrides to the model default.
7. **DCP or other context-parallel decode:** after this checklist, run the `dcp-on-pd-enablement` porting checklist
   (it needs C4's list of per-token states, each marked sharded or replicated per leg).

Decision rule: this is a method, not a lever: the output is the card. A useful card gives each filled row its source
(file, log line or profile), gives the forward-path feature flags "checkpoint default / launcher value / live value",
and has a KV cell that matches the log within ~1 % (this last one is a correctness check on your capacity numbers).
These are a minimum bar; polishing trivia (formatting, rows irrelevant to your model) is a waste of budget.

## Result

GLM-5.2-MXFP4 intake card, assembled from measurements taken between 2026-09-18 and 2026-10-27 (they were collected
piecemeal during the campaign; this handoff is the card we should have written first). Status = method; individual
facts are `info` unless marked.

### C2 Weight dtype inventory (per rank, decode leg TP4 / attention-DP4 / EP1; parameter dump of rank 0, 2026-10-08)

| weight group | dtype [shape] per rank | note |
|---|---|---|
| target routed + fused shared experts w13 / w2 | uint8[257, 1024, 3072] + scale uint8[257, 1024, 192]; uint8[257, 6144, 256] + scale uint8[257, 6144, 16] | MXFP4 packed (fp4x2), e8m0 scales; 257 = 256 routed + 1 fused shared |
| draft (MTP) experts w13 / w2 | bf16[257, 1024, 6144]; bf16[257, 6144, 512] | **bf16**, run by CK 2-stage MoE (not the a4w4 kernels) |
| fused_qkv_a_proj_with_mqa | bf16[2624, 6144] | q_lora 2048 + kv_lora 512 + rope 64 |
| q_b_proj / o_proj | bf16[16384, 2048] / bf16[6144, 16384] | |
| indexer wq_b / wk / k_norm | bf16[4096, 2048] / bf16[128, 6144] / bf16[128] weight + bias | |
| router gate + e_score_correction_bias | bf16[256, 6144] + f32[256] | |
| dense MLP (layers 0-2) gate_up / down | bf16[6144, 6144] / bf16[6144, 3072] | |
| embed_tokens / eh_proj (draft) | bf16[154880, 6144] / bf16[6144, 12288] | |
| MLA absorb matrices | fp8 | from the kernel shapes (`_batched_gemm_a8w8`) |
| attention k_scale / v_scale | f32 scalars | |

Evidence: experiment (engine parameter dump via a shape recorder, one rank). Consequence later in the campaign:
bf16 GEMM retuning (`aiter-gemm-retune`) and a draft FP8 item (`draft-quantization`) were both in the final stack.

### C3 Checkpoint bytes per category (header-only accounting, 282 safetensors headers, 2026-09-23)

| category | GiB (2^30) |
|---|---:|
| target routed experts | 358.5938 |
| target router gate / bias | 0.2198 |
| target shared experts | 1.4008 |
| target attention | 24.3421 |
| target dense MLP | 1.2656 |
| target embedding / norm / head / other | 3.5467 |
| draft (MTP layer) | 18.5388 |

Derived (same tool): 256 experts EP4 vs a synthetic 8-expert EP4 checkpoint would save 87.0599 GiB per rank of routed
weights (incl. the replicated router slice). Evidence: code-read class (checkpoint tensor bytes, NOT measured VRAM; it
excludes padding, repacking, workspaces and graphs). Measured engine weights on the decode leg (TP4, EP1, real 256
experts, shared-expert fusion on): target 119.24 GB + NextN draft 6.92 GB per rank (`Load weight end`).

### C4 KV cell (per attention-DP rank, fp8_e4m3 KV, page 64)

| pool | per layer | layers | B/token | check against log |
|---|---:|---:|---:|---|
| MLA latent (kv_lora 512 + rope 64) | 576 | 78 | 44,928 | |
| DSA index-K (128 fp8 + per-128 scale) | 132 | 78 | 10,296 | |
| **main pool** | 708 | 78 | **55,224** | decode 114.51 GB / 2,226,368 tokens = 55,228; prefill 117.79 GB / 2,290,176 |
| MTP draft pool (decode only, separate) | | | **708** | 1.47 GB / 2,226,368 |
| decode total | | | 55,932 | |

The cell does not depend on expert count or `ep_size`. Inference (arithmetic, not separately checked): 708 = 576 + 132,
i.e. the draft pool is one layer of the same cell. An earlier sizing note used 128 B for index-K (54,912 B/token,
0.57 % low) because it left out the scale. Capacity example (from that note, workload of 2026-09): ISL p50 ~109k ->
about 6 GB of KV per request, a 114.5 GiB pool held ~20 p50-sized requests per rank, ~13 at the length-biased mix,
giving a decode ceiling of roughly 52 concurrent requests over 4 ranks, consistent with the first `#prealloc-req > 0` at
C56 and a stall at C96 at that time.

Feature switches that change the cell (write them on the card even if you cannot use them; code-read, 2026-10-13
KV-cache report): the checkpoint marks 21 indexer layers `full` and 57 `shared`; eliding the shared layers' index-K
would take the main cell 55,224 -> 47,700 B (+15.8 % tokens in the main pool), and a non-PD offline run showed exactly
the 47,700 B cell. On v0.5.19/v0.5.21 the engine only elides when `disaggregation_mode == "null"` and the PD transfer
matches sender / receiver buffer lists by length, so under PD it needed a symmetric prefill + decode change (not done);
the v0.5.22-based 4+4 stack logs the elided 47,700 B/token cell under PD (`handoff:decode-kv-capacity`; gain never
isolated). Re-derive the cell from your engine's KV log line. FP4 KV is not
reachable for this attention type (the DSA path always builds an fp8 pool). Removing MTP frees the 708 B draft pool
and ~6.92 GB of draft weights per rank (+7.3 % tokens at mem 0.85, measured), at the cost of speculative decoding.

### C5 Layer / feature map

| feature | layers | source |
|---|---|---|
| dense MLP (intermediate 12288) | 0-2 | config + shapes |
| MoE: 256 routed top-8 + 1 shared appended as expert 257 (topk 9), moe_intermediate 2048 (512 per rank at MoE TP4) | 3-77 (75 layers) | shape capture |
| MLA: 64 heads, q_lora 2048, kv_lora 512, rope 64, qk_head 256 (nope 192 + rope 64), v_head 256 | all 78 | config (teammate's compute-flow note) |
| DSA indexer (32 heads x 128, top-k 2048) computed | 21 of 78: 0, 1, 2, 6, 10, ..., 74 (every 4th after 2) | shape capture |
| DSA top-k reused (`prev_topk_indices` from the last indexer layer) | the other 57 | shape capture |
| NextN MTP draft (1 decoder layer, own lm-head / eh_proj) | layer 78 | config |

Consequence for PP prefill (teammate's note): a 20/20/20/18 layer split gives PP0 7 indexer layers and PP1-PP3 5 each.

### C6 Decode module shapes (decode TP4 / attention-DP4 / EP1, EAGLE 5/1/6, rank 0)

Notation: B = requests per attention-DP rank, T = 6B (6 draft tokens per request in verify and draft-extend),
G = 4T (MoE input after the all-gather over 4 attention-DP ranks).

| op (TARGET_VERIFY, B=4: T=24, G=96, ISL 110,000) | per-rank shape | share of verify (graph ON, 33.1 ms/iter) |
|---|---|---:|
| MoE gemm1 (MXFP4 a4w4) | x bf16[96, 6144], w13 fp4x2[257, 1024, 3072], topk [96, 9] | 20.6 % |
| all-gather / reduce-scatter (DP attention) | [24, 6144] <-> [96, 6144] | 13.4 % |
| sparse MLA attention (triton) | q fp8[24, 64, 576], top-k idx i32[24, 2048] | 12.4 % |
| MoE gemm2 (MXFP4) | [96x9, 512] x w2 fp4x2[257, 6144, 256] | 10.0 % |
| o_proj (bf16) | [24, 16384] x [16384 -> 6144] | 8.4 % (+1.6 tail) |
| q_b_proj (bf16) | [24, 2048] x [2048 -> 16384] | 4.1 % |
| indexer logits (21 layers) | q fp8[24, 32, 128] -> logits f32[24, 110080] | 3.3 % |
| MLA absorb bmm x2 (fp8 weights) | [24, 64, 192] x [64, 192, 512]; [24, 64, 512] x [64, 512, 256] | 3.2 % |
| fused_qkv_a_proj (bf16) | [24, 6144] x [6144 -> 2624] | 2.5 % |
| lm-head | [96, 6144] x [6144 -> 38720] (vocab 154,880 / 4) | |

Draft-extend (1 MTP layer, 1.52 ms/iteration graph ON): the bf16 CK MoE is 25.1 % + 12.1 % = 37.2 % of it.
Scaling, three captured points: with B=6, T=36 and G=144 and everything else identical; at ISL 240,000 only the
indexer logits ([24, 240064]), its block table ([24, 3751]) and the top-k input change; all GEMMs, attention (fixed
2048 selected tokens) and comms depend on T / G only. Evidence: experiment (offline decode bench with the deployment's
flags, synthetic KV, simulated acceptance 3.61; one profiled graph-ON run, rank 0, profiler on: use for "which ops
matter", not as latency).

### C7 Prefill per-layer budget (PP4 x TP1 prefill, chunk 8192, PP0, teammate's trace of 2026-10-23, second-hand)

| kernel | median | per step | share of steady step (~237 ms) |
|---|---|---:|---:|
| sparse MLA (`_sparse_mla_fwd_split_dim_kernel`) | 5.2 ms / layer | 104 ms | ~44 % |
| MoE (`mfma_moe1` + `gemm2_a4w4`, MXFP4) | 1.27 + 1.10 ms / layer | 40 ms | 17 % |
| hipBLASLt bf16 GEMM (o_proj 0.97 ms at 1.70 PFLOPS, dense, q_a+kv_a, wq_b) | | 36 ms | 15 % |
| indexer logits (`_gluon_fp8_mqa_logits`) | 0.57 ms / call | 16 ms | 7 % |
| q / v absorb bmm (a8w8) | 0.32 ms | 13 ms | 5 % |
| q_b (triton a16w16, 0.98 PFLOPS) | 0.56 ms | 11 ms | 5 % |
| top-k 2048 | 0.24 ms | 7 ms | 3 % |

Caveats copied from the source: old trace (4+8 kit, C88, MTP K5); per-step medians (PP0 median 243 ms, mean 330 ms;
the teammate later withdrew the "stall step" reading of that gap as a profiler-timestamp artifact); a later trace of
the best stack showed the GPU busy only 52-54 % of a ~245 ms step, so kernel shares apply to the GPU-busy part only.
On the prefill leg the NextN draft MoE is bf16 and untuned; on decode the stack later ran it in online FP8
(`SGLANG_GLM_NEXTN_MOE_PTPC=1`, see `draft-quantization`).

Intake lesson from the same note (second-hand): the per-rank head count decides the kernel path. The FP8 sparse-MLA
path tuned for gfx950 only handles 8 or 16 heads per GPU (TP8 / TP4 of 64 heads); the TP1 prefill has all 64 heads
per GPU and falls to an untuned single-pass kernel. The teammate's microbench found no config gain and attributed the
gap to the per-layer KV pool exceeding 2 GB (see `sparse-mla-2gib`). For a new model, write "heads per GPU" for every
candidate shape and check which kernel variant each one selects.

### C8 Silent defaults and silently disabled optimizations

| finding | how it was found | effect measured | status |
|---|---|---|---|
| `index_share_for_mtp_iteration = true` in the checkpoint `config.json`; `'{}'` override = ON; every earlier project run had overridden it to false | config read during a fault investigation; reporting `'{}'` as "identical to the reference" hid it for hours | see `index-share-for-mtp` (+0.9 % score, TPOT -3.4 %, single run, on the 4+4 kit) | info (fixed in practice: set explicitly on both legs; the same switch was also the chosen workaround, set to false, in a decode memory-fault investigation, see `index-share-maf`) |
| NextN draft class `GlmMoeDsaForCausalLMNextN` inherited `fused_shared_experts_architecture` from `DeepseekV3ForCausalLMNextN`; the loader renames the draft arch, the gate's string compare never matched, the draft logged `Config does not support fused shared expert(s)` while the target logged `Shared experts fusion optimization enabled` | startup-log diff target vs draft, then code read | with the 1-line fix: enabled line x2, disabled line x0, draft weights 6.90 -> 6.92 GB | fixed (fork commit 4350d37c5, not in upstream main as of 2026-09-18; kept in later images) |

Runs table (only measured A/Bs of this node; the rest are info facts above):

| label | value | reference | delta | date | status | evidence |
|---|---|---|---|---|---|---|
| R05 (NextN fusion fix in) vs R06 (fix out), `spec_accept_length` min per round, real acceptance, same-node 1P1D, custom all-reduce off | 2.8625 (samples 2.8625 / 2.8684 / 3.05 / 2.8875) | 2.55 (samples 2.80 / 2.8125 / 2.625 / 2.55) | not claimed | 2026-09-18 | neutral | experiment, one sample each, decode-log ranges overlap (2.66-3.76 vs 2.17-3.46) |
| fork commit's own paired check, conc 4 | ITL ratio p50 0.997 over 79 requests; accept 3.62 vs 3.60 | same branch without fix | noise | 2026-08-29 | neutral | second-hand (commit message) |
| KV cell: computed vs log | 55,228 B/token (log) | 55,224 (arithmetic) | +0.01 % | 2026-10 | info | experiment |

Noise band and replicates: none of the intake facts is a throughput claim; the only A/B (fusion fix) is n = 1 per arm and
not separable from noise.

## Environment

See `items/env/environment.md`. Short form: nodes with 8 x AMD Instinct MI355X (288 GB HBM); `${IMAGE}` = SGLang
v0.5.19 (0.5.19.dev20260917+ga9fb1c3238) / v0.5.21 / v0.5.22-based ROCm images + local patches; model GLM-5.2-MXFP4 at
`${MODEL_DIR}`; KV fp8_e4m3, page 64; decode TP4 / attention-DP4 / EP1, EAGLE 5/1/6 (steps / topk / draft tokens),
DSA triton backends, simulated acceptance 3.61 for the shape and profile runs.

## Watch out

- An "FP4 checkpoint" is not an FP4 model: inventory every group; draft heads and attention linears may stay bf16.
- The draft (MTP/NextN) is a separate model class with its own config rewrite; it does not automatically inherit the
  target's fusion overrides. Diff the startup log target vs draft; an optimization gate that returns a reason string
  logs one line and continues.
- Resolve every config value to its runtime effect: an empty override means the checkpoint default. Prove values from
  `/get_server_info` or the server-args log line of each leg; `AutoConfig.from_pretrained` reads only `config.json` and
  does not see the override. Even the live args only show the override string: on the GLM-5.2 image neither
  `/get_server_info`'s top level nor `internal_states` carried the resolved `index_share_for_mtp_iteration`, although
  (code read, 2026-09-23) the resolved value changes the PD metadata wire schema (`get_dsa_seed_metadata_dim`). Set
  such flags explicitly on both legs so the intended value is at least visible; the override mechanism itself was not
  proven by a discriminating test (override `false`, expect `False`) — not run.
- KV cell: include side caches (sparse index-K incl. its scale) and the draft pool; confirm against the log line, which
  is per attention-DP rank (one GPU), not per instance.
- A KV-saving feature that works offline may be disabled under PD (GLM-5.2: DSA index-K elision for shared indexer
  layers is gated on non-disaggregated mode on v0.5.19/v0.5.21, while the v0.5.22-based stack logs the elided cell under
  PD); check each cell-changing switch in PD mode, on both legs, per engine version.
- The KV log line is per attention-DP rank: one pack-up's own analysis worded it "across the 4 DP ranks", which the
  per-rank arithmetic contradicts.
- Header byte accounting is checkpoint bytes, not VRAM (no padding, repacking, workspaces, graphs, KV).
- Shape captures used synthetic KV and simulated acceptance: shapes are exact, routing balance and timings are not.
  A "graph ON" capture can silently run eager: check the graph replay counters, not the flag.
- Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN`) is not correctness; the NextN fix's acceptance effect is unproven.
- Prefill compute budget is second-hand (teammate's trace) and from an older stack; re-measure for your model.
- Open: whether the NextN fusion fix changes acceptance or throughput at all (n = 1 per arm).

## Open directions

GLM-5.2 values here are priors for a new model, not rules.

- Not isolated on GLM-5.2: the NextN fusion fix (R05 vs R06 neutral, n = 1 per arm; fork check ITL ratio 0.997); the
  throughput effect of the elided 47,700 B index-K cell under PD on the v0.5.22 stack (logged, gain never isolated);
  MTP off (+7.3 % KV tokens measured, throughput trade not measured); the `index_share_for_mtp_iteration` override
  itself (discriminating test "override false, expect False" not run).
- Not done: the symmetric prefill + decode change that would allow index-K elision under PD on v0.5.19/v0.5.21.
- Second-hand / old: the prefill budget (C7) comes from an older 4+8 trace with ~54 % GPU-busy; re-measure.
- Could flip on another model (inference from the evidence): full attention instead of DSA makes decode attention
  scale with context (C6 invariance breaks); a checkpoint that quantizes the draft or attention removes the bf16
  GEMM / draft-FP8 targets; a different heads-per-GPU count selects a different sparse-MLA kernel variant.
- If intake shows KV capacity binds: consider structural options, not only mem fraction: decode layout
  (`dcp-on-pd-enablement`), MTP on/off (`draft-quantization`, `decode-kv-capacity`), index-K elision under PD, and
  re-diagnose the binding stage with `bottleneck-localization`.
- Cheap analysis before a GPU run (code read with LSP/serena on the engine source): the draft-arch rewrite in
  `model_config` and `shared_experts_fusion_disable_reason` (fusion gate); the class attribute
  `fused_shared_experts_architecture` on the NextN class; the DSA KV-pool construction and its
  `disaggregation_mode == "null"` gate for index-K elision; `get_dsa_seed_metadata_dim` (PD metadata schema depends on
  index_share). Search upstream (gh search prs/issues) for the NextN fusion attribute; the GLM-5.2 fix is fork commit
  4350d37c5 (a teammate's sglang fork), not in upstream main as of 2026-09-18.
- Logs/metrics to read first: `KV Cache is allocated`, `Load weight end`, fusion "enabled" / "not support" lines on
  both legs, `/get_server_info`. If the logs already show the fusion enabled, the expected cell and the intended
  flags, a dedicated A/B is unnecessary; a mismatch is decisive for a code read before any throughput run.

## Sources

- pack-up "glm52 MTP garbled decode root cause" (2026-09-18): notes section 1 and 7d, patches README (NextN fusion), the
  fork patch, the idempotent applier script.
- pack-ups "p8d8 agentx sweep" and "agentx t2 sweep simacc" (2026-09-20): patches README, task spec (NextN fix baked
  into the image).
- pack-up "expert8 PD" (2026-09-24): results/component memory-accounting (header-only accounting) and its script.
- DSA top-k indexer bug analysis (wrong turn 3) and pack-up "same-node triton idxshare C40" (2026-09-23): round 0,
  config audit.
- pack-up "decode-side prefill shapes" (2026-10-08): analysis sections 2-7, module tables p1-p4, working process.
- pack-up "v0521 cap c44c48" (2026-10-13): decode KV-cache report section 2.1; sglang queue-logic note (sizing).
- teammate's prefill-opt compute-flow note and README (2026-10-27): per-layer kernel budget.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/nextn-shared-experts-fusion.patch` (unreleased historical overlay, diff or raw log).
