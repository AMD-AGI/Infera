# Speculative decoding (EAGLE / NextN MTP)

## Purpose

This is an **area** node: the parent of the speculative-decoding branch of the PD-AgentX knowledge tree. It covers
everything about running an MTP / NextN draft with EAGLE chain speculation (`--speculative-algorithm EAGLE
--speculative-num-steps K --speculative-eagle-topk 1 --speculative-num-draft-tokens K+1`) in a PD-disaggregated
deployment that serves the multi-turn agentic AgentX workload:

- how acceptance is measured, and what simulated acceptance does to every throughput number (`acceptance-measurement`);
- the draft depth K (`mtp-depth`);
- the draft model's precision (inline sub-node `draft-quantization`);
- a sparse-attention shortcut that reuses the indexer top-k across draft steps (`index-share-for-mtp`);
- the PD wiring of the draft: the prefill must produce the draft's KV / seed (`prefill-mtp-seed`);
- which decode caches speculative decoding closes in SGLang PD (inline sub-node `spec-cache-interactions`).

Bottleneck it applies to: the **decode leg** when it is the binding PD stage at high batch (on GLM-5.2: decode GPU
100 %, KV usage about 0.90 at C96). Speculation multiplies the tokens each decode step emits, but every draft pass and
every verify row is paid by every request in the batch, the draft adds graph memory, and in SGLang PD it disables the
decode prefix cache.

Transferability: **[arch:MTP]** for the branch. Children are tagged individually: `index-share-for-mtp` is
[arch:DSA+MTP]; `spec-cache-interactions` is [agnostic SGLang PD, arch:MTP]; the PD wiring rule is [arch:MTP under PD].

Takeaway for a new model:
1. Wire the draft correctly on **both** PD legs before measuring anything. The prefill must carry the decode's
   speculative flags, or the decode draft reads uninitialized / stale prompt KV and silently falls to eager steps.
2. Measure **real** acceptance on what the benchmark really sends and on real prompts. Then pick the simulated value
   per K from the benchmark's rules. Simulation (`SGLANG_SIMULATE_ACC_LEN`) makes A/B runs stable, but the simulated
   value decides the K verdict and hides correctness.
3. Sweep K at the target concurrency. On GLM-5.2, K3 beat K5 by +4.8 % (single run, simulated acceptance) with decode
   step p50 55.3 -> 44.6 ms; that the step-bound decode is the reason is inference. K3 also freed verify-graph memory
   (10.51 -> 7.46 GB); that this is what let a later decode mem-fraction raise work is inference too.
4. Lower the draft's precision if its weights are the unquantized part of the model. FP8 draft experts gave +1.0 to
   +1.4 %; MXFP4 saved memory but no time and lowered real acceptance.
5. Model-specific draft shortcuts (here the DSA top-k reuse) are worth a few tenths of a percent to about 1 %. Enable
   them only once the stack is stable for hours.
6. Budget for what speculation closes. With EAGLE/MTP the SGLang PD decode ran without a radix cache and without
   HiCache on our v0.5.19/v0.5.21 bases, so every turn re-sent the whole context KV.

On GLM-5.2 the branch's two kept e2e levers on the main stack, K3 then FP8 draft, took the score from 44,432 (llr24)
to 47,014 tok/s/chip (llr29): +5.8 % over two sequential single runs, decode step p50 55.3 -> 43.3 ms. All of it was
measured with simulated acceptance, so there is no correctness claim.

## Tree position

- Parent handoff: `root` — PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X,
  SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs (ids as in the tree):
  - `acceptance-measurement` — Real vs simulated acceptance; measuring acceptance (method).
  - `mtp-depth` — MTP depth K3 (EAGLE 3/1/4) vs K5 (5/1/6) (knob).
  - `index-share-for-mtp` — index_share_for_mtp_iteration (reuse DSA top-k across draft steps) (knob).
  - `prefill-mtp-seed` — PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed) (pitfall).
- Sub-items covered inline (no handoff of their own), see `## Sub-items`:
  - `draft-quantization` — Draft (NextN) MoE precision: online FP8 PTPC vs MXFP4 (knob). Edges:
    `triggers -> aiter-gemm-retune`, `enables -> decode-mem-fraction`.
  - `spec-cache-interactions` — Spec decoding vs decode caches: decode radix cache and decode HiCache blocked by
    EAGLE/MTP (pitfall, owner of the fact). Edge: `blocks -> context-resend-decode-radix`.
- Edges of this node itself: none in the tree.
- Children's edges: `mtp-depth` `enables -> decode-mem-fraction`, `validated-by -> acceptance-measurement`;
  `acceptance-measurement` `related -> sim-acceptance-waiver`; `index-share-for-mtp` `unblocked-by -> index-share-maf`;
  `prefill-mtp-seed` `explains -> warm-stack-protocol`.
- Incoming edges into this branch: `prefill-pp4-tp1` `requires -> prefill-mtp-seed`; `context-resend-decode-radix`
  `blocked-by -> spec-cache-interactions`; `decode-mem-fraction` `enabled-by -> mtp-depth` and `enabled-by ->
  draft-quantization`; `decode-kv-capacity` `traded-off-by -> mtp-depth`; `model-intake` `related -> index-share-for-mtp`
  and `related -> draft-quantization`; `warm-stack-protocol` `related -> prefill-mtp-seed`; `sim-acceptance-waiver`
  `related -> acceptance-measurement`; `index-share-maf` `unblocks -> index-share-for-mtp`; `case-llrepro-48k`
  `exercised -> mtp-depth`.

## How to run

`items/command` holds the branch-level checks and the full speculative configuration of the final stack, written with
placeholders. Each child's own `items/command` holds the detail of its lever.

### Decision guide (suggested order; one variable per run vs a named reference)

The table is a guide that saves GPU hours and tokens, not a checklist to complete; skip rows that do not apply to
your base. Keep the correctness-related ones: both-leg wiring (step 1), real-acceptance measurement (step 2) and the
hour-scale fault check before keeping a draft shortcut (step 5).

Before any costly row (a K sweep, a draft-precision change, a decode-cache unlock), do the cheap analysis in
`## Open directions` first: code read, upstream issues, and the step-profile / acceptance / memory reads. Run only
when the experiment can discriminate between named hypotheses.

| Step | Question | Child / sub-node | Measurement | Rule | GLM-5.2 outcome |
|---|---|---|---|---|---|
| A | Which hypotheses would a run test? | (this node, `## Open directions`) | code paths, upstream PRs, step profile, offline real acceptance, free memory after capture | run only if the outcome can discriminate | (method guidance, no GLM-5.2 measurement) |
| 0 | Is the decode leg the binding stage at the target concurrency? | (outside the branch: `bottleneck-localization`) | decode GPU busy, step p50, running per rank, KV usage, prealloc waits | spend effort on spec decoding only when decode step time binds | decode-bound at C96 (GPU 100 %, KV 0.90) |
| 1 | Does the draft get its inputs in PD? | `prefill-mtp-seed` | prefill server args show the same EAGLE flags as the decode; draft entry count / pack size in the prefill log; draft kernel times on a fresh decode; first round on a fresh stack vs a warmed one | prefill speculative flags identical to the decode; fresh == warm within noise | fixed (teammate, second-hand: fresh decode 33,793 -> 34,582, +2.3 %; k_scatter 887-3,188 -> 19-24 us per call) |
| 2 | What is the real acceptance, and which simulated value per K? | `acceptance-measurement` | offline, one colocated server, completion tokens / verify steps per request, on the benchmark's own request mix and on real prompts | use the benchmark's golden value per K only when the objective requires comparability with that publication; otherwise simulate each K at its measured real AgentX-like accept length (handbook `references/tuning-flow.md`, step 1); record the real values next to the simulated ones; prove a real run by the absence of the simulation variable | real AgentX-like K5 2.67-2.81 / K3 2.32-2.61 vs simulated 3.61 / 2.99 |
| 3 | Which depth K? | `mtp-depth` | score, qps, TPOT, decode step p50/p90, verify-graph memory and free memory after capture, at the target concurrency | keep the K with the higher score outside the noise band; then re-test memory knobs | K3 kept: 44,432 -> 46,565 (+4.8 %), step 55.3 -> 44.6 ms, verify graph 10.51 -> 7.46 GB |
| 4 | Is the draft's weight precision worth lowering? | `draft-quantization` (inline) | weight dtype inventory of the draft; startup log (flag engaged, fusions disabled); step p50; real acceptance with the quantized draft | keep if the step drops and real acceptance holds; respect the publication rules | FP8 experts kept (+1.4 % K5, +1.0 % K3); MXFP4 neutral (-0.3 %), lower real acceptance |
| 5 | Model-specific draft shortcuts | `index-share-for-mtp` | TPOT / step p50 on a matched mix; hour-scale stability with idle DP ranks | identical on both legs; keep only after hours without faults | kept: +0.9 %, TPOT -3.4 % (single run, C80); neutral on DCP and in aggregated runs (aggregated: second-hand) |
| 6 | After any K or draft-precision change | (edges to `aiter-gemm-retune`, `decode-mem-fraction`) | "not found tuned config" GEMM shapes in the decode log; free memory after graph capture | re-collect and tune new shapes; re-test the mem fraction that failed before | decode mem 0.95 was VOID at K5 on an earlier stack (llr8, HSA out of resources) and +1.1 % (llr33) after K3 + FP8 draft + GEMM retune (attribution to K3 / FP8 is inference); GEMM csv #2 (49 FP8-draft shapes) neutral |
| 7 | Which decode caches does speculation close? | `spec-cache-interactions` (inline) | decode `server_info` (`disable_radix_cache`), launcher guards, prefill `kv_transfer_total_mb` vs ISL | size transfer and decode KV by the full context per request while decode radix / HiCache are off | decode radix off with EAGLE on v0.5.19/v0.5.21 (code read); decode HiCache rejected with MTP; whole context (~7.9 GB/request, arithmetic) re-sent each turn |

Steps 1 and 2 are prerequisites, not levers. Step 1 is a correctness and performance fix, and it changes the
reference for everything after it. Step 2 decides how every later number may be read.

### Children: headline results

| Child | What it is | Headline on GLM-5.2 | Reference | Delta | Status | Evidence |
|---|---|---|---|---|---|---|
| `acceptance-measurement` | the measurement method: simulated vs real acceptance, gauge semantics, input dependence, PD wiring check | real K5 accept length 2.806 (greedy) on AgentX-like synthetic prompts | simulated 3.61 | -22.3 % | method | mixed (own offline experiments + second-hand) |
| `mtp-depth` | draft depth K5 (5/1/6) -> K3 (3/1/4) on both legs | llr27 46,565 tok/s/chip, C96 | llr24 44,432 (K5) | +4.8 % | kept (simulated acceptance, n = 1) | mixed |
| `index-share-for-mtp` | reuse the DSA top-k across draft steps (model config flag, both legs) | llr3 37,743, C80, TPOT 20.5 -> 19.8 ms | llr1 37,392 | +0.9 % | kept (n = 1, inside the noise band; TPOT is the signal) | mixed |
| `prefill-mtp-seed` | give the PD prefill the decode's EAGLE flags so the draft KV / seed crosses the wire | teammate a5-pmtp 34,582, fresh decode, C176 | a4-spf 33,793 (no prefill MTP, fresh) | +2.3 % | fixed (second-hand, n = 1 each); our DCP4 round -6.1 % (bundled) | mixed |

Inline sub-nodes (no handoff of their own):

| Sub-node | Headline on GLM-5.2 | Reference | Delta | Status |
|---|---|---|---|---|
| `draft-quantization` | llr29 (K3 + FP8 draft experts) 47,014 | llr27 46,565 | +1.0 % | kept |
| `draft-quantization` | llr26 (K5 + FP8 draft experts) 45,066 | llr24 44,432 | +1.4 % | kept |
| `draft-quantization` | llr34 (MXFP4 draft instead of FP8) 47,282 | llr32 47,447 | -0.3 % | neutral, not used |
| `spec-cache-interactions` | decode HiCache on top of decode radix (teammate, P4D4 C40) 163,539 total tok/s | 171,279 | -4.5 % | rejected (second-hand) |

## Result

All e2e numbers are AgentX total tok/s per GPU (8 GPUs, "tok/s/chip"), 3600 s runs, simulated acceptance (3.61 at K5,
2.99 at K3), so **none is a correctness result**. Shape unless stated: PD 4+4 cross-node, PP4 x TP1 prefill (chunk 8192)
on GPU4-7 of `<prefill-node>` -> TP4/DP4 DP-attention decode on GPU4-7 of `<decode-node>`, the teammate's 4+4 kit plus a
kernel team's decode-kernel overlay, `${IMAGE}` (SGLang v0.5.22-based). Run ids: `llr<N>` = the reproduction series on
that 4+4 stack (llr24 = the C96 base before this branch's final levers, llr37 = the best stack).

### A. The branch's levers on the main stack, in the order they were applied

| Run | Change (one variable vs parent) | Parent | Score | Delta | qps | TPOT ms | Decode step p50 ms | Conc | Date | Status | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llr1 | teammate's 4+4 kit reproduced (index_share off) | — | 37,392 | — | 2.557 | 20.5 | — | C80 | 2026-10-23 | reference | experiment |
| llr3 | `index_share_for_mtp_iteration` true on both legs | llr1 | 37,743 | +0.9 % | 2.574 | 19.8 | — | C80 | 2026-10-23 | kept | experiment |
| llr24 | base at C96 (K5 5/1/6, BF16 draft, index_share on) | — | 44,432 | — | 2.942 | 17.6 | 55.3 | C96 | 2026-10-26 | reference | experiment |
| llr26 | decode `SGLANG_GLM_NEXTN_MOE_PTPC=1` (draft experts FP8) | llr24 | 45,066 | +1.4 % | 2.963 | 17.2 | 54.2 | C96 | 2026-10-26 | kept | experiment |
| llr27 | K3: EAGLE 3/1/4 on both legs, sim 2.99 | llr24 | 46,565 | +4.8 % | 3.041 | 15.4 | 44.6 | C96 | 2026-10-26 | kept | experiment |
| llr29 | decode `SGLANG_GLM_NEXTN_MOE_PTPC=1` on K3 | llr27 | 47,014 | +1.0 % | 3.063 | 14.9 | 43.3 | C96 | 2026-10-26 | kept | experiment |
| llr32 | aiter BF16 GEMM retune csv #1 (75 shapes) | llr29 | 47,447 | +0.9 % | 3.104 | 14.7 | 42.1 | C96 | 2026-10-26 | kept (outside branch) | experiment |
| llr33 | decode mem 0.93 -> 0.95 (had been VOID at K5 in llr8; that K3 + FP8 draft made it fit is inference) | llr32 | 47,957 | +1.1 % | 3.114 | 14.8 | 42.75 | C96 | 2026-10-26 | kept (edge `enables -> decode-mem-fraction`) | experiment |
| llr34 | MXFP4 draft (our patch) instead of FP8 | llr32 | 47,282 | -0.3 % | 3.090 | 14.7 | 42.4 | C96 | 2026-10-26 | neutral, FP8 kept | experiment |
| llr35 | aiter BF16 GEMM retune csv #2 (49 shapes that appear only with the FP8 draft) | llr33 | 47,843 | -0.2 % | 3.125 | 14.8 | 42.3 | C96 | 2026-10-26 | neutral, kept in stack | experiment |

Decode step went 55.3 (llr24) -> 42.3 ms (llr35r). By per-run deltas: K3 -10.7 ms, draft FP8 -1.3 ms, GEMM retune
-1.2 ms. The final best stack (llr37, 48,204 mean of 3 at C104) carries K3, the FP8 draft, index_share on both legs
and prefill MTP.

Noise: run-to-run spread about +-0.9 % on this stack at llr24-llr28 time; replicate llr35 vs llr35r 0.2 %; elsewhere
in the campaign >= 1.6 % (llr14 vs llr14r). Every row is a single run (n = 1). Deltas below about 1 % are inside the
noise band; for those, TPOT and step p50 are the signal, not the score.

### B. Real acceptance (offline, `<tuning-node>`, one TP4/DP4 server, bf16 draft, no simulation)

| Requests | K5 greedy / sampled | K3 greedy / sampled | Simulated value used in e2e |
|---|---|---|---|
| AgentX-style synthetic (40 requests) | 2.81 / 2.67 | 2.61 / 2.32 | K5 3.61 / K3 2.99 |
| real coding prompts (16 requests) | 3.92 / 3.81 | 3.24 / 3.12 | K5 3.61 / K3 2.99 |
| K5, 12 short generic prompts, MXFP4 draft vs bf16 draft (greedy) | MXFP4 3.16-3.42 vs bf16 3.547 / 3.550 | — | — |

The details (gauge semantics, prompt-class spread 2.51-4.46, a broken path that simulation hid) are in
`acceptance-measurement`.

### C. Prefill MTP (draft seed) — second-hand and ours

| Run | Shape | Value | Reference | Delta | Status | Evidence |
|---|---|---|---|---|---|---|
| teammate a5-pmtp vs a4-spf (fresh decode) | 2P(TP4/DPA4) + 1D(TP8/DPA8), v0.5.21, C176 | 34,582 | 33,793 | +2.3 % | fixed | second-hand |
| teammate a5-pmtp vs a4-spf2 (warmed decode, no prefill MTP) | same | 34,582 | 34,862 | -0.8 % | info | second-hand |
| ours dcpx8c vs dcpx7b (cross-node DCP4 decode, C56) | 4+4 cross-node DCP4 decode | 19,997 | 21,302 | -6.1 % | kept for draft-input correctness (bundled with log-only stats; transfer pack was the bottleneck then) | experiment |

Here dcpx = our DCP-decode series (2026-10-22).

## Environment

See `items/env/environment.md`. In short:
- Hardware: AMD Instinct MI355X (gfx950), 8 GPUs per node; prefill `<prefill-node>` GPU4-7, decode `<decode-node>`
  GPU4-7; 8 RDMA NICs per node, Mooncake transfer engine.
- Software: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches) for the llr series. Earlier facts come from
  SGLang v0.5.19 (`a9fb1c3238`) and v0.5.21 (`11b1fb21de`) based images; the upstream status was read on SGLang main
  `4142235c2b` (2026-09-24).
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`): 78 decoder layers + 1 NextN MTP layer. The draft's routed experts are BF16 in
  the checkpoint (E = 257).
- Benchmark: InferenceX AgentX client, commit 918524ff94045b3f091115f1051c22a8588edf2b, dataset cc-traces-weka-062126.

## Watch out

- **Simulated acceptance is timing-only.** Every throughput number in this branch used `SGLANG_SIMULATE_ACC_LEN`.
  It forces the accept count and writes unverified draft tokens. The K3-vs-K5 verdict rests on the two simulated values
  (2.99 / 3.61); real acceptance was lower for both. The 48k stack garbles under real acceptance; a teammate's bisect
  (second-hand, still running at 2026-10-27) points mainly at prefill `SGLANG_PP_COMM_OVERLAP=1` (+ decode custom
  all-reduce). Whether speculation contributes was not established. See `sim-acceptance-waiver`.
- **Kit decode flags garbled the offline real-acceptance server.** On the tuning node, the kit's decode flags
  `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` together with custom all-reduce produced garbage output
  (bf16 and MXFP4 draft); without them and with `--disable-custom-all-reduce` the output was sane (responsible flag not
  isolated). All e2e rows here carry these flags, so real-acceptance values were measured on a different flag set.
- **Both legs.** EAGLE flags, `index_share_for_mtp_iteration` and K must be identical on prefill and decode. Our draft
  precision env (`SGLANG_GLM_NEXTN_MOE_PTPC=1`) was set on the **decode only** in llr26-llr37; the prefill draft
  layer, which writes the draft KV seed, stayed BF16. The effect of that mismatch was not measured (open). The
  `prefill-mtp-seed` child recommends identical draft precision too.
- **Last flag wins.** When appending speculative flags to a kit's extra-args, check the live `server_args`
  (`speculative_num_steps`, `speculative_num_draft_tokens`, `json_model_override_args`) in each leg's log.
- **Silent side effects of draft flags.** FP8 PTPC disables the draft's shared-expert fusion (log line). On v0.5.19
  the NextN draft class had silently lost shared-expert fusion. Grep the startup log for "fusion" and the flag's own
  confirmation line.
- **Changing K or draft precision changes M of the GEMMs and the graph memory.** Re-collect untuned shapes and re-test
  memory knobs. K3 hit 10 M values K5 did not; the FP8 draft produced 49 new BF16 GEMM shapes.
- **Publication rules.** InferenceX disallows an MXFP4 draft. Its rule for an FP8 draft was not established.
- **Decode caches.** With EAGLE/MTP, the PD decode ran radix-off and HiCache-off on our v0.5.19/v0.5.21 bases. In the
  v0.5.22-based image the PD check accepts EAGLE (code read in the sibling handoff `context-resend-decode-radix`).
  There, decode radix + session affinity cut transfer MB p50 864 -> 45 but scored -4.0 % (llr12, single run); DP-rank
  imbalance was observed in the same run (running/rank 12.5/13.0/8.3/10.4, one rank prealloc frac 0.42); that it
  caused the loss is not isolated. Re-read the guard on every rebuild.
- **Idle / padded DP ranks.** The index_share decode fault came from an eager IDLE DP-padding draft step. Test
  speculative shortcuts for hours with idle ranks present (`index-share-maf`).
- **Single runs.** Every e2e row is n = 1; only the stack spread (llr35/llr35r) was replicated.
- Open: K4 at C96/C104; e2e with real acceptance at K3 vs K5; DCP seed remap; the decode-only draft precision. See
  `## Open directions`.

## Open directions

GLM-5.2 numbers here are priors from single runs under simulated acceptance, not rules.
- **Not tried or not isolated.** K4 (golden 3.33) at C96/C104; K3 vs K5 end-to-end with real acceptance; FP8 draft
  precision on the prefill leg too (decode-only in llr26-llr37); the DCP seed remap; how the 10.7 ms K3 saving splits
  between draft and verify; which kit decode flag garbled the real-acceptance server; whether speculation adds to the
  48k-stack garble; decode radix + EAGLE with a balance-aware router (llr12 -4.0 %, n = 1, imbalance not isolated).
- **When the verdict could flip (inference).** Real acceptance far from the simulated values (K3/K5 ranking rests on
  2.99 / 3.61); a decode that is not step-bound at the target concurrency, or a lower concurrency (K can be chosen per
  concurrency, `mtp-depth`); a draft that is already quantized (no FP8 win to take); a kernel path with row limits
  (the decode overlay engages only at TARGET_VERIFY <= 128 rows, `kf-decode-overlay`); a base where decode radix /
  HiCache coexist with EAGLE (#40857 merged 2026-10-14), which changes what speculation costs.
- **If this lever stalls**, re-run `bottleneck-localization` and consider structural options: MTP off frees +7.3 % KV
  but loses speculation (`decode-capacity-closed-doors`); decode layout (`decode-dpa-vs-dcp`); P:D ratio / instances
  (`shape-pd-ratio-instances`, `deployment-shape`); decode prefix reuse (`context-resend-decode-radix`); decode KV
  sizing (`decode-kv-capacity`); EAGLE verify-prep D2H syncs (>= 0.86 ms, open, `decode-frontend-cpu`).
- **Cheap analysis before a GPU run on a new model.**
  - Read (LSP/serena): the draft-precision switch (`glm4_moe.py` PTPC path, `model_config.py` / `weight_utils.py`
    requantization gates for the draft class), `pd_disaggregation_hook.py` spec guard, `pipeline.py` hook order and
    `_resolve_speculative_algorithm_alias` (`speculative_hook.py`), `kv_cache_hook` radix/HiCache check.
  - Search upstream: sglang #40263, #40857, #37725, #32459 / #32574, #28771, #35694, #38292; the model's golden accept
    length per K in the benchmark rules.
  - Read on the current stack: decode step p50 and profile share of draft decode / TARGET_VERIFY / DRAFT_EXTEND
    (`decode-step-anatomy`), draft weight dtypes, "not found tuned config" shapes, free memory after graph capture,
    live server_args per leg, offline real accept length per K.
  - Unnecessary if decode is not the binding stage, or the draft is a small step share and already low precision.
    Decisive if the verify/draft share is large and real acceptance per K is measured: then sweep K at the target C.

## Mechanism (evidenced)

- One EAGLE iteration = K draft decode passes -> TARGET_VERIFY over K+1 rows per request -> DRAFT_EXTEND (see
  `decode-step-anatomy`). K3 vs K5 removes 2 draft passes and 2 verify rows per request; how the 10.7 ms step saving
  splits between them was not measured.
- The draft MoE was BF16 (CK 2-stage) while the target routed experts were MXFP4 a4w4. In DRAFT_EXTEND (1.52 ms per
  iteration, graph on) the BF16 draft MoE took 25.1 % + 12.1 % (single profiled run, 2026-10-08). That is the part the
  FP8 PTPC flag quantizes (log: draft expert weights under `model.layers.78.mlp` cast to fp8_e4m3 per-channel).
- The aiter fused-MoE tuner has no candidate kernels for BF16 no-quant E = 257 (stage1 tasks 0), so the BF16 draft MoE
  ran "using 2stage default" in all 10 token buckets and could not be tuned. Quantizing was the route instead.
- Decode HiCache with MTP fails upstream (second-hand code read, main `4142235c2b`): the PD hook forces
  `disable_radix_cache=True` on the decode when a speculative algorithm is set, and `kv_cache_hook` then rejects
  "enable-hierarchical-cache and disable-radix-cache are mutually exclusive". No direct check forbids the combination.

## Sub-items

### draft-quantization — Draft (NextN) MoE precision: online FP8 PTPC vs MXFP4 (knob)

Transferability: [arch:MTP+MoE]. Edges: `triggers -> aiter-gemm-retune`, `enables -> decode-mem-fraction`.

What: the GLM-5.2 MXFP4 checkpoint keeps the NextN draft's routed experts in BF16. Two ways to lower them were
tried on the decode leg:
- **Online FP8 PTPC** (per-token / per-channel): decode env `SGLANG_GLM_NEXTN_MOE_PTPC=1`, a flag that already
  existed in `${IMAGE}`. Its origin was not traced; flag-only code read in `glm4_moe.py`. Startup log:
  `SGLANG_GLM_NEXTN_MOE_PTPC=1: MTP fused MoE (model.decoder.mlp.experts) runs as PTPC-FP8`, `casting draft expert
  weights under model.layers.78.mlp to fp8_e4m3 per-channel`, and `GLM NextN PTPC does not support shared experts
  fusion. Shared experts fusion optimization is disabled.`
- **Online MXFP4**: `--speculative-draft-model-quantization quark_mxfp4` with our SGLang patch (about 20 lines in
  `model_config.py` and `weight_utils.py`). It widens the Qwen3.5-only requantization gates to
  `GlmMoeDsaForCausalLMNextN`, uses experts prefix `model.layers.<num_hidden_layers>.mlp.experts`, and keeps
  attention / indexer, `eh_proj` and `shared_head` in BF16. See `items/code/mxfp4_draft.patch`.

| Run | Change | Reference | Value | Delta | Step p50 ms | Status | Note |
|---|---|---|---|---|---|---|---|
| llr26 | FP8 PTPC, K5 | llr24 44,432 | 45,066 | +1.4 % | 55.3 -> 54.2 | kept | TPOT 17.6 -> 17.2 |
| llr29 | FP8 PTPC, K3 | llr27 46,565 | 47,014 | +1.0 % | 44.6 -> 43.3 | kept | TPOT 15.4 -> 14.9; qps 3.041 -> 3.063 |
| llr34 | MXFP4 instead of FP8 (PTPC off) | llr32 47,447 | 47,282 | -0.3 % | 42.1 -> 42.4 | neutral | started on the llr32 base because of a queue race; still one variable vs llr32 |
| offline | MXFP4 draft memory | bf16 6.92 GB | 5.07 GB | — | — | info | real acceptance K5 3.16-3.42 vs bf16 3.547/3.550 (12 prompts) |
| llr35 | GEMM retune csv #2: 49 BF16 shapes that appear only with the FP8 draft | llr33 47,957 | 47,843 | -0.2 % | 42.75 -> 42.3 | neutral, kept (0 untuned BF16 GEMMs left) | edge `triggers -> aiter-gemm-retune` |

Older related fact (v0.5.19, 2026-09-18): the NextN draft class `GlmMoeDsaForCausalLMNextN` inherited the DeepSeek
NextN class's `fused_shared_experts_architecture`, so the fusion gate's name compare never matched. The draft
silently ran without shared-expert fusion; the log said "Config does not support fused shared expert(s)". A fork fix
adding the attribute was verified live ("Shared experts fusion optimization enabled" 2x, draft weights 6.90 -> 6.92
GB). It was neutral: accept length min 2.8625 with it vs 2.55 without, one sample each with overlapping ranges.

Lessons:
- The draft runs every decode step; if its weights are the unquantized part of an otherwise quantized model,
  quantizing them is a cheap flag-level step-time win.
- Going below FP8 saved memory but no time and lowered real acceptance; FP8 was the sweet spot here.
- If a kernel path has no tunable candidates for a dtype/shape, change the dtype instead of tuning.
- Verify engagement in the startup log and look for disabled fusions; re-collect untuned GEMM shapes afterwards.

### spec-cache-interactions — Spec decoding vs decode caches (pitfall, owner of the fact)

Transferability: [agnostic SGLang PD, arch:MTP]. Edge: `blocks -> context-resend-decode-radix`.

Facts, with the version each was read on:

| Fact | Version / date | Evidence |
|---|---|---|
| The PD hook (`pd_disaggregation_hook.py` L97-113) raises for `--disaggregation-decode-enable-radix-cache` unless `speculative_algorithm` is None or DSPARK, so decode radix is off with EAGLE MTP | SGLang v0.5.21 (`11b1fb21de`), 2026-10-12; v0.5.19 base rejects any spec algorithm | code read |
| Upstream main rejected EAGLE / EAGLE3 / NEXTN with decode radix until 2026-10-14; only DSPARK was allowed (#40263, merged 09-19, which also allows decode radix + HiCache L1/L2 under DCP). #40857 (allow EAGLE/EAGLE3 + SWA ownership fix) merged to main 2026-10-14, so on bases after that merge no local opt-in patch is needed for EAGLE/EAGLE3; #40681 closed unmerged; #37725, #32170, #36686 open at 09-28. Whether NEXTN is still rejected before alias normalization on current main was not re-read | main `4142235c2b` 2026-09-24 / 09-28 snapshot; #40857 status re-checked 2026-10-29 | second-hand (teammate web/code research) + GitHub PR state |
| The teammate's local opt-in patch (`SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1`) allows EAGLE/NEXTN with topk 1 on the v0.5.19 base | v0.5.19 `a9fb1c3238` | second-hand |
| In the v0.5.22-based image used for the llr series, the PD check accepts EAGLE natively; llr12 ran decode radix + router `--session-affinity both`: transfer MB p50 864 -> 45, score 42,506 -> 40,814 (-4.0 %); DP-rank imbalance observed in the same run (running/rank 12.5/13.0/8.3/10.4, one rank prealloc frac 0.42), cause of the loss not isolated | SGLang `e9b22a0818`, 2026-10-24 | experiment (n = 1) + code read (sibling `context-resend-decode-radix`) |
| The PD hook runs before NEXTN -> EAGLE normalization (`pipeline.py` L127 vs L285; alias resolved in `speculative_hook.py`), so an allowlist of (None, DSPARK, EAGLE, EAGLE3) still rejects the documented spelling `--speculative-algorithm NEXTN` | main `4142235c2b` | second-hand code read |
| Decode HiCache with MTP: the launcher exits "Decode MTP and HiCache cannot both be enabled"; in SGLang it fails because the PD hook forces `disable_radix_cache=True` and the kv-cache hook rejects HiCache without radix | harness `engine.sh`; main `4142235c2b` | code read (launcher) + second-hand (SGLang) |
| Decode HiCache (write_through, ratio 1.5, kernel, page_first) on top of decode radix: 171,279 -> 163,539 total tok/s (-4.5 %), ITL 13.58 -> 14.42 ms, about +1.7 ms per decode step; py-spy: HiCache code ~0.3 % of the scheduler thread, the extra time is on the GPU timeline | P4D4 C40, 2026-09-24 | second-hand (teammate experiment, single runs) |
| Decode host receive (`--disaggregation-decode-host-receive-threshold`) needs a transport with `supports_host_destination` (none in tree; Mooncake support PR #43781 open) and dense MHA pools: unusable for MLA/DSA. PR #43407 (after our image) flips its semantics (1 = off, 0 = always on) | image `11b1fb21de`, 2026-10-12 | code read |
| Host memory cannot raise decode running capacity: every step reads every running request's full context, so only idle KV can live in host memory; `--disaggregation-decode-retraction-backup host_pool` only covers retracted requests (0 at C176) | v0.5.21 analysis, 2026-10-15 | second-hand code read |
| Upstream issues: #32459 (closed as completed 2026-10-03) EAGLE drops GLM-DSA multi-turn prefix reuse 97 % -> 40-53 % (aggregated; candidate fix #32574 open); #28771 (closed inactive) GLM-5.1 + EAGLE + HiCache + DSA acceptance decays over time; #35694 (open) overshoot tokens should stay out of radix keys (hit rate, not correctness) | 2026-09-24 | second-hand; not reproduced locally |

Consequence on GLM-5.2: every AgentX turn ships the whole context KV prefill -> decode. That is about 143k tokens x
55 KB, about 7.9 GB per request (arithmetic; per-token size from session notes). KV send residence was 5.25 s at
C44, the largest TTFT phase (v0.5.21 same-node). The lever and its measurements live in `context-resend-decode-radix`.

Lessons:
- Before planning a decode-side cache tier, check the feature-compatibility gates (spec decoding, DP attention, PP) in
  the server-args hooks and the launcher, and the order in which hooks run (a hook that forces a flag can block a
  combination no check forbids).
- Argument validators that run before alias normalization see raw CLI values; test every documented alias.
- A decode cache tier must be justified by decode KV pressure; at moderate load its per-step overhead dominated.
- Re-check flag semantics on every engine rebuild (upstream flipped 0 = off to 0 = always on).
- Before porting a local unlock, check upstream for competing PRs and contribute evidence rather than a duplicate.

## Cross-cutting lessons (model-agnostic)

1. A speculative-decoding config is a **two-leg** config in PD: algorithm, K, draft tokens, draft model / precision,
   and any model flag that changes the PD metadata must match on prefill and decode. A missing producer is silent.
2. Simulated acceptance makes A/B runs stable, but it is a choice of input. It decides depth verdicts and hides
   correctness. Measure real acceptance per K on the benchmark's own inputs and on real prompts, and keep a separate
   correctness gate.
3. At high batch on a step-bound decode, fewer draft passes and verify rows can beat a higher accept length. Sweep K at
   the target concurrency.
4. Every speculative change moves memory (graphs, draft KV, draft weights) and GEMM shapes. Re-test memory knobs and
   re-harvest untuned shapes afterwards; levers that failed before may now fit.
5. Check startup logs for silently disabled fusions and for the confirmation line of each draft flag.
6. Speculation closes doors elsewhere (decode prefix cache, decode cache tiers). Count those costs when choosing it,
   and re-read the guards on every engine version.
7. Under DP attention, idle / padded ranks and seedless requests push the draft onto eager paths. Test hour-scale with
   them present, and count eager steps explicitly.

## Sources

- Pack-up llrepro-k3-mtp (2026-10-26): README (e2e table llr24-llr28, real acceptance, side work), notes, site env
  files llr24-llr29, llr26 decode key log lines, `mxfp4_draft/` patch and start script.
- Pack-up llrepro-k3-fp8-gemm-mem (2026-10-27): README (llr27-llr36 table, decode state), notes.
- Pack-up llrepro-c104-conc (2026-10-27): site env llr37 / llr37r (final speculative config).
- Pack-up llrepro-pp4-dpa4 (2026-10-24) via the child `index-share-for-mtp` (llr1 / llr3).
- Pack-up glm52-mtp-garbled-decode-rootcause (2026-09-18): notes section 1, NextN fusion patch note.
- Pack-up decode-side-prefill-shapes (2026-10-08): operator analysis section 4 (draft MoE BF16 share).
- Pack-ups v0521-cap-c44c48 / v0521-hicache-sensitivity (2026-10-12..14): working process N1, upstream PD decode
  memory research R5.
- Patch inventory (2026-10-27): INDEX s14, config findings (a).
- Optimization ledger rows A-26, A-29, A-34, D; weekly report 2026-10-19..26.
- Teammate notes (second-hand): decode-kv-aware-mtp-radix (2026-09-24): UPSTREAM-STATUS, PERF-AB, DECODE-HICACHE;
  3p1d-tp4-tp8-v0521 RESULT section 6.5.
- Benchmark harness `engine.sh` / `config.full.sh` (launcher guard).
- Child handoffs `acceptance-measurement`, `mtp-depth`, `index-share-for-mtp`, `prefill-mtp-seed`; sibling handoff
  `context-resend-decode-radix`.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/mxfp4_draft.patch` (unreleased historical overlay, diff or raw log).
