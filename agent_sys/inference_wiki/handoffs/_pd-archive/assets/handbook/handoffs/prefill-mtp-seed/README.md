# PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed)

## Purpose

What it is: a pitfall of prefill/decode (PD) disaggregation with speculative decoding (EAGLE / NextN MTP). In SGLang PD
the prefill and decode are separate servers. If only the decode is started with `--speculative-algorithm EAGLE ...`,
the prefill has no NextN (draft) layer and no draft KV pool, so the KV transfer carries no draft-layer KV, no draft
DSA index-K and no draft seed (top-k / hidden state / DSA top-k seed). Nothing errors. The decode's draft layer then
reads whatever its pool rows held for the prompt positions (zeros in a fresh process, stale rows of earlier requests
later), and the first draft step of every new request has no seed and runs eager. The fix is to give the prefill the
same EAGLE flags as the decode ("prefill MTP", called "mode S" in the DCP design notes; without it = "mode N").

When it applies: any PD deployment where the decode runs a draft model that consumes per-token state the prefill is
supposed to produce (MTP/NextN, EAGLE heads, DSA indexer keys of the draft layer). It shows up as (a) a decode that is
slow when fresh and gets "faster" as it runs ("cold/warm drift"), (b) a low real acceptance length, (c) eager draft
steps that the server log does not report. It is invisible to throughput benchmarks that force the acceptance length
(`SGLANG_SIMULATE_ACC_LEN`), except through its timing effects.

Transferability: **[arch:MTP under PD]** (the producer/consumer check is model-agnostic; the k_scatter slowdown is
**[arch:DSA, gfx950 kernel specific]**; the DCP seed-remap question is **[arch:DSA + DCP decode]**).

Takeaway for a new model: start the PD prefill with exactly the decode's speculative flags (algorithm, steps, top-k,
draft tokens, draft model / draft precision), and keep them identical whenever MTP depth changes. Then verify that the
draft state really crosses the wire (draft entry count / pack size in the prefill log, draft kernel times on a fresh
decode, real acceptance on long prompts). On GLM-5.2 (teammate, second-hand) a fresh decode without prefill MTP ran
its draft top-k scatter 15-170x slower than a warmed decode (per-rank median 887-3,188 us per call cold vs 14-183 us
warm; 19-24 us with the fix); with the fix the first run on a fresh stack was about as fast as a warmed one (n = 1 each:
34,582 tok/s/GPU cold vs 33,793 cold without it, +2.3 %; -0.8 % vs the warmed 34,862) at a prefill cost of one extra
layer (about 4.6 GB/GPU, 6.6 % fewer prefill KV tokens). Our own cross-node DCP4 round that added it scored -6.1 %
(21,302 -> 19,997, single run, bundled with logging, taken while the transfer pack was the bottleneck); it was kept
for correctness of the draft input. Every later stack, including the 48.2k best stack, carries it.

## Tree position

- Parent handoff: `spec-decoding` (Speculative decoding (EAGLE / NextN MTP)), under `root`.
- Child handoffs: none (leaf).
- Sub-items covered inline (no separate nodes): the seedless-request eager draft step (code read, DPA min-reduce);
  the batch-wide eager trigger and its full-width eager buffers (teammate code read); mode N stale/zero draft KV
  (code read); the DCP seed-remap open question and the `SGLANG_DSA_DCP_PD_DROP_MTP_SEED` A/B switch; the PP-prefill
  and harness-audit details of applying prefill MTP.
- Cross-links (tree.final.json edges): `explains -> warm-stack-protocol` (part of the "first run on a fresh stack is
  slower" effect is this seed problem; teammate inference for our runs, measured on the teammate's stack).
- See also (siblings, not edges): `acceptance-measurement`, `mtp-depth`, `index-share-for-mtp`,
  `spec-cache-interactions`; DCP side: `dcp-on-pd-enablement`, `dcp-pack-fix`.

## How to run

Knobs (SGLang server args; exact values used on GLM-5.2):

| Where | Knob | Value on GLM-5.2 |
|---|---|---|
| prefill | `--speculative-algorithm EAGLE` | same as decode |
| prefill | `--speculative-num-steps` / `--speculative-eagle-topk` / `--speculative-num-draft-tokens` | 5 / 1 / 6 (K5 stacks); 3 / 1 / 4 (K3 stacks, llr27 and later; set on both legs) |
| prefill | `--max-running-requests` | set it explicitly (code read: with EAGLE the prefill is otherwise capped at 48); ours 64 |
| prefill (PP4 x TP1) | `SGLANG_PP_LAYER_PARTITION` | `20,20,20,18`: the last stage also holds the LM head and the NextN layer |
| decode | `SGLANG_SIMULATE_ACC_LEN` (+ `_METHOD=match-expected`, `_TOKEN_MODE=real-draft-token`) | perf runs only; 3.61 (K5) / 2.99 (K3). Never use for correctness. |
| decode, DCP only (diagnostic) | `SGLANG_DSA_DCP_PD_DROP_MTP_SEED=1` | A/B switch that drops the prefill's top-k seed (local, not filed, never run in a scored round) |
| our harness | `DCPX_PMTP=1` (exports `PREFILL_MTP=1`) | appends the decode's spec flags to `PREFILL_EXTRA_ARGS` |

Procedure (guidance, not a checklist to complete line by line; `items/command` has the commands). The minimum bar is
steps 1-4 plus one fresh-decode measurement; polishing the rest for its own sake is a waste of tokens and GPU hours.

1. Analyze first (cheap, no GPU run): read `speculative_algorithm` from both servers (`/get_server_info`). If the decode
   has EAGLE and the prefill has `None`, you are in mode N. On a new model or engine version, also do the code read and
   upstream search listed in `## Open directions` before spending GPU hours; it usually decides whether a throughput
   A/B is needed at all (this change is a correctness setting).
2. Copy every speculative flag of the decode to the prefill (algorithm, steps, top-k, draft tokens, draft model path and
   any draft-precision env such as a draft-MoE quantization switch). Set the prefill `--max-running-requests`.
   For a PP prefill, give the last stage fewer layers (it now hosts the NextN layer).
3. Update your harness: an audit that expects the prefill to have no speculative algorithm will trip on the change
   (ours did twice: the live-config audit and the AgentX env check).
4. Check the transfer carries the draft: the prefill log memory/pool lines (one more layer; on GLM-5.2 the DCP pack
   buffer went from 4 x 351.0 MB to 4 x 355.5 MB at chunk 8192 = 79 instead of 78 entries x 576 B/token). No
   "item length mismatch" / "state component count mismatch" / "Rejecting state transfers" lines.
5. Measure on a FRESH decode (first round after restart), because mode N only hurts while the pool is clean:
   decode step time at matched busiest-rank load (@6, @8 running), the draft-path top-k kernel time per call from a
   short profile, and round 1 vs round 2 drift. Optionally count eager draft steps (they are not in the log).
6. If the code read leaves the draft/seed path in doubt, measure real acceptance once (no `SGLANG_SIMULATE_ACC_LEN`, temperature 0, long prompts, mode N vs mode S on the
   same decode). The design notes predict a lower accept length for mode N on long prompts; no paired A/B exists in
   our data (see Result), so treat it as the check to run, not a known outcome.
7. Decision rule: keep prefill MTP whenever the decode runs MTP. It is the configuration of the InferenceX multi-node
   recipes and the only one where the draft sees the prompt. Do not "fix" the cold effect by pre-warming the pool,
   initializing the pool to non-zero values, or making the top-k kernel tolerate ties: those keep the draft reading
   wrong data. Recover the prefill cost elsewhere (prefill mem fraction, prefill kernels, prefill balance).

## Result

Throughput unit: AgentX `total_tput_tps` per GPU ("tok/s/GPU" = "tok/s/chip"), closed loop, simulated acceptance
unless stated. Run-to-run / node-to-node spread on these stacks is about +-1.5 % (teammate, same config on two node
sets) to ~3 % (ours); every row is a single run (n = 1) unless stated.

| Run (label) | Shape | Conc. | Reference | Value | Delta | Date | Status | Evidence |
|---|---|---|---|---|---|---|---|---|
| a5-pmtp (teammate; prefill MTP, fresh decode, first round) | 2P(TP4/DPA) + 1D(TP8/DPA8), 16 GPUs, v0.5.21 image | C176 | a4-spf (no prefill MTP, fresh decode) 33,793 | 34,582 | +2.3 % | 2026-10-21 | fixed (new baseline) | second-hand experiment |
| a5-pmtp vs warmed | same | C176 | a4-spf2 (no prefill MTP, second round, warmed) 34,862 | 34,582 | -0.8 % | 2026-10-21 | info (prefill cost) | second-hand experiment |
| a4-spf vs a4-spf2 (the drift itself) | same | C176 | a4-spf2 34,862 | 33,793 | -3.1 % | 2026-10-21 | info | second-hand experiment |
| 1P(PP4 chunk 8k + prefill MTP)+1D (teammate) | 1P(PP4)+1D(TP8), 12 GPUs | C64 | TP4/DPA prefill, no prefill MTP, cold, 23,241 (intvty p90 51.4) | 27,253 (p90 66.0) | +17 % (p90 +28 %) | 2026-10-21 | kept | second-hand experiment, confounded |
| same | same | C32 | 14,153 (intvty p90 73.2) | 16,085 (p90 106.7) | +14 % (p90 +46 %) | 2026-10-22 | kept | second-hand experiment, confounded |
| dcpx8c (ours; = dcpx7b + prefill MTP + log-only transfer stats) | cross-node 1P1D, prefill TP4/DP4 DPA, decode TP4 EP4 + DCP4, v0.5.22 overlay | C56 | dcpx7b 21,302 | 19,997 | -6.1 % | 2026-10-22 | kept (draft-input correctness) | experiment, bundled |
| later stacks (teammate kit + our llr runs) | 4+4 PP4 prefill + DPA4 decode | C80-C104 | - | carried up to the 48.2k best stack | n/a (never A/B'd off) | 2026-10-23..28 | kept | config read |

Details behind the rows:

- Teammate decode step at matched busiest-rank load (ms, @6 / @8 / @12 / @14 running): a4-spf (cold, mode N)
  48.7 / 50.4 / 72.9 / 75.6; a4-spf2 (warm, mode N) 37.6 / 39.2 / 66.2 / 69.2; a5-pmtp (cold, prefill MTP)
  36.5 / 40.0 / 67.0 / 69.6; a5-pmtp2 (second round, first 17 min) 35.5 / 39.1 / 64.0 / 70.8. ITL p50 23.4 / 20.0 /
  20.1 ms (a4-spf / a4-spf2 / a5-pmtp).
- Teammate profile, draft-indexer top-k scatter kernel `k_scatter` median per call over 8 ranks: cold mode N
  887-3,188 us; warm mode N 14-183 us; prefill MTP 19-24 us (round 2: 16-25 us). 40-step GPU busy / span:
  820 / 3,783 ms, 364 / 3,140 ms, 256 / 2,913 ms.
- Teammate prefill cost (a5-pmtp vs a4-spf2): GPU KV per rank 2,501,248 -> 2,336,704 (-6.6 %); prefill cache share
  95.6 % -> 95.7 %; prefill new tok/s 24,366 -> 23,561 (-3.3 %); TTFT p50 / p90 / mean 7.3 / 14.6 / 11.2 ->
  7.6 / 15.5 / 11.9 s; waiting-for-transfer per decode rank 5.37 -> 5.65; decode KV > 90 % time 28.2 % -> 26.1 %.
- Teammate low-concurrency rows changed prefill PP4, chunk 8k and prefill MTP together; the teammate attributes the
  decode-step gain (@6 41 ms vs 46 ms cold) to prefill MTP. Not separated.
- Ours dcpx8c vs dcpx7b: qps 1.315 -> 1.232, TPOT 16.7 -> 16.9 ms, TTFT p50/p90 11.13/36.99 -> 11.57/42.57 s,
  KV transfer latency p50/p90 11.29/28.99 -> 12.29/32.28 s, ISL 128,756 -> 129,211. At that time the DCP transfer
  pack was the bottleneck (fixed in the next rounds, see `dcp-pack-fix`), so this delta says little about prefill
  MTP alone.
- Seedless eager draft steps (ours, code read + counters, mode N, v0.5.21, DPA4 decode): upper bound of eager
  draft-decode steps about 12.5 % (cross-node g4x1 = cross-node 1P1D baseline run) vs about 8.6 % (same-node idxf1b);
  a debug run (dbge6a, one node, index_share on, idle-backend fix + seed guard counters) counted on DP0 pd_seedless batches 1,360 and
  draft_eager 3,653 of 83,297 draft iterations (4.4 %, computed). The per-step cost of these eager steps was NOT
  measured; at matched load the cross-node vs same-node TPOT residual was about +0.1 ms, so they were not the main
  TPOT factor there.
- Real acceptance (second-hand): with mode N the teammate's bring-up check (long-context retrieval, 41k-122k) gave
  accept length 1.6-2.1; the teammate quotes our 1P1D AgentX real-acceptance measurement as 2.59; golden 3.61. Prefill MTP + DPA decode:
  real accept length median 4.5-4.6 (teammate, different prompt set). The September real-acceptance pack-up ran with
  prefill `speculative_algorithm None` and measured 2.15-3.07 per rank. These are different prompt sets; no paired
  mode N vs mode S acceptance A/B exists in our data.
- DCP seed remap: not measured (open, see Watch out).

## Mechanism (evidenced)

Code read (SGLang v0.5.21 image and the v0.5.22-based DCP branch `ae529c96bf` / overlay `93034eba91`; line numbers as
read there):

1. Mode N registers no draft entries: the prefill appends draft entries only when it has a draft pool
   (`disaggregation/prefill.py:297-312`), so `num_draft_entries = 0`; the decode's extra NextN entry has no source and is
   skipped by the layer-id pairing (`disaggregation/utils.py:1128-1150`, "n_dst may exceed n_src when the decode side
   runs speculative decoding and the prefill side does not"). No error. (Second-hand: the InferenceX AMD multi-node
   recipe comments that newer SGLang reports "state component count mismatch" here while older versions tolerate it
   silently; the SGLang versions we and the teammate ran raised no error. Which component, transfer backend or SGLang
   version does the rejecting was not checked by us.)
2. The first decode batch is PREBUILT and never enters a forward (`disaggregation/decode_schedule_batch_mixin.py:23-35`),
   so nothing on the decode writes draft latent KV / draft index-K for prompt positions; only generated tokens get it.
3. The prefill writes `output_topk_p`, `output_topk_index`, `output_hidden_states` and the DSA seed only with EAGLE
   (`prefill.py:1009-1022`, `disaggregation/utils.py:602-623`); otherwise they stay zero and the seed stays -1
   (`utils.py:436-450`). An all -1 seed gives `dsa_topk_indices = None` (`speculative/eagle_disaggregation.py`), so the
   first draft step is not graph-compatible and runs eager. Under DP attention graph compatibility is min-reduced over
   DP ranks (`dp_attn.py:54-70`), so one seedless request makes all DP ranks run that draft step eager
   (`eagle_disaggregation.py:63-108`, `decode.py:2529-2534, 3020-3045`). The server log's `cuda graph` field covers
   target-verify only, so these steps are invisible (`eagle_worker_common.py:607` -> `eagle_utils.py:614` ->
   `metrics_reporter.py:756`).
4. Teammate code read of the overlay: one new request without a seed is enough to put the whole batch's draft in eager
   (`speculative/eagle_info.py:257-270`); eager steps allocate `[6*bs, W]` int32 page tables and fp32 indexer logits at
   full `req_to_token` width (~1.05 M columns; about 1 GB each at bs 40, 3.2 GB at bs 128;
   `dsa_backend.py:1143`, `paged_mqa_logits.py:110-114`). The teammate infers (no allocation trace) that these
   variable-shape allocations explain a +15-17 GiB growth of reserved memory on a DCP decode.
5. Teammate kernel read + profile: the draft indexer's top-k first finds a threshold bucket from a histogram, takes
   elements above it, and appends elements EQUAL to it as candidates (512 per block, then one global atomic per element
   on the same row cursor). Indexer scores are ReLU-weighted sums, so positions whose K is zero score exactly 0; a row
   full of zero K puts everything into the threshold bucket and the kernel runs 15-170x slower. Stale (non-zero) rows
   are fast but select wrong tokens (teammate inference from the code read; draft quality in the warm mode-N state
   was not measured). Teammate summary: fresh process = slow; dirty pool = fast but wrong drafts; prefill MTP = fast
   (measured) and reading the real prompt KV (code read).

Prefill MTP side (our code-read workflow, 19 agents, adversarially verified, not measured): EAGLE on a PD prefill loads
NextN + a draft KV pool (cell size +1 layer; OffloaderV2 does not offload the draft layer), runs one extra draft-extend
forward per chunk, HiCache packs the draft as an extra host layer; under DCP4 the draft KV is sharded like the target
(+1/78 bytes; pack buffer 351 -> 355.5 MiB); no assert against prefill + OffloaderV2 / HiCache / DPA.

## Sub-items

### Seedless requests and eager draft steps under DP attention
See Mechanism 3 and the dbge6a counters above. Diagnostic: count eager draft steps with a counter in the draft path
(our debug build had `pd_seedless` / `draft_eager` / `draft_iters` counters); the stock log does not show them. A
hypothesis from our DCP rounds (not established): in two index_share=true DCP rounds without prefill MTP (dcpx3,
dcpx4) the decode crashed with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` right after `_fused_dsa_draft_extend_metadata_kernel`
/ `_fused_dsa_decode_metadata_kernel` were loaded late, with 0.01-0.67 GiB free device memory; these late loads appeared only in
index_share=true rounds. Seedless requests running an eager draft path were suspected; not proven.

### Batch-wide eager trigger and its memory (teammate code read)
Eager draft steps are entered when bs > captured graph max (e.g. `--max-running-requests 256` with graph max 128) or
when any new request lacks a seed. Rule: keep `--max-running-requests <= --cuda-graph-max-bs-decode` and make sure the
prefill sends seeds, so the decode never enters an eager path whose buffers scale with the maximum context length.

### Mode N stale draft KV (code read, DCP branch)
Same with and without DCP: under DCP the stale rows are still valid slots on their owning rank, so nothing goes out of
bounds; the target output stays exact (verify), only draft quality on long prompts degrades. Cheap checks from the
design notes: (a) pack/pool size in the prefill log (78 vs 79 entries); (b) real accept length at C1, 4 prompts x 400
tokens, temperature 0, mode S vs mode N on the same decode, plus one short prompt (< 64 tokens) as control.

### DCP decode: the seed is not remapped to local slots (open)
The prefill sends `output_dsa_topk_indices` as the seed for the decode's first draft step. Under DCP the decode does not
remap it to local slots (`layers/attention/dsa/utils.py:173-181`); it keeps request-relative positions and uses an
unfused TopK (`utils.py:184-199`). Risk R2 of the DCP design: if mishandled, real accept length drops to ~1. Planned
check (never run in our group): mode S real accept length vs mixed (non-PD) DCP4 (sglang #44322 reports 3.47), then the
decode with `SGLANG_DSA_DCP_PD_DROP_MTP_SEED=1`; ~1 without the env and normal with it = seed path broken under DCP.
All our DCP perf rounds used simulated acceptance, which hides this.

### Applying prefill MTP with a PP prefill
The last PP stage holds the LM head and the NextN layer (teammate kit: `SGLANG_PP_LAYER_PARTITION=20,20,20,18` for
78 layers at PP4); in the teammate's reading of the DCP branch design, the draft KV is sent only from the last stage (not run). The InferenceX GB300 recipe
moved to one PP4 prefill worker per node relying on upstream sglang #39378 ("Fix disagg PP MTP for GLM-5.2", merged
2026-09-19). With prefill MTP, `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` raised an AssertionError (our llr20b).

## Environment

See `items/env/environment.md`. Short form: MI355X (gfx950) nodes, 8 GPUs each; SGLang PD with Mooncake KV transfer;
`${IMAGE}` = SGLang v0.5.21-based ROCm image + local patches (teammate a4/a5 rows, our g4x1/dbge6a counters) or
SGLang v0.5.22-based ROCm image + DCP overlay (sglang commit `93034eba91`, branch `ae529c96bf`; our dcpx rows and later
stacks). Model GLM-5.2 MXFP4 (DSA attention, 78 layers + 1 NextN MTP layer). Client InferenceX AgentX.

## Watch out

- Silent: no error, no warning, correct target output. Only draft kernels, cold/warm drift and real acceptance show it.
- Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN`) hides draft quality but not the timing cost; never present a
  simulated-acceptance score as evidence that the draft path is correct.
- A fresh-stack benchmark (InferenceX style: new server, short warm-up) runs exactly the cold case. Warmed mode-N scores
  depended on dirty memory; the teammate retired his 35,377 best for that reason. Do not compare mode-N warm runs with
  mode-S runs as if they were the same configuration.
- Prefill MTP is not free: one more layer (about 4.6 GB/GPU on GLM-5.2), fewer prefill KV tokens (-6.6 %), one extra
  draft-extend forward per chunk, slightly higher TTFT. Size the prefill KV again after enabling it.
- Prefill `--max-running-requests` must be set explicitly with EAGLE (code read: cap 48 otherwise).
- Keep the two legs' speculative flags identical when changing MTP depth or draft precision (our K3 change was applied
  through both PREFILL_EXTRA_ARGS and DECODE_EXTRA_ARGS, appended after the kit's 5/1/6 defaults; argparse keeps the last value).
- Harness audits that assume "no MTP on prefill" will stop the run; update them together with the flag.
- Simulation env on the prefill: InferenceX sets the three `SGLANG_SIMULATE_ACC_*` vars on every role with spec decoding,
  prefill included; our stacks set them on the decode only. Our code read noted that on ROCm the prefill auto-enables
  rejection sampling unless `SGLANG_SIMULATE_ACC_LEN` is visible to it; we left it as in the teammate's kit. Effect
  not measured (open).
- Our own -6.1 % (dcpx8c) is one run, bundled with log-only stats, taken while transfer was the bottleneck; the
  teammate's +2.3 % / -0.8 % rows are second-hand and on another cluster. No clean same-stack A/B of prefill MTP
  alone exists in our data; the low-concurrency +14-17 % rows are confounded with PP4 and chunk 8k.
- DCP decode: seed remap under DCP is unverified (open); real acceptance under PP prefill + prefill MTP + DCP decode
  was never measured in our group.
- Part of the generic "first run is slower" effect (`warm-stack-protocol`) may come from this problem; for our own
  stacks that link is the teammate's inference, not measured.

## Open directions

GLM-5.2 numbers here are priors, not rules.

- Not isolated: no same-stack A/B of prefill MTP alone exists (dcpx8c -6.1 % is bundled with logging and was taken while
  the DCP pack was the bottleneck; +2.3 % / -0.8 % are second-hand, n = 1; the +14-17 % low-C rows are confounded with
  PP4 and chunk 8k). Every stack since 10-23 carries it, so its cost on the 48.2k stack is unknown.
- Not measured: the per-step cost of seedless eager draft steps (dbge6a: 4.4 % of draft iterations); real acceptance
  mode N vs mode S on one decode; the DCP seed remap (`SGLANG_DSA_DCP_PD_DROP_MTP_SEED=1` A/B, never run); the
  prefill-side `SGLANG_SIMULATE_ACC_*` scope; real acceptance under PP prefill + prefill MTP + DCP decode.
- Could flip (inference): the cold slowdown is tie handling in the gfx950 DSA draft top-k (`k_scatter`); elsewhere the
  drift may vanish, leaving only the correctness side. The prefill cost (+1 layer, -6.6 % KV) weighs more on a
  prefill-bound stack (`prefill-kv-capacity`). Newer SGLang may reject mode N outright (second-hand InferenceX comment).
- If the prefill cost is not recovered: keep the flag (correctness) and move structurally: `shape-pd-ratio-instances`
  (more prefill instances), `prefill-pp4-tp1`, `prefill-mem-fraction`, `mtp-depth` (K on both legs), `draft-quantization`;
  under a new decode layout see `dcp-on-pd-enablement` (sharded draft KV relayout) and `decode-max-running-graph-bs`.
- Cheap analysis before a GPU run on a new model:
  - Code (LSP/serena): draft-entry registration in `disaggregation/prefill.py`, layer-id pairing in
    `disaggregation/utils.py`, seed writes (`output_topk_p/index`, `output_dsa_topk_indices`), the seedless -> eager path in
    `speculative/eagle_disaggregation.py` / `speculative/eagle_info.py`, the DP min-reduce in `dp_attn.py`; under DCP the
    seed handling in `layers/attention/dsa/utils.py`.
  - Upstream: `gh search prs/issues` disagg/PP + MTP, "state component count mismatch"; e.g. sglang #39378, #44322.
  - Logs/metrics: both legs' `speculative_algorithm`, prefill pack lines (+1 entry), fresh-decode draft top-k profile.
  - Decisive: legs already identical and the pack has the extra entry -> no experiment needed. Mode N but fresh-decode
    draft kernels no slower than warm -> apply for correctness and measure only the prefill cost. Run the real-acceptance
    A/B only when the code read leaves the seed/draft-KV path in doubt (e.g. a new decode layout).

## Sources

- Teammate result log of the 2P1D campaign on a second cluster (2026-10-19..21), sections 2.12-2.14 (cold/warm drift,
  root cause, a5-pmtp verification).
- Teammate result log of the 2P1D v0.5.22 campaign (2026-10-20..22), PP4 chunk 8k C64 / C32 rows.
- Teammate 4+4 kit README note 10 and `worker.sh` comment (prefill carries the decode's EAGLE flags).
- Teammate DCP4 analysis (2026-10-22) and DCP4 improvement notes (2026-10-23) section 4 (eager full-width buffers).
- Pack-up dcpx-pack-fix-best (2026-10-23), opt.readme §3 and notes §4-5; harness DCP config file
  (DCPX_PMTP block).
- Pack-up v0521-baseline-xnode-g3g4 (2026-10-22), tpot_analysis §3 and notes §6 (seedless eager steps).
- Pack-up dcp4-pd (2026-10-22), design `pd_dcp_dsa.md` §2/§5 and `t4_runbook.md` (Steps, Mode N).
- Patch inventory (2026-10-27): INDEX D12, PR_STATUS, config_findings (C-20, prefill MTP row).
- InferenceX vs SGLang/Dynamo analysis (2026-10-23): EAGLE 5/1/6 on prefill, synthetic acceptance on every role.
- Debug ledger entries 2026-10-20 14:5xZ (dbge6a counters), 2026-10-21 08:0xZ, 2026-10-22 07:3xZ, 15:47Z-19:2xZ.
- Pack-ups llrepro-k3-mtp (2026-10-26) REPRODUCE and llrepro-c104-tail (2026-10-28) `worker.sh` / site env.
