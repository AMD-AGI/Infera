# Simulated acceptance waives correctness

## Purpose

What this node is: the pitfall that comes with the standard benchmark knob for speculative decoding (MTP / EAGLE) in
SGLang, `SGLANG_SIMULATE_ACC_LEN`. Every GLM-5.2 AgentX throughput number of this campaign (20.7k -> 48.2k
tok/s/chip, 2026-09-18..10-28) was measured with it set on the decode leg: 3.61 at MTP depth K5 (EAGLE 5/1/6, the InferenceX GLM-5.2
value) and 2.99 at K3 (EAGLE 3/1/4, the ATOM-derived recipe value, Infera PR #209). The knob FORCES how many draft tokens each verify step
accepts. It does not choose WHICH tokens are right, so the deployment emits wrong (garbled) text by construction,
the acceptance gauge reports the forced value, and no throughput number made this way says anything about output
correctness. It also hides real decode / KV bugs: the ~48k stack (llr35, the base of the best run) was later found to
garble under real acceptance (teammate's probe, second-hand) after levers such as decode custom all-reduce, fused
decode kernels, async depth, stream interval and PP comm overlap had been kept on simulated runs only.

Applies to: any model served with speculative decoding where benchmark runs fix the acceptance length so that
throughput is comparable across runs and engines (AgentX / InferenceX style). Not relevant for models or legs that
run without a draft.

Transferability: [arch:MTP] (any draft-verify speculative scheme with a forced-acceptance knob); the env names and
code paths are SGLang-specific; the lessons are model-agnostic.

Takeaway for a new model: use forced acceptance for throughput work, because it removes acceptance noise from the
comparison, but treat it as a timing-only mode with three hard rules. (1) Never gate a simulated run on text
coherence and never "fix" its garbled output; a garbled smoke under simulation only proves that KV moved prefill ->
decode. (2) Run correctness with simulation OFF on the same engine config, before the perf phase and again on the
final stack (and on any lever that touches numerics or communication); enforce "sim OFF" inside the eval script.
(3) Do not reason that a forced value below the real mean is "conservative" - forcing picks a count, not correct
tokens - and do not present the forced gauge, or any OSL/token-count figure from a simulated run, as model behaviour.
Also record the real acceptance on your workload, because the throughput you report rests on the forced value.

## Tree position

- Parent handoff: `correctness` - Correctness under performance tuning.
- Ancestors: `correctness` -> `root` (PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none (leaf).
- Inline sub-nodes: none assigned in the tree; covered here as subsections: S1 what the knob does (code read),
  S2 garbled output is the design (smoke = transport check only), S3 the "forced < real mean is conservative"
  fallacy, S4 the coherence-gate trap (a healthy 4.6 h run torn down), S5 what simulation masks (real bugs,
  real acceptance, OSL), S6 the operating protocol (perf track vs correctness track).
- Cross-links (edges from the tree):
  - `related -> acceptance-measurement` (how to measure real acceptance; real vs simulated values per depth)
  - `related -> tuning-flow` (correctness gate with real acceptance at step 1 and re-qualification at step 8)
- Related handoffs this node points to (not formal edges): siblings under `correctness`: `correctness-gates` (the
  real-acceptance test suite), `custom-ar-garble` (the v0.5.19 bug that made the campaign switch to simulated perf
  runs), `best-stack-garble` (the 48k stack garbling under real acceptance); under `spec-decoding`: `mtp-depth` (the
  K3 lever that rests on the simulated pair 3.61 / 2.99).

## How to run

Knobs (decode leg; SGLang env, read in `environ.py`):

| env | value used on GLM-5.2 | meaning (code read) |
|---|---|---|
| `SGLANG_SIMULATE_ACC_LEN` | 3.61 (K5) / 2.99 (K3); default -1 = off | forced mean accept length (tokens per verify step incl. the bonus) |
| `SGLANG_SIMULATE_ACC_METHOD` | `match-expected` (default) | per step draws floor or ceil of the value so the mean matches; `multinomial` = normal(mean, 1) rounded, does not match the mean |
| `SGLANG_SIMULATE_ACC_TOKEN_MODE` | `real-draft-token` (default in the overlay is `fixed`) | `real-draft-token`: emits the draft's own top-1 chain tokens + a target-argmax bonus; `fixed`: emits token id 100; requires `speculative_eagle_topk=1` |

Harness wrappers seen in the kits: the teammate kit's `SIM_ACCEPT_LEN=<v>` (empty = real acceptance) adds all three
envs to the decode container; our v0.5.21 harness used `DECODE_SIMULATE_ACC_LEN=<v>` (empty = real acceptance).

Suggested procedure (a guide, not a checklist to polish; the correctness-related steps are the ones that matter):
0. Cheap analysis first (minutes, no GPU): grep your engine build for the simulation knob and read what it does
   (see Open directions for the functions to open); note the forced value you plan to use and where it came from;
   check whether the eval script already detects a simulated deployment. This decides whether step 2 is needed now.
1. Correctness track, simulation OFF: bring the stack up with the three envs absent from the decode container
   (check the live env with `docker inspect`; the launch script can differ), run smoke + an eval (GSM8K) +
   long-context probes (see `correctness-gates`). A guard in the eval script that exits when the decode env has
   `SGLANG_SIMULATE_ACC_LEN` is cheap and prevents a simulated run from being read as an accuracy result.
2. Measure real acceptance on workload-like prompts at each MTP depth you will benchmark (see
   `acceptance-measurement`). Write it next to the simulated value you will use.
3. Perf track: set the three envs on the decode leg only (as here; see Watch out for the prefill side), keep the
   value fixed for every run that is compared, and run the bring-up smoke only as a transport check (KV arrived,
   no error) - garbled text is a pass. Skip the coherence gate here (or set the driver's override, e.g.
   `ALLOW_GARBLED=1`); on GLM-5.2 it tore down a healthy run.
4. Read the per-rank `sglang:spec_accept_length` from decode `/metrics` after the bench as a wiring check: every rank
   that served decode should read near the forced value (ranks that served nothing read 0.0).
5. Re-qualify: after the perf phase, and for any kept lever that touches numerics or communication (custom
   all-reduce, fused kernels, PP comm overlap, quantized draft, overlap/async scheduling), rerun step 1 on the final
   stack. Report the garble-free throughput separately from the simulated number.

Decision rule: a throughput delta measured under simulation is kept only as "faster at a fixed acceptance"; it is not
a deliverable until the stack passes step 1 with simulation off. Levers that change acceptance itself (MTP depth,
draft precision) cannot be judged under simulation alone - their gain rests on the chosen forced values.

`items/command` has the env settings, the per-rank gauge read, the env audit, the eval guard and the coherence gate
in placeholder form. The steps and the kind check are a minimum bar; adapt them to your harness rather than
reproducing every detail.

## Result

What happened on GLM-5.2 (MI355X, SGLang v0.5.19 -> v0.5.22-based images, PD 1P1D). No throughput delta belongs to
this node; the rows are the observations that establish the pitfall. n = 1 per row unless stated.

| # | observation | value | reference / comparison | date | status | evidence |
|---|---|---|---|---|---|---|
| 1 | Three-deployment table (parallel P8D8/TP8 session, recorded in our pack-up): A sim OFF -> coherent, real accept 4.69; B sim 3.61 + fused top-k OFF -> garbled; C sim 3.61 + IndexShare OFF -> garbled (`1!au!au!...`, 3/3 probes) | sim is the only variable aligned with garbling | prediction written before the test ("sim off + workaround kept will still be garbled") | 2026-09-18/19 | info (falsified the fused-top-k hypothesis) | second-hand (parallel session) |
| 2 | t2e stack (a cross-node P4D4 sweep stack, sim 3.61, custom AR on): garbled probe read as invalidation, stack torn down | > 4.6 h of load with no decode GPU memory access fault; C40 and C56 points valid timing data | the coherence gate is right only for real-acceptance runs | 2026-09-19 | info (avoidable loss of a healthy run) | experiment |
| 3 | Same-node P4D4 C40, sim 3.61: smoke reply | `1!Sans!Sans!...`; gauge ~3.59 | forced 3.61 | 2026-09-22 | info | experiment |
| 4 | Same-node C40 (triton, IndexShare on), per-rank gauge | 3.575 / 3.500 / 3.525 / 3.650 (mean 3.5625) | forced 3.61 | 2026-09-23 | info | experiment |
| 5 | v0.5.21 prefill rounds, `spec_accept.after-bench` | 3.55-3.78 per DP | forced 3.61 | 2026-10-13 | info | experiment |
| 6 | cx90 = pf90 (the then-best v0.5.21 same-node throughput config, C48) with ONLY the three SIMULATE envs removed (dryrun diff) | 22/23 tests pass (smoke x6 greedy+sampled, needle 8k-256k x 3 depths, 5-fact 100k x 2); the fail was `needle_128k_d10` sampled, `finish=length` after 4101 reasoning tokens vs `max_tokens` 4096 | same engine config as the scored row | 2026-10-14 | info (correctness track) | experiment |
| 7 | Real acceptance, separate single-node TP4/DP4 server, bf16 draft, no simulation: AgentX-style synthetic (40 req) | K5 2.81 greedy / 2.67 sampled; K3 2.61 / 2.32 | simulated 3.61 (K5) / 2.99 (K3) | 2026-10-26 | info | experiment |
| 8 | Same, real coding prompts (16 req) | K5 3.92 / 3.81; K3 3.24 / 3.12 | simulated 3.61 / 2.99 | 2026-10-26 | info | experiment |
| 9 | MTP K3 lever (llr27 = llr24, the K5 best stack at C96, + EAGLE 3/1/4, sim 2.99) | 46,565 tok/s/chip (+4.8 % vs llr24 44,432) | rests on the simulated pair 3.61 / 2.99; not run e2e with real acceptance | 2026-10-26 | kept, caveated | experiment (sim) |
| 10 | Best-stack check with real acceptance (llr35 = the 47.9k stack: K3, draft FP8, custom AR, PP comm overlap, ...) | 200-question probe 10 garbled; long-context needle 13/64 at 16k, 2/16 at 86k vs 64/64 on the reference; main cause prefill `SGLANG_PP_COMM_OVERLAP=1`; decode custom AR adds short-prompt garbles | every lever in that stack was kept on simulated runs only | 2026-10-27 | open (see `best-stack-garble`) | second-hand (teammate bisect) |
| 11 | v0.5.19 TP4/DP4 decode custom all-reduce corrupted the speculative path under real acceptance (with IndexShare off); `--disable-custom-all-reduce` fixed text and acceptance | - | 5-round A/B | 2026-09-18 | fixed then (see `custom-ar-garble`); the reason the campaign moved perf work to simulated acceptance | experiment |
| 12 | Teammate kit protocol: real acceptance for smoke (6/6) and GSM8K (0.9697 strict / 0.9704 flexible, 1,319 q, conc 64); `SIM_ACCEPT_LEN=3.61` only for AgentX (2P1D C176 35,637 tok/s/GPU) | - | split perf / correctness tracks | 2026-10-24 | method | second-hand (teammate kit README) |
| 13 | Real-acceptance check on a single TP4/DP4 server (v0.5.22-based image, bf16 and MXFP4 draft): the kit decode flags `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` together with custom all-reduce gave garbage output; without them and with `--disable-custom-all-reduce` output was sane | responsible flag not isolated | all e2e perf runs of that phase carried these flags; simulation hid it | 2026-10-26 | open | experiment (single server, not PD) |

Noise band and replicates: not applicable to the pitfall itself. Rows 7-8 are single measurements per cell; row 10 is
one bisect round (round 2 had no result at the time of the source). The run-to-run spread of simulated AgentX scores
on this campaign is about +-0.9 % at C80 (3 runs each of two configs), measured with simulation on; the spread
with real acceptance was not measured.

Not measured: e2e AgentX throughput with real acceptance on any of the scored stacks. Real acceptance on AgentX-style
prompts is below both simulated values (rows 7-8), so real throughput would differ from the reported numbers; the
size and even the sign of that difference per lever is not established. The "garble-free" envelope runs of the
last days (prefill PP comm overlap off, decode custom AR off; see `best-stack-garble` / `tuning-flow`) were also
perf-track runs; they remove the known garble causes but are not real-acceptance throughput.

## Mechanism (evidenced)

S1 - what the knob does (code read, v0.5.22-based SGLang overlay; the same logic was read at
`spec_utils.py:401-434` in the v0.5.19 image):
- `spec_utils.py:404-440` `sample_simulated_acc_len`: with `match-expected`, each verify step draws floor or ceil of
  the value (e.g. 3 or 4 for 3.61) with weights that make the mean equal the value, clamped to [1, spec_steps+1].
- `spec_utils.py:442-484` `generate_simulated_accept_index`: sets the accept index to the first N positions
  regardless of what the target accepted and sets `num_correct_drafts = N - 1`. In `real-draft-token` mode it writes
  the draft's top-1 chain candidates into `predict` for the accepted positions and the target's prediction at
  position N-1 as the bonus; in `fixed` mode it fills `predict` with token id 100.
- `eagle_utils.py:809-830`: the simulation runs after the real verify (the target forward and verify are still
  computed, then the accept result is overwritten); `real-draft-token` requires `speculative_eagle_topk=1`.
- `arg_groups/speculative_hook.py:28-62`: on HIP, rejection sampling is auto-enabled for EAGLE topk=1 unless
  `SGLANG_SIMULATE_ACC_LEN` is visible to that server ("the Triton chain sampler is paid for and thrown away").

S2 - garbled output is the design: from S1, accepted tokens are unverified draft tokens; once one is wrong the
draft continues down its own branch (topk=1) and the divergence compounds (mechanism note supplied by a parallel
session and recorded in our pack-up; the compounding itself was not traced token by token - inference consistent
with S1). Hence `1!Sans!Sans!...`, `1!au!au!...` replies. A router smoke that returns any text still proves the
request was prefilled, its KV transferred and decode ran.

S3 - the fallacy "real acceptance is 4.69, we force only 3.61, so forcing is conservative and cannot corrupt" is
wrong: 4.69 counts tokens that agree with the target; forcing chooses a count, not correct tokens (S1). A forced
count below the real mean still writes wrong tokens. Row 1 falsified the competing explanation (fused top-k) with a
prediction written down before the test.

S4 - the coherence gate (3 temperature-0 probes; fail on a leading `1!` or any 1-8 char substring repeated 5+ times,
checking both `content` and `reasoning_content` because GLM-5.2 garbles inside the reasoning field) is correct for
real-acceptance runs and wrong as a precondition for simulated runs: it tests a property the configuration violates
on purpose. Row 2 lost a healthy run to it; the P8D8 driver then gained `ALLOW_GARBLED=1`.

S5 - what simulation masks: (a) real decode/KV/communication bugs - rows 10, 11 and 13; (b) the real acceptance and
hence the real speculative gain - rows 7-9; (c) every token-count-derived figure: under forced acceptance the emitted
text is unverified draft output, so OSL and output-length figures describe the draft, not the target. The pack-up
also asserts that input-side throughput and TTFT are prefill-side and unaffected; that was not measured (in a
closed-loop multi-turn benchmark the draft-made output feeds later turns, so treat it as unverified).

## Environment

See `items/env/environment.md`. Summary: <prefill-node> -> <decode-node> (and same-node <tuning-node>) with 8x AMD
MI355X each, ${IMAGE} (SGLang v0.5.19 / v0.5.21 / v0.5.22-based ROCm images + local patches), GLM-5.2 MXFP4 at
${MODEL_DIR}, fp8_e4m3 KV, decode EAGLE MTP K5 (5/1/6) or K3 (3/1/4), AgentX 3600 s closed-loop benchmark from
InferenceX (`918524ff` in the teammate kit). Simulation envs set on the decode leg only.

## Watch out

- Simulated acceptance != correctness. Never present the acceptance gauge (it reports the forced value) or any
  simulated throughput number as a correctness or quality result. Keep perf and correctness ledgers separate.
- Garbled smoke under simulation is the config working; do not "fix" it, do not tear down on it, do not gate on it.
  A garbled reply under REAL acceptance is a fault - know which mode the stack is in before reading the reply
  (`docker inspect` the decode env).
- "Forced value below the real mean is safe" is false (S3).
- Simulation hides real bugs: the 48k stack garbles with real acceptance (row 10, second-hand); kit decode fusion
  flags + custom AR garbled on a single real-acceptance server (row 13, culprit flag not isolated); every lever touching
  numerics/communication needs a real-acceptance check before it is called correct.
- Levers that change acceptance (MTP depth, draft quantization) are judged on the chosen forced values: K3 +4.8 %
  rests on 2.99 vs 3.61, and real acceptance on AgentX-style prompts is lower for both depths (inference from rows
  7-8 that the K3/K5 ratio is similar; not an e2e result).
- Simulated values are borrowed (3.61 InferenceX, 2.99 Infera PR #209 / ATOM), not measured on this stack; real acceptance
  depends strongly on the prompts (AgentX-style synthetic 2.67-2.81 vs real coding 3.81-3.92 at K5).
- The env must reach the right process: set on decode only, prefill (if it runs EAGLE) auto-enables HIP rejection
  sampling because the env is not visible there (code read; perf effect not measured). Audit the live container env.
- `SGLANG_SIMULATE_ACC_TOKEN_MODE` default in the read overlay is `fixed` (token id 100); the runs here used
  `real-draft-token`. Mode, method and value must match across runs you compare.
- OSL and output-token figures from simulated runs describe the draft's output, not the target's.
- A rank that served no decode tokens reads `spec_accept_length` 0.0; read the gauge only on ranks whose counters
  moved.
- Correctness was explicitly waived for the throughput phase by the user (2026-10-28); the waiver is a scope
  decision, not evidence. Open: a real-acceptance e2e throughput run of the best stack.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated on GLM-5.2:
- No e2e AgentX throughput with real acceptance on any scored stack, so the size and sign of the real-vs-simulated
  gap per lever is unknown (rows 7-10). The noise band with real acceptance was not measured either.
- The kit decode flag responsible for the single-server garble (`--enable-fused-qk-norm-rope`,
  `--enable-aiter-allreduce-fusion`, custom AR) was not isolated (row 13); the `best-stack-garble` bisect was second-hand.
- The perf effect of HIP prefill rejection sampling being auto-enabled when the env is absent on prefill was not measured.
- Whether input-side throughput / TTFT is unaffected by draft-made output in closed-loop multi-turn runs is unverified (S5).
When the GLM-5.2 conclusion could shift (inference): if the forced value is close to the real acceptance measured on
the target workload, simulated throughput is closer to real (acceptance is prompt-dependent: 2.67-2.81 synthetic vs
3.81-3.92 coding at K5), and depth choices like the K3 +4.8 % (`mtp-depth`) may change; another engine or build may
implement simulation differently (token mode `fixed` vs `real-draft-token`), and the HIP-only rejection-sampling
side effect may not apply on other hardware.
Structural alternative if simulated tuning stalls or its gains look suspicious: run a real-acceptance perf track on
the candidate stack (`acceptance-measurement`, `correctness-gates`, `tuning-flow` step 8) and re-check acceptance-
changing levers (`mtp-depth`, `draft-quantization`) with measured values instead of borrowed ones.
Cheap analysis before a GPU run on a new model: read `sample_simulated_acc_len`, `generate_simulated_accept_index`
(`speculative/spec_utils.py`), the simulation hook in `speculative/eagle_utils.py`, `arg_groups/speculative_hook.py`
and the env defaults in `environ.py` with LSP/serena; search upstream issues/PRs for `SGLANG_SIMULATE_ACC_LEN` /
simulated acceptance and the source of your forced value (GLM-5.2: InferenceX 3.61, Infera PR #209 for 2.99); read
the live decode container env and the per-rank `sglang:spec_accept_length` gauge. If the code shows forced tokens are
unverified (as on GLM-5.2), a garbled smoke needs no experiment; a real-acceptance measurement on workload prompts
is decisive for acceptance-changing levers (inference: less needed for levers touching neither acceptance nor numerics).

## Sources

- pack-up agentx-t2sweep-simacc (2026-09-20): notes §1, spec sweep-driver-log "Rung 2" and "The t2e points are VALID",
  scripts coherence_gate.
- pack-up p8d8 agentx-sweep (2026-09-20): notes §2 (three-deployment table), REPRODUCE §6d (`ALLOW_GARBLED=1`).
- pack-up mtp-garbled-decode-rootcause (2026-09-18): README (custom AR finding + scope correction).
- pack-up samenode-p4d4 agentx-c40 (2026-09-22): RESULT "SCOPE LIMITS"; pack-up samenode-triton-idxshare c40-full
  (2026-09-23): RESULT (per-rank gauge).
- pack-ups samenode-v0521 c44 (2026-10-10): notes B, REPRODUCE §3, working_process R013; v0521-1p1d c44
  (2026-10-12): working_process R042.
- pack-ups v0521-prefill-complete / prefill-kv-bottleneck / prefill-mem-hicache-policy / runshare-highconc
  (2026-10-14): caveat notes; v0521-c48-followups (2026-10-15): README cx90.
- pack-ups llrepro-pp4-dpa4 (teammate kit README, 2026-10-24), llrepro-kf-ar-topk (2026-10-24) notes §3,
  llrepro-k3-mtp (2026-10-26) README (real-acceptance table) and OPT_LEDGER rows 27/53.
- patch-inventory (2026-10-27) INDEX §0 and config_findings; weekly report 2026-10-19..26; debug ledger 2026-10-22
  (prefill rejection sampling) and 2026-10-26 (real acceptance).
- repo eval script `bench/glm5p2_pd/eval/gsm8k.sh` (simulation guard); SGLang overlay source `environ.py`,
  `speculative/spec_utils.py`, `speculative/eagle_utils.py`, `arg_groups/speculative_hook.py`.
