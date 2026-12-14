# Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs (GLM-5.2)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `sweep-heterogeneous-isl-batch` from the original `kernel_profiling` task package (draft, historical).

## Purpose

Question: can a scheduler-free decode bench run a batch whose requests have **different input lengths
(ISLs)** without giving up the determinism gates that make its numbers trustworthy, and what in SGLang
has to change for it? Real serving batches are ragged (a 70K-token agentic context next to a 300K one);
a bench that only accepts one scalar ISL cannot answer "what does a long-request tail cost the batch".

Tool: the in-process whole-step decode bench (handoff:tool-inprocess-step-bench). It drives SGLang's
`TpModelWorker` + `EAGLEWorkerV2` directly (no HTTP server, no Scheduler) with real weights, real MoE
routing, a synthetic physically initialised FP8 KV prefix and simulated acceptance (one scalar per
iteration broadcast to the batch). Before this change `--input-len` was a single integer and batch
uniformity was asserted every iteration (`topology.py:69`: `len(set(previous_lens)) == 1`), so a ragged
batch was actively rejected on the first step.

This handoff is the feature plus its verification runs. It is the enabler of the long-ISL share sweeps
(handoff:sweep-isl-300k-fraction-c64, handoff:sweep-isl-500k-fraction-c48).

Transferability: [agnostic] for F2, F4 and the verification design (any speculative-decode bench with
simulated acceptance and a cross-rank progress check); [arch:DSA/MLA] for the F1 code read and the
dense/sparse dispatch note; [specific] for the gate values (3.6134393063583814 / 2768).

Takeaway for a new model: four code reads done BEFORE writing code (F1-F4) shrank the task to the bench's
own bookkeeping. F1 the attention backend is already ragged-safe; F2 the acceptance-uniformity check is
true by upstream construction and must be kept; F3 KV allocation is uniform-max, so a mix costs the KV of
an all-longest batch; F4 the per-request worker-progress check is already elementwise. The change then
cost ~170 production lines, and was verified by bit-exact equality of every acceptance field between a
ragged batch and a uniform control, plus a bit-exact uniform regression. (Footprint per the
implementation record: 278 insertions / 42 deletions in 7 modified files plus 2 new; the final commit
bce29162, which also carries the README and both new files, is 822 / 44 over 10 files.) It established that ragged
batches **run correctly**; it did **not** establish what they cost (single-shot TPOTs only).

## How to run

Everything is in `items/command` (placeholders; faithful to what ran). Code: `items/code/key_changes.md`
(the edits, with the reasoning) and `items/code/isl_spec.py` (the stdlib-only spec parser, verbatim).

### 1. Cheap analysis first (no GPU): the four reads that decide the size of the job

Do these for the new model/engine version before touching the bench. On GLM-5.2 they took the estimate
from "rewrite the batch path" to "fix the bench's bookkeeping".

| # | read | where (GLM-5.2) | what decides it |
|---|---|---|---|
| F1 | does the attention backend take per-request `seq_lens` and derive the max, or assume a scalar? Are CUDA graphs keyed on batch size only? | `dsa_backend.py` init-forward-metadata: `cache_seqlens_int32 = (forward_batch.seq_lens + draft_token_num)`; `max_seqlen_k = int(forward_batch.seq_lens.max().item()) + draft_token_num` (pinned fork lines 1143-1153; a v0.5.15-line checkout has it at ~736-746 and prefers `seq_lens_cpu.max()`) | derived max -> zero backend change |
| F2 | how is simulated acceptance produced: per request or one scalar broadcast? | `spec_utils.py` `generate_simulated_accept_index`: one `simulate_acc_len` sampled per call, then `sim_accept_index[:, :simulate_acc_len] = ...` (pinned fork lines 411-419) | broadcast -> keep `len(set(accept_lens)) == 1`; remove only the `previous_lens` uniformity |
| F3 | how does the bench reserve KV for the batch? | `allocate_batch`: `batch.prepare_for_extend()` runs BEFORE the per-request truncation loop, rows sized by `required_token_capacity(local_bs, max(ISL), OSL, page, reserve)` | uniform-max -> a mix reserves like all-longest; state it, size runs on `max(ISL)` |
| F4 | is the per-iteration worker-progress check elementwise? | `batch_state.py::validate_worker_progress` compares `new_lens == [prev + accept]` per request | elementwise -> zero change |

Also read the backend's length-based dispatch: GLM-5.2 logs
`[dense-decode] DSA dual-graph enabled: capturing dense (k-only) + sparse (full indexer) decode graphs;
dispatch on max_kv_len vs index_topk=2048.` This path lives in the image's SGLang team branch;
`git grep 'dual-graph'` finds no such dispatch in the v0.5.15-line checkout, so check whether your
engine version has one at all. Per the log line, a mixed batch is routed by its longest member and the
whole batch takes that path together; if a length threshold falls between your short and long ISLs,
the "mixed" result would be a step change, not a blend (not measured: all GLM-5.2 ISLs were above it).

Search before coding: SGLang issues/PRs on `SGLANG_SIMULATE_ACC_LEN` / `generate_simulated_accept_index`
(to know whether acceptance is still broadcast in your version) and on the attention backend's metadata
init (whether `seq_lens_cpu` can be `None` on your path, which changes where the max comes from).

### 2. The design (Plan 1) and the interface

| decision | choice | why |
|---|---|---|
| distribution across DP ranks | **Plan 1**: every attention-DP rank gets the SAME ISL multiset in the SAME order | keeps the cross-rank equality check provable. Plan 2 (split one global distribution unevenly) would have required deleting it. Cost: granularity is one request per rank (with dp=8, 8 of a 64-request batch) |
| spec scope | the spec describes ONE rank: `count = batch_size // dp_size` | error messages spell out that arithmetic |
| where resolved | once, in the parent, before `mp.spawn`; the list is pickled to the ranks | agreement by construction; a typo fails in ~1 s, not after ~30 min of load + capture |
| RNG | private `random.Random(seed)`; a test asserts `random.getstate()` unchanged | the bench's acceptance coins come from the global stream; one stray draw would change `realized_accept_length` |
| bimodal rounding | minority side rounds UP (`ceil`); ratio parsed as exact `Fraction` | IEEE `70 * 0.1 == 7.000000000000001` would ceil to 8 and the realized batch would disagree with the recorded spec |
| normal clamp | saturate to `[lo, hi]`, never resample; `describe()` reports `clamped_low/high` | reproducible draw count; distortion visible |
| ordering | bimodal emits all `a` then all `b`; normal in draw order; list verbatim | nothing shuffled, so cross-rank determinism is cheap |
| cross-rank signature | element-0 fields replaced by an order-sensitive digest `d = (d*1000003 + v + 1) mod (2^61-1)` of the whole vector; completion `final_len` -> per-request `final_lens` | element 0 cannot see divergence elsewhere; still 7 int64s |
| result file | `input_len` = scalar only if uniform else `null`; new `input_lens`, `input_len_uniform`; config gains `input_len_spec_resolved`, `input_lens_realized` only when a spec is given | no false single ISL in a result; uniform runs stay byte-compatible |
| server-equivalence tool | rejects `--input-len-spec` | it builds `seq_lens` from the scalar; refusing beats silently measuring a uniform batch |

Modes (`--input-len 70000` still works and means `uniform:70000`; passing both flags is an error):

```
--input-len-spec uniform:70000
--input-len-spec bimodal:8192,70000,0.25      # 25 % get 8192; minority rounds UP; "1/10" also parses
--input-len-spec normal:40000,8000,2,70000    # mean, std, lo, hi; rounded, saturating clamp
--input-len-spec list:4096,4096,70000,...     # exactly local_batch_size values; list:@file = one int per line
```

### 3. Verification procedure (ordered, cheapest first)

1. CPU unit suite: `python3 -m pytest tests -q` -> `60 passed, 40 subtests passed` (26 before). No GPU,
   no container, no sglang install.
2. CPU, the four modes through the real parser (`resolve_input_lens` runs in the parent): bimodal 10 % ->
   4/28 and 90 % -> 28/4 at local count 32 (both ceil directions).
3. CPU, acceptance is ISL-independent: drive `DecodeAccounting` with one fixed per-iteration accept
   sequence for uniform / bimodal / a 2..31002 spread -> identical `(146, 3.4246575342465753, 16000)`.
4. GPU Run A, back-compat regression at the published config (C=256, ISL 70000, OSL 10000): gate
   `realized_accept_length == 3.6134393063583814` bit-exact, `verify_iterations == 2768`, `complete`.
   Run it first; a miss means the change is broken regardless of timing.
5. GPU Run B, ragged batch + uniform control (C=64, OSL 128, `--max-steps 20`): the seven acceptance
   fields must be identical; `final_seq_lens` spread must equal the ISL spread.
6. Kernel identity grep on every GPU log (requested backend != executed backend).
7. Re-run the gate script over all pre-change result files (back-compat of the checker itself).

Decision rule: keep the feature if 1-7 pass. Do **not** read cost from these runs: they are single-shot
and the bench's within-run drift was 0.35-0.61 %. Cost questions go to a designed sweep (shuffled order,
same-reservation control, repeats) such as handoff:sweep-isl-500k-fraction-c48.

## Result

GLM-5.2-MXFP4, TP8 / EP1 / DP attention (dp=8), EAGLE 5/6/1, simulated acceptance 3.61, fp8 KV, CUDA
graph ON, 8x MI355X on <node-A>, one container, 2026-09-15. Evidence: code-read (F1-F4) + experiment
(single run per point). "TPOT" below is the bench's `effective_token_latency_ms_per_user` field of the
result file. All numbers are GLM-5.2 on this image; none of them transfers to a new model as a value.

### F1-F4 (the findings)

| finding | statement | evidence class | confirmed on hardware by |
|---|---|---|---|
| F1 backend needs no change | per-request `seq_lens`, `max_seqlen_k` derived via `.max()`; graphs key on batch size, not sequence length | code-read | `target_graph=True` on every logged iteration, `target_graph_iterations = 20` for the ragged run |
| F2 accept broadcast | one `simulate_acc_len` per iteration broadcast to all rows; `len(set(accept_lens)) == 1` kept | code-read + experiment | all acceptance fields bit-identical ragged vs uniform (table below); CPU proof over three ISL vectors |
| F3 uniform-max KV | allocation sized for `max(ISL)` before per-request truncation; a mix costs all-longest KV | code-read + experiment | bimodal 2048/8192 and uniform 8192 both reserved 67072 tokens per rank (8384 per request); one 300K request per rank: 640512 -> 2480128 (310016 per request), `max_memory_allocated_bytes` 186263004672 -> 243119629312 (173.5 -> 226.4 GiB) |
| F4 elementwise progress | `validate_worker_progress` compares worker `new_seq_lens` to bookkeeping per request every iteration | code-read + experiment | 2768 iterations per point in the later mixed 70K/500K series without a mismatch |

### Ragged vs uniform at C=64 (smoke, 20 steps)

`smokeA2` = `--input-len-spec bimodal:2048,8192,0.25` (realized per rank `[2048, 2048, 8192 x 6]`,
`ceil(8 * 0.25) = 2` short); `smokeB` = `--input-len 8192`; everything else identical.

| field | ragged 2k/8k | uniform 8192 | same |
|---|---|---|---|
| `verify_iterations` | 20 | 20 | yes |
| `raw_accept_tokens` | 4992 | 4992 | yes |
| `realized_accept_length` | 3.9 | 3.9 | yes |
| `useful_output_tokens` | 4992 | 4992 | yes |
| `accept_histogram` | `{3:128, 4:1152}` | `{3:128, 4:1152}` | yes |
| `num_correct_drafts` | 3712 | 3712 | yes |
| `target_graph_iterations` | 20 | 20 | yes |
| `input_len` / `input_len_uniform` | `None` / `False` | 8192 / `True` | by design |
| `final_seq_lens` min / max | 2126 / 8270 | 8270 / 8270 | spread 6144 = 8192 - 2048; every request +78 tokens |
| reserved tokens per rank | 67072 | 67072 | F3 |
| TPOT ms | 10.822083120449232 | 10.816141103322689 | +0.055 %: single runs, no conclusion |

Global `input_lens` had 64 entries = the 8-entry per-rank pattern repeated 8 times (Plan 1 held on all
ranks). Progress log: `iteration=1 context_min=2052 context_max=8196 useful=32 target_graph=True`.
Kernel log: 1x `Set DSA backends ... decode=flydsl`, 8x `FlyDSL sparse MLA decode declined: q shape
(48, 64, 576), need (seq, 8 or 16, 576)`, same as the published baseline (`48` = local batch 8 x 6 draft
tokens; 64 q heads per rank under DP attention). Which fallback ran was not logged: TileLang is inferred from the
dispatch code (proven at TP8/DPA C256 by with_stack, handoff:profile-ep8-c256-decode); the 8x
`Loading tilelang libs` lines are printed by every rank in every run and are not a marker.

### All verification runs

Full table: `items/result/verification_runs.csv`.

| run | config | gate | TPOT ms | status | note |
|---|---|---|---|---|---|
| smokeA_bimodal | C=8, dp=8 -> local 1, bimodal | n/a | - | void | died at parse time in 0 s: `bimodal:2048,8192,0.25 degenerates at count=1` (guard working; cost 1 s, not a 30-min startup) |
| smokeA2_bimodal_c64 | C=64, bimodal 2k/8k, 20 steps | acceptance fields = control | 10.822083 | info | ragged batch runs, graphs ON |
| smokeB_uniform8192_c64 | C=64, uniform 8192, 20 steps | - | 10.816141 | info | control |
| regression_uniform70k_c256 | C=256, ISL 70000, OSL 10000 | 3.6134393063583814 / 2768 exact, complete | 25.774790 | kept | +0.35 % vs p1-arm 25.6862 (mission baseline 25.6740); single run, inside drift |
| c64_all70k_control | C=64, ISL 70000 | exact | 12.553723 | open | later found 4.75 % above a byte-identical point (11.9839) of the 300K series; unexplained |
| c64_one300k | C=64, `list:300000,70000 x7` per rank | exact | 12.098938 | void | the "3.62 % faster" reading is superseded: one run per arm, order confounded, control was the outlier |

Other checks: `verify_point.py` passes all 11 published pre-change result files (`pass 11, missing 1`;
the missing one never had a result file). On the ragged smoke with `--expect-heterogeneous
--expect-output-len 128 --expect-accept 3.9` the only problems were the `--max-steps` truncation
(`complete is not true`, `useful_output_tokens 4992 != C*OSL 8192`).

### What came after (uses of the feature, see the sibling handoffs)

| series | design | result | handoff |
|---|---|---|---|
| 300K share, C=64, local 8 | shuffled 50,0,100,25,75,12.5 | 11.9839 -> 12.7757 ms (+6.61 %), monotone; same-reservation subset +5.36 % | handoff:sweep-isl-300k-fraction-c64 |
| 500K share, C=48, local 6 | shuffled 50,0,83.3,33.3,100,16.7,66.7 | 10.4832 -> 11.6401 ms (+11.04 %), monotone; one repeat +0.124 % | handoff:sweep-isl-500k-fraction-c48 |

In the 500K series the ISL mix was verified three ways: live `context_min=70004 / context_max=500004`,
F4 elementwise reconciliation against the worker's `new_seq_lens` on all 2768 iterations, and the
cross-rank digest. Result files there show `reserved_tokens` 480384 at the 0 % point and 3060096 at every
point containing a 500K request (the KV POOL was 3,471,936 tokens at every point) - the F3 reservation
step exists in that series too.

## Environment

- Hardware: 1 node, 8x AMD MI355X (gfx950), shared host (containers on it ignored the batch scheduler;
  check `rocm-smi --showpids` before believing any number).
- Image: `${IMAGE}` = ROCm image on `lmsysorg/sglang:v0.5.18-rocm720-mi35x`, SGLang team branch
  `dev_glm52_0907` + team PR #51 + #50, aiter 2c71811b. The ISL feature is pure bench code bind-mounted
  from the repo; the image matters only because the numbers were taken on it.
- Bench: in-process decode bench, feature commit bce29162 (packup commit 41020f5f); CPU tests on host
  python 3.13.13.
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}` (`max_position_embeddings` 1048576, `index_topk` 2048, 64 heads).
- Details: `items/env/environment.md`.

## Watch out

- **Ragged batches buy no KV headroom (F3).** If all-longest does not fit, the mix does not either.
  When a sweep compares a uniform-short point with mixed points, the reservation differs (640512 vs
  2480128 at C=64/300K): build a same-reservation subset into the design as a control.
- **The spec is per DP rank.** `list:` must hold exactly `batch_size // dp_size` values; with dp=8 the
  finest share step is 1/local_bs (12.5 % at C=64, 16.7 % at C=48). Choose C so the shares you want are
  exactly representable.
- **The degenerate-bimodal guard can only fire at count 1.** With ceil on the minority and 0 < ratio < 1
  the minority is >= 1 for every count >= 2; the guard is narrower than its wording.
- **`IslSpec.describe()` is not pure**: `clamped_low/high` reflect the latest `generate()` (None before).
  Correct at the single call site (resolve then describe).
- **Do not read TPOT from the verification runs.** All single-shot; drift 0.35-0.61 %; the first long-ISL
  pair produced a "3.62 % faster" artefact that the shuffled 300K series later overturned.
- **Gate values are configuration-specific.** `realized_accept_length` depends on the iteration count
  (accept, OSL, seed); `verify_point.py` had 70000/10000 hard-coded until `--expect-accept`/`--expect-output-len`
  were added. Recompute the gate from one uniform run of the new configuration.
- **`--max-running-requests C` is mandatory above 48** with speculative decoding (default resets to 48;
  per-rank `ReqToTokenPool` = 48 // dp); the failure text talks about KV bytes, not slots.
- **The server-equivalence tool does not support ragged batches** and rejects `--input-len-spec`.
- **Simulated acceptance is not correctness.** Bit-exact gates prove the same logical work ran, not that
  outputs are right (pdx:sim-acceptance-waiver).
- **Shared hosts:** the GPU smoke was first blocked by three foreign workloads (in two containers) while
  the scheduler showed the node as ours; preempting them needed explicit user authorisation
  (`docker stop -t 30` on the two named containers, no removal; one was rank 3 of a 4-node job, so the
  stop also ended work on three other machines). Capture tenancy before and after every point.
- Process traps: `pgrep/pkill -f` self-match; killing the outer `docker exec` leaves the in-container run
  alive; graph capture is silent (silence is not a hang); never `tail` a runtime log with multi-MB tqdm lines;
  `run_decode.sh` refuses a pre-existing iteration dir.

## Open directions

- **Cost attribution was never profiled.** The share sweeps give monotone orderings (+6.61 %, +11.04 %),
  not a mechanism. Next cheap step: one graph-ON profile window at the 0 % and 100 % points (method in
  handoff:profile-ep8-c256-decode) and compare per-kernel time; on a uniform 70K->75K context step only
  the paged-MQA-logits kernel scaled (+7.0 %), which is the first suspect, unverified for mixed batches.
- **Dispatch thresholds.** GLM-5.2 routes dense vs sparse decode graphs on `max_kv_len` vs
  `index_topk=2048`; all tested ISLs were above it. A new model with a length threshold inside the served
  ISL range could make a mixed batch take the slow path for every request; read the backend's dispatch
  code first, and if a threshold sits in range put sweep points on both sides.
- **Uniform-max allocation is a bench limitation, not an engine property.** A per-request reservation
  (allocate `ceil_page(isl_i + OSL + reserve)` per row) would let mixed batches fit where all-longest does
  not, and would remove the reservation confound from share sweeps. Not attempted (out of scope).
- **Plan 2** (an uneven global distribution across DP ranks) is the realistic serving case for DP
  attention, where ranks hold different contexts and the slowest rank gates the collective. It needs a
  different cross-rank check (multiset or per-rank-digest gather instead of equality). Not attempted.
- **Real acceptance.** With per-request acceptance (real drafts) requests finish on different iterations;
  F2's broadcast no longer holds and the completion and accounting logic must handle staggered finishes.
- **Interleaving.** bimodal emits all short then all long; whether row order matters to kernels (e.g. split
  scheduling in attention) was not tested; `list:` can interleave.
- **Noise floor.** None of the verification TPOTs has a repeat; the 4.75 % outlier on one host vs a
  0.124 % repeat on another says host-level variance must be measured before quoting magnitudes.
- **Cheap analysis before any GPU run on a new model/engine** (not done for a model other than GLM-5.2):
  - code paths (LSP/serena `find_symbol`): `python/sglang/srt/speculative/spec_utils.py`
    `generate_simulated_accept_index` / `_sample_simulated_acc_len` (F2: still one scalar, still
    `sim_accept_index[:, :simulate_acc_len]`?); the new model's attention backend
    `init_forward_metadata` (v0.5.15-line `dsa_backend.py:726`, max derived at 736-746; F1) and its
    `init_forward_metadata_replay_cuda_graph*` (does replay depend on anything but batch size?); bench
    `bench/profile_decode.py::allocate_batch` (F3), `bench/batch_state.py::validate_worker_progress` (F4),
    `bench/topology.py::rank_progress_signature` (cross-rank check).
  - gh searches: `gh search prs --repo sgl-project/sglang "SIMULATE_ACC_LEN"`,
    `gh search prs --repo sgl-project/sglang "generate_simulated_accept_index"`,
    `gh search issues --repo sgl-project/sglang "seq_lens_cpu None spec v2"` (the eager fallback comment
    at `dsa_backend.py:741-745`), and the backend name of the new model + "cuda graph seq_lens".
  - traces: grep `context_min=` / `context_max=` and `target_graph=` in `runtime.log` of the first
    ragged smoke; `target_graph` is the worker result's `can_run_cuda_graph` (`profile_decode.py:443`),
    so any `False` on a ragged run means the target step did not run in a CUDA graph (F1 broken).
- Flip conditions for a new model: an attention backend that assumes a scalar max or keys graphs on
  sequence length (F1 fails); per-request simulated acceptance (F2 fails); an allocator that reserves per
  request (F3 changes, capacity headroom appears).

## Related

- handoff:tool-inprocess-step-bench - the bench this extends (design, gates, history).
- handoff:sweep-isl-300k-fraction-c64 - first designed use of the feature (300K share at C=64).
- handoff:sweep-isl-500k-fraction-c48 - second use (500K share at C=48), with ISL-realization proof.
- handoff:profile-ep8-c256-decode - how to profile the same bench (next step for cost attribution).
- handoff:kernel-profiling-overview - where sweeps sit in the profiling method.
- handoff:decode-bench-tools-overview - which bench answers which question.
- pdx:measurement-discipline - single variable, shuffled order, noise floor.
- pdx:sim-acceptance-waiver - simulated acceptance is not correctness.
- pdx:decode-kv-capacity - KV capacity reasoning for long ISL.
- pdx:shell-harness-traps - remote quoting and pkill self-match traps.

## Sources

- Pack-up "isl heterogeneous batch" (2026-09-15): README (result table, modes, limitations, C=64 300K
  pair), notes (decisions 1-11, two mistakes), design spec (Plan 1, per-file contract, amendment 1
  `final_lens`), implementation status (mode table, CPU proofs, GPU smoke, regression, gate behaviour),
  REPRODUCE (CPU and GPU halves), environment, mission book (F1-F4 code reads), modified-files diff,
  sources (`isl_spec.py`, `topology.py`, `batch_state.py`, `verify_point.py`), per-point result files.
- Pack-ups "300k fraction c64" (README superseded-claims table, notes 4/5/7) and "500k fraction c48"
  (README, ISL realization, per-point result files for `reserved_tokens`).
- Bench working-copy CLAUDE.md for the task (F1-F4 statements); current bench `profile_decode.py`
  (`allocate_batch`, `bootstrap`, `resolve_input_lens`), `topology.py`, `batch_state.py`.
- Local SGLang checkout (release/v0.5.15 line) re-read 2026-11-02: `dsa_backend.py`, `spec_utils.py`.
- Research atoms: T7-sweeps-isl-spec-feature, -lens-digest-signature, -float-ratio-ceil,
  -validity-gate, -500k-fraction-c48, -long-isl-cost-unprofiled, -flydsl-64head-fallback,
  -tenancy-gate; T3-tool3-internal-heterogeneous-isl, -cross-rank-progress-check,
  -allocation-reserve, -determinism-gate, -simulated-acceptance, -context-scaling-kernel,
  -isl-share-sweeps.
