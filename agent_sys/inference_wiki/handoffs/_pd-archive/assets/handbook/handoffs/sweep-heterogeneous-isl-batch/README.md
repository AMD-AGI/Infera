# Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs (GLM-5.2)

Completed diagnostic/reproduction procedure and selected observed outputs.

Question: can a scheduler-free decode bench run a batch whose requests have **different input lengths (ISLs)** without giving up the determinism gates that make its numbers trustworthy, and what in SGLang has to change for it? Real serving batches are ragged (a 70K-token agentic context next to a 300K one); a bench that only accepts one scalar ISL cannot answer "what does a long-request tail cost the batch".

Tool: the in-process whole-step decode bench (handoff:tool-inprocess-step-bench). It drives SGLang's `TpModelWorker` + `EAGLEWorkerV2` directly (no HTTP server, no Scheduler) with real weights, real MoE routing, a synthetic physically initialised FP8 KV prefix and simulated acceptance (one scalar per iteration broadcast to the batch).

This handoff is the feature plus its verification runs. It is the enabler of the long-ISL share sweeps (handoff:sweep-isl-300k-fraction-c64, handoff:sweep-isl-500k-fraction-c48).

Transferability: [agnostic] for F2, F4 and the verification design (any speculative-decode bench with simulated acceptance and a cross-rank progress check); [arch:DSA/MLA] for the F1 code read and the dense/sparse dispatch note; [specific] for the gate values (3.6134393063583814 / 2768).

## Source and conditions

Original recorded handoff: `sweep-heterogeneous-isl-batch`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| regression_uniform70k_c256 | 25.774790025595575 | 25.6862 |

## Procedure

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

## Applicability

1. Provide one length per local request, with count equal to batch size divided by DP size. Check the realized lengths after generation.
2. Budget KV for the longest reserved length on this harness. Verify ragged-batch support separately before comparing to a server-equivalence run.
