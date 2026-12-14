# Correctness under performance tuning

Load this when a PD-AgentX throughput campaign uses speculative decoding (MTP / EAGLE) with forced acceptance, when
output looks garbled, when a GPU memory access fault (MAF) or a hang appears, or before any throughput number is
published. Tree node: `correctness` (area) and its children. Transferability: [agnostic] unless a row says otherwise;
GLM-5.2 numbers are examples, not targets.

Evidence labels used below: **exp** = our experiment; **code** = code read; **2nd** = second-hand (a teammate's or
another session's result, not rerun by us). All throughput numbers in this campaign used simulated acceptance and are
timing-only.

## 0. The rules (read first)

1. **Simulated acceptance is not correctness.** `SGLANG_SIMULATE_ACC_LEN` forces how many draft tokens are accepted,
   not which tokens are right. Every simulated run emits wrong text by construction. No simulated score, gauge or
   output-token figure says anything about output quality. (`handoff:sim-acceptance-waiver`)
2. **Gate with real acceptance before the perf phase and again on the final stack.** On GLM-5.2 the 48.2k stack
   (llr37 = the best-stack run, C104, mean of 3) was never gated itself; its config llr35 garbles under real
   acceptance (2nd). (`handoff:best-stack-garble`, `handoff:correctness-gates`)
3. **Every throughput flag that touches communication, numerics, stream ordering or idle-rank paths is a suspect.**
   Repeat offenders on GLM-5.2: decode custom all-reduce, prefill `SGLANG_PP_COMM_OVERLAP=1`,
   `--pp-async-batch-depth 1`, a JIT grouped top-k switch, fused qk-norm-rope + aiter all-reduce fusion (not
   isolated), `index_share_for_mtp_iteration` (MAF via an idle-rank path).
4. **A probe must be able to fail.** Prove each gate catches a known-bad config before trusting its "clean".
5. **Report the garble-free number next to the fast number.** On GLM-5.2: 48,204 (fast, garbles) vs 44,245 at C88
   (two flags off, single run, not itself gated). With the teammate's fix (patch v3): the llr35 config + v3 passed the
   gate, and llr37 + v3 scored 48,360 at C104 vs 48,408 (llr37/llr37r mean, without v3) (2nd, single run, other node pair; v3 cost not isolated).
6. A perf-phase correctness waiver is a scope decision, not evidence (GLM-5.2: user decision 2026-10-28). Write it
   into the brief and into every result label.

## 1. Simulated acceptance: what it does and what it hides

Mechanism (code, SGLang v0.5.22-based overlay, `speculative/spec_utils.py`, `eagle_utils.py`): with
`SGLANG_SIMULATE_ACC_METHOD=match-expected` each verify step draws floor or ceil of the value (3.61 -> 3 or 4) so the
mean matches, clamped to [1, K+1]; the accept index is overwritten to the first N positions after the real verify;
`real-draft-token` mode writes the draft's own top-1 tokens plus a target bonus token (`fixed` mode, the overlay
default, writes token id 100). On HIP, rejection sampling is auto-enabled for EAGLE topk=1 only where the env is not
visible (e.g. a prefill that also runs EAGLE) (code; perf effect not measured). (`handoff:sim-acceptance-waiver`)

| What simulation hides | GLM-5.2 evidence | Handoff |
|---|---|---|
| Real decode / KV / collective bugs | v0.5.19 decode custom AR garbled MTP (0/16 coherent) while every simulated run with it looked healthy (exp); the 48k config garbles under real acceptance (2nd); kit fused flags + custom AR gave garbage on a single real-acceptance server, flag not isolated (exp, not PD) | `custom-ar-garble`, `best-stack-garble` |
| The real acceptance, hence the real spec-decode gain | AgentX-like synthetic K5 2.81 greedy / 2.67 sampled vs simulated 3.61; K3 2.61 / 2.32 vs 2.99 (exp, single server, 40 requests) | `acceptance-measurement` |
| Levers that change acceptance | MTP K3 (+4.8 %, llr27 = K3 stack run, 46,565 vs 44,432) rests on the simulated pair 3.61 / 2.99; real K3/K5 ratio 0.87-0.93 on AgentX-like prompts vs 0.828 simulated (arithmetic) | `mtp-depth`, `acceptance-measurement` |
| Output-token figures | Under forcing, OSL and output text describe the draft, not the target (inference from the code read) | `sim-acceptance-waiver` |
| Input side of a closed loop | "Input throughput and TTFT are unaffected" was asserted, not measured: in a multi-turn closed loop the draft-made output feeds later turns (unverified) | `sim-acceptance-waiver` |

Traps:

| Trap | What happened | Rule |
|---|---|---|
| "Forced value below the real mean is conservative" | Falsified: a P8D8 table (2nd, parallel session) had sim off coherent (real accept 4.69), sim 3.61 garbled in two other variants | Forcing picks a count, not correct tokens |
| Coherence gate on a simulated run | A healthy cross-node run (> 4.6 h load, no MAF) was torn down after a garbled probe (exp, 2026-09-19) | Garbled smoke under simulation = transport check passed; never gate simulated runs on coherence (driver override e.g. `ALLOW_GARBLED=1`) |
| Not knowing the mode | Same garbled reply means "fine" (sim) or "fault" (real) | `docker inspect` the live decode env; prove "real" by 0 occurrences of `SGLANG_SIMULATE_ACC_LEN` in the emitted launch line |
| `${VAR-x}` vs `${VAR:-x}` | Harness default `${DECODE_SIMULATE_ACC_LEN-3.61}`: empty = real only because of the single dash | Check the expansion form |
| Mixed modes across compared runs | Token mode / method / value differences change timing | Keep all three envs identical across compared runs |

## 2. Measuring real acceptance

Method (`handoff:acceptance-measurement`, tools in its `items/code/`):

| Step | What | GLM-5.2 value / note |
|---|---|---|
| Offline, one colocated server, conservative flags (custom AR off, no fusion flags, bf16 draft) | Accept length = completion tokens / `spec_verify_ct` per request (`return_spec_tokens_details: true`), greedy and sampled, on (a) what the benchmark client sends and (b) real prompts | K5: 2.81 / 2.67 (AgentX-like) vs 3.92 / 3.81 (real coding); K3: 2.61 / 2.32 vs 3.24 / 3.12 (exp, 2026-10-26) |
| Input dependence | Same live service, only prompt class varies | 2.506 (freeform) to 4.456 (memorized), 1.78x (exp) |
| Live gauge in PD | `sglang:spec_accept_length` per `dp_rank`; read only ranks whose value is non-zero and moved | Idle rank reads 0.0; idle-after-busy keeps its last value |
| Length vs rate | Length = accepted + bonus per step; rate = accepted / proposed | Broken config: length 1.25 vs rate 0.05 (same run) |
| PD wiring check | MTP args on BOTH legs; compare real accept length with a colocated server on the same eval | Without prefill MTP args: GSM8K decode-log median 3.86 vs 4.55 with (2nd); draft layer read uninitialized KV / index-K |
| Pass bar used | min active-rank accept length >= 2.0 at K5 plus coherent text | First real-acceptance AgentX C40: per rank 2.15 / 2.33 / 3.08 / 2.79, PASS (exp) |

Do not chain a real-acceptance e2e number with a simulated one: realacc C40 12,157 vs simulated C40 20,711 differed in
custom AR, HiCache, max-running, duration and warm-up as well (not attributable; exp).

## 3. Correctness gates

`handoff:correctness-gates` holds the suite, commands and thresholds: our 23-test long-context suite is in its
`items/code/correctness_tests.py`, the full gate driver (smoke, rank test, kv gate, garble probe, long context,
capped-pool gate) in `items/command`. The teammate tools it calls (`kv_gate.py`, `gsm8k_probe.py`,
`longctx_probe.py`, `gate_pass.py`) are referenced by placeholder path, not packaged; re-implement them from the spec
below. Real-acceptance measurement tools: `handoff:acceptance-measurement` `items/code/`.

Spec of the unshipped tools (from the teammate's design notes, 2nd; any OpenAI-compatible client against the router
suffices). Calibrate every accuracy bar on a known-good server first, and prove the tool fails on a known-bad config:

| Tool (gate) | Input | Output | Pass rule |
|---|---|---|---|
| `kv_gate.py` (G3) | Per request a unique synthetic registry document (~40k tokens short tier, ~115k long tier; several prefill chunks), T=0, ask for one record's code; router DP-rank affinity off so transfers cross ranks; 8 in flight | Per request: correct / `other_record` (a real code from another record) / `fabricated` (not in the document) / `missing_prefix` (first token dropped), plus HTTP errors | No HTTP error, 0 fabricated, accuracy >= 0.95 on the easy tier; the long tier needs its own bar from a known-good baseline (a flat 0.95 there false-failed a healthy stack) |
| `gsm8k_probe.py` (G4) | 200 GSM8K test prompts, 64 in flight with continuous arrival (a 64-prompt burst was far less sensitive: 7 vs 60 garbled), T=0, max_tokens 16384 | Per prompt: garbled = a literal chat-template tag (`</think>`, `</arg_value>` on GLM-5.2) in content OR `reasoning_content`; runaway = finish_reason `length`; correct = final answer equals the GSM8K reference | 0 garbled and accuracy >= the known-good bar (GLM-5.2: 0.955); treat runaways as a second garble indicator (older builds degenerate into repetition, not tags) |
| `longctx_probe.py` (G5) | 128 prompts of ~16k tokens, each with independent random filler (no shared prefix; every request past the 2048-token sparse-attention threshold), 32 in flight; half needle (4 access codes at random depth), half a GSM8K question after the filler | Per prompt: needle codes recovered; GSM8K correct; garbled / runaway as in G4 | needle >= 62/64 and long-prefix GSM8K >= 60/64 (GLM-5.2 bars); it did not catch the custom-AR garble at conc 32, so it is not a substitute for G4 |
| `gate_pass.py` (G6) | The driver output of the change run and of the same-cap control, number of long-context passes (2) | Per stage verdict | smoke 6/6; probe garbled 0 and correct >= 0.955; needle >= 62/64; GSM8K >= 60/64, in every pass; compare with the control before blaming the change |

G5 coverage of `correctness_tests.py`: its 15 needle tests (8k-256k x depth 10/50/90) and 2 five-fact ~100k tests
(17 of 23) are the sequential long-context part; its 6 smoke tests are a G1 complement. It runs requests one at a time,
matches on `content` only and uses max_tokens 4096 (raise it for reasoning models), so the concurrent 128 x 16k part of
G5 needs `longctx_probe.py` or an equivalent. Minimum set for a new model:

| # | Gate | Catches | GLM-5.2 bar / evidence | Cost (where recorded) |
|---|---|---|---|---|
| G1 | Smoke: max_tokens 1/3/8 ladder, nonce echo (`Reply with exactly: BASELINE_OK_<nonce>`), 8 concurrent 400-token generations + `/metrics` | Gross decode garble; first-token-right/rest-degenerate signature | nonce exact; with a draft head only: min active accept >= 2.0 (K5) [arch:MTP] | ~2 min |
| G2 | Rank test: 16 identical T=0 requests, read every reply | Rank-dependent failure modes | R03: 0/16 coherent, mode period 4 = dp_size (exp) | 16 x 12 tokens (duration not recorded) |
| G3 | Known-answer KV gate: unique registry docs ~40k / ~115k tokens (several prefill chunks), DP-rank affinity off | Cross-rank KV transfer / kernel-selection bugs; split other-record vs fabricated vs missing first token | JIT grouped top-k on: 0/48; off: 48/48 easy (2nd) | not recorded |
| G4 | Reasoning-aware garble probe: 200 GSM8K, concurrency 64, continuous arrival, T=0, max_tokens 16384; count literal template tags in content OR reasoning, and finish=length | Concurrency/batch-dependent garble | Pass: garbled 0, correct >= 0.955 (2nd); llr35: 0.945 / 10 garbled | not recorded |
| G5 | Long context: needle 8k-256k x depth 10/50/90, 5-fact ~100k, and 128 x ~16k independent prompts at conc 32 | Prompts longer than the prefill chunk and past the sparse-attention threshold (2048-token DSA top-k on GLM-5.2) | llr35: needle 13/64 at 16k, 2/16 at ~86k vs 64/64 clean (2nd) | 23-test suite: first cold 256k prefill took 470 s (exp) |
| G6 | Capped prefill pool `--max-total-tokens 300000` + two identical long-context passes + same-cap control; or HiCache round-trip check (filler 1.6 x sum of pools, prove host read-back >= half probe tokens) | Eviction / backup / reload / early-send paths | v3 stack under cap: 4 garbled in test AND control (2nd, open) | 1 deployment each |
| G7 | 1319-prompt probe + "bad start" check (corrupt right after first token) | 1-3 % rare events | 200 prompts cannot resolve them (2nd) | not recorded |
| G8 (optional) | `--disaggregation-enable-kv-checksum` on both legs, one validation run | Transferred-bytes corruption (not decode math) | 13.2 s JIT first call, 2-5 ms/request idle, up to ~200 ms under long kernels, synchronous on the scheduler thread (exp); false-aborts with PP prefill -> TP decode (2nd, code read) | validation only |

Without speculative decoding, skip accept-length bars and the simulated-acceptance switch; every perf run is then a
correctness-valid run.

When to run:

| Trigger | Gates |
|---|---|
| Bring-up of a new model / image / shape, before any simulated run | G1-G5 (+G8 once) |
| A change to KV transfer path, routing, PP send path, early send | G1, G3, G4, G5 (+G8 if PP is not involved) |
| A change to cache tiers / eviction / HiCache policy | G6 with control |
| A change to collectives (custom AR, QuickReduce, fusion), decode kernels, quantized draft, MTP depth, async / overlap scheduling, stream intervals | G1, G2, G4, G5 |
| Admission / scheduler patches | Synthetic burst smoke sized to fire the cap, prove engagement from the patch's own counter (exp: 64 x ~69.4k never reached the cap; 64 x ~231k did) |
| Final stack before publishing | All, plus G7 |

Gate hygiene (each learned the hard way):

| Pitfall | Evidence |
|---|---|
| Accuracy-only evals hide garble | lm-eval GSM8K 0.9697 on llr35 while the probe had 10 garbled and needle 13/64 (2nd) |
| Read `reasoning_content` too | GLM-5.2 garbles inside reasoning; content may be empty (exp) |
| finish_reason first | Two "FAILs" were reasoning exhausting max_tokens 4096 at 128k (exp) |
| Small / burst / concurrency-1 gates miss concurrency bugs | 5-request DCP gate passed while DP2xDCP2 garbled 3-27 per 200-320 at 40-concurrent (kit, other session); concurrency 1 0.958 vs concurrency 64 63 garbled (2nd, aggregated) |
| Probes that cannot fail | 128 x 16k probe passed the unfixed custom-AR baseline; first HiCache check never reached host; first burst never reached the cap |
| Text equality is not a signal | T=0 text differs across DP ranks cold/cold (2nd); use known answers |
| Machine coherence classifiers | Mis-scored truncated-correct replies and ASCII word salad; read replies by eye (exp) |
| Thresholds without a baseline | 95 % on a hard 115k set had no baseline -> false FAIL (2nd) |
| Keep CUDA graphs on in the gate | An eager-only gate missed a graph-mode garble (DP2xDCP2 eager 0/40) |
| Decode-only restart to switch to sim | Once produced "no content" errors under a live prefill/router (cause not established); restart the full stack if anything looks off |

## 4. Garble bisect method

Tree node `garble-bisect-method` (no own handoff; worked examples `handoff:custom-ar-garble`,
`handoff:best-stack-garble`).

1. **Read the signature.** max_tokens 1/3/8 ladder: first token right, later tokens degenerate -> decode side (in PD
   the first token comes from prefill). Cold long prefix wrong but cached repeat right, multi-chunk prompts only,
   reproducible at concurrency 1 -> freshly computed prefill KV of chunked prompts, not a request-mixing race.
   Period = dp_size across identical sequential requests -> rank-indexed state (a clue, not a localization).
2. **MTP off first.** R04 (`DECODE_MTP=0`, verified absent from the engine args) gave 16/16 vs 0/16 and exonerated
   target model, KV handoff, rail pinning, plain decode (exp).
3. **Collective fast path second.** Custom AR on/off per parallel shape (TP4 garbled, TP8 coherent with another
   variable different) (exp).
4. **One variable per round against the failing control; write down beforehand what each outcome means.** Include a
   "ref" variant that must still fail in the shortened setup (e.g. HiCache off to speed restarts).
5. **Remove-one from failing, then add-one to clean.** Add-back proved both PP causes break a clean config alone (2nd).
6. **Re-bisect after the dominant cause is fixed.** Round-1 "no change" items (kernel overlay, FP8 draft,
   index_share) were masked by the dominant fault and are not cleared (2nd).
7. **Test mechanism hypotheses with minimal patches and drop them when the symptom persists** (patches v1/v2 rejected,
   v3 fixed both triggers; 2nd).
8. **Low acceptance alone cannot explain wrong text** (rejected drafts fall back to the target token by design); and
   garbage can read as high acceptance if draft and target degenerate together. Check content.
9. **Verify the live engine config** (`server_args` dump), compare against the last known-good kit, and check whether
   a suspected code site is actually reachable (gates, env defaults) before adopting a mechanism. Single surviving
   config differences were asserted as causes twice on v0.5.19 and refuted by the next run.

## 5. GPU memory-access-fault localization ladder

Tree node `gpu-fault-localization` (no own handoff; worked example `handoff:index-share-maf`). ROCm tools, agnostic
logic.

| Rung | Action | Why / GLM-5.2 evidence |
|---|---|---|
| 0 | Rule out hardware: fault reason text and `amd-smi metric --ecc` | A "Memory access fault ... Reason: DRAM ECC failure" was an HBM ECC node (exp); check ECC on every new node |
| 1 | Find the first failing rank and time; translate KFD node to HIP device | On these 8-GPU nodes KFD node = HIP index + 2 (exp, node-class specific). After one rank faults, the others die ~10 min later on the collective watchdog; `/metrics` still answers: looks like a hang, is a corpse (exp) |
| 2 | Rate it: faults per instance-hour per variant, full bench length | index_share: 5 faults ON vs 0 in ~11.5 h OFF (v0.5.19); a single clean ~80 min run was a lucky survivor (exp) |
| 3 | Discriminator reruns, one knob each, across nodes | chunk size, node, custom AR, feature switch (exp) |
| 4 | `AMD_SERIALIZE_KERNEL=3` for a synchronous host stack | Localized an idle-rank MAF in the DP2xDCP2 work (kit, other session). The async host stack at an abort can name the wrong kernel (exp) |
| 5 | ROCm debug agent, lean: `HSA_TOOLS_LIB=${ROCM_PATH}/lib/librocm-debug-agent.so.2 HSA_ENABLE_DEBUG=1 ROCM_DEBUG_AGENT_OPTIONS=--disable-linux-signals`, decode only | Names kernel + pc in eager and graph replay; ~1.00x in a microbenchmark (4.3x with `--precise-memory --all`) (exp). Caveat: aborted perf runs on one driver version (amdgpu 6.16, kit notes): diagnosis rounds only |
| 6 | Disassemble the code object, map SGPRs to the kernel-argument struct, compute fault offset vs expected buffer widths | Fault ~46 KB after row 0 while a paged score row is 4 MiB -> only the 2048-wide k-only path fits (exp) |
| 7 | Guards at the choke point: counters allocated at init (before graph capture), eager calls checked synchronously before launch, then a clamp + batch-dump mode | 5 of 7 guard versions were blind (lazy allocation after capture, 60 s async logger, wrong path) (exp) |
| 8 | No-model micro-repros encoding the suspected mechanism and its control; predict outcomes first | Separated hypotheses hour-long runs could not (exp) |
| 9 | Fix the root cause; validate with the fix as the only change, replicate on >= 2 more nodes | idxf1a/b/c: 0 MAF in A1+A2 on 3 nodes (exp) |

A fault-free window is finite: "0 MAF" means rarer, not impossible. Keep the debug agent off for scored runs.

## 6. The three GLM-5.2 cases

| | Decode custom AR garble | index_share decode MAF | Best-stack garble |
|---|---|---|---|
| Handoff | `handoff:custom-ar-garble` | `handoff:index-share-maf` | `handoff:best-stack-garble` (patch in `handoff:pp-comm-overlap`) |
| When / where | 2026-09-18, v0.5.19, PD decode TP4/DP4 DPA, EAGLE 5/1/6, real acceptance | 2026-09-18..10-21, decode, v0.5.19 and v0.5.21 | 2026-10-27, llr35 (47.9k config) at real acceptance; 4+4 PP4xTP1 prefill -> TP4/DP4 DPA decode |
| Symptom | First token right, then `1!!!!!!!`; 0/16 coherent; accept len 1.25 / rate 0.05 | `Memory access fault ... Reason: Unknown`, 23-100 min into load, no kernel name | Smoke 5/6 (cold long prefix wrong, cached repeat right); probe 10 garbled; needle 13/64 (16k), 2/16 (~86k); lm-eval GSM8K looked healthy |
| Found by | 16-identical rank test + ladder (exp) | Knob bisect + debug agent + SGPR map + guards (exp) | Teammate's gate (2nd) |
| Cause | Decode custom all-reduce is the discriminator (R03 vs R05; R07 fusion off still garbled). PD mechanism not established. Aggregated deployment (2nd): aiter `CustomAllreduce` registers graph-pool tensors at capture, peers read stale data on replay | IDLE DP-padding rank drafts eagerly; `EagerRunner._execute_idle` re-inits the draft-extend backend, not the active forward-context backend; DSA indexer uses stale metadata; `coop_topk_kernel` (no row-bound check) over-reads (code + exp) | Prefill `SGLANG_PP_COMM_OVERLAP=1` and `--pp-async-batch-depth 1` let the CPU run ahead; a non-final chunk's KV is RDMA-read before its forward writes it; the wait event existed only for the overlap-schedule path (2nd, teammate code read + experiments) |
| Fix | `--disable-custom-all-reduce` on decode (exp); capture copy-in patch keeps custom AR in the aggregated case: 50 -> 0 garbled (2nd) | Additive 2-import + 4-line change in `_execute_idle`; upstream sglang PR #45156 (ours #45483 closed as duplicate). Kernel still has no bound check | Patch v3: record an event on `forward_stream` before sending a non-final chunk under PP; extend the cached-prefix early-send gate to PP (2nd). Patches v1/v2 (proxy-tensor lifetime) rejected |
| Validation | R05 8/8, accept 2.86-3.05 (exp) | 0 MAF in A1+A2 on 3 nodes (exp) | Full llr35 + v3: 1319 probe 0.972 / 0 garbled, needle 64/64 (16k), 16/16 (100k) (2nd) |
| Perf price | Custom AR worth +0.4 % / TPOT -4.8 % (llr6 vs llr5, single runs, exp) | Keeping index_share ON (with the fix) is worth little: +0.9 % / TPOT -3.4 % on the 4+4 kit (llr3 vs llr1, single run, inside the noise band); -1.0 % A2 / +1.0 % A1 same-node (n = 1 each); neutral on DCP (exp; `handoff:index-share-for-mtp`) | Overlap off: -14.4 % at C104 (llr44, single); safe envelope 37.9-44.2k, unstable (llr45 vs llr45r -10 %), more 1800 s transfer timeouts (exp). v3: 48,360 vs 48,408 (2nd) |
| Lesson | Collective fast paths can be wrong only on some shapes / graph-eager interleavings; make custom AR on/off an early bisect axis per shape | Idle / padding ranks still run model code; resolve config defaults to runtime effect (index_share was ON by model default) | Stream-ordering races hide behind flags that only remove CPU blocking; gates need prompts longer than the prefill chunk |

Caveat on the "garble-free" envelope: llr44-llr48 still ran `--pp-async-batch-depth 1`, which alone breaks long
context (2nd), and were not gated: they price "two flags off", not a correct stack (inference).

## 7. Collective-backend and cross-rank agreement hazards (hangs)

Tree node `collective-backend-hazards` (no own handoff). Rule: any choice that gates a collective must be made
identically on all ranks of the group.

| Hazard | Evidence | Fix / mitigation | Cost |
|---|---|---|---|
| Ranks pick different all-reduce backends per call by local tensor size (custom AR -> QuickReduce -> RCCL) under DP attention; mutual wait | Prefill hang capture: three ranks in an RCCL kernel, one in a QuickReduce kernel (2nd); a 3P1D prefill hung three times at `copy_done.synchronize` with GPU 100 % (2nd; cause inferred from the other capture, not re-proven on 3P1D; an `HSA_NO_SCRATCH_RECLAIM` hypothesis was tried and did not fix it). Decode uses fixed graph sizes and never hung (2nd) | `ROCM_QUICK_REDUCE_QUANTIZATION=NONE` on prefill (~4.5 h no hang after, 2nd) or `--disable-custom-all-reduce` (stronger) | Prefill full chunk 1505/1460 -> 1699/1654 ms (~13 %) (2nd) |
| Base image sets lossy QuickReduce `INT8` (code default `NONE`) | Inherited by v0.5.21/v0.5.22 images; QuickReduce off alone left 44 garbled in the custom-AR case (2nd) | Inspect image ENV; decide explicitly | - |
| Rank-local deferred KV release after client cancels diverges attn-TP admission; ranks hang in different collectives | DCP4 decode (attn_tp 4): all ranks KVTransferError then hang (exp, code read) | MIN-reduce ready flags; make the empty-queue poll skip a group decision; raise on divergence. Release hunk superseded by merged sglang PR #45453. Fallback `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=0` trades the hang for a write-after-free risk | One extra 2-int gloo all-reduce per transfer poll (unmeasured). 4 of 5 new CPU tests fail on old code; GPU cancel repro never run |
| Kernel-selection env changes (e.g. JIT grouped top-k) | Known-answer gate 0/48 with it on (2nd) | `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=0`; rerun G3 after any such env change | - |

Hang triage: capture per-rank active dispatches (debugger) to see which collective each rank is in before guessing.

## 8. Idle / DP-padding ranks are a repeated fault source

Tree node `idle-padding-rank-faults` (no own handoff), related `decode-dp-balance`. Test idle and padded ranks
explicitly (low concurrency with DP attention, uneven batches, forced eager fallbacks).

| Bug | Where | Evidence | Status |
|---|---|---|---|
| Eager IDLE draft step reads stale indexer metadata -> `coop_topk_kernel` over-read | DPA decode + EAGLE + DSA, index_share on | `handoff:index-share-maf` (exp + code) | Fixed by local patch; equivalent upstream sglang PR #45156 open as of 2026-10-27 |
| `graph_utils.padded()` did not pad a batch-major DSA prefill output (49 vs 50 rows) | DP2 x DCP2 decode, attn_tp > 1 | exp (kit, other session) | Fixed (merged upstream as sglang PR #46424) |
| ROCm lacked the eager-IDLE indexer short circuit (CUDA-only gate) -> idle DP ran top-k on padded rows -> MAF | same | localized with `AMD_SERIALIZE_KERNEL=3` (exp, kit) | Fixed (sglang PR #46822 ready at the time) |
| `_pad_inputs_to_size` extended a shared host list in place -> 42 vs 36 rows -> MAF in a paged MQA logits kernel | same | exp (kit) | Fixed (merged as sglang PR #45796); same in-place pattern remains on two other lists with no pre-pad reader found |
| Decode fused DSA indexer fault on an earlier image (all four ranks after 10-13 min of real-MTP GSM8K) | TP4/EP4 decode | 2nd; bypass `--no-enable-dsa-fused-indexer` passed 1,319/1,319 | Open (no kernel-level RCA) |

Audit list for a new backend: CUDA-only guards that ROCm (or your vendor) lacks; in-place padding of shared metadata
lists; any per-step backend state an idle rank reads without re-initialization; min-reduced flags that force every
DP rank into eager mode.

## 9. Open items (at machine release, 2026-10-28)

Tree node `unresolved-faults` plus open rows of the cases.

| Item | Evidence | Note |
|---|---|---|
| Prefill MAF at address 0xfffffffff000, ~1 per 17-19 prefill instance-hours; GPU stays wedged until a GPU reset | 2nd, two clusters, v0.5.21 and v0.5.22 | Also at low load (1 new seq, ~0.4-4.4k new tokens with 158-175k cached tokens). "Page index -1 x page size" is an inference only. Not seen under PP4 yet |
| Capped-pool garble: 4 / 200 with v3, also in the control | 2nd | Candidate under test: early send of cached-prefix pages (`SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=0`) |
| DP2 x DCP2 graph-mode garble 3-27 per 200-320 at 40-concurrent | kit, other session | Mechanism not established |
| Kit fused flags `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` + custom AR garbage on a single server | exp, not PD | Culprit not isolated; full llr35 + v3 PD stack passed the gate with them (2nd) |
| "Bad start" short-prompt garbles (1-3 %) associated with decode custom AR in 200-prompt probes | 2nd | Did not reproduce on 1319 prompts after v3; not attributed |
| 40.95 % output-token shortfall in the first real-acceptance AgentX run (183 of 1,067 requests short) | exp | Benign (model EOS) vs defect not separated; `DECODE_MTP=0` control not run. The benchmark reported 0 errors |
| Exactly 180 empty-content errors per bench on one expert-truncation variant | exp | Not investigated; check error-dropped counts next to every score |
| Small constant InvalidInferenceResultError counts | 2nd, reproduced | Warm-up with max_tokens=1 generating a single `<think>` token gives empty content: classify, do not call the run dirty |
| Garbled replies to simple requests under high AgentX load | 2nd report | Unreproduced; probe with a nonce every 1-5 s during a load run |
| Real-acceptance e2e throughput of any scored stack | - | Never measured; real acceptance on AgentX-like prompts is below both simulated values, so the real number would differ, size and sign per lever unknown |
| Per-layer KV checksum for PP -> TP | 2nd code read | Built-in checksum false-aborts; would need a patch |

## 10. Pre-publication checklist

Run on the exact final stack (image, flags, envs, graphs, concurrency) before any number leaves the team.

| # | Check | Done when |
|---|---|---|
| 1 | Simulation envs absent from the live decode (and prefill) process | `docker inspect` / engine `server_args` dump shows no `SGLANG_SIMULATE_ACC_*` |
| 2 | Engine config equals the scored config except those envs | dryrun / argv diff shows only the three envs |
| 3 | Smoke + nonce + per-rank real accept length | All pass; min active-rank accept >= the bar calibrated for your model and K |
| 4 | Garble probe at serving concurrency, continuous arrival, content AND reasoning checked | garbled 0; accuracy within the band of a known-good deployment |
| 5 | Long context beyond the prefill chunk and the sparse-attention threshold, up to the workload's max ISL | needle and long-prefix within thresholds (GLM-5.2: >= 62/64, >= 60/64) |
| 6 | Cache-tier / eviction path exercised (capped pool + control, or HiCache round trip with proven host read-back) | clean, or failure also in the control and filed separately |
| 7 | Rare-event probe (1319 prompts or equivalent) | 0 garbled, 0 bad-start |
| 8 | Each probe shown able to fail on a known-bad config | recorded |
| 9 | Soak at load >= 1.5 h with fault counters (MAF grep, eager-fallback count, collective timeouts) | 0 faults; faults/hour quoted with window length |
| 10 | Every kept throughput flag that touches comm / numerics / streams / idle paths individually re-gated, or covered by the full-stack gate | listed with its gate result |
| 11 | Real acceptance measured on workload-like and real prompts at the published K | written next to the simulated value used |
| 12 | Error-dropped counts, OSL fulfilment, transfer timeouts read for the scored runs | explained or listed as open |
| 13 | Publication rules (e.g. InferenceX: upstream image, no mounted overlays / local patches) checked | GLM-5.2 best stack failed this: kernel overlay, FP8 draft, mounted GEMM csvs, engine patches not allowed (`handoff:case-best-stack-llr37`) |
| 14 | Result label carries: acceptance mode and value, correctness status, garble-free number | e.g. "48,204 (sim 2.99, garbles at real acceptance; garble-free 44,245 at C88, not gated)" |

## Handoffs and tree nodes cited

`handoff:sim-acceptance-waiver`, `handoff:acceptance-measurement`, `handoff:correctness-gates`,
`handoff:custom-ar-garble`, `handoff:index-share-maf`, `handoff:best-stack-garble`, `handoff:pp-comm-overlap`,
`handoff:mtp-depth`, `handoff:index-share-for-mtp`, `handoff:case-best-stack-llr37`; tree nodes without handoffs: `garble-bisect-method`,
`gpu-fault-localization`, `collective-backend-hazards`, `idle-padding-rank-faults`, `unresolved-faults`
(see `plan/tree.final.md`).
