# Simulated acceptance waives correctness

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the pitfall that comes with the standard benchmark knob for speculative decoding (MTP / EAGLE) in SGLang, `SGLANG_SIMULATE_ACC_LEN`. Historical performance measurements used the following controlled acceptance settings on the decode leg: 3.61 at MTP depth K5 (EAGLE 5/1/6, the InferenceX GLM-5.2 value) and 2.99 at K3 (EAGLE 3/1/4, the ATOM-derived recipe value, Infera PR #209). The knob FORCES how many draft tokens each verify step accepts. It does not choose WHICH tokens are right, so the deployment emits wrong (garbled) text by construction, the acceptance gauge reports the forced value, and no throughput number made this way says anything about output correctness.

Applies to: any model served with speculative decoding where benchmark runs fix the acceptance length so that throughput is comparable across runs and engines (AgentX / InferenceX style). Not relevant for models or legs that run without a draft.

Transferability: [arch:MTP] (any draft-verify speculative scheme with a forced-acceptance knob); the env names and code paths are SGLang-specific; the lessons are model-agnostic.

Takeaway for a new model: use forced acceptance for throughput work, because it removes acceptance noise from the comparison, but treat it as a timing-only mode with three hard rules. (2) Run correctness with simulation OFF on the same engine config, before the perf phase and again on the final stack (and on any lever that touches numerics or communication); enforce "sim OFF" inside the eval script. (3) Do not reason that a forced value below the real mean is "conservative" - forcing picks a count, not correct tokens - and do not present the forced gauge, or any OSL/token-count figure from a simulated run, as model behaviour. Also record the real acceptance on your workload, because the throughput you report rests on the forced value.

## Source and conditions

Original recorded handoff: `sim-acceptance-waiver`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| same-node C40 smoke | 3.59 | forced 3.61 |
| same-node C40 triton idxshare per-rank gauge | 3.5625 | forced 3.61 |
| v0.5.21 prefill rounds gauge |  | forced 3.61 |
| cx90 (pf90 config, sim OFF) |  | pf90 scored config |
| real acceptance AgentX-style synthetic |  | simulated 3.61 (K5) / 2.99 (K3) |
| real acceptance real coding prompts |  | simulated 3.61 / 2.99 |
| llr27 MTP K3 (sim 2.99) | 46565 | llr24 44,432 (K5, sim 3.61) |
| teammate kit split protocol | 35637 | real-acceptance smoke 6/6, GSM8K 0.9697/0.9704 |

## Procedure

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
3. Perf track: set the three envs on the decode leg only (as here; see Watch out 6 for the prefill side), keep the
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

## Applicability

This is a diagnostic pitfall record with no throughput delta. The observations come from GLM-5.2 MXFP4 (KV fp8_e4m3) on MI355X with SGLang v0.5.19, v0.5.21 and v0.5.22-based ROCm images, in same-node and cross-node 1P1D PD deployments and on single TP4/DP4 servers, with decode EAGLE K5 (5/1/6, forced 3.61) or K3 (3/1/4, forced 2.99) and the simulation envs set on the decode leg only. The env names, code paths and the HIP side effect are SGLang-specific; the rule that forced acceptance is timing-only applies to any draft-verify speculative scheme with a forced-acceptance knob.

## Watch out

1. `SGLANG_SIMULATE_ACC_LEN` forces the accept count, not which tokens are right, so every simulated run emits wrong text by design and its throughput is timing only. A forced value below the real mean is not "conservative": real acceptance counts tokens that agree with the target.
2. Under simulation a garbled smoke only proves that KV moved from prefill to decode: do not fix it, gate on it or tear the stack down for it, as a healthy run was lost that way. Under real acceptance a garbled reply is a fault, so read the decode env (`docker inspect`) before judging any reply.
3. The acceptance gauge `sglang:spec_accept_length` reports the forced value and is only a per-rank wiring check. Read it only on ranks whose counters moved, because a rank that served no decode reads 0.0.
4. Simulation hides real bugs: the best simulated GLM-5.2 stack garbled under real acceptance (teammate bisect, second-hand), and kit decode fusion flags plus custom all-reduce gave garbage on a single real-acceptance server (flag not isolated). Re-qualify every lever that touches numerics or communication with simulation off.
5. Levers that change acceptance (MTP depth, draft precision) are judged only on the chosen forced values, which were borrowed (3.61 from InferenceX, 2.99 from the ATOM-derived recipe, Infera PR #209) rather than measured on this stack. Real acceptance depends strongly on the prompts: it was below both forced values on AgentX-style synthetic prompts and above them on real coding prompts.
6. Audit the live container env of each leg. With the envs set on the decode only, a prefill that runs EAGLE on HIP auto-enables rejection sampling because the env is not visible there (code read; perf effect not measured).
7. Keep `SGLANG_SIMULATE_ACC_TOKEN_MODE`, the method and the value identical across compared runs: the read overlay defaults to `fixed` (token id 100), while these runs used `real-draft-token`. OSL and output-token figures from simulated runs describe the draft's output, not the target's.
8. Add an eval-script guard that exits when the decode env has `SGLANG_SIMULATE_ACC_LEN`. A user waiver of correctness for a perf phase is a scope decision, not evidence; report garble-free throughput separately, since no scored GLM-5.2 stack had a real-acceptance end-to-end AgentX run.
