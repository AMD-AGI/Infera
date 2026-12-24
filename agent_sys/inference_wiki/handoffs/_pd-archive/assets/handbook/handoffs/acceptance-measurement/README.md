# Real vs simulated acceptance; measuring acceptance

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the measurement method for speculative-decoding acceptance (EAGLE on a NextN / MTP draft layer) in a PD-disaggregated deployment, and the line between the two ways acceptance enters a throughput campaign:


Transferability: **[arch:MTP]** (any model served with a speculative draft; the gauge, harness and PD-wiring points are SGLang-specific, the method is not).

Takeaway for a new model: before choosing a simulated acceptance value or a draft depth K, measure real acceptance offline on one colocated server, per request (completion tokens / verify steps), on two request sets: what the benchmark client really sends, and real prompts. On GLM-5.2 these differed a lot (K5 2.67-2.81 on AgentX-like synthetic prompts vs 3.81-3.92 on real coding prompts; simulated 3.61), and acceptance moved 1.78x on one unchanged service with the prompt class alone. Treat simulated runs as timing runs (label them, never read their gauge), prove a run is real by the variable's absence from the launch line, read live gauges only on DP ranks whose value moved, never confuse accept length with accept rate (the two real AgentX PD readings, 2.57-2.59, were taken with the prefill lacking the EAGLE args, see prefill-mtp-seed, so they are not a clean measure of the model's acceptance), and use real acceptance as a cheap PD wiring check (draft KV must reach decode: give the prefill leg the same speculative args).

## Source and conditions

Original recorded handoff: `acceptance-measurement`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| realacc C40 (AgentX C40, P4D4, real acceptance, K5) | spec_accept_length min 2.1500 / mean 2.5868 over 4/4 active ranks (2.1500/2.3305/3.0750/2.7917); rate 0.23/0.27/0.42/0.36 | simulated 3.61 |
| R03 / R07 (custom AR on, real acceptance) | length 1.00/1.00/2.81/1.00 and 2.51/3.65/1.00/1.00; 0/16 coherent | R05 custom AR off: 2.89/3.05/2.87/2.86, 8/8 coherent |
| P8D8 probe by prompt class (real, same service, max_tokens 512, 8-way) | memorized 4.456 / codeedit 3.569 / adversarial 3.263 / boilerplate 3.188 / freeform 2.506 | freeform 2.506 |
| real AgentX C72 P8D8 (earlier session) | mean 2.57 (2.05-3.26) | P4D4 C40 mean 2.5868 (config-diff source rounds it to ~2.57) |
| offline K5 agentx-like synthetic (40 req) | 2.806 greedy / 2.667 sampled | simulated 3.61 |
| offline K3 agentx-like synthetic (40 req) | 2.605 greedy / 2.317 sampled | simulated 2.99 |
| offline K5 real coding prompts (16 req) | 3.920 greedy / 3.812 sampled | simulated 3.61 |
| offline K3 real coding prompts (16 req) | 3.242 greedy / 3.124 sampled | simulated 2.99 |
| offline K5, 12 short generic prompts (ledger entry) | bf16 draft 3.547 / 3.550; MXFP4 draft 3.16-3.42 | simulated 3.61 |
| simulated runs: realized gauge | same-node C40 3.725/3.575/3.450/3.625 (mean 3.59) and 3.575/3.500/3.525/3.650; ofs0 3.551/3.539/3.675/3.55; ppda1 3.47/3.43/3.53/3.70; ppda2 3.58/3.68/3.60/3.66 | forced 3.61 |
| PD wiring: prefill without vs with MTP args (teammate, second-hand) | GSM8K decode-log median 3.86 (mean 4.18) without -> 4.55 (mean 4.82; 4.40 on rows with >= 8 running) PP4 + TP8 DPA decode no HiCache, 4.54 with HiCache, 4.60 TP4/DPA prefill, 4.62 DCP4 decode, 4.50 DCP4 + HiCache | 3.86 without prefill MTP args |
| realacc C40 vs simulated full C40 (TTFT) | TTFT p50 8.73 s / p90 56.20 / p95 101.84; ITL mean 16.4 ms; 12,157 tok/s/chip | simulated full C40: TTFT p50 3.97 s / p90 14.11 / p95 24.66; ITL 12.8 ms; 20,711 tok/s/chip |

## Procedure

Knobs (exact names as used; `items/command` shows them with placeholders):

| knob | where | values / meaning |
|---|---|---|
| `SGLANG_SIMULATE_ACC_LEN` | decode container env | 3.61 (K5), 2.99 (K3); absent = real acceptance |
| `SGLANG_SIMULATE_ACC_METHOD` | decode env | `match-expected`: each verify step draws floor or ceil of the value with weights that match the mean |
| `SGLANG_SIMULATE_ACC_TOKEN_MODE` | decode env | `real-draft-token`: forced-accepted positions take the draft's tokens, bonus from the target |
| `DECODE_SIMULATE_ACC_LEN` | bench harness | default `${DECODE_SIMULATE_ACC_LEN-3.61}` (single dash): pass it EMPTY for a real run |
| `--speculative-algorithm EAGLE --speculative-num-steps K --speculative-eagle-topk 1 --speculative-num-draft-tokens K+1` | decode AND prefill legs in PD | K = 5 or 3 on GLM-5.2 |
| `return_spec_tokens_details: true` | request body | returns `spec_verify_ct` and `spec_correct_drafts_histogram` per request |
| `sglang:spec_accept_length`, `sglang:spec_accept_rate`, `sglang:spec_verify_calls_total` | decode `/metrics`, per `dp_rank` | gauges (recent mean) and a counter |
| `accept len: X, accept rate: Y` | decode log `Decode batch` line | per-batch second source |

Procedure (suggested order; adapt it to what the campaign needs - the steps are a guide, not a checklist to
complete for its own sake):

0. **Cheap analysis before any GPU run** (see `## Open directions`, last bullet): read the launch line and the
   harness expansion of the simulation variable, the simulation code path, and existing decode logs / `/metrics`.
   Often this already answers the question (e.g. the run was simulated, so its gauge carries no information).
1. **Offline real acceptance first** (`items/command offline`). One colocated server (GLM-5.2: TP4/DP4 DPA, 4 GPUs),
   no simulation, conservative flags that are known to give coherent output (GLM-5.2: `--disable-custom-all-reduce`,
   no fused qk-norm-rope / aiter AR fusion, bf16 draft). Build two request sets: `code/acc_build.py` (40 requests that
   mimic what the AgentX/AIPerf client sends: trace-shaped messages, filler content, `ignore_eos`) and
   `code/acc_build_real.py` (16 real coding requests). Send each set greedy and sampled at 8-way concurrency to the
   same server at every K you consider (`code/acc_bench.py`), then `code/acc_analyze.py`: pooled accept length
   (tokens / verify steps), per-request p10/p50/p90, and the step-wise conditional acceptance curve. Read the output
   text: acceptance from a garbled server is not a measurement.
2. **Choose the simulated value consciously**. If the campaign must use simulated acceptance (comparability with a
   published recipe, or a correctness bug still open), write down the real values from step 1 next to it, and which
   direction the simulation biases the score on your workload.
3. **Correctness probe on the exact serving config, real acceptance**, before trusting a stack (temperature-0 probes:
   a simple question and an exact-echo nonce; GLM-5.2 also used GSM8K). Prove "real" with
   `items/command prove <launch-command-lines>` (0 occurrences of `SGLANG_SIMULATE_ACC_LEN`).
4. **Live gauge on the PD decode leg** (`items/command live`): scrape `/metrics` before the load, start the
   benchmark, scrape again while it runs, keep only ranks whose gauge is non-zero and changed
   (`code/accept_gauge_read.py`); cross-check with the decode-log `accept len` lines; optionally keep a time series
   (`code/mtp_sampler.sh`).
5. **If two acceptance numbers disagree**, run the single-variable input experiment on one live service
   (`code/acc_by_input.sh`: five prompt classes, same max_tokens and concurrency) before suspecting configuration;
   then tabulate every config row with first-hand evidence and mark rows confounded with the workload.
6. **PD wiring check** (`items/command wiring`): with MTP args on both legs, the real accept length on a standard eval
   must match a colocated server's on the same eval; a large drop means draft KV / draft index state is not
   transferred.
7. **When simulated runs choose K**, re-check the decision against the real K-ratio from step 1.

Decision rules (guidance; the correctness point is the one that protects results):
- A real-acceptance correctness probe passes on the exact config (coherent text AND min accept length over active
  ranks >= a bar; GLM-5.2 used 2.0 at K5) -> the stack can be benchmarked with simulation; otherwise fix first or
  state the waiver explicitly (the GLM-5.2 perf phase waived it by user decision; see `sim-acceptance-waiver`).
- When reporting an acceptance number, say which metric (length or rate) and whether it is real or simulated; workload
  / prompt set, greedy or sampled and active-rank count help a reader but are context, not a gate. Steps 5-7 are only
  worth their cost when the question they answer is open; polishing labels and tables beyond that is a waste.

## Applicability

Measured on GLM-5.2 MXFP4 with its NextN MTP layer as the EAGLE draft (topk 1; K5 = EAGLE 5/1/6, K3 = 3/1/4) and an fp8_e4m3 KV cache, on 8-GPU MI355X servers running SGLang v0.5.19-, v0.5.21- and v0.5.22-based images with local patches and Mooncake KV transfer. Offline real acceptance came from one 4-GPU colocated TP4/DP4 DP-attention server with a bf16 draft and conservative flags known to give coherent output; live gauges came from PD deployments (cross-node P4D4 and P8D8, same-node P4D4, PP4 prefill with DPA4 decode) under the InferenceX AgentX replay through AIPerf. No acceptance cell was replicated, and the PD wiring comparison is second-hand. The gauge, harness-variable and PD-wiring details are SGLang-specific; the method applies to any model served with a speculative draft, and the values are priors for this model and draft.

## Watch out

1. SGLANG_SIMULATE_ACC_LEN forces the accept count and, with SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token, writes unverified draft tokens into the output, so garbled text is expected and spec_accept_length echoes the forced value. Label every number taken this way as timing-only, and do not gate a simulated run on a coherence probe.
2. Simulation hides real decode bugs: with decode custom all-reduce on, the simulated perf runs looked healthy while real acceptance read accept len 1.25 / rate 0.05 with 0/16 coherent replies. Run a real-acceptance probe on the exact serving config and read the output text before trusting a stack.
3. Prove a run is real by absence: SGLANG_SIMULATE_ACC_LEN must occur 0 times in the emitted launch line. The harness default ${DECODE_SIMULATE_ACC_LEN-3.61} uses a single dash so that an empty value disables simulation; the ${DECODE_SIMULATE_ACC_LEN:-3.61} form would silently restore 3.61.
4. Accept length (accepted drafts plus the bonus token per verify step) is not accept rate (accepted / proposed drafts); one real run read length 2.15-3.08 and rate 0.23-0.42 on the same ranks. Name the metric in every report.
5. The live gauges are recent means and do not decay: a rank that served no decode reads 0.0, and a rank that went idle keeps its last value. Scrape before and during the load and use only DP ranks whose value moved, cross-checked with spec_verify_calls_total or the decode-log accept len lines.
6. Acceptance depends on the input: one unchanged service read 2.506 (freeform) to 4.456 (memorized list), and output length also moved it. Measure on what the benchmark client actually sends (the AgentX replay synthesizes filler text) and on real prompts, and report both.
7. The simulated values 3.61 (K5) and 2.99 (K3) were external values, not measurements on this stack, and the real offline K3/K5 ratios differed from 2.99/3.61. Re-check a draft depth chosen under simulation against real acceptance; a real-vs-simulated e2e pair that also changed other settings is not attributable.
8. In PD, give the prefill leg the same speculative arguments as decode; otherwise the draft layer's KV and sparse-index state is not transferred and decode reads uninitialized memory (second-hand). The SGLang version used here stayed silent; newer versions fail with state component count mismatch.
