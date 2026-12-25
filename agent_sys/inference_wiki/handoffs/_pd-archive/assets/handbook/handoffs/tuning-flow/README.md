# PD-AgentX tuning flow for a new model

## Purpose

Reproduce an admissible baseline and identify the binding stage with measured queue and runtime observations. Evaluate eligible one-variable changes within their validated measurement and correctness scope. The current serving workflow provides reusable experiment and validation procedures.

## Result

Use the source-specific successful diagnostic and validation Handoffs indexed by the current serving workflow.

## Reproduction

[Recorded procedural command](items/command).

## Applicability

A procedural reference distilled from the GLM-5.2-MXFP4 PD AgentX campaign on MI355X: SGLang v0.5.21 same-node and cross-node 1P1D P4D4 (TP4/DP4 DPA on both legs), a DCP4 decode leg on a v0.5.22-based image, and the 4+4 reproduction (PP4xTP1 prefill to TP4/DP4 DPA decode) on sglang 0.5.22.dev20261018 with Mooncake, driven by InferenceX AgentX trace replay through AIPerf with simulated MTP acceptance (3.61 at EAGLE 5/1/6, 2.99 at K3). It carries no qualified measurement of its own: maintain an admissible baseline, matched measurement controls and separately verified correctness gates, and take numbers from the qualified Handoffs indexed by the current serving workflow. The order of steps transfers to closed-loop agentic PD serving; the GLM-5.2 numbers do not.

## Watch out

1. Simulated acceptance is timing only: every perf run of the flow used `SGLANG_SIMULATE_ACC_LEN` (3.61 at EAGLE 5/1/6, 2.99 at K3), and the best stack's flags garbled under real acceptance (teammate check, second-hand). Gate every new stack with real acceptance before perf runs and re-qualify the final stack, reporting the garble-free envelope separately.
2. Write the objective of the phase (throughput only, latency SLO, correctness gate, publication rules) into the brief and re-read it before proposing a run, because throughput-only and correctness-first phases need different runs. Analyse the code path, upstream issues and PRs and existing traces before a costly run; the expensive mistakes were runs started without that analysis.
3. An unsafe lever can cost more at the final operating point than it gained where it was tested: prefill `SGLANG_PP_COMM_OVERLAP=1`, a garble suspect, gave a small gain at C80 while removing it at C104 cost far more (mechanism not measured). Test each lever at the operating point where its bottleneck binds.
4. Most stacking steps were single runs and the replicate band was about +-1 % (three replicates at C80 and at C104); a single-run gain of 1-2 % shrank on replication, so replicate before keeping it.
5. Multi-variable rounds are not attributable (one DCP round changed node, driver, debug agent, two knobs and code at once), and the same argv on another node or image build is not a single-variable comparison. A reproduction is not an identity either (the rebuilt image had a different image ID and a patch applied at a +3 line offset); record such differences next to the claim.
6. In a closed loop the score is about qps x mean ISL, so a lower score can hide higher qps and lower TTFT; read qps, mean ISL, TTFT and stage histograms with the score (`run_summary.py` prints them side by side).
7. After a stage gets faster the queue moves to the adjacent stage, and a throughput ~ 1 / decode step model ignores prefill limits; re-locate the bottleneck after every structural win or large kept change, and switch to a structural option when several one-knob runs land in the noise band.
8. Publication rules (InferenceX, teammate's reading, second-hand) can forbid the levers that gave the gain: monkey-patched kernels, draft quantization below the published precision, files mounted over the image, engine patches without waiver and FLOP-reducing tricks. Tag compliance per lever from the start; the dashboard ranks by E2E-normalized interactivity p90, which includes TTFT.
