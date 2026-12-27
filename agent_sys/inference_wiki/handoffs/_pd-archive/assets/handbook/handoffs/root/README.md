# PD-disaggregated serving diagnosis and workflow reference

## Purpose

This historical procedure organizes model intake, workload, topology, routing, prefill, KV transfer, decode, speculative decoding, kernels, memory, evidence and validation into a serving investigation. Apply the individual qualified Handoff scopes rather than combining unrelated measurements.

## Result

Use the source-specific successful diagnostic and validation Handoffs indexed by the current serving workflow.

## Reproduction

[Recorded procedural command](items/command).

## Applicability

Maintain an admissible baseline, matched measurement controls, and separately verified correctness gates.

## Watch out

1. Simulated acceptance is not correctness. Every throughput number in this campaign forced the MTP accept length (`SGLANG_SIMULATE_ACC_LEN` 3.61 at EAGLE 5/1/6, 2.99 at EAGLE 3/1/4); it decided the MTP depth verdict and hid real garbling, and real accept lengths on AgentX-like prompts were lower.
2. The best simulated-acceptance stack garbled under real acceptance (second-hand bisect): prefill `SGLANG_PP_COMM_OVERLAP=1` with `--pp-async-batch-depth 1` exposed a PP non-final chunk-KV race, and decode custom all-reduce remained a second, unresolved suspect. Run an output gate before copying any part of that stack.
3. Compare like with like: never chain a real-acceptance number with simulated-acceptance results, and treat the campaign headline as a comparison of runs that differ in configuration, acceptance, concurrency, nodes and kit. Many steps were bundled, and many inherited kit knobs were never isolated on the final shape.
4. Tag benchmark-rule compliance per lever from the start: the InferenceX publication rules, as read by a teammate (second-hand), forbid the kernel overlay, FP8 draft, mounted GEMM tables and engine patches of the best stack.
5. Most steps are single runs: same-pair replicates spread about +-1 % at C80-C104, identical argv on another node differed far more, and an unreplicated single-run gain shrank when replicated. Read qps, mean ISL, TTFT and stage histograms with every score, because the closed-loop mix differed by more than 3 % between runs.
6. A lever's value depends on the operating point and the rest of the stack. Re-measure inherited levers at the target concurrency and MTP depth; one decode memory setting aborted at one MTP depth and ran at another.
7. Second-hand results (teammate campaigns, external recipes) were not re-measured here and are not like-for-like, and the GLM-5.2 numbers are priors for ranking a ledger, not expected gains on a new model.
