# DeepSeek-V4.1 Infera router session-affinity bring-up

## Purpose

Run the supported Infera router with session affinity and measure actual feature engagement and scored deployment status.

## Run and environment

2026-12-10, MI355X x8, SGLang 2P1D, same derived image and engine flags; Infera 0.3.4 router, C768 FAST 1200-second AgentX. Router tokenize on, session affinity prefill, guarded completion, decode demand weight 1e6. All engines ran with `SGLANG_SIMULATE_ACC_LEN=3.51`, `SGLANG_SIMULATE_ACC_METHOD=match-expected` and `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` (simulated DSpark acceptance 3.51).

## Results

The Infera 0.3.4 session-affinity candidate completed the source C768 FAST benchmark at 325,578.5 tok/s/GPU, above the project bring-up goal of about 300k, with 25,191 successful and 6 error records, passing the source benchmark contract and smoke. This is a simulated-acceptance contract score (simulated DSpark acceptance 3.51 on all engines). Recorded session-affinity decisions: 22,814 hits, 4,132 new, no expired/invalid/capacity-reached decisions. The native encoder fell back rather than forwarding tokenized prefixes; the source render probe observed zero parity on the workers, so KV-aware prefix scoring was not exercised in this run.

[Selected measured data](items/result/summary.json).

## Reproduction

Use the source router setup with actual session-key and prefill/decode endpoint mapping. Check render parity, token forwarding and cache-aware decisions through router metrics separately from session affinity. Keep the deployment flags fixed, including `SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` on every engine for the simulated-acceptance score contract, and verify smoke plus source benchmark contract. Record first-session and continuing-session TTFT separately.

## Limitations

This is a verified functional deployment result at its project target. The old gateway was faster on the same-node comparison, so no optimization rating is submitted. Native encoder and token-prefix-cache path were not exercised; subsequent router PR review had no corresponding new run.

[Source and publication manifest](../SOURCE.json).
