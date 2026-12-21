# KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows)

## Purpose

Operator reference and serving-image replay, production-like defined workset, SNR gate 25 dB.

A complete KernelForge (KF) campaign result for one decode operator of GLM-5.2-MXFP4 on MI355X (gfx950): the DSA sparse-MLA attention kernel that SGLang's Triton DSA backend runs once per layer (78 layers) in every TARGET_VERIFY step of the decode leg (DP-attention layout, all 64 heads per rank, fp8 KV cache, top-2048 slots per query row, MTP verify rows T = 6 x batch). It covers the whole chain an engineer or agent repeats for a new model: workset -> KF task -> 14-iteration campaign -> best kernel (3.165x on the KF driver) -> independent re-measurement (and why it first disagreed) -> kernel A/B inside the serving image -> overlay integration with gates and a live check -> e2e A/B (as part of a three-kernel bundle) -> re-engineered upstream PR with its own single-kernel e2e.

Transferability: [arch:MLA] [arch:DSA] [arch:MTP] for the kernel content (any sparse/top-k MLA decode with all heads on a rank and many short query rows); [agnostic] for the campaign method, the verification ladder and the traps.

Takeaway for a new model: the KF number (mean case ratio, CUDA-graph timing, workset shapes) was real and re-measured in the serving image (3.13-3.48x), and a re-engineered version still gave -11.8 % median ITL on its own in a DPA8 server. But the value only reached the deployment because (a) the timing mode matched production (graph replay; eager timing showed 1.07-1.42x for the same kernel), (b) the gate was calibrated to the incumbent's measured precision, (c) the overlay gated on forward mode and logged engagement, and (d) the kernel happened to engage at the much smaller batches the deployment actually ran. The same kernel was a no-op on a DCP decode layout, which runs a different sparse kernel (`handoff:kf-campaign-dcp-sparse`).

## Environment

Original recorded handoff: `kf-campaign-sparse-mla`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| kf-iter14 | 3.165172x (0.1151 -> 0.0325 ms) | pristine, KF driver, cudagraph |
| diff2x2-iter14 | graph 3.13-3.59x / eager 1.07-1.42x | pristine |
| kbench-serving-image | 3.13-3.48x | production kernel, same image |

## How to run

Use the [recorded command](items/command) with the retained environment and input artifacts. Confirm the current engine and kernel revisions, then rerun the measurement and applicable numerical gate within the recorded operating scope.

## Watch out

1. Keep eager and graph-replay timing separate. Match local batch coverage and the exact integrated revision.
2. Check the incumbent’s reference error across the same shapes and precision. Gate supported forward modes before dispatch and use the original path for uncovered shapes.
