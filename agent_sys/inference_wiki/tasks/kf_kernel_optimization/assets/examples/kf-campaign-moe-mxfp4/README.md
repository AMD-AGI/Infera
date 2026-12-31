# KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive

## Purpose

Operator suite and independent serving-image M192/M240/M288/M336 benchmark against production, SNR gate 30 dB.

A `kernel_campaign_result` instance: one KernelForge (KF) campaign on the largest decode operator of GLM-5.2-MXFP4 on MI355X (gfx950), the routed MoE (aiter `fused_moe`, MXFP4 activations x MXFP4 weights, FlyDSL GEMMs, 257 experts incl. one fused shared expert, top-9, EP1). It covers the whole chain: task construction from the decode workset, oracle repair, campaign run with two operator steering directives (one of them a "roofline first" directive), the best kernel (iter 14, 1.104899x KF-measured), re-measurement inside the serving image, integration through the overlay, and the e2e bundle A/B.

Transferability: method [agnostic]; the byte-roofline reasoning [arch:MoE] (any decode MoE whose weight stream dominates); the numbers are GLM-5.2-MXFP4 / MI355X / one software stack only.

Takeaway for a new model: 1. **Decode MoE at small M is a weight-streaming problem.** Every call here touched all 257 experts (1.288 GB of weights + scales per call per rank). Compute the bytes per call and divide by an **achievable** stream rate measured for that access pattern before you spend optimizer hours. The spec-sheet estimate (8 TB/s -> floor ~161 us, "~1.3x left") was wrong by a wide margin; the measured streaming ceiling was 6.70-6.74 TB/s and the op floor ~192-194 us, i.e. at most ~1.09-1.10x over the 212-213 us iter-8 incumbent. That bound is relative to the incumbent, not to pristine (pristine 236 us -> floor gives ~1.2x total). The final best (iter 14, 1.105x vs pristine) recorded case times within ~1 % of iter 8's, so the ~1.09x left by the roofline was **not** consumed; the campaign ended there (iters 17/18 reverted). 2. **A KF campaign on a production MoE finds small, real, structural wins, not multiples.** The kept iterations removed non-weight traffic or latency (tuned-table key -> block_m 16, a cheaper prologue sort, a multi-CTA HIP sort+zero kernel); 0.236 -> 0.214 ms came from iters 2, 6 and 8. Iter 14 (shared-expert tile spreading + pre-quantized activations + BK-256 gemm2 + 4-MiB aligned output) documents eager per-kernel gains, but its KF score over iter 8 is inside the cross-node spread (see Result). Tile/config retuning of the existing GEMMs stayed within about +-1 % per the kernel comments. 3. **Steering works through KF's own state.** Writing an operator review into `run_state.json` (`active_hypothesis`, `suppressed_directions`, stall counter = 3) made the supervisor intervene at the next iteration; the first directive was followed by the 1.097x iteration, the second produced a full roofline report that bounded the remaining headroom (that iteration was preempted before it submitted a candidate). Attribution of the gain to the directive is plausible, not proven. 4. **Fix the oracle before the kernel.** The workset reference for this op scored 13.0 / 12.8 dB against production (wrong activation-quant rule); the gate would have been meaningless. Prove "oracle == production" first. 5. **A KF number is a hypothesis for the serving stack.** In the serving image the same candidate measured 1.087-1.129x (CUDA graph) on the workset shapes; e2e only the three-kernel bundle was measured, and the live per-rank batch (mean 4.6-5.4) sat mostly below the tuned shapes (bs 8-14). The MoE's own e2e contribution was never isolated; arithmetic from its 24.6 % share gives about 2.3 % of the decode iteration [inference].

## Environment

Original recorded handoff: `kf-campaign-moe-mxfp4`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| iter14 | 1.104899 | pristine |
| kbench in serving image | 1.129 / 1.089 / 1.095 / 1.087x (M 192/240/288/336) | production MoE in the same v0.5.22-based image |

## How to run

Use the [recorded command](items/command) with the retained environment and input artifacts. Confirm the current engine and kernel revisions, then rerun the measurement and applicable numerical gate within the recorded operating scope.

The shipped pristine kernel (`items/code/task/moe_mxfp4_kernel.py`) is reading only on its own: `driver.py` also loads the four workset routing blobs in every mode, and they are not shipped. The workset generator of handoff:workset-glm52-decode regenerates them byte for byte ([digests](items/code/candidate/POINTER.md)); with them and the graph harness of handoff:kf-campaign-indexer, the shipped task files are every task-directory input of command steps 2 and 3 (pristine validation and campaign start). Steps 6 and 7 stay reading only because the iter-14 kernel is not shipped.

## Watch out

1. Recreate routing and the actual output-buffer alignment for the second GEMM. Check whether repeated activations remain hot in cache.
2. Measure the incumbent on the same node and check the AITER configuration loaded inside the image before comparing small differences.
