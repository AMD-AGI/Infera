# GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:workset-extraction` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/README.md)

**Producing task** [operator_workset_extraction](../../../tasks/operator_workset_extraction/README.md)

## Purpose

Worked example of **operator extraction**: turning decode-loop profiles into an *operator workset* that a kernel optimizer (a human, an agent, KernelForge) can work on one operator at a time. The workset holds, per operator: a definition (axes, dtypes, inputs/outputs, a torch reference), the shapes it is called with at the live operating point, how often per decode iteration, the probability of each shape, and the operator's share of the iteration.

Instance: GLM-5.2-MXFP4 decode leg of a PD deployment (TP4 / attention-DP4 / EP1, EAGLE MTP steps 5 / draft tokens 6 / topk 1, DSA sparse attention, fp8 KV, MI355X / gfx950), built 2026-10-15 (dataset) and measured 2026-10-19 (four batch-size support points). Output: a FlashInfer-Trace ("fib", flashinfer-bench) dataset with **13 definitions / 80 workloads**, a per-operator share table weighted over a batch distribution, and an expected decode iteration of **59.4 ms** (TPOT ~16.4 ms at simulated accept length 3.61). It was the direct input (shapes, blobs, scored-case weights) of three later KernelForge campaigns (handoff:kf-campaign-sparse-mla, handoff:kf-campaign-indexer, handoff:kf-campaign-moe-mxfp4); the three after them (fused indexer, DCP sparse, DCP indexer) generated synthetic inputs inside their drivers instead.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/items/env/environment.md)

## Results

- **s8_isl230k** — t_iter 52.55 ms (reference: bs_graph 8, P 2.0 %).
- **s10_isl210k** — t_iter 56.64 ms (reference: bs_graph 10, P 42.3 %).
- **s12_isl180k** — t_iter 61.46 ms (reference: bs_graph 12, P 48.7 %).
- **s14_isl155k** — t_iter 63.18 ms (reference: bs_graph 14, P 6.9 %).

- [Selected measured evidence and source scope](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/README.md)
