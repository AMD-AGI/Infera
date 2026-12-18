# TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

A concurrency sweep with the in-process (scheduler-free) decode bench that answers one layout question for a MoE + DSA/MLA + MTP model on one 8-GPU node: **with TP8 and DP-attention on, does expert parallelism (EP8) or plain TP MoE (EP1) give the lower decode TPOT, and does the answer hold from low to high concurrency?** It also shows how a sweep is tied to a kernel profile at one of its points (C=256), so that a TPOT gap can be followed down to the kernel rows that move.

Transferability: the method is **[agnostic]** (same-node, same-container, back-to-back single-variable sweep; deterministic validity gate; capacity arithmetic; sweep-to-profile link). The numbers are **[arch:MoE MXFP4 + DSA + EAGLE/MTP]** priors for GLM-5.2-MXFP4 on 8x MI355X, not rules.

Takeaway for a new model: on GLM-5.2 at TP8/DPA, EP1 was faster than EP8 at 9 of 10 concurrencies, by -12.62 % TPOT at C=48 shrinking to -1.17 % at C=320 (C=224: +0.19 %). Every point is a single run, so differences of a few percent are inside unmeasured run-to-run variation. Treat "EP on" as a lever to measure per model and per concurrency, not as a default; and keep curves of different TP sizes as separate curves.

What the bench is (see handoff:tool-inprocess-step-bench): `bench/profile_decode.py` drives SGLang's `TpModelWorker` + `EAGLEWorkerV2` directly (no HTTP server, no Scheduler, no PD path). Real target and draft weights, real MoE routing, real kernels; synthetic FP8 prefix KV and **simulated acceptance** (accept length 3.61). It measures the decode loop, not serving and not correctness.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/items/env/environment.md)

## Results

- **C48** — 10.558470914000646 (reference: 12.083191042300314).
- **C64** — 11.97458934430033 (reference: 13.142841791105457).
- **C96** — 14.912221134098946 (reference: 16.237883286201395).
- **C128** — 17.323120285704498 (reference: 17.847756853699686).

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/README.md)
