# TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process decode bench, GLM-5.2)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

A `decode_bench_sweep` instance: the first topology sweep run with the scheduler-free in-process decode bench (handoff:tool-inprocess-step-bench). Question: on one 4-GPU TP4 / EP4 decode instance, does attention data parallelism (DPA: `--enable-dp-attention`, DP4 / attention-TP1) beat plain attention TP4 (DP1), and where does the preference flip as global concurrency C grows from 4 to 24?

Transferability: [arch:MLA|DSA|MoE|MTP] for the numbers, [agnostic] for the method. The numbers only hold for GLM-5.2-MXFP4 at ISL 70000 / OSL 10000 with EAGLE 5/6/1 under simulated acceptance 3.61 on MI355X.

Takeaway for a new model: 1. DPA vs attention-TP is a concurrency-dependent choice, not a fixed rule. Here DPA off was faster at C = 4..20 (by 14.57 % of the DPA-on TPOT at C4, shrinking to 1.19 % at C20) and DPA on was faster at C24 (DPA-off TPOT 2.90 % above DPA-on). Sweep past your intended operating point before you choose. 2. Requested kernel != executed kernel. Every DPA-on point declined the FlyDSL sparse-MLA decode kernel (each rank carries 64 local Q heads; the decline message asks for 8 or 16) and fell back to the stack's non-FlyDSL path; DPA-off C20/C24 verify (120/144 rows, message asks for 1..96) fell back too. Which kernel the fallback ran was NOT established: the pinned SGLang source was not read, and `Loading tilelang libs` is logged on all ranks in every point (also DPA-off C4, which has no decline), so it is not a fallback marker. So this sweep compares the pinned stack's dispatch/fallback policy, not DPA alone. Grep the decline and `FlyDSL sparse MLA decode engaged` lines from the runtime log for every point. 3. Per-rank KV demand differs 4x: the bench reserves 80,064 tokens per local request, so 1,921,536 tokens per rank at DPA-off C24 (local bs 24) vs 480,384 at DPA-on C24 (local bs 6). The per-rank KV pool is not the same in both arms either (target KV + DSA index buffer bytes per rank: 136.43 GB off vs 115.30 GB on, constant over C). The maximum C each arm can hold was not measured; for a KV-bound decode leg compute it before comparing TPOT.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/items/env/environment.md)

## Results

- **dpa_off_c4** — 6.150485536899941 (reference: dpa_on_c4 7.199073620900163).
- **dpa_off_c8** — 7.99908359490073 (reference: dpa_on_c8 8.870461466099368).
- **dpa_off_c16** — 10.286110925300454 (reference: dpa_on_c16 10.98085749430029).
- **dpa_off_c20** — 11.667058517300756 (reference: dpa_on_c20 11.807832517800852).

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-ep4-dpa/README.md)
