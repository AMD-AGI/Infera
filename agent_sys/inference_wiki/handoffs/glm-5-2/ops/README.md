# Operations: bring-up, images, nodes, hygiene

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/ops/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the overview of the operations branch of the PD-AgentX tuning tree. It collects everything that is not a throughput lever but decided whether a throughput experiment produced a valid number at all: moving to a new engine version, putting both PD legs on one node, knowing which image and which patches actually ran, JIT caches and bring-up time, node health, GPU memory release after teardown, cluster allocation and preemption, disks and quotas, shell/harness traps, and not damaging other people's work on shared hosts.

Applies to: any PD-disaggregated deployment benchmarked with long closed-loop runs on shared, scheduler-allocated GPU nodes. The GLM-5.2 numbers are from MI355X + ROCm + SGLang + Mooncake; the rules are not.

Transferability: **[platform specific, rules agnostic]**. Thresholds, durations, QoS behaviour, driver versions and file names are specific to the GLM-5.2 campaign platform; the rules (gate on the measured resource, pin identities, budget time per round, scope every destructive action to what you own) carry over unchanged.

Takeaway for a new model (one paragraph): on GLM-5.2 infrastructure cost more wall time than the experiments it served. Before the first tuning run on a new model, set up: (1) a node preflight that gates on per-GPU VRAM with two readings, ECC, foreign containers, disk and the per-rail RDMA probe; (2) an image identity record (in-image commits + image ID per node) and a patch delivery path that is checkable (mounted files diffed against the image, or a read-only overlay); (3) per-image/per-role seeded JIT caches; (4) a run wrapper whose stop is verified by observation and whose next launch waits for VRAM drain; (5) node-local output with a disk gate; (6) owner-tagged containers and literal-path deletes only. Budget a round (bring-up + A1 + A2 + drain) at ~3.5 h on a GLM-scale 1P1D stack.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/ops/items/env/environment.md)

## Results

- **child version-migration: relaxed e1c at C40** — 168,389 tok/s total (21,049/GPU) (reference: v0.5.19 168,260 (21,032/GPU), other node).
- **child same-node-colocation: DECODE_PID_OFFSET=30000** — decode first try 3/3; error 201 = 0; KV fail = 0 (reference: default IPC + private PID: decode 0/4).
- **child image-provenance: silently rebuilt tag** — decode ITL p50 43.00 / 46.09 / 46.51 ms (C32/C48/C64) (reference: known-good 9.9-11.8 ms).
- **child jit-cache-warmup: re-seed with cp -an** — PD warm-up 61 s (reference: > 30 min timeout on a partial / locked cache).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/ops/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/ops/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/ops/README.md)
