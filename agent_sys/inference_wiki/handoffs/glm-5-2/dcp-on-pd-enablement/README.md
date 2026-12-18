# Porting DCP to a new DSA/MLA model under PD (checklist)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:dsa` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:dcp` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 9 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/items/env/environment.md)

## Results

The source headline reports PD DCP4 decode correctness gate (math + passkey 8K/34K/96K, sim off, 5 requests): PASS eager (pdBe-r1) and CUDA graph (pdBe-r5g). Recorded reference: upstream ROCm main with --dcp-size 4: crash (default backend) or garbled (triton forced; second-hand). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/README.md)
