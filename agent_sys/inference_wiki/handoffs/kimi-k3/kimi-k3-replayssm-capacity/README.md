# Kimi-K3 ReplaySSM and state-pool capacity bundle

**Tags** `agent_sys_type:handoff` `attention:kda` `attention:mla` `bottleneck:capacity` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main-kernel:kda` `main_propose:e2e` `method:cache` `model:kimi-k3` `moe:routed` `scope:aggregated` `stage:d` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Kimi-K3 ReplaySSM and state-pool capacity bundle.

## Run and environment

Same Kimi-K3 TP8/DCP8 DSpark block 7 on MI355X. r2 bundle enables linear ReplaySSM, caps mamba state pool at 320 and requests MRR 64; Rust TreeCore on all 8 ranks and local weight loading used in this configuration.

## Results

r1 logical KV 2,307,568, MRR 46; r2 logical KV 5,471,144 (2.37×), MRR 64, 21 GB device free. r2 full native GSM8K .9651/.9644 and coding real AL 3.20/3.07 versus r1 3.11/3.02, native GSM8K window AL 4.68.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Verify actual KDA state/SSM intermediate allocations. Use the documented --enable-linear-replayssm-spec plus --max-mamba-cache-size 320 and MRR 64 configuration; preserve the tested DSpark draft/attention and TreeCore support. Run full native GSM8K and coding acceptance, record logical KV and state-pool sizes; compare effective live capacity under the intended workload.

## Limitations

Verified combined capacity and native-output gate, not an isolated ReplaySSM speedup. Real C44 score 1542→1610.8 used different nodes and is within node spread. The intermediate state, cap and TreeCore changes were bundled, so individual effects are not isolated.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/replayssm-capacity-native-gate.txt)
- [Source artifact 2](content/items/result/source/state-pool-procedure.txt)
- [Source artifact 3](content/items/code/dummy_probe.sh.txt)
- [Source artifact 4](content/items/code/accept_probe.py.txt)
