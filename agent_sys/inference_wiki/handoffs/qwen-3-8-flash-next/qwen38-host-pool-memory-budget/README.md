# Qwen3.8-Flash-Next SGLang HiCache sizing on MI455X: per-GPU host-memory budget and the host pool that binds

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:p` `bottleneck:memory` `bottleneck:cache` `method:host-memory` `method:hicache` `method:measure-memory-headroom` `method:measure-cache-hit`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Record a HiCache sizing procedure for a hybrid GDN / QSA model served with host-only Mamba checkpoints on a node with a per-GPU host-memory budget. It has three parts: derive the budget, check a pool setting against the peak memory of the whole server process tree, and find which host pool (Mamba states or KV) limits host prefix hits at a given total with a matched split move read through the end-of-run pool gauges. Observations only; no throughput claim.

## Run and environment

One aggregated SGLang TP1 server for `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` (bd6e49d9) on GPU 3 of node-b, a four-GPU MI455X (gfx1250) node with MemTotal 1,051,866,584 kB, shared with other users' jobs. Image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`; team fork `xiaobochen-amd/sglang` `mi455_qwen38` at fd490bb5 with `xiaobochen-amd/aiter` at 7c7a32bb, and on some arms the shortest-prefill-first options later published as fork PR #83 (`SGLANG_OPT_SPF_RANK_REUSE=1`). The flags were fixed: admission 192, prefill-decode interval 10, Mamba cache 480 and host-only Mamba checkpoints. The runs varied only `--hicache-size` (450, 170 or 140 GB), the Mamba share carved out of it (`SGLANG_HICACHE_MAMBA_SIZE_GB`) and the client concurrency (192-384). Protocol: InferenceX AgentX FAST (1,200 s scored window, one warmup request per lane), a fresh server per run and simulated acceptance 2.32. Details are in the [recorded environment](content/items/env/environment.md).

## Results

Budget: (floor(1,051,866,584 / 1024) - 16,384) // 4 = 252,707 MiB (264.98 GB) per GPU, which must hold the pools, the host-resident PLE embedding table, the tokenizer and detokenizer workers and the runtime.

Whole-tree peak (summed RSS every 5 s): 170 GB with a 42 GB Mamba share peaked at 271,102 MiB, 107.3 % of the budget and 18,395 MiB over. 140 GB with 34 GB peaked at 238,390-242,581 MiB (94.3-96.0 %, 8 runs, c192-c384), and 140 GB with 70 GB at 239,901-240,330 MiB (94.9-95.1 %, 3 runs). The tree held 102.4-106.5 GiB above the declared pools (derived). At the 170 GB peak the processes other than the scheduler held 37.0 GiB (derived), including six tokenizer workers of 2.90-3.85 GiB each. The estimate behind 170 GB had assumed about 10 GiB for them.

Binding pool (end-of-run gauges, cumulative since server start). At 140 / 34 both host pools ended full: 576-577 of 577 Mamba states and 7.69-7.70M of 7.70M KV tokens, with host hits of 0.83-0.98 % of prompt tokens. In the matched move to 140 / 70 (same tree, client concurrency 256, GPU and command, one environment line changed) the state pool ended at 788 of 1,187 used, the KV pool stayed full, and host hits rose from 0.97 % to 2.88 % (uncached share 13.70 % to 12.35 %). Host Mamba states bound at 140 GB. At 450 / 110 both pools also ended nearly full (1,789-1,818 of 1,864 states; 24.70M of 24.70M KV tokens; host hits 10.42 % and 10.87 %). The converse matched move to 450 / 150 at c384 left 1,644 of 2,542 states used with the KV pool full, and host hits fell to 9.35 %. Host KV bound at 450 GB. The gauges before each move did not identify the binding pool; the matched move did.

These are memory, pool and cache counters from FAST timing runs with simulated acceptance 2.32, not comparable with official 3,600 s results. No real-acceptance gate ran at 170 or 140 GB or with a 150 GB Mamba share. Of the runs published here, only the 450 / 110 runs with the scheduler options have a real-acceptance gate on their exact tree and server command (without the simulated-acceptance variables): InferenceX lm-eval GSM8K chat 5-shot 0.9788 strict and flexible and a multi-needle test 50/50, at client concurrency 192.

## Reproduction

Compute the budget from MemTotal and the GPUs per node. Sample the whole server process tree's summed RSS every 5 s beside a real run and compare its peak with the budget, or run once with `memory.max` at the budget. Read the end-of-run host pool gauges and the host-sourced cached tokens. If both pools are full, move the Mamba/KV split in a matched pair at the same total and read which pool stays full and whether host hits rise; repeat at every total. The steps, metric names and a sampler excerpt are in the [primary evidence](content/README.md).

## Limitations

The throughput effects of the split moves, of the reductions from 450 to 170 or 140 GB, of the concurrency sweep and of the scheduler options at 140 GB are withheld. The split and option rows are ungated single candidate runs, the size reductions lost throughput, one c288 row was confounded by KFD queue evictions of the scheduler process (cause not established), and no real-acceptance gate covers 170 or 140 GB or the 150 GB Mamba share. The memory check is an RSS measure on one node, not an enforced cgroup cap. Only two Mamba shares were tried at 140 GB and two at 450 GB, so the best split is unknown. The counter files of the fork-head 140 / 34 control at c256 were not archived.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Observations](content/items/result/observations.json)
- [Source artifact 1](content/items/artifacts/001-server-tree-memory-170-42-c384.txt)
- [Source artifact 2](content/items/artifacts/002-server-tree-memory-140-34-c384.txt)
- [Source artifact 3](content/items/artifacts/003-pool-gauges-140-34-c256.txt)
- [Source artifact 4](content/items/artifacts/004-pool-gauges-140-70-c256.txt)
- [Source artifact 5](content/items/artifacts/005-pool-gauges-450-110-c384.txt)
- [Source artifact 6](content/items/artifacts/006-pool-gauges-450-150-c384.txt)
- [Source artifact 7](content/items/artifacts/007-host-only-checkpoint-code-read.txt)
- [Source artifact 8](content/items/artifacts/008-server-tree-sampler.txt)
