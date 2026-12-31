# DeepSeek-V4.1 Flash vLLM c30 control rounds at C896 and C928: serving scores and decode FULL-graph coverage

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `bottleneck:runtime` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:sweep` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:all` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the two surviving c30 control rounds that the concurrency frontier and decode FULL-graph coverage records compare against, so that their published control figures can be checked against the run output: A/040 at C896 and A/020 at C928, formal AgentX rounds of the c30 stack on one cluster A node. This Handoff carries no rating of its own. The [serving concurrency bracket](../../../graph/routes/serving-concurrency-bracket.json) and [decode FULL-graph coverage](../../../graph/routes/decode-full-graph-coverage.json) relationships rate the comparisons; their candidate runs are listed in the [recovery inventory](../../../graph/missing-handoffs.json).

## Run and environment

DeepSeek-V4.1 Flash vLLM 1P1D on four MI355X GPUs of one cluster A node (node-001 in the retained summaries): prefill DP2 on GPUs 4,5 and decode DP2 on GPUs 6,7, fp8_e4m3 KV on both legs, KV transfer over Mooncake RDMA and a 762939 MiB UMBP host KV pool in HIP VMM host memory; KV tokens per rank 45,693,601 (prefill) and 63,094,487 (decode). Arm c30-dmnbt-np (P_GMU=0.95 D_GMU=0.95 D_PSI=2), GATE=0, PROFILE_AT=0 and formal AgentX scoring over a 3600 s window: A/020 at C928 started 2026-12-02 11:45 UTC as the node's second round, A/040 at C896 started 15:56 UTC as its fifth. The AgentX timing used simulated acceptance: decode ran on the golden acceptance from start-up, and the c30 arm uses draft length 4 with golden acceptance length 3.26.

Original run identities: `A/020 cr-A-020-c30-c928-1202T1145`, `A/040 cr-A-040-c30-c896-base-rerun-1202T1556`.

## Results

A/040 at C896 scored 686,536 total tok/s/GPU (output 5,116; 78342/88262 requests ok; TTFT p50/p90 2.35/10.56 s; server prefix-cache hit rate 0.982). A/020 at C928 scored 680,089 total tok/s/GPU (output 5,069; 78567/88841 requests ok; TTFT p50/p90 2.73/11.50 s; hit rate 0.981), 0.9% below A/040. Decode steps without a FULL graph descriptor were 22% on each decode rank at C896 (9160 of 42300 and 9150 of 42228) and 42% at C928 (16964 of 40302 and 16972 of 40274). Over its 3600 s window the A/020 step log records decode graph modes FULL 23338, NONE 16864 and '-' 100 on rank 0 (23302, 16864 and 108 on rank 1); its rank 0 decode-only steps fit 18.6 ms + 0.246 ms × requests (mean 269 requests and 84.8 ms per step), against 18.6 ms + 0.241 ms × requests (mean 259 requests and 80.9 ms per step) at C896.

Comparison: Same node, arm and settings, one run per point; only the concurrency differs (C896 in A/040, C928 in A/020). A/020 ran about four hours earlier as the node's second round and A/040 as its fifth, and A/020 recorded 245 KFD evictions of at least 500 ms (225.3 s in all) against 25 (27.3 s) in A/040. The source reads the two scores as a C896–C928 plateau of the c30 stack. In the source ledgers, A/040 and A/020 are the c30 points of the concurrency frontier record, and A/020 is the c30 control at C928 for the k10 bundle run A/110.

Validation: Both rounds passed the serving smoke (rc=0: one prefill and one decode worker behind the router, non-streaming and streaming answers, RDMA traffic for a 16k-token request, DP2 with fp8_e4m3 KV on both legs, UMBP wired to prefill) and finished AgentX with rc=0. With GATE=0 they skipped the native accuracy gate. The c30 arm's native gate ran separately as cr-001-c30-gate-1202T0839 on another cluster A node: GSM8K 196/200 (0.980), needles 32/32 at 16k, 64k and 128k, and the kv-aware check passed.

### Retained output and validation examples

- [001-summary.txt](content/items/artifacts/001-summary.txt): A/020 at C928, run summary.
- [002-steplog.txt](content/items/artifacts/002-steplog.txt): A/020 at C928, prefill and decode step-log analysis.
- [003-summary.txt](content/items/artifacts/003-summary.txt): A/040 at C896, run summary.

## Reproduction

Run the c30 arm on one node with four MI355X GPUs, prefill DP2 and decode DP2, and score AgentX at C896 and at C928 over a 3600 s window with the same simulated acceptance. Compare each summary's score, KFD eviction and decode analysis lines (lines 14 to 16) and the step log's per-rank decode graph modes. The c30 arm is retained as 013-c30-dmnbt-np.sh in the [shortest-prefill-first Handoff](../dsv41-spf-lookahead-b020/README.md), and the gate summary of the c30 arm as 008-cr-001-c30-gate-summary.txt in the [prefill shared-expert Handoff](../dsv41-prefill-shared-expert-aux/README.md). The parent arms that the c30 arm file loads and the rounds' engine commands, from which the deployment [launcher](../dsv41-original-pd-queue-sweep/content/items/code/launch_1p1d.sh) starts, are not in the Wiki, so the rounds cannot be rebuilt from the Wiki alone; the engine image that the source's environment file names, `infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2`, has a [rebuild recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md).

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace.

## Limitations

Each concurrency point is one run, and the two rounds differ in node history and KFD eviction time as well as in concurrency. Both rounds skipped the native accuracy gate. A/010, the node's first c30 round at C896, survives in the source but is not retained: the source found first rounds on a node slow and does not use them as baselines.

The raw run directories of the other runs in the concurrency frontier and decode FULL-graph coverage records are absent from the source tree: the k10 bundle runs A/100, A/110 and A/130, the k08 screen D/045 with its D-series rounds, and the k39 run F/060; the recovery inventory records them. Only the cited files of the two rounds are retained; their compare, KFD-eviction, slow-step, pack and UMBP-availability files and the A/040 step log stay in the source.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-summary.txt](content/items/artifacts/001-summary.txt)
- [002-steplog.txt](content/items/artifacts/002-steplog.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
