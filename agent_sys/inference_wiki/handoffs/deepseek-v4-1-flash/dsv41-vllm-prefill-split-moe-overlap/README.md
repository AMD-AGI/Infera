# DeepSeek-V4.1 vLLM prefill split AG/RS expert overlap

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:p` `bottleneck:communication` `method:overlap` `main-kernel:moe`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Enable the checked split prefill expert computation/communication path and compare targeted prefill timings.

## Run and environment

vLLM #72394 layered on #70331, source MI355X DP2 TP1 aggregate prefill microbench; 16k input, one output, concurrency 32. Production PD evidence 1P1D, DP2 per leg, C1152, synthetic scored acceptance plus independent accuracy gates.

[Recorded environment](content/items/env/environment.md).

## Results

The source controlled DP2 two-GPU 16k prefill-only benchmark measured +23.7/+24.2/+23.8% for this PR alone after prior decode; +9.6/+9.5/+9.6% on the production prefill settings. Source static HIP queue mode was used to avoid remapping interference in this microbenchmark. Unit tests on the exact branch passed. Six non-first formal PD runs on three nodes measured 842,331–853,339 tok/s/GPU (mean 847,824) versus one fourth-node off run 822,207; TTFT p50 3.69–4.18 vs 7.21 s; GSM8K 0.960–0.985 vs 0.975 and needles passed. This independent PD support differs in node and is not an isolated same-node E2E pair.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use [vLLM #72394](https://github.com/vllm-project/vllm/pull/72394) and its pinned dependencies. On P set `VLLM_ROCM_MOE_SPLIT_AG_RS=1`, `VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3`, `VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096`, `VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1`. Compare the prefill-only step after prior decode using matched queue configuration, then measure actual prefill activity and timing on the serving path.

## Limitations

Mixed decode-heavy steps can regress. Dynamic queues can map the auxiliary stream onto the compute pipe after decode; static queues were useful for the controlled microbenchmark, but the source same-node PD static-queue experiment showed no supported benefit. Do not attribute the cross-node PD difference as a precise isolated effect.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pr72394.md](content/items/result/source-pr72394.md)
