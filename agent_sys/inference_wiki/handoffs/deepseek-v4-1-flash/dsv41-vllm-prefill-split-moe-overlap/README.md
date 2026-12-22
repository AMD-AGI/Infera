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

The source controlled DP2 two-GPU 16k prefill-only benchmark measured +23.7/+24.2/+23.8% for this PR alone on the first prefill load, the repeated prefill load and the prefill load after a decode-heavy load; +9.6/+9.5/+9.6% on the production prefill settings. The intervening decode-heavy load measured −2.5% alone and −1.4% with the production settings. Source static HIP queue mode (`DEBUG_HIP_DYNAMIC_QUEUES=0` on both server pairs) was used to avoid remapping interference in this microbenchmark. Unit tests on the exact branch passed. Six non-first formal PD runs on three nodes measured 842,331–853,339 tok/s/GPU (mean 847,824) versus one fourth-node off run 822,207; TTFT p50 3.69–4.18 vs 7.21 s; GSM8K 0.960–0.985 vs 0.975 and needles passed. This independent PD support differs in node and is not an isolated same-node E2E pair.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use [vLLM #72394](https://github.com/vllm-project/vllm/pull/72394) and its pinned dependencies. On P set `VLLM_ROCM_MOE_SPLIT_AG_RS=1`, `VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3`, `VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096`, `VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1`. For the two-GPU microbenchmark, set `DEBUG_HIP_DYNAMIC_QUEUES=0` on both server pairs and run the prefill, repeated prefill, decode-heavy and post-decode prefill loads in the same servers, then measure actual prefill activity and timing on the serving path.

## Limitations

Mixed decode-heavy steps can regress. In one default dynamic-queue run the runtime moved the comm (collective) stream onto the experts' queue during the decode-heavy load, after which prefill was no faster than without the PR; in another default-queue run with the production prefill settings the two shared one queue from the start, and the split ran at 128k–133k tok/s versus 139k–143k without it on other nodes (a cross-node comparison whose split run was the first after node allocation, which the source says reads up to about 6% low). Static queues were useful for the controlled microbenchmark, but the source same-node PD static-queue experiment showed no supported benefit. Do not attribute the cross-node PD difference as a precise isolated effect.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pr72394.md](content/items/result/source-pr72394.md)
