# DeepSeek-V4.1 Flash decode fp8 combine graph

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:communication` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main-kernel:moe` `main_propose:inprocess` `model:deepseek-v4-1-flash` `moe:routed` `quality:operator-validated` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

DSv4.1 decode naive DP AG/RS where FULL graph payload dominates and FP8 peer-contribution path applies. Latest code #72385 explicitly tests new inputs under replay and numerical bounds. E2E decode +0.3% and high-conc +1.2% within drift, so only graph-collective operator scope is admitted.

Original run identities: `a04-c6-c768`, `c30 gate`, `upstream #72385 commit938ddf9691, unit and events`.

## Results

Independent correct latest collective bench: BF16 reduce-scatter vs FP8 combine graph time at 64/512/1536 tokens/rank 34.2/119.1/336.2 ->22.1/78.5/189.5 us. At 64 rows eager instead 34.1->64.1 us, demonstrating graph dependence/crossover. Real CudaCommunicator, 2 MI355X hidden5120, 50 iterations, graph10 calls; back-to-back within2.4%. Source earlier D bundle reduced combined RCCL27.3->9.4ms/step, not a valid old E2E result or isolated combine effect.

Comparison: Latest commit938ddf9691 graph-replayed BF16 RS versus same-shape FP8 combine on real communicator. Earlier prototype c6/c30 and correct gate show D deployment use; prefill E2E positive separately represented by existing prefill route.

Validation: Latest source #72385 eight pytest pass (2/4 GPUs, uneven/empty sizes, default/batch-invariant fallback, graph replay with new inputs bit-identical to same eager computation). Relative sum error bound explicitly tested, 0.6–2.5% 2-rank cases. Correct c30 original prototype model gate .980 and all needles; latest PR includes model GSM8K. FP8 opt-in because numerics change.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- Latest standalone raw event table lives in retained source PR body; original console stream may be absent. No isolated positive DSv4.1 D E2E throughput established.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-fp8_combine_g.py](content/items/artifacts/001-fp8_combine_g.py)
- [002-fp8_combine_g_test.py](content/items/artifacts/002-fp8_combine_g_test.py)
- [003-fp8_combine_g_test.sh](content/items/artifacts/003-fp8_combine_g_test.sh)
- [004-cr-001-c30-gate-summary.txt](content/items/artifacts/004-cr-001-c30-gate-summary.txt)
- [005-unit-0741-pr72385-unit-pr.log.txt](content/items/artifacts/005-unit-0741-pr72385-unit-pr.log.txt)
- [006-72385-after-1215.md.excerpt.txt](content/items/artifacts/006-72385-after-1215.md.excerpt.txt)
- [007-bench_72385_combine.py](content/items/artifacts/007-bench_72385_combine.py)
- [008-pr_bench_72385.sh](content/items/artifacts/008-pr_bench_72385.sh)
