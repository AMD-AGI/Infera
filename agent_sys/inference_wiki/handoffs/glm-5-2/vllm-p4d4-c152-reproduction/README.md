# vLLM P4D4 C152 repeated deployment reproduction

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `engine:vllm` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:deployment` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

vLLM P4D4 C152 repeated deployment reproduction.

## Run and environment

One 8-GPU MI355X node, GLM-5.2-MXFP4, prefill TP1×PP4 and decode DP4, vLLM nightly de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3 plus the archived 12 upstream/fork diffs, Infera build reference 0fcce3334ed4767d772bc518b542cdbf9dcff70c, InferenceX client/eval d490919c. C152, draft 4, synthetic scored AL 3.33.

## Results

C1 four 3600 s scores: 70,672, 70,209, 70,647, 70,122 total tok/s/GPU (mean 70,412 over three nodes). Accuracy GSM8K .9682/.9719 and native AL 3.254 (source gate PASS). First arm 17/18,105 invalid inference records; replay reference 69,682 with 11 errors. Earlier best 71,061. C1 reproduced the level of the older stack.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Use the pinned Infera checkout 0fcce3334ed4767d772bc518b542cdbf9dcff70c as Docker build context, the retained Dockerfile.nightly, and patches directory as named patches build context; set VLLM_BASE_IMAGE to the pinned nightly and PATCH_SERIES=series-C1.txt. Select C1 recipe variant, supply model/InferenceX checkouts and verified local driver/RDMA mapping. Run native eval at C152 then separately construct the C152 golden-acceptance score deployment for 3600 seconds using the original kit run.sh C1 OUT_DIR protocol. The retained site-independent variant, exact patch series and original launch/eval/score procedure excerpts identify all settings. Use independently authorized hardware and adapt the original site adapter; the original scripts are available from the pinned public source.

## Limitations

Reproduction deployment proof, not a controlled new speedup. Scored AL synthetic; native gate distinct. Scores and gate summaries are retained, raw four run JSONs are not present in this checkout. Site-specific scripts are source excerpts, not runnable without the documented adapter/dependencies. Later F-B0 routing variant is separate from C1.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/c1-summary.txt)
- [Source artifact 2](content/items/result/source/c1-repeats.txt)
- [Source artifact 3](content/items/result/source/kit-reproduction.txt)
- [Source artifact 4](content/items/code/kit/variants/C1.env)
- [Source artifact 5](content/items/code/kit/numerics/dense_fp8_qcfg.json)
- [Source artifact 6](content/items/code/Dockerfile.nightly)
- [Source artifact 7](content/items/code/patches/series-C1.txt)
- [Source artifact 8](content/items/code/patches/vllm/61985-mxfp4-indexer-kcache-glm5.diff)
- [Source artifact 9](content/items/code/patches/vllm/llying-001-12-61985-mtp-draft-fp8.diff)
- [Source artifact 10](content/items/code/patches/vllm/llying-001-11-58710-rebased-de7cf7f8.diff)
- [Source artifact 11](content/items/code/patches/vllm/69540-cpu-lru-no-heap-compaction.diff)
- [Source artifact 12](content/items/code/patches/vllm/68845-coalesce-adjacent-hit-ranges.diff)
- [Source artifact 13](content/items/code/patches/vllm/69616-rocm-fused-shared-experts-once-per-token-dp.diff)
- [Source artifact 14](content/items/code/patches/vllm/llying-001-13-aiter-agrs-full-graph.diff)
- [Source artifact 15](content/items/code/patches/vllm/llying-001-7-dp-lb-kv-weight.diff)
- [Source artifact 16](content/items/code/patches/vllm/llying-001-14-60909-with-kv-offload.diff)
- [Source artifact 17](content/items/code/patches/vllm/llying-001-15-fp4-dispatch.diff)
- [Source artifact 18](content/items/code/patches/vllm/llying-001-16-fp4-dispatch-pack.diff)
- [Source artifact 19](content/items/code/patches/vllm/llying-001-17-triton-decode-topk.diff)
- [Source artifact 20](content/items/code/kit/env.sh.txt)
- [Source artifact 21](content/items/code/kit/run.sh.txt)
- [Source artifact 22](content/items/code/kit/engine-up.sh.txt)
- [Source artifact 23](content/items/code/kit/agentx.sh.txt)
- [Source artifact 24](content/items/code/kit/eval.sh.txt)
- [Source artifact 25](content/items/code/kit/down.sh.txt)
- [Source artifact 26](content/items/code/kit/tools-metrics_sampler.py.txt)
- [Source artifact 27](content/items/code/build.sh.txt)
- [Source artifact 28](content/items/result/source/patch-source-attribution.txt)
