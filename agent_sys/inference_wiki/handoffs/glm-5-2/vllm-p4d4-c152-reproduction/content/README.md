# vLLM P4D4 C152 repeated deployment reproduction

Recorded historical evidence; no additional experiments were run during publication.

## Result

C1 four 3600 s scores: 70,672, 70,209, 70,647, 70,122 total tok/s/GPU (mean 70,412 over three nodes). Accuracy GSM8K .9682/.9719 and native AL 3.254 (source gate PASS). First arm 17/18,105 invalid inference records; replay reference 69,682 with 11 errors. Earlier best 71,061. C1 reproduced the level of the older stack.

[Structured result](items/result/summary.json)

## Environment

One 8-GPU MI355X node, GLM-5.2-MXFP4, prefill TP1×PP4 and decode DP4, vLLM nightly de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3 plus the archived 12 upstream/fork diffs, Infera build reference 0fcce3334ed4767d772bc518b542cdbf9dcff70c, InferenceX client/eval d490919c. C152, draft 4, synthetic scored AL 3.33.

## Reproduce

Use the pinned Infera checkout 0fcce3334ed4767d772bc518b542cdbf9dcff70c as Docker build context, the retained Dockerfile.nightly, and patches directory as named patches build context; set VLLM_BASE_IMAGE to the pinned nightly and PATCH_SERIES=series-C1.txt. Select C1 recipe variant, supply model/InferenceX checkouts and verified local driver/RDMA mapping. Run native eval at C152 then separately construct the C152 golden-acceptance score deployment for 3600 seconds using the original kit run.sh C1 OUT_DIR protocol. The retained site-independent variant, exact patch series and original launch/eval/score procedure excerpts identify all settings. Use independently authorized hardware and adapt the original site adapter; the original scripts are available from the pinned public source.

## Limitations

Reproduction deployment proof, not a controlled new speedup. Scored AL synthetic; native gate distinct. Scores and gate summaries are retained, raw four run JSONs are not present in this checkout. Site-specific scripts are source excerpts, not runnable without the documented adapter/dependencies. Later F-B0 routing variant is separate from C1.

## Evidence

- [c1-summary.txt](items/result/source/c1-summary.txt)
- [c1-repeats.txt](items/result/source/c1-repeats.txt)
- [kit-reproduction.txt](items/result/source/kit-reproduction.txt)
- [C1.env](items/code/kit/variants/C1.env)
- [dense_fp8_qcfg.json](items/code/kit/numerics/dense_fp8_qcfg.json)
- [Dockerfile.nightly](items/code/Dockerfile.nightly)
- [series-C1.txt](items/code/patches/series-C1.txt)
- [61985-mxfp4-indexer-kcache-glm5.diff](items/code/patches/vllm/61985-mxfp4-indexer-kcache-glm5.diff)
- [contributor-001-12-61985-mtp-draft-fp8.diff](items/code/patches/vllm/contributor-001-12-61985-mtp-draft-fp8.diff)
- [contributor-001-11-58710-rebased-de7cf7f8.diff](items/code/patches/vllm/contributor-001-11-58710-rebased-de7cf7f8.diff)
- [69540-cpu-lru-no-heap-compaction.diff](items/code/patches/vllm/69540-cpu-lru-no-heap-compaction.diff)
- [68845-coalesce-adjacent-hit-ranges.diff](items/code/patches/vllm/68845-coalesce-adjacent-hit-ranges.diff)
- [69616-rocm-fused-shared-experts-once-per-token-dp.diff](items/code/patches/vllm/69616-rocm-fused-shared-experts-once-per-token-dp.diff)
- [contributor-001-13-aiter-agrs-full-graph.diff](items/code/patches/vllm/contributor-001-13-aiter-agrs-full-graph.diff)
- [contributor-001-7-dp-lb-kv-weight.diff](items/code/patches/vllm/contributor-001-7-dp-lb-kv-weight.diff)
- [contributor-001-14-60909-with-kv-offload.diff](items/code/patches/vllm/contributor-001-14-60909-with-kv-offload.diff)
- [contributor-001-15-fp4-dispatch.diff](items/code/patches/vllm/contributor-001-15-fp4-dispatch.diff)
- [contributor-001-16-fp4-dispatch-pack.diff](items/code/patches/vllm/contributor-001-16-fp4-dispatch-pack.diff)
- [contributor-001-17-triton-decode-topk.diff](items/code/patches/vllm/contributor-001-17-triton-decode-topk.diff)
- [env.sh.txt](items/code/kit/env.sh.txt)
- [run.sh.txt](items/code/kit/run.sh.txt)
- [engine-up.sh.txt](items/code/kit/engine-up.sh.txt)
- [agentx.sh.txt](items/code/kit/agentx.sh.txt)
- [eval.sh.txt](items/code/kit/eval.sh.txt)
- [down.sh.txt](items/code/kit/down.sh.txt)
- [tools-metrics_sampler.py.txt](items/code/kit/tools-metrics_sampler.py.txt)
- [build.sh.txt](items/code/build.sh.txt)
- [patch-source-attribution.txt](items/result/source/patch-source-attribution.txt)

[Source manifest](../SOURCE.json)
