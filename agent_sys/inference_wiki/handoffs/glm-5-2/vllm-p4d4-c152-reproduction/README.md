# vLLM P4D4 C152 repeated deployment reproduction

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `engine:vllm` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:deployment` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

vLLM P4D4 C152 repeated deployment reproduction.

## Run and environment

One 8-GPU MI355X node, GLM-5.2-MXFP4, prefill TP1×PP4 and decode DP4, vLLM nightly de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3 plus the archived 12 upstream/fork diffs, Infera engine wrapper and router from a development checkout (provenance: Infera 0fcce3334ed4767d772bc518b542cdbf9dcff70c; rebuild: Infera main de8fd6d4cc12e3395961e68c7d57550bb1073fad plus the shipped delta), InferenceX client/eval d490919c. C152, draft 4, synthetic scored AL 3.33.

### Additional run details

`C1-full-11271954`, `a49-replay`, `C1-GEM-multiple-nodes`.

## Results

C1 four 3600 s scores: 70,672, 70,209, 70,647, 70,122 total tok/s/GPU (mean 70,412 over three nodes). Accuracy GSM8K .9682/.9719 and native AL 3.254 (source gate PASS). First arm 17/18,105 invalid inference records; replay reference 69,682 with 11 errors. Earlier best 71,061. C1 reproduced the level of the older stack.

[Structured evidence](content/items/result/summary.json).

### Additional checks

The additional C1 files cover the first 70,672 tok/s/GPU arm of the four-run set. The command, score, engine settings, native GSM8K and acceptance results share that same run identity.

## Reproduction

Rebuild the engine image on Infera main: in a checkout of de8fd6d4cc12e3395961e68c7d57550bb1073fad (PR #256), apply [infera-main-de8fd6d4c-c1-delta.diff](content/items/code/infera-main-de8fd6d4c-c1-delta.diff), copy [contributor-001-7-dp-lb-kv-weight.diff](content/items/code/patches/vllm/contributor-001-7-dp-lb-kv-weight.diff) into `deploy/docker/patches/vllm_glm52/` and build `deploy/docker/Dockerfile.vllm.glm52` with the C1 image tag ([command](content/items/command)). Main at that commit already has the vLLM nightly, the other 11 C1 patches, the Mooncake patches and the GEM allocator; the delta adds the `INFERA_VLLM_DP_ENGINE_LB` switch (the same `args.py` change as the [#250 switch diff](../glm-vllm-engine-dp-rank-selection/content/items/code/infera-250-dp-engine-lb.args.py.diff)), the router's 4 s upstream pool idle time and patch #7 in its C1 position. This is enough for a functional rebuild, not a byte-identical one, and was not built during publication; the delta's header lists the remaining differences. Main's router takes `--vllm-mooncake-serial` instead of the kit's `INFERA_VLLM_MOONCAKE_SERIAL=1`: append it to `ROUTER_ARGS`. The retained Dockerfile.nightly and build.sh.txt record the original build. Select C1 recipe variant, supply model/InferenceX checkouts and verified local driver/RDMA mapping. Run native eval at C152 then separately construct the C152 golden-acceptance score deployment for 3600 seconds using the original kit run.sh C1 OUT_DIR protocol. The retained site-independent variant, exact patch series and original launch/eval/score procedure excerpts identify all settings. Use independently authorized hardware and adapt the original site adapter; the original kit scripts are the `.txt` reference copies listed under Evidence (the Infera development checkout does not contain them).

### Additional replay inputs

Use the C1 engine settings and original C152 command. Check the full GSM8K and acceptance reports independently of the 3,600-second score. Compare the four repetitions in the serving record.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `ofile --url http://192.0.2.1:28300 --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_001} --concurrency 152 --benchmark-duration 3600 --tokenizer-trust-remote` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `:27201/metrics http://192.0.2.1:27301/metrics --output-artifact-dir ${WIKI_PATH_002} --public-dataset semianalysis_cc_traces_weka_062126` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `LD_PRELOAD=/opt/infera-gem/libhip_gem_alloc.so MC_CUSTOM_TOPO_JSON=${WIKI_PATH_003} VLLM_PP_LAYER_PARTITION=20,20,20,18 VLLM_KV_OFFLOAD_MAX_BATCH_DESCRI` | [005-engine-config.txt](content/items/artifacts/005-engine-config.txt) (line 2) |
| `WIKI_PATH_004` | `LD_PRELOAD=/opt/infera-gem/libhip_gem_alloc.so MC_CUSTOM_TOPO_JSON=${WIKI_PATH_004} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 VL` | [005-engine-config.txt](content/items/artifacts/005-engine-config.txt) (line 4) |

## Limitations

Reproduction deployment proof, not a controlled new speedup. Scored AL synthetic; native gate distinct. Scores and gate summaries are retained, raw four run JSONs are not present in this checkout. Site-specific scripts are source excerpts, not runnable without the documented adapter/dependencies. Later F-B0 routing variant is separate from C1.

### Additional scope limits

The client version and nodes varied across historical recipes. Treat C1 as a stack-level reproduction.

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
- [Source artifact 9](content/items/code/patches/vllm/contributor-001-12-61985-mtp-draft-fp8.diff)
- [Source artifact 10](content/items/code/patches/vllm/contributor-001-11-58710-rebased-de7cf7f8.diff)
- [Source artifact 11](content/items/code/patches/vllm/69540-cpu-lru-no-heap-compaction.diff)
- [Source artifact 12](content/items/code/patches/vllm/68845-coalesce-adjacent-hit-ranges.diff)
- [Source artifact 13](content/items/code/patches/vllm/69616-rocm-fused-shared-experts-once-per-token-dp.diff)
- [Source artifact 14](content/items/code/patches/vllm/contributor-001-13-aiter-agrs-full-graph.diff)
- [Source artifact 15](content/items/code/patches/vllm/contributor-001-7-dp-lb-kv-weight.diff)
- [Source artifact 16](content/items/code/patches/vllm/contributor-001-14-60909-with-kv-offload.diff)
- [Source artifact 17](content/items/code/patches/vllm/contributor-001-15-fp4-dispatch.diff)
- [Source artifact 18](content/items/code/patches/vllm/contributor-001-16-fp4-dispatch-pack.diff)
- [Source artifact 19](content/items/code/patches/vllm/contributor-001-17-triton-decode-topk.diff)
- [Source artifact 20](content/items/code/kit/env.sh.txt)
- [Source artifact 21](content/items/code/kit/run.sh.txt)
- [Source artifact 22](content/items/code/kit/engine-up.sh.txt)
- [Source artifact 23](content/items/code/kit/agentx.sh.txt)
- [Source artifact 24](content/items/code/kit/eval.sh.txt)
- [Source artifact 25](content/items/code/kit/down.sh.txt)
- [Source artifact 26](content/items/code/kit/tools-metrics_sampler.py.txt)
- [Source artifact 27](content/items/code/build.sh.txt)
- [Source artifact 28](content/items/result/source/patch-source-attribution.txt)

### Additional measurements and inputs

- [Recorded result and validation scope](content/result.json)
- [001-README.md](content/items/artifacts/001-README.md)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [004-agentx_conc152_conc152.json](content/items/artifacts/004-agentx_conc152_conc152.json)
- [005-engine-config.txt](content/items/artifacts/005-engine-config.txt)
- [006-al_gate_al_gate.json](content/items/artifacts/006-al_gate_al_gate.json)
- [007-results_2026-11-27T20-32-06.308192.json](content/items/artifacts/007-results_2026-11-27T20-32-06.308192.json)
- [C1.env](content/items/code/kit/variants/C1.env)
- [series-C1.txt](content/items/code/patches/series-C1.txt)
- [011-REVIEW.md](content/items/artifacts/011-REVIEW.md)
