# GLM-5.2 SGLang-main FP4 indexer prefill logits row-stride alignment

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:dsa-indexer` `main-kernel:top-k` `main_propose:e2e` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Historical record of an FP4 prefill logits row-alignment change that keeps the logits and the top-k selection up to ties, measured in AgentX serving and in a one-GPU operator bench. The Wiki retains the prefill's and the decode's SGLang overlays, partly as public SGLang commits, and the operator bench; [glm-sglmain-host-pool-cgroup-correctness](../glm-sglmain-host-pool-cgroup-correctness/README.md) holds the deployment kit and the engine image recipe. The Infera wrapper overlay is not retained, so the serving runs cannot be rebuilt exactly.

## Run and environment

GLM-5.2 SGLang-main 22b626be16, MI355X P4D4 PP4/DPA4, AgentX C136 simulated acceptance, FP4 target indexer + FP8 draft, previously adopted fp4idx stack. Dec 7-8, 2026. The AgentX timing used simulated acceptance 2.99.

Original run identities: `B0bestixpggdf-fp4idx-c136`, `B0bestixpggdf-fp4idx-c136-rep`, `B0bestixpggdf-fp4idx-tk-c136`, `B0bestixpggdf-fp4idx-tk-c136-rep`, `B0bestixpggdf-fp4idx-tk-gate`, `B0bestixpggdf-fp4idx-tk-cold`, `fp4topk-bench`.

## Results

Same-node C136 two baseline scores 57,107/57,657 and aligned-row scores 59,336/59,166 (means 57,382 vs 59,251, +3.26%). Prefill new-token rate 20.7k→21.9k/s; queue 20.2→15.5. Independent one-GPU 8192-row probes on FP4, old vs aligned stride, top-k ms 3.2724→1.0949 (65,537 prefix), 10.9793→3.4505 (262,145), 27.9328→8.7535 (655,361), matching logits.

Comparison: Two fp4idx and two fp4idx-tk runs on same node; only alignment overlay differs. Operator test uses same FP4 numerical values/reference inputs; no comparison of absolute FP4 vs FP8 model quality.

Validation: Direct operator report `results/fp4topk-bench/summary.txt` rc 0: fix_logits_equal=True all four shapes; FP4 recall unchanged vs same FP4 baseline; row set agreement 0.9998–0.9999 (ties). Historical gate GSM8K 97.0%, real acceptance 3.62, long-prefix 48/48. FP4 baseline still had documented synthetic FP4-vs-FP8 recall deficit; this shape-preserving padding fix does not validate FP4 precision itself.

### Retained output and validation examples

The gate summary 027-summary.txt records the smoke result, the GSM8K return code and the real acceptance. Its GSM8K line stops inside lm-eval's task configuration, before the score, because the source's item_v2.sh keeps only the first 300 characters of that output (006-item_v2.sh, line 69). The GSM8K score of 97.0% is in the RUNLOG D51 excerpt [037-RUNLOG.md.excerpt.txt](content/items/artifacts/037-RUNLOG.md.excerpt.txt).

- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [009-engine-config.env](content/items/artifacts/009-engine-config.env)
- [010-runtime.env](content/items/artifacts/010-runtime.env)
- [011-kfd_evictions.txt](content/items/artifacts/011-kfd_evictions.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [016-kfd_evictions.txt](content/items/artifacts/016-kfd_evictions.txt)
- [017-summary.txt](content/items/artifacts/017-summary.txt)
- [019-engine-config.env](content/items/artifacts/019-engine-config.env)
- [020-runtime.env](content/items/artifacts/020-runtime.env)
- [021-kfd_evictions.txt](content/items/artifacts/021-kfd_evictions.txt)
- [022-summary.txt](content/items/artifacts/022-summary.txt)
- [025-runtime.env](content/items/artifacts/025-runtime.env)
- [026-kfd_evictions.txt](content/items/artifacts/026-kfd_evictions.txt)
- [027-summary.txt](content/items/artifacts/027-summary.txt)
- [028-engine-config.env](content/items/artifacts/028-engine-config.env)

## Reproduction

Both arms ran the B0bestixpggdf serving stack on SGLang 22b626be16 with the fp4idx layer ([001-B0bestixpggdf-fp4idx.env](content/items/artifacts/001-B0bestixpggdf-fp4idx.env)). The candidate changed only the mounted `fp4_index_hip.py` ([002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env)). The decode's patches-ix3 overlay is rebuilt below, and the deployment kit and the engine image as in [glm-sglmain-host-pool-cgroup-correctness](../glm-sglmain-host-pool-cgroup-correctness/README.md) (Reproduction). The Infera wrapper overlay is not retained ([result.json](content/result.json) `missing`), so the serving runs cannot be rebuilt exactly.

Rebuild the prefill overlay from SGLang `22b626be16` on sgl-project/sglang main. Paths are relative to `python/sglang/`. Check each SHA-256 before the next step.

| Step | File | Input | Expected SHA-256 |
| --- | --- | --- | --- |
| 0. Base | `kernels/ops/attention/dsa/fp4_index_hip.py` | SGLang 22b626be16 | `aba460f90bfdf8a61d204fb14a607581c824c70dc81491db08f84a6480bf8074` |
| 1. Patch | `kernels/ops/attention/dsa/fp4_index_hip.py` | [sglang-fp4idx-on-22b626be16.diff](content/items/code/patches-fp4idx/sglang-fp4idx-on-22b626be16.diff), applied with `git apply` at the repository root to its 9 files | `c1ca5a21ceddeaa8c711782324fe713f18c69e683141f23b2db2eb7b78d67180` |
| 1. Patch | `srt/layers/attention/dsa/dsa_indexer.py` | Same | `47e3f246bcf857c0f90d39bd01fc420d439bd5a0bab08cadc09dd75aa8dd7952` |
| 1. Patch | `srt/layers/attention/dsa/dsa_indexer_hip.py` | Same | `12820ff773db25fa417ce9cbfed6e976e3985477dbdbf8468ee4dba75205d1cb` |
| 1. Patch | `srt/mem_cache/index_key_cache_hip.py` | Same | `e7ac7215b63277f7b9a025aab5af923a10d0f89f88806901cbb96bcc28b2ccc4` |
| 1. Patch | `srt/mem_cache/kv_cache_configurator.py` | Same | `dd007be75aa04b03382ccc014573e0693daa6bb77eff61e46554d997b1e11e4d` |
| 1. Patch | `srt/mem_cache/memory_pool.py` | Same | `9c6567211f593696c61229471e5846157693e63fb393e09fed0cd7bab43143ef` |
| 1. Patch | `srt/mem_cache/static_kv_storage.py` | Same | `8bd14f90405742a36ffa26cd76ef7fd2a7530f8de54dcebb71c29cb8efbfb241` |
| 1. Patch | `srt/model_executor/pool_configurator.py` | Same | `ea9521e909f4449972576bd464ba9020e690b06c0846ba35dcca48595e36ca53` |
| 1. Patch | `srt/speculative/base_spec_worker.py` | Same | `32bdf288bf2065c5f6d64dbbc2e74f3f87f9e6047bfb02517a963f723cb8c133` |
| 2. Baseline arm | `kernels/ops/attention/dsa/fp4_index_hip.py` | [The baseline arm's file](content/items/code/patches-fp4idx/kernels/ops/attention/dsa/fp4_index_hip.py), equal to the step-1 file with 003-sglang-fp4idx-tk-on-fp4idx.diff reverse-applied | `a026cfecd501f16b24afdd8a76da0c4422c16cd0c829cd6933832b0e22cd0355` |
| 3. Candidate arm | `kernels/ops/attention/dsa/fp4_index_hip.py` | [003-sglang-fp4idx-tk-on-fp4idx.diff](content/items/artifacts/003-sglang-fp4idx-tk-on-fp4idx.diff) applied to the step-2 file | `c1ca5a21ceddeaa8c711782324fe713f18c69e683141f23b2db2eb7b78d67180` |
| 4. Patch | `srt/environ.py` | [sglang-47897-47872-52629-on-22b626be16.diff](content/items/code/patches-ix2/sglang-47897-47872-52629-on-22b626be16.diff) applied to 22b626be16; the prefill mounted only this file of it | `9b69d7e6ab587abbbf337150c813d6594fd79939fb5328c2ef79469afb5e5447` |
| 5. Patch | `srt/layers/quantization/quark/quark.py` | The 001 diff of the [target dense online FP8](../glm-sglmain-target-dense-online-fp8/README.md) Handoff, applied with `patch <file>` | `034de109321f3e609a02212c79841599cf721dcbd2aed5ad910a8357e7762537` |

The source's fp4idx diff already contains the row-stride change, which its README lists among the fp4idx changes, so step 1 already gives the candidate's `fp4_index_hip.py`, and the 003 diff then fails as already applied. Applied to the unmodified 22b626be16 file, the 003 diff gives a different file (`69a17780176655b247d83c57c056835cebe62c14da42d9afaf8be10fcbf27960`) that keeps the upstream `check_pool`, which refuses the measured DCP1 layout. On gfx950, the fp4idx `dsa_indexer_hip.py` calls `_prefill_mqa_logits_fn` in `init_indexer_hip` for every indexer, and that function reads `SGLANG_USE_GLUON_DSA_PREFILL_LOGITS`. SGLang 22b626be16's `environ.py` does not define it; only the step-4 `environ.py` does, so the engine and the operator bench need step 4. Each arm's prefill mounted the files of steps 1, 4 and 5, with `fp4_index_hip.py` from step 2 or step 3, and set the env and arguments of [009-engine-config.env](content/items/artifacts/009-engine-config.env) and 001.

The decode mounted 13 files of the source's patches-ix3 overlay, SGLang 22b626be16 with sgl-project/sglang PRs #47897, #47872 and #52629 and a port of #48302, together with the step-1 files (`fp4_index_hip.py` from step 2 or step 3, as on the prefill) and the step-5 `quark.py`. Rebuild the 13 files from 22b626be16 in this order; paths are relative to `python/sglang/`.

| Decode step | File | Input | Expected SHA-256 |
| --- | --- | --- | --- |
| D1 | `kernels/ops/attention/dsa/paged_mqa_logits.py` | The step-4 patches-ix2 diff | `5104923ebb6df413190c4e193ba506c8790f192d3023a7f1888bf002493761fa` |
| D1 | `srt/layers/attention/dsa/dsa_topk_backend.py` | Same | `6e60be3f88e2bc586e70a792d198aded97be618417dc33225c753e62a731bae8` |
| D1 | `srt/environ.py` | Same; the step-4 file | `9b69d7e6ab587abbbf337150c813d6594fd79939fb5328c2ef79469afb5e5447` |
| D2 | `srt/batch_overlap/two_batch_overlap.py` | sgl-project/sglang PR #48302 at `57059edfce10e2a10974e181c5b75e5d63bdf5a1`: `git diff b500bea1b0e86eb1a3fd177ea70884bcd81bdb58 57059edfce10e2a10974e181c5b75e5d63bdf5a1` limited to the seven D2 files, applied with `git apply` | `1eaf6c0bee7db837acf272723841a7644734cd8332e71708d76c0ac078f8119f` |
| D2 | `srt/distributed/device_communicators/custom_all_reduce.py` | Same | `20080385adfae6e1cac2beb641d7d69490998595375de69308a41b0d460afa6e` |
| D2 | `srt/layers/attention/graph_variants.py` | Same | `21c57e0e54e7bd34039576e7be6860727a8c3090e66d11303d566297c59146a1` |
| D2 | `srt/managers/schedule_batch.py` | Same | `60c495a68744c5da7d8f79aaecffc7868c3ea092a0a360327516bf5cb2babd17` |
| D2 | `srt/model_executor/forward_batch_info.py` | Same | `ffe8795f46bd546076cc0e409ed9ca010747ccd94d447e5bb6595f4e7eec7554` |
| D2 | `srt/model_executor/runner/decode_cuda_graph_runner.py` | Same | `c34ad319f88f4abc586eb7474e509a0d7ceed9d5d3711f6f80ccd103e4d7d809` |
| D2 | `srt/speculative/eagle_draft_cuda_graph_runner.py` | Same | `1758f4e41c41bd218db95dd0285144accba50c95d234bf207b82e80f5b40804d` |
| D3 | `srt/managers/scheduler_components/dp_attn.py` | [sglang-48302-dp_attn-on-22b626be16.diff](content/items/code/patches-ix3/sglang-48302-dp_attn-on-22b626be16.diff), the source's port of #48302 to this file, on which the PR's hunks do not apply | `a84abfdd818777bd1a23ba6ebb0816f825cf6c944f11029b34654e8533c9d405` |
| D4 | `kernels/ops/attention/dsa/gluon_paged_mqa_logits.py` | New file of PR #47897 at its head `8e3c60eb322b7733b3599a04a0019fbaf928ee13` | `bcde6639e8a03decc7ef2471dc4c9d65409fb8ca6a6c3f061776e46083c1b007` |
| D5 | `kernels/ops/attention/dsa/triton_topk_transform.py` | New file of PR #47872 at `4c7f9e7aeb6ea2ec8cc52980970e2182489536dc`, a commit of the PR whose merged version differs | `98bee349d03d8fcf4896716f41a703120c01ec9dcbdf0fe108e8d25cc474663c` |

The step-4 diff also changes `srt/layers/attention/dsa/dsa_indexer_hip.py`; the decode mounted the step-1 copy instead.

Run the operator bench on one gfx950 GPU with the candidate prefill overlay, as [005-bench_fp4_prefill_topk.sh](content/items/artifacts/005-bench_fp4_prefill_topk.sh) does. It mounts [004-bench_fp4_prefill_topk.py](content/items/artifacts/004-bench_fp4_prefill_topk.py) next to its helper [036-bench_fp4idx.py](content/items/artifacts/036-bench_fp4idx.py) under the helper's original name, `bench_fp4idx.py`. Recount logits equality at all four tested shapes and check top-k tie differences. Compare the two repeated C136 scores per arm.

The cold-prefix gate (030-summary.txt) ran [glm-sglmain-compact-kv-c136/024-cold.sh](../glm-sglmain-compact-kv-c136/content/items/artifacts/024-cold.sh), which calls [glm-sglmain-compact-kv-c136/025-cold_prefix.py](../glm-sglmain-compact-kv-c136/content/items/artifacts/025-cold_prefix.py), from 006-item_v2.sh (kind `cold`): a sequential pass and then a four-way pass, each sending 3 lengths x 8 needles (about 16k, 66k and 130k tokens) through the router, 24/24 per pass. The other kit files that 006-item_v2.sh calls (kit/env.sh and engine/common.sh, up.sh, worker.sh, down.sh, smoke.sh, smoke.py, eval.sh, agentx/agentx.sh and agentx/summarize.py), its helper scripts and its site settings are rebuilt from Infera main as [glm-sglmain-host-pool-cgroup-correctness](../glm-sglmain-host-pool-cgroup-correctness/README.md) describes (Reproduction, Deployment kit).

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-B0bestixpggdf-fp4idx.env](content/items/artifacts/001-B0bestixpggdf-fp4idx.env)
- [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env)
- [003-sglang-fp4idx-tk-on-fp4idx.diff](content/items/artifacts/003-sglang-fp4idx-tk-on-fp4idx.diff)
- [004-bench_fp4_prefill_topk.py](content/items/artifacts/004-bench_fp4_prefill_topk.py)
- [005-bench_fp4_prefill_topk.sh](content/items/artifacts/005-bench_fp4_prefill_topk.sh)
- [036-bench_fp4idx.py](content/items/artifacts/036-bench_fp4idx.py)
- [patches-fp4idx/sglang-fp4idx-on-22b626be16.diff](content/items/code/patches-fp4idx/sglang-fp4idx-on-22b626be16.diff)
- [patches-fp4idx/kernels/ops/attention/dsa/fp4_index_hip.py](content/items/code/patches-fp4idx/kernels/ops/attention/dsa/fp4_index_hip.py)
- [patches-ix2/sglang-47897-47872-52629-on-22b626be16.diff](content/items/code/patches-ix2/sglang-47897-47872-52629-on-22b626be16.diff)
- [patches-ix3/sglang-48302-dp_attn-on-22b626be16.diff](content/items/code/patches-ix3/sglang-48302-dp_attn-on-22b626be16.diff)
- [006-item_v2.sh](content/items/artifacts/006-item_v2.sh)
- [009-engine-config.env](content/items/artifacts/009-engine-config.env)
- [010-runtime.env](content/items/artifacts/010-runtime.env)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [019-engine-config.env](content/items/artifacts/019-engine-config.env)
- [020-runtime.env](content/items/artifacts/020-runtime.env)
- [025-runtime.env](content/items/artifacts/025-runtime.env)
- [028-engine-config.env](content/items/artifacts/028-engine-config.env)
- [glm-sglmain-compact-kv-c136/024-cold.sh](../glm-sglmain-compact-kv-c136/content/items/artifacts/024-cold.sh)
- [glm-sglmain-compact-kv-c136/025-cold_prefix.py](../glm-sglmain-compact-kv-c136/content/items/artifacts/025-cold_prefix.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-B0bestixpggdf-fp4idx.env](content/items/artifacts/001-B0bestixpggdf-fp4idx.env) (line 7) |
| `WIKI_PATH_002` | `_F=${WIKI_PATH_002}` | [001-B0bestixpggdf-fp4idx.env](content/items/artifacts/001-B0bestixpggdf-fp4idx.env) (line 8) |
| `WIKI_PATH_003` | `source ${WIKI_PATH_003}` | [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env) (line 4) |
| `WIKI_PATH_004` | `_O=${WIKI_PATH_004}` | [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env) (line 5) |
| `WIKI_PATH_005` | `_N=${WIKI_PATH_005}` | [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env) (line 6) |
| `WIKI_PATH_006` | `W=${WIKI_PATH_006}` | [005-bench_fp4_prefill_topk.sh](content/items/artifacts/005-bench_fp4_prefill_topk.sh) (line 6) |
| `WIKI_PATH_010` | `MODEL=${WIKI_PATH_010}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 4) |
| `WIKI_PATH_011` | `WORK_DIR=${WIKI_PATH_011}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 7) |
| `WIKI_PATH_012` | `PREFILL_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_012} SGLANG_USE_GLUON_DSA_PREFILL_LOGITS=1\ SGLANG_GLM_DENSE_FP8=1` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 32) |
| `WIKI_PATH_013` | `DECODE_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_013} SGLANG_DSA_TOPK_TRITON=1\ SGLANG_USE_ROCM700A=0\ SGLANG_HIP_DP_FUSED` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 33) |
| `WIKI_PATH_014` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 34) |
| `WIKI_PATH_015` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 34) |
| `WIKI_PATH_016` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_014} ${WIKI_PATH_015} ${WIKI_PATH_016}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 34) |
| `WIKI_PATH_017` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_018` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_019` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_020` | `FILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_021` | `${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_022` | `${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_023` | `${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_024` | `${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_025` | `${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_026` | `${WIKI_PATH_022} ${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_027` | `${WIKI_PATH_023} ${WIKI_PATH_024} ${WIKI_PATH_025} ${WIKI_PATH_026} ${WIKI_PATH_027}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 35) |
| `WIKI_PATH_028` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_029` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_030` | `DECODE_MOUNT_EXTRA=${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_031` | `CODE_MOUNT_EXTRA=${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_032` | `${WIKI_PATH_028} ${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_033` | `${WIKI_PATH_029} ${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_034` | `${WIKI_PATH_030} ${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_035` | `${WIKI_PATH_031} ${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_036` | `${WIKI_PATH_032} ${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_037` | `${WIKI_PATH_033} ${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_018}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_038` | `${WIKI_PATH_034} ${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_018} ${WIKI_PATH_019}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_039` | `${WIKI_PATH_035} ${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_040` | `${WIKI_PATH_036} ${WIKI_PATH_037} ${WIKI_PATH_038} ${WIKI_PATH_039} ${WIKI_PATH_040} ${WIKI_PATH_018} ${WIKI_PATH_019} ${WIKI_PATH_020} ${WIKI_PATH_021}` | [009-engine-config.env](content/items/artifacts/009-engine-config.env) (line 36) |
| `WIKI_PATH_041` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_041}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 1) |
| `WIKI_PATH_042` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_042}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 44) |
| `WIKI_PATH_043` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_043}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 45) |
| `WIKI_PATH_044` | `AIPERF_DATASET_MMAP_CACHE_DIR=${WIKI_PATH_044}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 46) |
| `WIKI_PATH_045` | `MPLCONFIGDIR=${WIKI_PATH_045}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 47) |
| `WIKI_PATH_046` | `HF_HOME=${WIKI_PATH_046}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 48) |
| `WIKI_PATH_047` | `UV_PYTHON_INSTALL_DIR=${WIKI_PATH_047}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 49) |
| `WIKI_PATH_049` | `XDG_CACHE_HOME=${WIKI_PATH_049}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 51) |
| `WIKI_PATH_050` | `XDG_CONFIG_HOME=${WIKI_PATH_050}` | [010-runtime.env](content/items/artifacts/010-runtime.env) (line 52) |
| `WIKI_PATH_051` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_051}` | [015-runtime.env](content/items/artifacts/015-runtime.env) (line 44) |
| `WIKI_PATH_053` | `PREFILL_MOUNT_EXTRA=${WIKI_PATH_017} ${WIKI_PATH_018} ${WIKI_PATH_053} ${WIKI_PATH_020} ${WIKI_PATH_021} ${WIKI_PATH_022} ${WIKI_PATH_023}` | [019-engine-config.env](content/items/artifacts/019-engine-config.env) (line 35) |
| `WIKI_PATH_054` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_054}` | [020-runtime.env](content/items/artifacts/020-runtime.env) (line 44) |
| `WIKI_PATH_056` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_056}` | [025-runtime.env](content/items/artifacts/025-runtime.env) (line 44) |
| `WIKI_PATH_058` | `python3 ${WIKI_PATH_058}` | [patches-fp4idx/README.md](content/items/code/patches-fp4idx/README.md) (line 119) |

## Limitations

A high selection overlap is compatible with ties. The retained FP4 comparison cannot establish equivalence to a different quantization format.

Full per-request AgentX and underlying steady-state traces not committed; score, recorded engine configuration, launch script, gate and operator output retained. The SGLang overlay files that the configuration mounts are retained or rebuilt from public SGLang commits (Reproduction); the Infera wrapper overlay is not. Historical projection can verify measured intervention scope, not full independent scoring replay.

The Infera wrapper overlay is not retained, so the serving runs cannot be rebuilt exactly; [result.json](content/result.json) `missing` gives its source locator. The container image is not published; [glm-sglmain-host-pool-cgroup-correctness](../glm-sglmain-host-pool-cgroup-correctness/README.md) gives its recipe.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-B0bestixpggdf-fp4idx.env](content/items/artifacts/001-B0bestixpggdf-fp4idx.env)
- [002-B0bestixpggdf-fp4idx-tk.env](content/items/artifacts/002-B0bestixpggdf-fp4idx-tk.env)
- [003-sglang-fp4idx-tk-on-fp4idx.diff](content/items/artifacts/003-sglang-fp4idx-tk-on-fp4idx.diff)
- [004-bench_fp4_prefill_topk.py](content/items/artifacts/004-bench_fp4_prefill_topk.py)
- [005-bench_fp4_prefill_topk.sh](content/items/artifacts/005-bench_fp4_prefill_topk.sh)
- [036-bench_fp4idx.py](content/items/artifacts/036-bench_fp4idx.py)
- [Attribution and license notice](content/items/code/NOTICE.md)
- [patches-fp4idx/README.md](content/items/code/patches-fp4idx/README.md), the original note of the fp4idx layer
- [patches-fp4idx/sglang-fp4idx-on-22b626be16.diff](content/items/code/patches-fp4idx/sglang-fp4idx-on-22b626be16.diff)
- [patches-fp4idx/kernels/ops/attention/dsa/fp4_index_hip.py](content/items/code/patches-fp4idx/kernels/ops/attention/dsa/fp4_index_hip.py), the baseline arm's file
- [patches-ix2/sglang-47897-47872-52629-on-22b626be16.diff](content/items/code/patches-ix2/sglang-47897-47872-52629-on-22b626be16.diff)
- [patches-ix3/sglang-48302-dp_attn-on-22b626be16.diff](content/items/code/patches-ix3/sglang-48302-dp_attn-on-22b626be16.diff), the decode's port of PR #48302 to dp_attn.py
- [006-item_v2.sh](content/items/artifacts/006-item_v2.sh)
- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [009-engine-config.env](content/items/artifacts/009-engine-config.env)
- [010-runtime.env](content/items/artifacts/010-runtime.env)
- [011-kfd_evictions.txt](content/items/artifacts/011-kfd_evictions.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [015-runtime.env](content/items/artifacts/015-runtime.env)
- [016-kfd_evictions.txt](content/items/artifacts/016-kfd_evictions.txt)
- [017-summary.txt](content/items/artifacts/017-summary.txt)
- [019-engine-config.env](content/items/artifacts/019-engine-config.env)
- [020-runtime.env](content/items/artifacts/020-runtime.env)
- [021-kfd_evictions.txt](content/items/artifacts/021-kfd_evictions.txt)
- [022-summary.txt](content/items/artifacts/022-summary.txt)
- [025-runtime.env](content/items/artifacts/025-runtime.env)
- [026-kfd_evictions.txt](content/items/artifacts/026-kfd_evictions.txt)
- [027-summary.txt](content/items/artifacts/027-summary.txt)
- [028-engine-config.env](content/items/artifacts/028-engine-config.env)
- [030-summary.txt](content/items/artifacts/030-summary.txt)
- [033-summary.txt](content/items/artifacts/033-summary.txt)
- [glm-sglmain-compact-kv-c136/024-cold.sh](../glm-sglmain-compact-kv-c136/content/items/artifacts/024-cold.sh)
- [glm-sglmain-compact-kv-c136/025-cold_prefix.py](../glm-sglmain-compact-kv-c136/content/items/artifacts/025-cold_prefix.py)
- [037-RUNLOG.md.excerpt.txt](content/items/artifacts/037-RUNLOG.md.excerpt.txt) (RUNLOG D51 gate clause)
