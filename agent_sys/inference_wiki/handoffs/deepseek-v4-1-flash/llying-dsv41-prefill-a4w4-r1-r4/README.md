# DeepSeek-V4.1 Flash prefill a4w4 r1 r4

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:routed-moe` `main_propose:e2e` `method:precision` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

DSv4.1 Flash, vLLM, MI355X. Preserve the original workload, graph/MTP mode, stage and measurement boundary.

Original run identities: `R1 pd1p1d-c768-r1-capacity-1123T2103`, `R4 pd1p1d-c768-r4-a4w4p-1123T2327`, `R5`, `R21`.

## Results

R4 matched 128k needle prefill step median 324 ms versus R1 361 ms (−10.2%).

Comparison: R1 and R4 matched component needle load.

Validation: Both R1/R4 raw GSM8K files 193/200, needle 16k/64k/128k each 32/32; kv-aware 8/8 in source report. R4 AgentX warmup deadlocked, so component-only R4 Handoff; later R21 source-qualified serving scope.

### Retained output and validation examples

- [003-gsm8k.jsonl](content/items/artifacts/003-gsm8k.jsonl)
- [004-needle128k.jsonl](content/items/artifacts/004-needle128k.jsonl)
- [005-needle16k.jsonl](content/items/artifacts/005-needle16k.jsonl)
- [006-needle64k.jsonl](content/items/artifacts/006-needle64k.jsonl)
- [013-compare.txt](content/items/artifacts/013-compare.txt)
- [014-steplog.txt](content/items/artifacts/014-steplog.txt)
- [021-gsm8k.jsonl](content/items/artifacts/021-gsm8k.jsonl)
- [022-needle128k.jsonl](content/items/artifacts/022-needle128k.jsonl)
- [023-needle16k.jsonl](content/items/artifacts/023-needle16k.jsonl)
- [024-needle64k.jsonl](content/items/artifacts/024-needle64k.jsonl)
- [029-compare.txt](content/items/artifacts/029-compare.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-r1-capacity.sh](content/items/artifacts/001-r1-capacity.sh)
- [002-r4-a4w4p.sh](content/items/artifacts/002-r4-a4w4p.sh)
- [012-arm.sh](content/items/artifacts/012-arm.sh)
- [015-arm.sh](content/items/artifacts/015-arm.sh)
- [016-decode.cmd](content/items/artifacts/016-decode.cmd)
- [018-prefill.cmd](content/items/artifacts/018-prefill.cmd)
- [028-arm.sh](content/items/artifacts/028-arm.sh)
- [030-arm.sh](content/items/artifacts/030-arm.sh)
- [031-decode.cmd](content/items/artifacts/031-decode.cmd)
- [033-prefill.cmd](content/items/artifacts/033-prefill.cmd)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [002-r4-a4w4p.sh](content/items/artifacts/002-r4-a4w4p.sh) (line 5) |
| `WIKI_PATH_002` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_002}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_003})` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 15) |
| `WIKI_PATH_003` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_002}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_003})` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 15) |
| `WIKI_PATH_004` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_004}","torch_profiler_with_stack":false}')` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 16) |
| `WIKI_PATH_005` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_005}","torch_profiler_with_stack":false}')` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 17) |
| `WIKI_PATH_006` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_006} INFERA_VLLM_DP_ENGINE_LB=1 VPD_STEPLOG_DIR=${WIKI_PATH_003} python3 -m` | [016-decode.cmd](content/items/artifacts/016-decode.cmd) (line 2) |
| `WIKI_PATH_007` | `nable-kv-events --kv-events off --host 0.0.0.0 --port 31301 --model ${WIKI_PATH_007} --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --language-model-o` | [016-decode.cmd](content/items/artifacts/016-decode.cmd) (line 2) |
| `WIKI_PATH_008` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_008}"\,\"torch_profiler_with_stack\":false\}` | [016-decode.cmd](content/items/artifacts/016-decode.cmd) (line 2) |
| `WIKI_PATH_014` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_014} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VP` | [018-prefill.cmd](content/items/artifacts/018-prefill.cmd) (line 2) |
| `WIKI_PATH_015` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_015}"\,\"torch_profiler_with_stack\":false\}` | [018-prefill.cmd](content/items/artifacts/018-prefill.cmd) (line 2) |
| `WIKI_PATH_017` | `# arm ${WIKI_PATH_017}` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 1) |
| `WIKI_PATH_018` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_018}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_019})` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 10) |
| `WIKI_PATH_019` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_018}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_019})` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 10) |
| `WIKI_PATH_020` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_020}","torch_profiler_with_stack":false}')` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 11) |
| `WIKI_PATH_021` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_021}","torch_profiler_with_stack":false}')` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 12) |
| `WIKI_PATH_022` | `File "${WIKI_PATH_022}", line 107, in &lt;module&gt;` | [029-compare.txt](content/items/artifacts/029-compare.txt) (line 2) |
| `WIKI_PATH_023` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_023} INFERA_VLLM_DP_ENGINE_LB=1 VPD_STEPLOG_DIR=${WIKI_PATH_019} python3 -m` | [031-decode.cmd](content/items/artifacts/031-decode.cmd) (line 2) |
| `WIKI_PATH_024` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_024}"\,\"torch_profiler_with_stack\":false\}` | [031-decode.cmd](content/items/artifacts/031-decode.cmd) (line 2) |
| `WIKI_PATH_026` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_026} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock VL` | [033-prefill.cmd](content/items/artifacts/033-prefill.cmd) (line 2) |
| `WIKI_PATH_027` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_027}"\,\"torch_profiler_with_stack\":false\}` | [033-prefill.cmd](content/items/artifacts/033-prefill.cmd) (line 2) |

## Limitations

R1/R4 completed component operation, not the failed R4 serving score; missing R21 report detail remains explicit.

- Raw R21 removal test/control absent; R4/R1 raw gate and command evidence survive, R4 does not have a valid complete AgentX score.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-r1-capacity.sh](content/items/artifacts/001-r1-capacity.sh)
- [002-r4-a4w4p.sh](content/items/artifacts/002-r4-a4w4p.sh)
- [003-gsm8k.jsonl](content/items/artifacts/003-gsm8k.jsonl)
- [004-needle128k.jsonl](content/items/artifacts/004-needle128k.jsonl)
- [005-needle16k.jsonl](content/items/artifacts/005-needle16k.jsonl)
- [006-needle64k.jsonl](content/items/artifacts/006-needle64k.jsonl)
- [012-arm.sh](content/items/artifacts/012-arm.sh)
- [013-compare.txt](content/items/artifacts/013-compare.txt)
- [014-steplog.txt](content/items/artifacts/014-steplog.txt)
- [015-arm.sh](content/items/artifacts/015-arm.sh)
- [016-decode.cmd](content/items/artifacts/016-decode.cmd)
- [017-decode.log.gz](content/items/artifacts/017-decode.log.gz)
- [018-prefill.cmd](content/items/artifacts/018-prefill.cmd)
- [019-prefill.log.gz](content/items/artifacts/019-prefill.log.gz)
- [020-smoke-golden.json](content/items/artifacts/020-smoke-golden.json)
- [021-gsm8k.jsonl](content/items/artifacts/021-gsm8k.jsonl)
- [022-needle128k.jsonl](content/items/artifacts/022-needle128k.jsonl)
- [023-needle16k.jsonl](content/items/artifacts/023-needle16k.jsonl)
- [024-needle64k.jsonl](content/items/artifacts/024-needle64k.jsonl)
- [028-arm.sh](content/items/artifacts/028-arm.sh)
- [029-compare.txt](content/items/artifacts/029-compare.txt)
- [030-arm.sh](content/items/artifacts/030-arm.sh)
- [031-decode.cmd](content/items/artifacts/031-decode.cmd)
- [032-decode.log.gz](content/items/artifacts/032-decode.log.gz)
- [033-prefill.cmd](content/items/artifacts/033-prefill.cmd)
- [034-prefill.log.gz](content/items/artifacts/034-prefill.log.gz)
- [035-smoke-golden.json](content/items/artifacts/035-smoke-golden.json)
