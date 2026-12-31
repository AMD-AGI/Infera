# DeepSeek-V4.1 Flash vLLM prefill A4W4 step time at a matched 128k needle load

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `engine:vllm` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:routed-moe` `main_propose:e2e` `method:precision` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure prefill A4W4 at a matched long-needle load.

## Run and environment

DeepSeek-V4.1 Flash vLLM on MI355X. R1 and R4 used the 128k-context needle probe to measure prefill component time.

Original run identities: `R1 pd1p1d-c768-r1-capacity-1123T2103`, `R4 pd1p1d-c768-r4-a4w4p-1123T2327`, `R5`, `R21`.

## Results

At the same 128k needle load, the R4 prefill full-step median was 324 ms versus 361 ms for R1 (−10.2%). R1 and R4 ran on two different nodes, one run each; the same-node R21 removal test points the same way (P full step 351 ms with A4W4, 387 ms without).

Comparison: R1 and R4 at the same 128k needle load on two different nodes, one run each. In the same campaign the source attributes a 10% P full-step difference between R14 and R15 (357 vs 393 ms) to a node change, so this pair is cross-node evidence; the same-node R21 removal test (P full step 351 ms with A4W4, 387 ms without) corroborates the direction.

Validation: Both R1/R4 raw GSM8K files 193/200, needle 16k/64k/128k each 32/32; kv-aware 8/8 in source report. R4's AgentX run aborted in warmup without a score, so component-only R4 Handoff; later R21 source-qualified serving scope.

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

Match R1 and R4 at the 128k needle step. Check the precision path and compare median prefill step times. Recount GSM8K and each needle length separately. Run both arms on the same node, or repeat across nodes: R1 and R4 ran on different nodes, and the source attributes a 10% P full-step difference between R14 and R15 to a node change. Warm the A4W4 JIT kernels before an AgentX run; R6 sent 36 random prompts of 1k–64k words with max_tokens=1 first.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, start the deployment from the retained commands with the DSv4.1 [launcher](../dsv41-original-pd-queue-sweep/content/items/code/launch_1p1d.sh) (the commands have its input format; these runs do not record their engine image, which the [shared DSv4.1 vLLM image recipe](../dsv41-original-pd-queue-sweep/content/items/code/README.md) rebuilds for the other serving runs), and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-r1-capacity.sh](content/items/artifacts/001-r1-capacity.sh)
- [dsv41-engram-vmm-stall-repro/001-r4-a4w4p.sh](../dsv41-engram-vmm-stall-repro/content/items/artifacts/001-r4-a4w4p.sh)
- [012-arm.sh](content/items/artifacts/012-arm.sh)
- [016-decode.cmd](content/items/artifacts/016-decode.cmd)
- [018-prefill.cmd](content/items/artifacts/018-prefill.cmd)
- [028-arm.sh](content/items/artifacts/028-arm.sh)
- [031-decode.cmd](content/items/artifacts/031-decode.cmd)
- [033-prefill.cmd](content/items/artifacts/033-prefill.cmd)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [dsv41-engram-vmm-stall-repro/001-r4-a4w4p.sh](../dsv41-engram-vmm-stall-repro/content/items/artifacts/001-r4-a4w4p.sh) (line 5) |
| `WIKI_PATH_002` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_002}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_003})` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 15) |
| `WIKI_PATH_003` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_002}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_003})` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 15) |
| `WIKI_PATH_004` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_004}","torch_profiler_with_stack":false}')` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 16) |
| `WIKI_PATH_005` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_005}","torch_profiler_with_stack":false}')` | [012-arm.sh](content/items/artifacts/012-arm.sh) (line 17) |
| `WIKI_PATH_006` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_006} INFERA_VLLM_DP_ENGINE_LB=1 VPD_STEPLOG_DIR=${WIKI_PATH_003} python3` | [016-decode.cmd](content/items/artifacts/016-decode.cmd) (line 2) |
| `WIKI_PATH_007` | `nable-kv-events --kv-events off --host 0.0.0.0 --port 31301 --model ${WIKI_PATH_007} --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --language-model` | [016-decode.cmd](content/items/artifacts/016-decode.cmd) (line 2) |
| `WIKI_PATH_008` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_008}\"\,\"torch_profiler_with_stack\":false\}` | [016-decode.cmd](content/items/artifacts/016-decode.cmd) (line 2) |
| `WIKI_PATH_014` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_014} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [018-prefill.cmd](content/items/artifacts/018-prefill.cmd) (line 2) |
| `WIKI_PATH_015` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_015}\"\,\"torch_profiler_with_stack\":false\}` | [018-prefill.cmd](content/items/artifacts/018-prefill.cmd) (line 2) |
| `WIKI_PATH_017` | `# arm ${WIKI_PATH_017}` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 1) |
| `WIKI_PATH_018` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_018}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_019})` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 10) |
| `WIKI_PATH_019` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_018}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_019})` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 10) |
| `WIKI_PATH_020` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_020}","torch_profiler_with_stack":false}')` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 11) |
| `WIKI_PATH_021` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_021}","torch_profiler_with_stack":false}')` | [028-arm.sh](content/items/artifacts/028-arm.sh) (line 12) |
| `WIKI_PATH_022` | `File "${WIKI_PATH_022}", line 107, in <module>` | [029-compare.txt](content/items/artifacts/029-compare.txt) (line 2) |
| `WIKI_PATH_023` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_023} INFERA_VLLM_DP_ENGINE_LB=1 VPD_STEPLOG_DIR=${WIKI_PATH_019} python3` | [031-decode.cmd](content/items/artifacts/031-decode.cmd) (line 2) |
| `WIKI_PATH_024` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_024}\"\,\"torch_profiler_with_stack\":false\}` | [031-decode.cmd](content/items/artifacts/031-decode.cmd) (line 2) |
| `WIKI_PATH_026` | `NCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 MC_CUSTOM_TOPO_JSON=${WIKI_PATH_026} UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock` | [033-prefill.cmd](content/items/artifacts/033-prefill.cmd) (line 2) |
| `WIKI_PATH_027` | `-profiler-config \{\"profiler\":\"torch\"\,\"torch_profiler_dir\":\"${WIKI_PATH_027}\"\,\"torch_profiler_with_stack\":false\}` | [033-prefill.cmd](content/items/artifacts/033-prefill.cmd) (line 2) |

## Limitations

R4's AgentX warmup aborted without a score, not in an engine deadlock. About 2 minutes into warmup both P workers stalled for about 3 minutes in a first-use FlyDSL A4W4 JIT compile, the cold first wave stretched to 1,824 s, and one of the three root requests still in flight was reset at the warmup phase switch, so AIPerf stopped. The source later traced these phase-switch resets to the router's 128-entry listen backlog. R1 and R4 ran on two different nodes, one run each. Only R4's completed component measurement and independent probes are comparable.

Raw R21 removal test/control absent; R4/R1 raw gate and command evidence survive, R4 does not have a valid complete AgentX score.

Step recorder: VPD_STEPLOG_DIR loaded instr/vpd_steplog.py. The pinned revision's version, which adds VPD_STEPLOG_FLUSH_S and VPD_STEPLOG_BEGIN, was committed on 2026-11-25, after these runs. The version committed before them is 301c5686ae6b5e6b0724aed2692e548690ba819c:contributor/vllm-1p1d-dsv41-cluster-a-20261123/instr/vpd_steplog.py:441f98863f2f050b7d91697d807e0a0893c7070e80aafc41407e99da6d30febf, loaded by 0462ce11e53aa923bf0ff7bae19e6c140f1f1f34:contributor/vllm-1p1d-dsv41-cluster-a-20261123/instr/vpd_steplog.pth:e061f0eb5f39dad0cd72d6d76809ecc637a5073afa9954a738326f2a8a517343.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-r1-capacity.sh](content/items/artifacts/001-r1-capacity.sh)
- [dsv41-engram-vmm-stall-repro/001-r4-a4w4p.sh](../dsv41-engram-vmm-stall-repro/content/items/artifacts/001-r4-a4w4p.sh)
- [003-gsm8k.jsonl](content/items/artifacts/003-gsm8k.jsonl)
- [004-needle128k.jsonl](content/items/artifacts/004-needle128k.jsonl)
- [005-needle16k.jsonl](content/items/artifacts/005-needle16k.jsonl)
- [006-needle64k.jsonl](content/items/artifacts/006-needle64k.jsonl)
- [012-arm.sh](content/items/artifacts/012-arm.sh)
- [013-compare.txt](content/items/artifacts/013-compare.txt)
- [014-steplog.txt](content/items/artifacts/014-steplog.txt)
- [016-decode.cmd](content/items/artifacts/016-decode.cmd)
- [017-decode.log.gz](content/items/artifacts/017-decode.log.gz)
- [018-prefill.cmd](content/items/artifacts/018-prefill.cmd)
- [019-prefill.log.gz](content/items/artifacts/019-prefill.log.gz)
- [021-gsm8k.jsonl](content/items/artifacts/021-gsm8k.jsonl)
- [022-needle128k.jsonl](content/items/artifacts/022-needle128k.jsonl)
- [023-needle16k.jsonl](content/items/artifacts/023-needle16k.jsonl)
- [024-needle64k.jsonl](content/items/artifacts/024-needle64k.jsonl)
- [028-arm.sh](content/items/artifacts/028-arm.sh)
- [029-compare.txt](content/items/artifacts/029-compare.txt)
- [031-decode.cmd](content/items/artifacts/031-decode.cmd)
- [032-decode.log.gz](content/items/artifacts/032-decode.log.gz)
- [033-prefill.cmd](content/items/artifacts/033-prefill.cmd)
- [034-prefill.log.gz](content/items/artifacts/034-prefill.log.gz)
