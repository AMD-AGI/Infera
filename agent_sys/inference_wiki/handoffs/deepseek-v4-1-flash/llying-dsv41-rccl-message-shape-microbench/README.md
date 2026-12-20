# DeepSeek-V4.1 Flash rccl message shape microbench

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:all-gather` `main-kernel:reduce-scatter` `main_propose:analysis` `method:communication-bench` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

Two MI355X GPUs connected as production prefill pair; actual message volume167,772,160 bytes per direction, 5 warmup and30 timed calls with synchronized GPU execution; pair bandwidth test, not RDMA or full service.

Original run identities: `rccl-bench-307619`.

## Results

Actual default RCCL AG/RS at rank-local16,384×5120 BF16: 3.115/3.171 ms =53.9/52.9 GB/s per direction; peer copy2.774ms=60.5 GB/s one direction. Channel/protocol variants 16,32,64/Simple do not establish a meaningful gain; use baseline measured bandwidth to constrain expected communication savings rather than theoretical maximum.

Comparison: Identical messages/default vs RCCL env configurations and independent direct peer copy baseline. Timing of channel/protocol is diagnostic comparator, not positive optimization claim.

Validation: Original numerical output and actual script retained; all operations completed under same reference shape. Test only communication latency/bandwidth; not model correctness or e2e speed.

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [003-rccl_bench.py](content/items/artifacts/003-rccl_bench.py)

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-job-307619.out](content/items/artifacts/001-job-307619.out)
- [002-rccl-bench-307619.txt](content/items/artifacts/002-rccl-bench-307619.txt)
- [003-rccl_bench.py](content/items/artifacts/003-rccl_bench.py)
- [004-EXPERIMENT.zh-CN.md](content/items/artifacts/004-EXPERIMENT.zh-CN.md)
