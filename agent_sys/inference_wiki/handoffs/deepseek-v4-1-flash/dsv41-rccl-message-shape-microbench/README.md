# DeepSeek-V4.1 Flash RCCL pair bandwidth at the prefill message shape

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `engine:vllm` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main-kernel:all-gather` `main-kernel:reduce-scatter` `main_propose:analysis` `method:communication-bench` `model:deepseek-v4-1-flash` `moe:routed` `scope:aggregated` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Measure the pair bandwidth available at the actual prefill message size.

## Run and environment

Two MI355X GPUs connected as production prefill pair; actual message volume 167,772,160 bytes per direction, 5 warmup and 30 timed calls with synchronized GPU execution; pair bandwidth test, not RDMA or full service.

Original run identities: `rccl-bench-rccl-shape`.

## Results

Actual default RCCL AG/RS at rank-local 16,384×5120 BF16: 3.115/3.171 ms =53.9/52.9 GB/s per direction; peer copy 2.774ms=60.5 GB/s one direction. Channel/protocol variants 16,32,64/Simple do not establish a meaningful gain; use baseline measured bandwidth to constrain expected communication savings rather than theoretical maximum.

Comparison: Identical messages/default vs RCCL env configurations and independent direct peer copy baseline. Timing of channel/protocol is diagnostic comparator, not positive optimization claim.

Validation: Original numerical output and actual script retained; all operations completed under same reference shape. Test only communication latency/bandwidth; not model correctness or e2e speed.

## Reproduction

Use two GPUs with the prefill link topology. Run five warmups and thirty synchronized samples at 16,384 by 5,120 BF16 per rank. Compare collective duration against a one-direction peer copy.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [003-rccl_bench.py](content/items/artifacts/003-rccl_bench.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `== 2026-11-23T23:15:21Z done: 21 lines in ${WIKI_PATH_001}` | [001-job-rccl-shape.out](content/items/artifacts/001-job-rccl-shape.out) (line 2) |

## Limitations

The 167,772,160-byte numerator is per direction. This device-pair check does not measure cross-node RDMA.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-job-rccl-shape.out](content/items/artifacts/001-job-rccl-shape.out)
- [002-rccl-bench-rccl-shape.txt](content/items/artifacts/002-rccl-bench-rccl-shape.txt)
- [003-rccl_bench.py](content/items/artifacts/003-rccl_bench.py)
- [004-EXPERIMENT.md](content/items/artifacts/004-EXPERIMENT.md)
