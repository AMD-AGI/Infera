# Qwen3.8-Flash-Next SGLang host-only Mamba radix checkpoints with a ROCm producer fence on MI455X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:d` `bottleneck:capacity` `method:cache` `method:hicache` `method:host-memory` `method:rocm` `method:correctness`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Free device KV on Qwen3.8-Flash-Next by keeping its radix Mamba (Gated DeltaNet) checkpoints only in the host Mamba pool, so the device Mamba pool can shrink, and make the host-only copy path safe on ROCm with a producer fence. The record keeps the capacity effect, the fence evidence, the guarded gate order and the real-acceptance gates.

## Run and environment

SGLang team fork `xiaobochen-amd/sglang` (branch `mi455_qwen38`), one aggregated TP1 instance per MI455X GPU (gfx1250), image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`, model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`. Reference: tree 5dbbffb024 with the continuation-cut page-alignment fix and the HC mix row-threshold patch, device Mamba pool 960, HiCache 450, checkpoint level 3 with 2 states per path, admission 192, client concurrency 256. Candidate: the same tree with the host-only checkpoint patch (merged later as fork PR #74), device Mamba pool 480 and a 110 GB host Mamba share. Readouts come from one InferenceX AgentX FAST run per arm on node-b; see the [recorded environment](content/items/env/environment.md).

## Results

- Device KV tokens at boot: 19,086,400 with checkpoints on device (pool 960) and 21,083,072 with host-only checkpoints (pool 480), +10.46 %. Host KV tokens fell from 25,048,256 to 23,921,216 (-4.50 %) because the host Mamba share rose from 94.02 GB to 110.01 GB.
- Device Mamba slots per running request (decode-line mean) fell from 3.01 to 2.01, with at most 384 of 480 slots in use; evictable device checkpoint slots fell from a mean of 275.9 to 0. The host-only path made 12,137 copies with 0 host waits and 0 forced reaps.
- Producer fence: a standalone GPU repro under a GEMM load and a 120 s bound passed 200 of 200 iterations bitwise with the fence; the unfenced control copied stale bytes in 6 of 6 trials.
- Real-acceptance gate covering the candidate flags, device Mamba pool and host Mamba share (prefix-reuse GSM8K, 400 questions x 2 turns on a shared 25,082-token preamble, HiCache 200 instead of 450, concurrency 16): turn-1 strict 0.9875 against 0.9875 for the reference, 0/0 discordant, 799 host Mamba loads. Other host-only stacks passed InferenceX lm-eval GSM8K chat with 0.9773 (concurrency 32) and 0.9826 (concurrency 192); a later deployable stack passed GSM8K 0.9780 strict / 0.9773 flexible and a 16k-200k multi-needle test 50/50.
- Protocol boundary: the readout runs used InferenceX AgentX FAST (1,200 s window, one warmup per lane) with simulated MTP acceptance 2.32 for timing, not comparable with official 3,600 s results; correctness comes from the real-acceptance gates. [Structured observations](content/items/result/observations.json).

## Reproduction

Use a tree with fork PR `xiaobochen-amd/sglang#74`, set `SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`, `SGLANG_OPT_MAMBA_SLOT_STATE_TRANSFER_KERNEL=1`, `SGLANG_OPT_MAMBA_HOST_LRU_REFRESH=1` and `SGLANG_HICACHE_MAMBA_SIZE_GB=110` with `--hicache-size 450`, and size `--max-mamba-cache-size` at about two slots per admitted request plus parking headroom (480 at admission 192). Gate in order: CPU tests with the flags off and on, a standalone GPU repro with an unfenced control under a hard timeout, a watchdog smoke with a no-progress trigger, lm-eval GSM8K, a FAST readout run, then a prefix-reuse GSM8K gate. Steps and settings: [Reproduce](content/README.md#reproduce).

## Limitations

- Throughput deltas are withheld because every recorded score comparison is a single-run directional pair across GPUs or days with a bundled change.
- The bundle (host-only mode, device pool 960 to 480, host Mamba share 94 to 110 GB, side-state transfer kernel, LRU refresh) has no one-variable decomposition.
- The lm-eval gate loaded only 8 host Mamba states, and the prefix-reuse gate ran at HiCache 200 and concurrency 16 rather than at the readout point.
- The host Mamba pool holds every radix checkpoint in this mode and took 4.50 % of host KV at the larger share; size it per node.

## Evidence

- [Historical evidence projection](content/README.md)
- [Structured observations](content/items/result/observations.json)
- [Recorded environment](content/items/env/environment.md)
- [Standalone repro log](content/items/artifacts/001-gate2-repro-log.txt)
- [Gate index and fence code read](content/items/artifacts/002-hostonly-notes.txt)
- [Candidate readout](content/items/artifacts/004-readout-hostonly.txt) and [reference readout](content/items/artifacts/005-readout-reference.txt)
- [Prefix-reuse gate](content/items/artifacts/006-prefix-reuse-gate.txt)
- [Source provenance and digests](SOURCE.json)
