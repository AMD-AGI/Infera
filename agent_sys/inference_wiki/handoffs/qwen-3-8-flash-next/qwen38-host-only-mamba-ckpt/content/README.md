# Host-only Mamba radix checkpoints with a ROCm producer fence on MI455X

Recorded historical evidence; no additional experiments were run during publication.

## Result

**Binding stage before the change.** On the reference configuration (one aggregated TP1 instance, admission 192, client concurrency 256, device Mamba pool 960, HiCache 450), device KV stopped 23.7 % of prefill passes that still had chunk budget and a queue, while 4.6 % stopped at the admission cap. Decode KV usage had p50 0.93, with 44 % of decode lines at or above 0.95 ([diagnosis excerpt](items/artifacts/014-kv-binding-diagnosis.txt)). With checkpoints on device, the reference held 3.01 device Mamba slots per running request plus a mean of 276 evictable checkpoint slots.

**Capacity.** Keeping the radix Mamba checkpoints only in the host Mamba pool let the device Mamba pool shrink from 960 to 480 slots. Boot readouts of one InferenceX AgentX FAST c256 run per arm on node-b:

| Readout | Reference, device pool 960 | Host-only, device pool 480 |
|---|---:|---:|
| Device KV tokens at boot | 19,086,400 | 21,083,072 (+10.46 %) |
| Host KV tokens at boot | 25,048,256 | 23,921,216 (-4.50 %) |
| Host Mamba share, states | 94.02 GB, 1,593 | 110.01 GB, 1,864 |
| Device Mamba pool, conv + SSM state | 1.98 + 50.68 GB | 0.99 + 25.37 GB |
| Device Mamba slots per running request, decode-line mean | 3.01 | 2.01 |
| Device Mamba slots in use, maximum | 576 | 384 of 480 |
| Evictable device Mamba slots, benchmark-window mean (max) | 275.9 (558) | 0 (0) |
| Host-only copies, host waits, forced reaps | - | 12,137, 0, 0 |

At most 28 slots were parked at once, all during warmup ([candidate readout](items/artifacts/004-readout-hostonly.txt), [reference readout](items/artifacts/005-readout-reference.txt)).

**Producer fence.** A standalone GPU repro drove host-only backup and load-back of real-shaped slots through the real transfer engine and host Mamba pool while a GEMM stream ran, under a 120 s bound. With the producer fence it completed 200 iterations with 0 bitwise failures; the forward stream took 101.01 ms per GEMM chunk against 101.76 ms alone. The unfenced control, submitted as the pre-patch tree does, copied stale bytes in 6 of 6 trials ([repro log](items/artifacts/001-gate2-repro-log.txt)). The code read in the [notes excerpt](items/artifacts/002-hostonly-notes.txt) explains why: on this ROCm stack the scheduler stream follows the forward stream only through the write-after-read barrier, which is enabled for CUDA only, so a checkpoint copy can start before the forward that writes the slot. The reference write-back path is already fenced.

**Real-acceptance gates.** Every gate that ran on a host-only stack passed:

| Gate | Stack | Result |
|---|---|---|
| Prefix-reuse GSM8K, 400 questions x 2 turns on a 25,082-token shared preamble, concurrency 16 | Candidate flags, device pool 480, 110 GB host Mamba share of HiCache 200, against the reference tree at pool 960 | Turn-1 strict 0.9875 vs 0.9875; discordant 0/0 (McNemar p 1.0); 799 host Mamba loads vs 0; turn-2 consistency 0.995 vs 0.9925; invalid answers 1 vs 2 |
| InferenceX lm-eval GSM8K chat 5-shot, concurrency 32 | Host-only tree before the LRU-refresh port, device pool 640, 96 GB share of HiCache 200 | 0.9773 +- 0.0041, strict = flexible; 8 host Mamba loads |
| InferenceX lm-eval GSM8K chat 5-shot, concurrency 192 | Later kernel stack with the host-only flags, device pool 480, 110 GB share of HiCache 200 | 0.9826 +- 0.0036; 0 host waits |
| GSM8K chat 5-shot (concurrency 192) and multi-needle 16k-200k | Later deployable stack with host-only checkpoints and the FP8 QSA indexer, HiCache 450 | Strict 0.9780, flexible 0.9773; needle 50/50 |

Gate evidence: [prefix-reuse gate](items/artifacts/006-prefix-reuse-gate.txt), [lm-eval c32](items/artifacts/007-gate3b-gsm8k.txt) with its [knobs](items/artifacts/008-gate3b-knobs.txt), [lm-eval c192](items/artifacts/009-kernel-stack-gsm8k.txt), [later-stack GSM8K](items/artifacts/010-later-stack-gsm8k.txt), [needle](items/artifacts/011-later-stack-needle.txt) and [knobs](items/artifacts/012-later-stack-knobs.txt).

**Protocol boundary.** The readout runs used InferenceX AgentX FAST (1,200 s window, one warmup per lane) with simulated MTP acceptance 2.32, which is not comparable with official 3,600 s results. Correctness rests on the real-acceptance gates above; the prefix-reuse gate covers the candidate flags and pool sizes at HiCache 200. No throughput delta is part of this record.

[Structured observations](items/result/observations.json)

## Environment

SGLang team fork `xiaobochen-amd/sglang` (branch `mi455_qwen38`), image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`, model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`, one aggregated TP1 instance per MI455X GPU (gfx1250). Reference tree 5dbbffb024 with the continuation-cut page-alignment fix and the HC mix row-threshold patch; the candidate adds the host-only checkpoint patch, merged later as fork PR #74. Details, trees, knobs and node aliases: [recorded environment](items/env/environment.md).

## Reproduce

1. Use a tree that contains fork PR `xiaobochen-amd/sglang#74` (host-only checkpoint parking backported from sgl-project/sglang#51060, plus the ROCm producer fence). When porting #51060 elsewhere on ROCm, keep the fence: submit each host-only copy after the forward stream (`after_stream`) whenever the write-after-read barrier is off.
2. Start from the readout settings in the [recorded environment](items/env/environment.md) and set `SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`, `SGLANG_OPT_MAMBA_SLOT_STATE_TRANSFER_KERNEL=1`, `SGLANG_OPT_MAMBA_HOST_LRU_REFRESH=1` and `SGLANG_HICACHE_MAMBA_SIZE_GB=110` with `--hicache-size 450` and `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`. Parking is always on in the merged form; the measured tree enabled it with a local switch.
3. Size `--max-mamba-cache-size` for about two device slots per running request plus parked slots: 480 at admission 192; keep at least 2 x admission + about 64.
4. Follow the gate order, each gate passing before the next ([gate plan](items/artifacts/003-gate-plan.txt)):
   1. CPU tests with the flags off and on, and a code read of every remaining host wait on the host-only path.
   2. A standalone GPU repro with an unfenced control under a hard timeout (120 s).
   3. A low-concurrency smoke with an external watchdog that triggers on no progress (a stale scheduler log line while requests are in flight), not only on a busy GPU with an idle memory controller.
   4. InferenceX lm-eval GSM8K chat with real acceptance.
   5. A FAST readout run: boot device and host KV tokens, device Mamba slots per running request, evictable device slots, host waits and forced reaps.
   6. A prefix-reuse GSM8K gate against the device-checkpoint reference, so that most answers load their Mamba state from host.

## Limitations

- Throughput deltas are withheld: every recorded AgentX score comparison of this change is a single-run directional pair across GPUs or days, and the change was a bundle.
- The bundle (host-only mode, device pool 960 to 480, host Mamba share 94 to 110 GB, side-state transfer kernel, LRU refresh) was measured only as a whole; no one-variable decomposition ran.
- The readouts come from one FAST run per arm on different GPUs of node-b.
- The lm-eval gate loaded only 8 host Mamba states. The prefix-reuse gate ran at HiCache 200 and concurrency 16, and its outputs were not token-identical across arms: completion lengths were equal for 79 of 400 turn-1 answers.
- With host-only checkpoints every radix Mamba checkpoint lives in the host Mamba pool, and a full pool evicts states. The larger share cut host KV by 4.50 %; size the share against the node's host-memory budget.
- Finished-request copies happen only for requests that finish in their prefill step; all 499 in the readout run were warmup requests. Neither mode keeps a decode-end state; the next turn reuses the prompt-end checkpoint.
- The stock blocking host-only mode stalled the scheduler in a synchronous device-to-host copy at concurrency 192 ([stall excerpt](items/artifacts/013-stock-mode-stall.txt)); its mechanism is unknown.

## Evidence

- [Standalone repro log](items/artifacts/001-gate2-repro-log.txt)
- [Gate index, fence code read, finished-copy path, flag renames and prefix-reuse result](items/artifacts/002-hostonly-notes.txt)
- [Gate plan](items/artifacts/003-gate-plan.txt)
- [Candidate readout](items/artifacts/004-readout-hostonly.txt)
- [Reference readout](items/artifacts/005-readout-reference.txt)
- [Prefix-reuse gate result](items/artifacts/006-prefix-reuse-gate.txt)
- [lm-eval GSM8K, concurrency 32](items/artifacts/007-gate3b-gsm8k.txt) and [its knobs](items/artifacts/008-gate3b-knobs.txt)
- [lm-eval GSM8K, concurrency 192, later kernel stack](items/artifacts/009-kernel-stack-gsm8k.txt)
- [Later-stack GSM8K](items/artifacts/010-later-stack-gsm8k.txt), [needle](items/artifacts/011-later-stack-needle.txt) and [knobs](items/artifacts/012-later-stack-knobs.txt)
- [Stock-mode stall](items/artifacts/013-stock-mode-stall.txt)
- [Binding-stage diagnosis](items/artifacts/014-kv-binding-diagnosis.txt)
- [Candidate server command](items/artifacts/015-candidate-server-command.txt)
- [Structured observations](items/result/observations.json)
- [Recorded environment](items/env/environment.md)

[Source manifest](../SOURCE.json)
