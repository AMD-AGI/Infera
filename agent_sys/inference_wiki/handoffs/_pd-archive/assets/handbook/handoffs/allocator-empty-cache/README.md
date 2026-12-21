# Caching-allocator reserve growth and the all-rank empty_cache patch

Only correctness-qualified positive effects and the controls needed to interpret them.

This node covers one decode-memory lever plus the measurement that found it. A long-running PD decode server was pushed to a higher `--mem-fraction-static` (a bigger KV pool) and died mid-load with a HIP runtime abort (`HSA_STATUS_ERROR_OUT_OF_RESOURCES`), never a torch OOM. A per-step memory log showed what filled the device: live tensors (`torch.cuda.memory_allocated`) were flat, but the PyTorch caching allocator's **reserved** pool (`torch.cuda.memory_reserved`) grew by ~15-17 GiB above them until the device had < 1 GiB free (the link from that to the HIP abort is inferred from timing, not traced). The lever is a small patch to the decode scheduler loop. Every 8 iterations, on **every** decode rank, it checks `torch.cuda.mem_get_info()`. If device free is below 6 GiB it calls `torch.cuda.empty_cache()`. With the patch the decode ran one notch higher (0.88 instead of 0.85): 27,685 vs 25,941 tok/s/chip (+6.7 %, one run each, on different nodes).

Transferability: **[agnostic]** (any PyTorch caching-allocator server) for the diagnosis (log allocated vs reserved vs device free) and the rule "release on every rank". The 6 GiB / 8-iteration numbers and the gain are **[specific]** to GLM-5.2 DCP4 decode on MI355X (ROCm).

## Source and conditions

Original recorded handoff: `allocator-empty-cache`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| S2d / S2e | Required controls at 0.88 without reclaim, both aborted. S2e reserved +15.7 GiB and allocated +0.8 GiB. | S2n completed |
| S2 | 25941 |  |
| S2r | 25433 | S2 25941 |
| S2n | 27685 | S2 25941 / S2r 25433 |

## Procedure

Knobs (full commands in `items/command`, patches in `items/code/`):

| Knob | Value used | Where |
|---|---|---|
| memlog diagnostic | append `mem: dev_free / alloc / rsv / peak_alloc / peak_rsv` (GiB) to each "Decode batch" log line | `items/code/01-memlog.metrics_reporter.patch` (TP0 only in our runs) |
| all-rank release | after `self.process_decode_queue()` in both disagg-decode event loops: every 8th iteration, if `torch.cuda.mem_get_info()[0] < 6 * 2**30`: `torch.cuda.empty_cache()` | `items/code/03-ec2-allrank.decode.patch` |
| decode static fraction | `--mem-fraction-static 0.85 -> 0.88` (0.92 also tried) | decode server args |
| tried, no effect | `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9` | decode env |

Suggested procedure (one variable per run, same node class, same concurrency and duration). The steps are guidance
to save GPU hours, not a checklist to complete line by line; adapt them to the new model.

0. Cheap analysis first (no GPU run). Grep the existing decode logs for `HSA_STATUS_ERROR_OUT_OF_RESOURCES` vs torch
   "out of memory", read the startup free-after-graph-capture line, and do the code read and upstream search listed in
   `## Open directions`. If free after capture is already below your release threshold, or the abort is not on the
   decode leg, the patch run below is probably not the right next experiment.
1. Find the highest decode mem fraction that completes a full-length load run (here 0.85, C80, 1800 s). Raise it in
   small steps until it aborts. Record the abort line and the time of the abort.
2. Mount the memlog patch and rerun the aborting fraction. In the decode log, compute `rsv - alloc` and `dev_free`
   over time. Our diagnostic signature: alloc nearly flat (+0.8 GiB), rsv +15.7 GiB, dev_free 16.36 -> 0.92 GiB, then
   abort 2 s later.
   - If **alloc** grows instead, live tensors are the consumer. This patch will not help; look at buffers, graphs
     and KV sizing (parent `memory`).
   - If dev_free falls with neither rsv nor alloc moving, the consumer is outside the torch allocator (see
     `hsa-oor-headroom`).
3. Apply the release patch so that it runs on **every rank** (a correctness-of-method point: a release only at a
   TP0-only log point let TP0 recover while the other ranks aborted). Rerun the same fraction.
4. Useful reads: completion (0 aborts), tok/s/chip, TTFT mean, decode admission-queue mean, decode KV tokens (startup
   log), rocm-smi VRAM on all decode GPUs. The patch cost was NOT measured here; counting `empty_cache()` firings per
   rank and timing each call is the cheapest way to learn it.
5. Decision guidance: a higher fraction is worth keeping when it completes and beats the lower fraction outside the
   run-to-run spread (ours: 25,941 vs 25,433 = 2.0 % on two 0.85 runs on different nodes). The next notch is not a
   safe extrapolation: here 0.92 + patch was stable but slower. If two or three notches land inside the noise band,
   step back to `## Open directions` instead of tuning threshold/period further.

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
