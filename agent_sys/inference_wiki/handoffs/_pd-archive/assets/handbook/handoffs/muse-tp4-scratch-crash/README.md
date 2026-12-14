# Muse TP4 mid-run abort `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (4/6 runs on one node): scratch allocation at ~0.2 GB free; `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` runs clean

## Purpose

This node records a stability finding from the Muse Spark phase-3 campaign (1106 image, TP4/EP4 C40 on GPUs 0-3 of one
MI355X node, colocated, no PD split). Four of six TP4 runs on one node aborted on TP1 with
`HSA_STATUS_ERROR_OUT_OF_RESOURCES` ("Queue ... Aborting", then a HIP unknown error in the DFlash worker). The first
crash happened in the FOOWW arm of an A/B pair and was attributed to FOOWW; that verdict was withdrawn within 45 min when
the control arm (no FOOWW) and a diagnostic on the other four GPUs crashed the same way. A code read of ROCr says an
`OUT_OF_RESOURCES` on a running queue is promoted from an "insufficient scratch" queue error when no scratch could be
allocated. A host-side VRAM sampler then showed TP1 free VRAM falling to ~0.2 GB after graph capture and staying there.
With `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` the same recipe completed (47,995.1 tok/s/GPU, ~0% vs the clean control
48,011.1) and every later TP4 run (all with the env) completed. Status **kept** as a stability default; the mechanism is
**consistent, not proven** (no crashed run was sampled with reclaim on, and the scratch requester was not identified).

When it applies: a ROCm serving engine aborts mid-run with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` and no PyTorch OOM, with
"Available Free mem" around 1 GB in the abort line, and the PyTorch memory fraction leaves almost no device memory free
after CUDA-graph capture (here `mem-fraction-static 0.86` + `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1` at TP4).

Transferability: **[specific]** for the numbers (Muse Spark MXFP4 + DFlash, 1106 image, TP4 at mem 0.86, one node);
**[layout:colocated]** for the setup (single-instance engine, proposed tag; on PD re-test on whichever leg runs with the
same near-zero post-capture headroom); **[agnostic]** for the two lessons: (1) a crash in the treatment arm is not a
verdict on the treatment until the control arm has been run as often on the same node and GPUs; (2) for runtime aborts
outside the PyTorch allocator, sample free VRAM from sysfs on the host (1 s) rather than reasoning from the KV pool size.

Takeaway for a new model:
- Read the abort line: `OUT_OF_RESOURCES` with "Available Free mem : ~1000 MB" and no torch OOM is runtime headroom
  (scratch, queues), not the KV pool. See also `hsa-oor-headroom`.
- Try `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` as a one-variable fix (cost here ~0%), and/or give back headroom
  (lower mem fraction); measure free VRAM per rank after capture with a sysfs sampler.
- Never drop a lever because its arm crashed until the control has been replicated on the same node and GPUs.

## Tree position

- Parent handoff: `case-muse-agentx-colocated` (knowledge map section 2.15).
- Ancestors: `case-muse-agentx-colocated` -> `root`.
- Child handoffs: none.
- Sub-items covered inline: crash ledger (6 runs), FOOWW misattribution timeline, ROCr scratch code read, VRAM sampler
  reading, reclaim0 A/B, open checks.
- Cross-links:
  - `analogue-of -> hsa-oor-headroom` — same abort on the GLM-5.2 PD legs; there post-capture free memory was a
    necessary guard, not a threshold; here the same signature at ~0.2 GB free was removed by an env, not by headroom.
  - `related -> decode-mem-fraction` — the knob that sets post-capture headroom.
  - `related -> allocator-empty-cache` — the other runtime-headroom lever in the PD tree.
  - `related -> muse-fooww-prefix-reuse` — the lever that was wrongly blamed; with reclaim0 it was kept
    (+5.4 / +5.8 / +6.3 % same-node pairs).
  - `related -> case-muse-agentx-colocated` — the case (phase 3, 1106 TP4) in which this happened; reclaim0 is part of
    its new base.

## Propose reason

Layout tags: `layout:aggregated`, `mix`.

Early TP4 crashes initially tracked a FOOWW attempt. Reproduce on the same control before attributing the fault to cache behavior, and inspect runtime scratch policy and VRAM headroom.

## How to run

Knob: `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` in the server environment (ROCr reads it at runtime init; `"0"` disables async
scratch reclaim and, per the ROCr comment, also alternate scratch). Nothing else changes.

`items/command` reproduces the decision faithfully (placeholder form, not a turnkey launcher): on one node, run the
InferenceX #4881 TP4/EP4 C40 recipe on GPUs 0-3 in official mode (3600 s, 10 warmups per lane) with a host VRAM
sampler running, first without and then with the env, and grep each server log for the abort line. Steps:

1. Start `vram_sampler.py --out <tsv> --interval 1 --until <iso>` on the host (sysfs only; no GPU API).
2. Control arm (no env) x as many runs as the node allows (the crash rate here was 4/6 on one node, 0/1 on another;
   a single clean run says little).
3. Treatment arm (env on), same node, same GPUs.
4. Per run: count abort lines; check the result JSON window (`request_metrics.qps.samples` ~3,620 = full window,
   `records_profiled` ~4,550 healthy at C40 without FOOWW); a client keeps scoring on a dead server, so a printed
   tok/s with a short window is not a result.
5. From the sampler: per-card minimum free MB after capture, time spent below 1,000 MB.

## Result

Crash ledger, 1106 image, TP4 C40 InferenceX #4881 recipe (`mem 0.86`, page 128, hicache 310), node A unless stated
[F: `working_process.md` 11-10 07:53Z..14:55Z, 21:57Z; configs; abort lines read in the three local log copies]:

| run tag | arm | GPUs | mode | outcome | abort (UTC) / free mem in abort line |
|---|---|---|---|---|---|
| `infx1106-tp4-fooww-c40-v3139s1` | R1 + FOOWW | 0-3 | 600 s screen | crashed (watchdog); 326 req, 301 qps samples; printed 24,508.4 not a result | log not re-read here |
| `infx1106-tp4-c40-v3139s2` | R1 | 0-3 | 600 s screen | passed, 34,452.8 (screen) | - |
| `infx1106-tp4-c40-o139r1a` | R1 | 0-3 | 3600 s | passed, **48,011.1** (4,544 req, 3,619 qps samples) | - |
| `infx1106-tp4-fooww-c40-o139r1b` | R1 + FOOWW | 0-3 | 3600 s | crashed during a prefill; printed 48,790.4 over 3,544 req / 2,511 qps samples: invalid | 13:15:34Z / 956 MB |
| `infx1106-tp4-c40-o139r2a` | R1 | 0-3 | 3600 s | crashed 14 min in | 13:52:49Z / 1062 MB |
| `infx1106-tp4-c40-o139g47` | R1 | **4-7** | 3600 s | crashed during warmup (token usage 0.01) | 14:39:53Z / 1006 MB |
| `infx1106-tp4-c40-o139nr` | R1 + **reclaim0** | 0-3 | 3600 s | **completed, 47,995.1** (4,550 req, 3,625 qps samples), 0 crash lines | - |

- Crash rate on node A without the env: 4/6 (2 of them FOOWW arms, 2 plain R1) [F]. Another node (R1, no env): 47,441.5,
  1/1 passed [F]. All 1106 TP8 runs (several nodes, incl. node A) never crashed [F: WP 14:55Z, 16:3xZ].
- reclaim0 cost: 47,995.1 vs 48,011.1 same node, same GPUs = **-0.03 %** [A], one run each; listed as "~0 % (stability)".
- After the env became default, FOOWW on the same node completed: `o139nrf` 50,581.5 vs `o139nr` 47,995.1 = +5.4 %
  [F]; a second node pair `b06a1` 47,777.3 / `b06f1` 50,560.0 = +5.8 % [F]; new-base mean 50,634 (+5.8 % vs 47,866) [F].
  All later TP4 runs carried the env and completed [F: packup notes].

### VRAM sampler (node A, 1 s, sysfs) [F: own re-read of `vram.tsv.gz` local copy, sha below]

| window (UTC 11-10) | what ran | lowest free MB |
|---|---|---|
| 16:40-20:36 | 1106 TP8 C112 / C128 / C96 runs, all 8 cards | **13,000** (one card) |
| 20:51-21:55 | `o139nr` TP4 + reclaim0, TP1 card | **185**; below 1,000 MB from 20:51:29Z to 21:52:48Z |
| 20:51-21:55 | `o139nr`, other TP4 cards | 265 / 401 / 757 |

TP1 card free MB per minute after launch [F]: 294,612 (20:38) -> 29,227 (20:40) -> 26,419 (20:42) -> 4,851 (20:43)
-> 1,519 (20:46) -> 1,479 (20:51) -> below 1,000 from 20:51:29Z. The working-process reading (kf2, 02:3xZ) states
"from ~26 GB after capture to 199 MB by 20:51Z, stayed 185-199 MB for > 1 h without abort; other TP4 ranks median
270-762 MB" [F: WP line]; the 26 GB -> ~1.5 GB step at 20:42-20:46Z is consistent with post-capture allocation [I].

### ROCr code read (kf2, ROCr master copies of `amd_aql_queue.cpp`, `flag.h`) [F: re-read for this handoff]

- Queue error handler: `if (error_code & 0x401) { // insufficient scratch, wave64 or wave32` ->
  `HandleInsufficientScratch(...)`; if afterwards neither main nor alt scratch base exists, `errorCode =
  HSA_STATUS_ERROR_OUT_OF_RESOURCES` (lines ~1167-1175).
- `flag.h`: `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM` -> `enable_scratch_async_reclaim_ = (var == "0") ? false : true;` with the
  comment "can be used to disable this feature ... also disables use of alternate scratch".
  `DEFAULT_SCRATCH_SINGLE_LIMIT = 140 MiB`; `scratch_single_limit_async_` defaults to 0.
- `CheckScratchLimits()` returns early when async reclaim is off; with it on, main / alt scratch above the use-once limit
  is reclaimed asynchronously (`AsyncReclaimMainScratch`, `AsyncReclaimAltScratch`).
- These are master-branch copies; the ROCr version inside the 1106 image was not recorded [F]. Which kernel asked for
  scratch was not identified: none of the Triton kernels compiled on 11-10 use scratch; candidates FlyDSL / aiter /
  hipBLASLt / RCCL / older cached Triton kernels (`scratch.tsv` lists some 11-07 Triton kernels with 84-268 B private
  segment) [F: WP 16:4xZ, `scratch.tsv`].

### How the crash was first misattributed to FOOWW [F: WP 11-10]

1. 07:53Z — FOOWW screen `v3139s1` printed 24,508.4 with half the window of the R1 screen; "cause of the short window
   not examined".
2. 13:37Z — official FOOWW arm `o139r1b` crashed; ledger read "FOOWW at TP4 C40 on 1106: 2/2 crashed; R1 (no FOOWW):
   0/3 crashed"; the FOOWW replicate `o139r2b` was dropped and a C48 run queued instead. (InferenceX had used FOOWW
   only at C28, which made the reading plausible.)
3. 14:22Z — control `o139r2a` (no FOOWW) crashed with the same error on the same GPU -> "FOOWW-at-TP4 verdict
   withdrawn back to unknown".
4. 14:55Z — `o139g47` on GPUs 4-7 crashed -> not tied to physical GPUs; TP8 on the same node fine.
5. 16:4xZ ROCr read -> 16:29Z sampler started -> 20:38Z `o139nr` -> 21:57Z clean -> 02:3xZ decision
   "reclaim0 is the TP4 default" -> 04:01Z FOOWW + reclaim0 clean, +5.4 % -> FOOWW kept, new base.

What the misattribution would have cost [A]: dropping FOOWW = the largest kept phase-3 lever (+5.8 % new-base mean
vs 47,866). What caught it: running the control arm again on the same node before acting on a 2-vs-3 split.

## Environment

- One node, 8 x MI355X (gfx950); TP4/EP4 on GPUs 0-3 (diagnostic on 4-7); colocated, no RDMA.
- `${IMAGE}` = `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106` (digest in `items/env/environment.md`); ROCm / ROCr
  version inside the image not recorded.
- Model `${MODEL_DIR}` Muse Spark Open 816B-A42B MXFP4 (Quark), DFlash draft `${DRAFT_DIR}`, simulated acceptance
  (`SGLANG_SIMULATE_ACC_LEN=4.05`, `match-expected`, `real-draft-token`; config key `"simulation": true`).
- Benchmark: InferenceX AgentX replay, C40, official mode 3600 s, 10 warmups per lane; metric per-GPU total tok/s
  (4 GPUs counted).
- Details: `items/env/environment.md`.

## Watch out

1. The client keeps scoring after the server dies: `o139r1b` printed 48,790.4 (above the control) over a truncated
   window. Check qps samples / profiled requests before reading any number.
2. A 2-crash vs 0-crash split between arms is not evidence about the lever: the control crashed next.
3. Crashes clustered on one node (4/6) and one rank (TP1); a single clean run elsewhere does not clear a recipe.
4. Free memory "after capture" printed by the engine is not the runtime minimum; TP1 went from ~26 GB to < 0.2 GB.
5. The fix is consistent with, not proof of, the scratch mechanism. Keep the sampler on when changing kernels or
   mem fraction.
Full list: `items/watchout`.

## Open directions

- Sample a crash with reclaim on (sampler + abort) to close the mechanism; identify the scratch requester
  (rocprof / `HSA_TOOLS` scratch events, or kernel descriptors of FlyDSL / aiter / hipBLASLt code objects).
- `mem-fraction-static 0.84` without the env (+~5.8 GB/GPU headroom, less KV) as an alternative fix — not run.
- Cross-node check with the env off was not completed (the other-node run was preempted after ~50 min, and it carried
  the env).
- Why TP4 containers saw ~2.6 GB on GPUs 4-7 with no `/dev/dri` holder (TP4 containers get all `/dev/dri`; only
  `HIP_VISIBLE_DEVICES` restricts) — unattributed.

## Feed back

The control reproduced the crash. Reclaim0 became the stability setting used in the cache A/B and public C58 recipe. The clean pair indicates little throughput effect. The exact requester and allocation mechanism remain unresolved.

## Sources

Muse workspace root `${MUSE}` = `${WORKSTATION_ARCHIVE}/muse_agentx_opt_20261027` (workstation);
shared-filesystem run root `${MUSE_NFS}` = `${SHARED_ARCHIVE}/muse_agentx_opt_20261027` (cluster NFS; not reachable from
the workstation when this was written, so NFS hashes are not given).

- Phase-3 pack `${MUSE}.packup_20261112`: `README.md` (headline row "+ reclaim0"), `notes.md` ("TP4 crash"),
  `REPRODUCE.md` §3-4, `environment.md`, `results/summary_json.md`, `configs/` (sha256 below), `scripts/kf2_tools/vram_sampler.py`.
- `${MUSE}/working_process.md` entries 11-10 07:53Z, 13:37Z, 14:22Z, 14:55Z, 16:29Z, 16:4xZ, 20:38Z, 21:57Z, 11-11 02:3xZ,
  04:01Z, 05:24Z.
- `${MUSE}/research/phase3_plan.md` (KEEP list); `${MUSE}/research/infx_4881/WHY_47K.md` (FOOWW only at C28).
- Phase-2 pack `${MUSE}.packup_20261110` (FOOWW history: +14.6 % at TP8).
- Artefacts, referenced not copied (sha256 of the workstation copies):

| artefact | path | sha256 |
|---|---|---|
| ROCr `amd_aql_queue.cpp` (master) | `${MUSE}/kf2/runs/tp4crash/amd_aql_queue.cpp` | `74ad664d47160d5565a3adebc1eb2728c3ff6ae558412c0556e46585a4e6c1a6` |
| ROCr `flag.h` (master) | `${MUSE}/kf2/runs/tp4crash/flag.h` | `1a3bb3edcd28195c0a17635beee9e563255159a7b395d6355dde500b08765336` |
| server log `o139r1b` | `${MUSE}/kf2/runs/tp4crash/infx1106-tp4-fooww-c40-o139r1b.log.gz` | `fad393908b0817360e19ac959b63c96cf6c59d1d774e44aa083a71add935e2fa` |
| server log `o139r2a` | `${MUSE}/kf2/runs/tp4crash/infx1106-tp4-c40-o139r2a.log.gz` | `19dbb720be7742518649b812ff018e6b7856f21fcc580e8f33b94bf53c058de3` |
| server log `o139g47` | `${MUSE}/kf2/runs/tp4crash/infx1106-tp4-c40-o139g47.log.gz` | `1fb4bbb7a44c65ee0baae3d9426b240a0138db721e89c9a6023d43a0a28d5f8f` |
| VRAM trace 16:28-22:22Z (gzip copy) | `${MUSE}/kf2/runs/tp4crash/vram.tsv.gz` | `d611e2b25eeaf7c85de7c4cabfd3c32dbeb1cac542403ceeb4b2772d73a96e48` |
| VRAM trace (original) | `${MUSE_NFS}/bringup_v3139/vram.tsv` | not computed |
| Triton scratch scan | `${MUSE}/kf2/runs/tp4crash/scratch.tsv` | `fa3d6983bccf8301d3c6b7db5f3d77077c50b50932417ef05f39c1542605a109` |
| full server logs | `${MUSE_NFS}/iterations/<tag>/server.log` | not computed |
| config `o139nr` | `${MUSE}.packup_20261112/configs/infx1106-tp4-c40-o139nr.json` | `fffeec30a9c4acc61c3eae20b19efc033802353993550d2277e191fe7822c7ec` |
| config `o139r1a` | `.../configs/infx1106-tp4-c40-o139r1a.json` | `e0a658d4aad312ded3e350cc5f6b7e9408098570f32bbcfd7a189c0793c51a96` |
| config `o139r1b` | `.../configs/infx1106-tp4-fooww-c40-o139r1b.json` | `4d46e4162f697b30bd6725323025ea6d87fe4a3df3c9da71c975473259052ccf` |
| config `o139r2a` | `.../configs/infx1106-tp4-c40-o139r2a.json` | `f1ff65cfaeb9742d56313c8b1470d0c06bb2bb7192fa622e880ba17af44a3fe5` |
| config `o139g47` | `.../configs/infx1106-tp4-c40-o139g47.json` | `55a0e0c9ba358fe017a9353c56c0d3c338309001252949980db2c67d98e69749` |
| `vram_sampler.py` | `${MUSE}.packup_20261112/scripts/kf2_tools/vram_sampler.py` | `17ffbc444b57282a92a9cd8a88d47285d4d0e98f5bf7b53eea2742fd83512e3c` |
| result JSON `o139nr` | `${MUSE}.packup_20261112/results/json/infx1106-tp4-c40-o139nr-c40/inferencex_result.json` | `d8b200611c820d6c52a5c3ef0fb0994db52fdf464d5ba377d880c7576917e97b` |
