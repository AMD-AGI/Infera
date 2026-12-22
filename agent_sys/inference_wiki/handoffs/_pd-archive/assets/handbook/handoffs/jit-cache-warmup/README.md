# JIT caches, graph capture time and warm-up hangs

Only correctness-qualified positive effects and the controls needed to interpret them.

This is a pitfall node about bring-up, not a throughput lever. On the ROCm stack used for GLM-5.2 (SGLang + aiter + Triton on MI355X), every engine launch compiles kernels just in time (aiter `.so` modules, Triton `.hsaco` kernels) and captures CUDA graphs. A PD bring-up with CUDA-graph capture typically took 22-35 min; in one same-node setup a cold-cache bring-up was ~45 min against ~15 min warm. That cost is paid on every fresh round, so cache handling decides how many experiments fit in a node hold. It also makes failures look alike: a JIT compile, a deadlocked build lock, dead scheduler processes and a slow weight load all look like "warm-up is hanging".

What went wrong, and the rules that came out of it:

- A stack killed during an aiter build left a lock file. A later warm-up blocked on it (py-spy) until it was stopped; an earlier attempt on the same cache had timed out after 30 min (cause not measured). - Two containers sharing one aiter cache directory clobbered each other's builds. aiter's lock is PID-based, and containers have private PID namespaces (log read; reported in another campaign's notes, second-hand here). - The cache is keyed by the local docker image ID. `docker load` of the same tar gave different IDs on different nodes, so a "seeded" cache was silently cold. - The Triton cache was container-private (cold on every bring-up) until it was bind-mounted. - `TMPDIR` on shared NFS made HIP fail to unbundle code objects (SIGSEGV even in `torch.fill_`).

## Source and conditions

Original recorded handoff: `jit-cache-warmup`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

- [Qualified source experience runtime-jit-tmpfs-context-enablers-13](../../../../../../graph/routes/runtime-jit-tmpfs.json). Source locator: line:454 (context-enablers-13). The compatible local JIT temporary-directory configuration resolved the reproduced HIP code-object unbundling failure. Scope: verified startup stability.
- [Qualified source experience seed-role-jit-cache-context-enablers-14](../../../../../../graph/routes/seed-role-jit-cache.json). Source locator: line:455 (context-enablers-14). The validated role-specific JIT cache seed reduced startup/warm-up time from the timeout envelope to 61 s. Scope: tested bring-up acceleration.

## Procedure

Knobs and layout (commands in `items/command`):

| Knob / item | Value used on GLM-5.2 | Why |
|---|---|---|
| aiter JIT dir | host dir bind-mounted at `/aiter-jit`, `AITER_JIT_DIR=/aiter-jit` | the persistent aiter build cache |
| aiter cache key | `${AITER_JIT_CACHE_ROOT:-/tmp/aiter-jit-<uid>}/<local image ID>` (default harness); our harness root `${NODE_RW}/cache/<node-key>/aiter/<role>` | a new image never reads old kernels; one dir per role |
| per-GPU-slot dir | `cache/<node>/aiter-jit/<image>/g0123` and `.../g4567` (two containers on one node) | aiter's lock is PID-based; it breaks across PID namespaces |
| Triton cache | `TRITON_CACHE_DIR=${NODE_RW}/cache/<node-key>/triton/<role>` (bind-mounted) | default `/root/.cache/sglang/triton` is container-private, so every bring-up compiled cold |
| TileLang JIT cache (DSA prefill, TileLang backend) | default `~/.tilelang/cache` is container-private (lost on restart); proposed, not tested: host dir per image ID mounted with `TILELANG_CACHE_DIR` | the first hit of each `inner_iter` bucket (<32, 32-63, 64-127, 128-255, 256-511, >=512 query tokens per rank on gfx950; contexts >2048 only) compiles ~11 s while the other DP ranks wait in the DP-attention all_gather (teammate experiment, v0.5.19, 2026-09-24; status open) |
| other caches | `HF_HOME`, `XDG_CACHE_HOME` under `${NODE_RW}/cache/<node-key>/{hf,xdg}/<role>` | same reason |
| TMPDIR | `--tmpfs ${NODE_RW}/tmp/<node-key>/<role>:rw,exec,size=8g` + `TMPDIR=` that path | NFS `TMPDIR` -> HIP "Failed to unbundle code object" SIGSEGV |
| seeding | `cp -an <seed>/aiter/{prefill,decode}/<image-id>/. <new>/aiter/{prefill,decode}/<image-id>/` + merge Triton; ~831 MB for aiter + Triton | saves ~25-30 min of compile |
| image identity | `docker image inspect -f '{{.Id}}' ${IMAGE}` per node; our config holds `EXPECTED_IMAGE_ID` per node and stops on a mismatch | the same tar loaded under different IDs on different nodes |
| ready timeout | `READY_TIMEOUT=3600` s (default harness); PD warm-up timeout 1,800 s | cold bring-up exceeds 30 min |
| warm-up watcher | py-spy dump of every python process in the prefill container if the PD warm-up is still running after 300 s | turns a "hang" into a stack trace |
| run guard | arm only after the benchmark's profiling phase starts | the AgentX client warm-up sends max_tokens=1 requests, so decode logs no batch lines for ~19 min |

Procedure for a new model / image / node. The steps are guidance and a minimum bar, not a checklist to polish: the
parts that protect correctness are the per-container cache dirs (step 2) and re-seeding after a killed bring-up
(step 4); adapt the rest to your harness.

0. Look before you spend a node hold (cheap, no GPU). A cold bring-up costs ~45 min on GLM-5.2, so first read what
   the harness and engine will do: how the cache key is built (`engine.sh` image key), which caches are
   container-private (Triton, TileLang), whether a lock or a short `.so` count is already in the cache, and the
   stage timestamps of the last bring-up on that node. See `## Open directions` for the code paths and signals.
1. Cold baseline once. Launch with empty caches. Record per-stage times from the engine logs (weight load, scheduler
   startup, graph capture, `Start of pd disaggregation warmup` -> `End of disaggregation warmup`). Count artifacts:
   aiter `.so` per role and Triton `.hsaco`. On GLM-5.2 v0.5.21 a complete seeded cache held 16 aiter `.so` for
   prefill and 14 for decode.
2. Lay out caches per node key / role / GPU slot / local image ID (table above). Do not let two containers write one
   aiter directory (correctness: that crashed at the first request).
3. For each new node: `docker load`, then read the local image ID. If it differs from the seed's ID, copy the seed
   cache under the new ID. Copy with `cp -an` (no clobber). Then compare the `.so` counts with the reference before
   you call the node "seeded".
4. Before each launch: check that no `lock_module_*` file sits in `<aiter dir>/build/`. If the previous stack was
   killed during bring-up, assume the cache is suspect: re-seed it from a known-good cache. Deleting the lock alone
   is not enough.
5. During bring-up, use the measured cold/warm durations as the timeout, not a guess. When a stage overruns, look
   before you wait: newest file mtime in the Triton/aiter caches, py-spy of the schedulers, `docker exec ... ps` for
   `<defunct>` children, `POST /generate` count, bootstrap-port connections.
6. Decision rule: a launch is "hung" only when no cache file is changing, py-spy shows no compile frames, and the
   cold-start budget has passed. Before that, it is still compiling. A process blocked in `file_baton.wait` on a lock
   whose writer PID is dead is a deadlock: stop the stack, re-seed, relaunch.

## Applicability

Observed on GLM-5.2-MXFP4 PD bring-ups on MI355X from 2026-09-18 to 2026-10-24, with SGLang v0.5.19 and v0.5.21 ROCm images and a v0.5.22-dev overlay whose aiter and Triton kernels compile just in time and whose engines capture CUDA graphs at launch, in same-node P4D4, cross-node P4D4 and P8D8 shapes. The qualified effects are startup stability with a tmpfs `TMPDIR` and a 61 s PD warm-up after re-seeding a partial, locked aiter cache that had timed out after 30 min (one run, no isolated timing A/B). The durations are specific to that stack and its nodes; re-measure cold and warm bring-up on a new stack before using them as timeouts.

## Watch out

1. A stack killed during bring-up can leave an aiter build lock (`build/lock_module_<name>`) and partial modules, and the next PD warm-up deadlocks in `file_baton.wait`. Deleting only the lock failed (`ModuleNotFoundError: module_norm`); re-seed from a complete cache with `cp -an` and count `.so` files against a reference before calling a cache seeded.
2. The aiter cache is keyed by the local docker image ID, and `docker load` of the same tar gave different IDs on different nodes. Copy the seed under the new ID, or the bring-up is silently cold.
3. Give each container (role or GPU slot) its own aiter directory. The aiter lock is PID-based and breaks across PID namespaces; two containers sharing one directory crashed at the first request (second-hand).
4. Mount the container-private compile caches. Triton's default cache is cold on every bring-up unless `TRITON_CACHE_DIR` is bind-mounted, and TileLang DSA prefill kernels compile once per `inner_iter` bucket (about 11 s each, contexts above 2048 tokens) while the other DP ranks wait, so pre-warm every bucket before measuring.
5. Put `TMPDIR` on tmpfs, not shared NFS. An NFS `TMPDIR` made HIP fail with "Failed to unbundle code object" and SIGSEGV even in `torch.fill_`; do not declare the node or GPU broken from that.
6. Root-owned files written by the container survive a user-level `rm`, partially and silently. Wipe through a throwaway root container and check that the directory is empty before using "cold cache" as an experimental variable.
7. Call a hang from progress signals, with the measured cold bring-up time as the threshold. Dead `<defunct>` schedulers can sit behind a live HTTP server (`/health` 503), and PD warm-up posts to the engine itself (`FAKE_BOOTSTRAP_HOST`), so a stuck warm-up is never a P/D pairing problem.
8. Arm liveness guards on decode batch lines only after the AgentX client warm-up: its `max_tokens=1` requests left decode without batch lines for about 19 min. A 22-35 min bring-up also exceeded a 20-min preemption-exempt window.
