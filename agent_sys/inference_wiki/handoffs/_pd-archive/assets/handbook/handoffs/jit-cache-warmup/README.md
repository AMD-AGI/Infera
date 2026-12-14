# JIT caches, graph capture time and warm-up hangs

## Purpose

This is a pitfall node about bring-up, not a throughput lever. On the ROCm stack used for GLM-5.2 (SGLang + aiter +
Triton on MI355X), every engine launch compiles kernels just in time (aiter `.so` modules, Triton `.hsaco` kernels)
and captures CUDA graphs. A PD bring-up with CUDA-graph capture typically took 22-35 min; in one same-node setup a
cold-cache bring-up was ~45 min against ~15 min warm. That cost is paid on every fresh round, so cache handling decides how many experiments fit in a node
hold. It also makes failures look alike: a JIT compile, a deadlocked build lock, dead scheduler processes and a slow
weight load all look like "warm-up is hanging".

What went wrong, and the rules that came out of it:

- A stack killed during an aiter build left a lock file. A later warm-up blocked on it (py-spy) until it was stopped;
  an earlier attempt on the same cache had timed out after 30 min (cause not measured).
- Two containers sharing one aiter cache directory clobbered each other's builds. aiter's lock is PID-based, and
  containers have private PID namespaces (log read; reported in another campaign's notes, second-hand here).
- The cache is keyed by the local docker image ID. `docker load` of the same tar gave different IDs on different
  nodes, so a "seeded" cache was silently cold.
- The Triton cache was container-private (cold on every bring-up) until it was bind-mounted.
- `TMPDIR` on shared NFS made HIP fail to unbundle code objects (SIGSEGV even in `torch.fill_`).

Transferability: **[specific ROCm/aiter]** for the lock, PID-namespace and image-ID details and all the minute
counts. **[agnostic]** for the rules: key every compile cache by image identity and by instance (role / GPU slot),
seed it from a verified complete cache, never reuse a cache a killed process may have locked, keep `TMPDIR` and
caches on node-local storage, and use the known cold-start time plus live progress signals (cache mtimes, py-spy,
process table) as the hang test instead of a guess.

Takeaway for a new model: before the first tuning round, do one cold bring-up and record (a) the time per stage
(weight load, JIT, graph capture, PD warm-up) and (b) the artifact counts in each cache (aiter `.so` per role, Triton
`.hsaco`). These are your seeding reference and your hang thresholds. Budget the cold time into node holds and
preemption windows. It is longer than a 20-min preemption-exempt window (see `cluster-preemption`).

## Tree position

- Parent handoff: `ops` (Operations: bring-up, images, nodes, hygiene), under `root`.
- Child handoffs: none.
- Sub-items covered inline (no separate tree nodes): (1) cold JIT / graph capture time and hang thresholds,
  (2) aiter cache keyed by image ID (and image re-IDs per node), (3) per-role / per-GPU-slot cache directories,
  (4) seeding with `cp -an` and verifying by `.so` count, (5) the stale aiter build lock after a kill,
  (6) Triton cache container-private, (7) `TMPDIR` on NFS breaks HIP code-object unbundling, (8) root-owned cache
  files defeat a user-level wipe, (9) "hung" warm-up that was dead schedulers, (10) weight-load stragglers and
  bring-up noise across nodes, (11) warm-up watchers (py-spy on long warm-ups, guard armed after warm-up).
- Cross-links: no edges in tree.final.json. Related siblings under `ops` (by topic, not formal edges):
  `image-provenance` (image re-ID on docker load), `same-node-colocation` (PID namespaces), `cluster-preemption`
  (bring-up longer than the preemption window), `vram-teardown`, `storage-host-limits`; and `run-supervision` under
  `methodology` (py-spy watcher, guard arming).

## How to run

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

## Result

All on GLM-5.2-MXFP4, MI355X, SGLang v0.5.19 / v0.5.21 images (dates 2026-09-18 .. 2026-10-21). These are
bring-up timings and incidents, not throughput results. Each is a single observation unless stated. Run labels:
ofg2h/ofg2h2/ofg2h3 = three consecutive same-node OffloaderV2 G2K1 rounds on one burst node; pf90b = the round
before them on that node; P4D4/P8D8 = 4+4 / 8+8 GPU PD shapes.

| Observation | Value | Reference | Shape / version | Date | Status | Evidence |
|---|---|---|---|---|---|---|
| Bring-up with CUDA-graph capture | ~30 min | - | P4D4, v0.5.19 | 2026-09-20 | info | experiment |
| Time to health, P8D8 | ~22 min; a later warm relaunch 5.5 min | - | P8D8, v0.5.19 | 2026-09-20 | info | experiment |
| Prefill / decode healthy | ~3 min / ~13 min (MTP graph capture) | - | P4D4, v0.5.19 kit | 2026-09-18 | info | experiment |
| Graph capture on a cold aiter cache | up to ~30 min | - | v0.5.19 | 2026-09-18 | info | experiment |
| Launch time normally | 25-35 min | - | same-node P4D4, v0.5.19 / v0.5.21 | 2026-09-23 .. 10-19 | info | experiment |
| Decode idle during the AgentX client warm-up | no `Decode batch` line for ~19 min (first batch 03:13 vs client start 02:54 in llr7, a cross-node 4+4 run) | - | cross-node 4+4, v0.5.22-based | 2026-10-24 | info | experiment |
| Cold vs warm bring-up | ~45 min cold vs ~15 min warm (cold caches add ~25 min) | warm | same-node P4D4, v0.5.21 | 2026-10-10 | info | experiment |
| First request on a cold aiter dir; decode cold JIT in PD | ~8 min; ~11 min | - | DCP4 kit, v0.5.22 overlay | 2026-10-21 | info | second-hand (notes of another campaign's DCP kit) |
| Cold Triton in the benchmark warm-up | first 150 s: 48 in flight, 0 returned; py-spy DP0 in `make_amdgcn`; then errors 0 | - | same-node P4D4, v0.5.21 | 2026-10-10 | info | experiment |
| ofg2h (same partial cache; the stale lock already existed) | PD warm-up timed out after 30 min (`asyncio.TimeoutError`); cause not measured (no py-spy of this attempt) | - | same-node P4D4, v0.5.21 | 2026-10-15 | void | experiment (cause: inference) |
| Stale aiter lock (ofg2h2), lock removed only | `ModuleNotFoundError: module_norm` | - | same | 2026-10-15 | rejected fix | experiment |
| Re-seed with `cp -an` (ofg2h3) | PD warm-up 61 s (prefill weight load 249.6 s) | >30 min timeout | same | 2026-10-15 | fixed | experiment |
| Two containers on one aiter dir | crash at first request (`module_gemm_a16w16_asm.so` missing, `module_custom_all_reduce.so` 0 bytes) | - | mixed + PD containers on one node | 2026-10-21 | fixed (per-slot dirs) | second-hand (same DCP kit notes, log read) |
| `TMPDIR` on NFS | `torch.fill_` SIGSEGV, "Failed to unbundle code object"; tmpfs `TMPDIR` passes; then 8/8 directed GPU RDMA checks pass at 40.11-42.44 GB/s | NFS `TMPDIR` | synthetic 8-expert GLM-5.2 P4D4 | 2026-09-23 | fixed (workaround) | experiment |
| Image re-ID on docker load | same tar -> different IDs on different nodes (e.g. one ID on most nodes, a second ID on three other nodes) | - | v0.5.21 image | 2026-10-13 .. 10-21 | info | experiment |
| Seeding a new node (`cp -a` of the aiter + Triton trees from a warm node) | ~831 MB copied; "saves ~30 min" (estimate from the cold/warm difference, not a paired measurement) | cold | v0.5.21 | 2026-10-12 .. 10-13 | kept | experiment |
| "Hung" warm-up | 23 min at `Start of pd disaggregation warmup`, `/health` 503; 4 `<defunct>` schedulers, DP controller 87 % CPU | - | same-node P4D4, v0.5.19 | 2026-09-22 | info | experiment |
| Weight-load straggler | 3 ranks ~230 s, 4th ~13 min (others in `dist_barrier_after_load`, py-spy); cold NFS load 670 s in the smoke run | - | decode-side kernel bench (two runs concurrent on GPUs 0-3 / 4-7, which may contribute) | 2026-10-08 | open | experiment |
| Triton cache inside the container | `TRITON_CACHE_DIR` unset, `HOME=/root`, cache at `/root/.cache/sglang/triton/`; 175 (notes) / 181 (environment record) compiled `.hsaco` found | - | same-node P4D4, v0.5.19, triton DSA | 2026-09-23 | info | experiment (live-process read) |
| Bring-up noise across nodes | prefill load_weight 56 s vs 370-392 s; scheduler_e2e 276-2,064 s; one PD warm-up 20 min 45 s vs 60-85 s elsewhere | - | same-node P4D4, v0.5.21 | 2026-10-15 | open | experiment |

Noise band: none applicable. These are durations and failure signatures, not rate measurements. The 61 s warm-up
after re-seeding is one run. Bring-up times varied 4-8x across nodes of the same class for unmeasured reasons.

## Mechanism (evidenced)

- Stale lock (py-spy + lock file read). In ofg2h2, schedulers DP1-3 were blocked in aiter
  `file_baton.wait <- mp_lock <- build_module` (layernorm `forward_hip` in the DSA indexer) on
  `/aiter-jit/build/lock_module_norm`, and DP0 was in a flydsl GEMM compile. The lock file was dated 07:47:27,
  i.e. before both the ofg2h warm-up (07:57) and the ofg2h2 warm-up (08:52). It contained the PID and host of the pf90b prefill, which had been killed during bring-up. The reused
  cache key held 4 prefill `.so` against 16 in complete caches: it had been wrongly marked as seeded. Removing the
  lock alone gave `ModuleNotFoundError: module_norm`, because the build had never completed. Why the first ofg2h
  warm-up passed 30 min is consistent with JIT builds during warm-up but was not measured.
- Shared dir across containers (log read). aiter logged "broke stale lock". The PID in the lock is not alive in the
  other container's PID namespace, so concurrent builds clobbered each other.
- PD warm-up is self-contained (code read): `_send_disaggregation_warmup_requests` (`http_server.py:2168`, v0.5.19)
  posts to the engine's own URL with `bootstrap_host=FAKE_BOOTSTRAP_HOST`. A stuck warm-up is never a P/D pairing
  problem; look at the engine itself (JIT, locks, dead children).
- `TMPDIR` on NFS: HIP logged `hip_fatbin.cpp:326 'Failed to unbundle code object'` before the SIGSEGV (native
  stack in `libamdhip64`). A differential (same image, GPU and 1,024-element fill; only `TMPDIR` changed) isolates
  `TMPDIR`. A short NFS bind path still failed. The COMGR/NFS mechanism is not established.

## Environment

See `items/env/environment.md`. In short: 8 x MI355X per node; `${IMAGE}` = SGLang v0.5.19 / v0.5.21 (later a
v0.5.22-dev overlay) ROCm image with aiter and Triton JIT, Mooncake RDMA (PR #4340 in v0.5.21 builds);
GLM-5.2-MXFP4 at `${MODEL_DIR}` (on shared NFS); caches under a writable root `${NODE_RW}` (node-local disk in some rounds, the shared NFS workspace in others; only
`TMPDIR` must be on tmpfs).

## Watch out

- A killed bring-up poisons the aiter cache: lock file plus partial modules. Re-seed; do not just delete the lock.
- Never mark a reused cache key as seeded without counting `.so` files against a reference cache.
- Cache keyed by local image ID: after `docker load` on a new node, or after a rebuild, check the ID and copy the
  seed under it, or the next bring-up is silently cold.
- One aiter dir per container (role / GPU slot). Its PID lock does not work across PID namespaces.
- The Triton default cache is inside the container: cold on every bring-up unless `TRITON_CACHE_DIR` is mounted.
- TileLang DSA kernels compile per `inner_iter` shape bucket at first use (~11 s each, up to 6 buckets per
  container). One compiling rank stalls all DP ranks. Pre-warm every bucket (a >2048-token prefix plus suffixes of
  roughly 16, 48, 96, 192, 384 and 600 tokens) before measuring. A long benchmark warm-up usually absorbs it; a short
  warm-up or a single-request TTFT test does not.
- `TMPDIR` on NFS: HIP SIGSEGV. Do not declare the node or GPU broken from that.
- Root-owned files from the container survive a user-level `rm` (partial and silent). Wipe through a throwaway
  root container, and check the directory is empty before using "cold cache" as an experimental variable.
- A reused node cache key also carried broken client caches (uv python missing `_sysconfigdata`). They were moved
  aside, not deleted.
- Decide "hang" from progress signals, not from a hunch: once a hang was called at 8 min when the known health time
  on that hardware was ~22 min. Dead `<defunct>` schedulers can sit behind a live HTTP server (`/health` 503).
- Run guards that look for decode batch lines must be armed after the benchmark's warm-up (~19 min without batch
  lines; code read of the AgentX client: every warm-up request uses max_tokens=1, so decode idles by design). A guard armed too early stopped a run in warm-up once.
- `--cuda-graph-max-bs 256` (P8D8 sweep) lengthens capture. Bring-up (25-35 min) is longer than a 20-min
  preemption-exempt window (`PreemptExemptTime=1200` s; see `cluster-preemption`).
- Open: cause of the per-node 4-8x bring-up spread, of the 20 min 45 s warm-up on one node with a complete cache,
  and of the weight-load straggler rank. The NFS/COMGR mechanism is also open.

## Open directions

GLM-5.2 durations here are priors, not rules. Not tried or not isolated:
- Cause of the ofg2h 30-min warm-up timeout (void: no py-spy of that attempt); of the 4-8x per-node bring-up spread;
  of the 20 min 45 s warm-up on a complete cache (GPU0-4 at 0 %, no error); of the weight-load straggler (two runs
  shared the node, which may contribute); the HIP/COMGR mechanism behind NFS `TMPDIR` (torch-before-Mooncake ordering
  was rejected as a fix).
- Seeding "saves ~30 min" is an estimate, not a paired cold/seeded measurement. Per-role roots on one node were
  precautionary (no collision shown there); the shared-dir crash is second-hand. The TileLang cache mount is untested.
- Graph-capture time as a function of the capture set was never timed on its own (only "max bs 256 lengthens capture").

Could flip on another model / hardware (inference): a JIT stack with AOT/prebuilt kernels, a lock that survives PID
namespaces, a cache keyed by content instead of local image ID, model weights on local disk, or a cluster without a
20-min preemption window would shrink or remove most of these costs.

If bring-up cost limits how many experiments fit, consider structural options (inference from sibling handoffs):
hold jobs instead of burst (`cluster-preemption`), a smaller capture set (`decode-max-running-graph-bs`; a coarse list
cost -8.9 %), patches as read-only overlays on a pinned image so its ID and cache stay valid (`runtime-patch-delivery`,
`version-migration`), and DiffID checks instead of tags (`image-provenance`).

Cheap analysis before a GPU run (or before calling a hang):
- Code read (LSP / serena): harness `engine.sh` cache keying; aiter `build_module` -> `mp_lock` -> `file_baton.wait`;
  sglang `_send_disaggregation_warmup_requests` (`http_server.py`); TileLang `inner_iter` bucketing in the DSA prefill.
- Upstream: no GLM-5.2 issue or PR was filed for this node; search aiter for `lock_module` / `file_baton` /
  `AITER_JIT_DIR`, Triton for `TRITON_CACHE_DIR`, ROCm for "Failed to unbundle code object".
- Logs / signals: `.so` count vs reference, `build/lock_module_*` and its writer PID, newest cache mtime, py-spy,
  `<defunct>` children, stage timestamps (weight load, capture, PD warm-up start/end).
- Unnecessary vs decisive: full count, no lock and fresh mtimes -> keep waiting, no relaunch; a lock with a dead writer
  or a short count -> re-seed directly; nothing changing, no compile frames, cold budget passed -> py-spy decides.

## Sources

- Default PD bench harness `engine.sh` and README §4 (AITER cache per image ID), `config.sh` (READY_TIMEOUT).
- Pack-up agentx-c40-realacc (2026-09-18), REPRODUCE §4; pack-up mtp-garbled-decode-rootcause (2026-09-18), REPRODUCE.
- Pack-up agentx-t2sweep-simacc (2026-09-20), REPRODUCE §2; pack-up p8d8 agentx-sweep (2026-09-20), notes §3 and poll log.
- Pack-up samenode-p4d4 agentx-c40 (2026-09-22), notes "Gotchas", harness shared-resource survey, config.
- Pack-up samenode-triton-idxshare c40-full (2026-09-23), notes, environment, working process round 0.
- Pack-up expert8-pd (2026-09-24), notes "Shared NFS temporary directory", round-000 README, bench-harness engine.sh.
- Teammate analysis of the prefill TileLang JIT stall (decode KV-aware MTP radix work, 2026-09-24), with py-spy
  stacks and a stall probe.
- Pack-up decode-side-prefill-shapes (2026-10-08), working process R3.
- Pack-up samenode-v0521 agentx-c44 (2026-10-10), REPRODUCE, poll, task spec; pack-up decode-transfer-kvcap (2026-10-13), TB3.
- Pack-up v0521-runshare-highconc (2026-10-14), REPRODUCE §3-4, harness analysis (a).
- Pack-up v0521-offloaderv2 (2026-10-15), notes §5; pack-up v0521-offloaderv2-highconc (2026-10-15), notes §1-2,
  `warmup_pyspy` script; pack-up offloaderv2-burst-c56c64 (2026-10-19), ledger 2026-10-15 09:20 UTC.
- Pack-up dcp4-pd (another campaign's DCP kit, 2026-10-22), notes §2; pack-up dcpx-xnode-dcp4decode (2026-10-22), REPRODUCE §1.
- Debug ledger 2026-10-15 and 2026-10-21 entries; run guard script of the llrepro campaign (2026-10-24).
