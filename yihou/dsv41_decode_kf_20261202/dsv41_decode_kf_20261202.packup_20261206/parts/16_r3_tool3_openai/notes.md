# Part 16 notes - setup traps, wrong turns, node state (what / why / how / context)

## T1. Image identity on the openai node: registry digest != local image Id
- **What:** first runner start 12:05:37Z stopped with "image digest differs from sha256:324984b5..." (`r3_t3ab.log`); the
  LOO attempt r3m at 16:57:19Z ended all 9 items in the same second with `ERROR: yihou-dsv41-t3r3o is not the pinned image`
  (`failed_loo_attempts/t3loo_r3m/r3m.log`).
- **Why (code read):** with the containerd image store the local `{{.Id}}` (sha256:10e5a766...) differs from the registry
  digest (sha256:324984b5...). The kit's `lib_t3.sh` line 25 compares `docker inspect -f '{{.Image}}' $CONTAINER` with
  `PINNED_DIGEST`. How r3m was launched (which PINNED_DIGEST) is not recorded; the log shows only the rc=2 lines.
- **How fixed:** `r3_t3ab_oai.sh` checks `{{.RepoDigests}}` against the registry digest, then pins the local `{{.Id}}`
  (script comment "12-05 (n04-29)"). r3n used the same container and succeeded.

## T2. Router top-k JIT build needs a seeded AITER_JIT_DIR
- **What:** runner starts 12:06:23Z and 12:08:31Z logged "topk build failed: A/B without topk" (X shrank to 5 ops; the two
  `absmr3o_*-gemm` smoke dirs). `r3_t3ab.log` lines 15-134: `start build [module_aiter_core] under
  /cache/aiter_topk_main/jit/build/...` -> `No module named 'module_aiter_core'` -> RuntimeError.
- **Why:** the build of the aiter-main top-k module points AITER_JIT_DIR at an empty cache dir, so aiter tries to JIT-build
  its own core module there and fails. Same failure seen on v3-182 (12-04) and on the 0.5.23 overlay build (packup_20261205).
- **How fixed:** before the build, copy the image's prebuilt `*.so` from aiter's default JIT dir into
  `/cache/aiter_topk_main/jit/` (`r3_t3ab_oai.sh` step 5; log line 143 "seeded from /sgl-workspace/aiter/aiter/jit: 140").
  The third start (12:10:01Z) built it; X runs then show `topk` hits.

## T3. check_hits.py false FAIL ("isolation {}") -> LOO STOP
- **What:** at 12:24:58Z the runner logged `check_hits B8/B32/B40 not clean`; the LOO wrapper r3l, which waits for
  "hit smoke OK", logged `STOP: main hit smoke not clean; LOO not started` (12:11:49Z on the stale earlier start, again
  12:25:11Z). The A/B itself continued (the runner only records HITS_BAD) and finished 12:55:23Z.
- **Why (code read + data):** `check_hits.py` globs `kfov_*.json`, which also matches the per-process `kfov_state_<pid>.json`
  files. Those have no `isolation` key (keys: pid, ppid, time, argv, flags, sitecustomize, ops, done, ready, patched,
  entries, hits, ...), so every state file adds a `kfov_state_<pid>.json: isolation {}` FAIL (`check_hits.log`: B8 33 of 38 files,
  B32 and B40 30 of 35 each, all of them `isolation {}`; `check_hits_ab.log` the same pattern). The summed hit keys themselves were the expected ones
  (e.g. B8: gemm, mhc_boundary/norm, moe_R192, smla_n48, idx_*, topk).
- **How to avoid:** exclude `kfov_state_*` in the glob (as `loo_table.py` does), or read the "hits" block by hand. Not
  patched in the overlay; the files here are verbatim.

## T4. Idle node time (4 h + 70 min)
- **What:** the A/B ended 12:55:23Z; nothing ran until the r3m attempt 16:57Z: about 4 h idle. The LOO r3n ended 17:30:54Z;
  the container was stopped and the request released 18:42:36Z: about 70 min idle (mission.md 16:57:05Z, 18:42:08Z; pool
  `released` event 18:42:36Z). Both gaps went unreported by the runner (mission.md: "unreported by forge2",
  "forge2 no report").
- **Why:** not established first-hand. The brief for this packup attributes it to background monitors expiring; this
  packup found no record that ties a specific monitor expiry to these two gaps.
- **How to avoid:** a waiter that reports on every terminal state (AB_DONE, STOP, rc != 0) plus the lead's own 10-min
  watchdog on the node's GPU use; re-arm monitors on expiry.

## T5. Request lease
Request created 03:44:53Z for the tool3 A/B; first job 37626 failed pool verification on n02-29 (docker_free 69G) and was
cancelled 06:52Z; job 37659 granted 11:58:33Z on n04-29 after the pool stopped one foreign GPU container on that node
(pool event `cleared-foreign` 11:57:00Z). Extended twice (request file `extended`: 11:24:46Z, 16:57:00Z; until 18:45Z),
released 18:42:36Z. Source: `../17_ops_20261205b/results/pool_events_openai_20261205_06.txt`, request JSON (part 17).

## Node state left on n04-29 (user decision 12-06: leave it)
- `/data/yihou/dsv41_sgl/models/DeepSeek-V4.1-Flash` (model copy, 476G per mission.md 18:42:08Z) and
  `/data/yihou/dsv41_decode_kf_t3/` (kit, overlay, `/cache` incl. the top-k .so, work dir `work_r3o`; whether r3l/r3m left a work dir is not recorded).
  Not re-checked at pack time (no node access was used by this packup).
- Containers: mission.md 18:42:08Z says "Container stopped"; whether `yihou-dsv41-t3r3o` / `yihou-dsv41-t3r3l` still exist
  (stopped) is not recorded. `r3_oai_clean.NOT_RUN.sh` would remove both by literal name.
- Since 12-06 10:24:23Z n04-29 is held again by the standing openai request t-1022132125-b0bf (lent to another dsv41
  session, notify infera-dsv41-0a; pool outbox). A run of the reproduction on that node can reuse the model copy if it is
  still there (the runner skips the copy when 48 shards and the byte total match).

## Data notes
- Realized accept 3.569 in all 17 measured runs (8 A/B + 9 LOO; A, X, Xi, Xt alike), so the step comparison is at equal
  accept. The 3 hit-smoke runs with OSL 32 show 3.667 (20 result files in the work-dir copy).
- kfov hit counters fire at eager warmup / graph capture only, not per replay (`overlay_ref/check_hits.py` docstring).
- A/B arms ran in mirrored order on one container; B8 and B40 have 1 run per arm. Run-to-run spread for X at B32 L128k:
  31.284-31.364 ms over 5 runs (2 A/B + 3 LOO, same container, ~5 h apart).
