# notes - part 12 (what / why / how / context)

## Failure and fix timeline, 2026-12-05 (UTC)
Sources: `../../../mission.md` (lines 04:45Z..10:40Z), `results/nfs_v3158/crsuse2-m2m-v3-158/{combined.log,after_*.log,gate_idx*/,pd/go_*.log}`,
D server.log of alk9 (`results/run_dirs_logs_gz/alk9.d0.server.log.gz`).

| time | event | evidence |
|---|---|---|
| ~04:45Z | user: controlled A/B on one image: native vs Forge overlay (no AKLR) vs AKLR | mission.md |
| 04:45:56Z | overlay arm planned with overlay6_0523 (4 ops: mhc, smla, gemm, topk; topk .so built in-arm); MoE and indexer blocked | mission.md |
| 04:47:35Z | forge2 ports ab_overlay6 to 0.5.23 (`KFOV_COMPAT=0523`, `_compat_0523.py`): mhc/smla/gemm portable via compat shims; MoE not portable (aiter 285579b6 lacks presorted_moe/moe_mxfp4_aux/herd) | mission.md; `_compat_0523.py` docstring |
| 05:03:46Z | user: indexer = option (b): flydsl 0.4.2 inside D's overlay; clean per-op A/B (both arms flydsl 0.4.2) | mission.md |
| 05:15:56Z | overlay6_0523_idx / _idxoff published (private 1.0 top-k stack, flydsl 0.4.2; GPU-unverified) | mission.md |
| 07:40:14Z | **alk6** (overlay6_0523, rid 6) fails rc=2 in the in-arm topk build: `import aiter` with `AITER_JIT_DIR=$DST/jit` tries to JIT-build module_aiter_core (known from v3-182 12-04). Fix: `build_topk_0523.sh` seeds the JIT dir with the image's prebuilt aiter modules (`cp -n`), md5 e7373061 (07:42:08Z) | combined.log 301-304, go_alk6.log, build_topk_0523.sh comment |
| 07:41Z / 07:43:56Z | **gate_idx / gate_idx2 GATE_FAIL**: steps 2, 3, 5 fail to build (`kf10_vendor/include/sgl_kernel_kf10/utils.h:36: fatal error: 'source_location.h' file not found`); step 4 activation `KeyError('sglang')` raised inside importlib `_get_parent_path` | gate_idx2/c_smoke_idx.log lines 30-99, after_gate2.log |
| 07:44:46Z | **alk9** (overlay6_0523, 4-op, rid 9) launched; D died during startup 07:51:01Z | combined.log 305-310 |
| 07:46Z | forge2 fix: `source_location.h` added to the vendored headers (14 total), `smoke_idx_0523.py` runs activation first (85f7624c), GATE_READY written (07:46:54Z) | GATE_READY, mission 07:47:57Z |
| 07:53:18Z-08:39:01Z | **nax10** native arm (after_alk9.sh), then all.5way.md | after_alk9.log |
| 08:40Z / ~08:49Z | gate_idx3 GATE_PASS (08:41Z), gate_idx4 GATE_PASS | gate_idx3/4 gate_driver.log, gate_only_gate_idx4.log |
| 08:41:04Z | **alk7** (overlay6_0523_idxoff, rid 7) launched; D died during startup 08:45:50Z | combined.log 311-316 |
| 08:51:15Z | root cause of alk9/alk7 (forge2): `_ov_topk.py`'s fallback called the image `aiter.topk_gating` with 9 positional args (incl. `num_valid_rows`, present in aiter main's signature), the image 285579b6 function takes 3-8 -> `TypeError: topk_gating() takes from 3 to 8 positional arguments but 9 were given` at D startup (MoE topk call during warmup/capture). Fixed `_ov_topk.py` md5 65510dac; gate step (d) `smoke_topk_path_0523.py` (91eff55d) added so the gate exercises the production topk path; `smoke_idx_0523_run.sh` 83675811 | alk9 d0 server.log line 578, mission 08:52:11Z, OVERLAY_FILES.md |
| 08:51:46Z | **alk11** (overlay6_0523_notopk = 3 ops smla/mhc/gemm, rid 11) launched; done 09:37:45Z rc=0 | combined_20261205-085145.log |
| 09:37:53Z-09:40:11Z | **gate_idx5** (with step d) on a fresh copy of overlay6_0523_idx: GATE_PASS | after_alk11.log, gate_idx5/ |
| 09:40:12Z | **alk12** (overlay6_0523_idx = 5 ops, rid 12) launched; engines healthy 09:46:29Z; client 09:46:37Z-10:23:37Z; stopped 10:27:47Z | go_alk12.log |
| 10:38Z | node synced + cleaned + released | mission.md |
| 10:39:29Z | forge2 edits `_ov_smla.py` (bucket `smla_orig_big`) in the NFS overlay dirs (after the runs) | NFS mtime, OVERLAY_FILES.md |

## Gotchas (what / why / how / context)
- **Namespace-package activation** (what): sitecustomize hooks must fire on the first `sglang.*` submodule, not on `sglang`.
  Why: in the image, `find_spec("sglang")` from cwd `/sgl-workspace` returns the repo-root namespace package (loader None).
  How: ab_overlay5q fix (12-04), kept in ab_overlay6. Context: on 12-04 the overlay silently did nothing in the e2e.
- **Fallback signature drift** (what): a shim's fallback must call the image function with the image's signature.
  Why/context: alk9/alk7 died because the topk shim was written against aiter 581579ab/main (`num_valid_rows`). How to
  avoid: the gate must run the production call path of every op (step d), not only the Forge entries.
- **Vendored header closure** (what): when vendoring JIT headers, take the full transitive closure incl. quoted includes
  (`#include "source_location.h"` was missed by a `<sgl_kernel/...>`-only scan).
- **In-arm topk build needs a seeded JIT dir** (alk6): see build_topk_0523.sh comment.
- **Counters are capture-time** (what): kfov hits do not count graph replays. Use them to prove routing (which keys appear),
  not to weight time. The overlay's summarize.py totals the activation-time report; the last state dump is larger (gemm
  110,604 vs 484,202 in alk11) because eager calls continue after activation.
- **smla/indexer "orig" still runs Forge module code** (the checkout replaces the image modules by name); a true image
  fallback is impossible in one process (`_ov_smla.py`, `_ov_indexer.py` docstrings).
- **AKLR #515 preshuffle** changes the GEMM path of every AKLR arm; disable knob `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`
  (task brief; not exercised in these runs).
- **One run id per arm attempt**: combined.sh refuses a run id whose run dir exists on NFS; failed arms (alk6/alk9/alk7)
  consumed their ids.
- **D death detection**: chain_env.sh greps s3.log for "died during startup" etc. and fails the pass (12-04 alf2 lesson).

## Open questions (not answered by any measurement here)
- Run-to-run spread of this chain on this image (needs replicates).
- Whether topk + indexer add anything in e2e: alk12 vs alk11 is within <= 0.6% on most rows, but the two arms also differ in
  flydsl and compat/indexer shim files; the clean idx-off/idx-on pair (both flydsl 0.4.2) was not run.
- Why AKLR off (PR contracts disabled) is 9.5% better on TPOT p50 than native: candidates named in the logs are the #515
  preshuffled GEMM and AKLR-main schemas (hc_boundary, hc_boundary_post served in the off arm, `all.r6.off-on.md`); not separated.
- Per-op time share of each Forge kernel inside the e2e step on 0.5.23 (needs a D-side kernel trace of alk12-like runs).
