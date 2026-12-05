# notes - part 13 (what / why / how / context). Times UTC.

## Node timeline (sources: results/nfs_results/results/crsuse2-m2m-v3-158/combined.log, mission.md, team-polls.md)
| node / job | window | runs |
|---|---|---|
| v3-221 / Spur 383883 (agentx) | 12-04 15:16Z-~18:20Z | validate 15:22Z PASSED; smoke nax3; r3 off/on/main (alf3/aln3/alm3); node cleaned + released (mission.md 18:20Z) |
| v3-158 / Spur 385614 (agentx), pool request r-1205114453-2d0e | 12-05 03:49Z-10:38Z | validate rid4 03:53Z; aln4 stop; aln5 + export; validate rid6 04:55Z; alf6/aln6/alm6; alk6/alk9/alk7 fail; nax10; gate_idx3/4/5; alk11; alk12; cleaned 10:38Z, released |

## Incidents
### 1. gpu-burn on all 8 GPUs (rule: GPUs 6,7 only)
- What: burn records exist for all GPUs 0-7 on v3-136 at 2026-12-04T14:36:22Z and on v3-158 at 2026-12-05T07:41:50Z
  (`results/gpuburn/crsuse2-m2m-v3-136/20261204T1436*-g{0..7}.jsonl`, `results/gpuburn/crsuse2-m2m-v3-158/20261205T0741*-g{0..7}.jsonl`).
- Why it matters: user rule (memory "gpu-burn only GPUs 6,7", restated by the lead 12-05): keep-busy burn may use only
  GPUs 6,7, never all 8, even for a gap; all-8 burn also collides with engines/validation starting.
- How fixed: kit `burn.sh` uses 6,7; `burn_until_weights.sh` stops only `yihou-gpu-stress-*` containers when
  `$MODEL/.complete` appears. Later burns on v3-158 (08:51Z) are on g6/g7 only (file names).

### 2. Stale run tag (v3-221, 12-04 15:23Z)
- What: smoke tag nax1 reused a v3-136 run dir on NFS -> stale s3.log -> smoke step stopped; node idle 15:23-15:41Z
  (mission.md 15:41:33Z line).
- How fixed: `combined.sh` preflight (lines 13-21 of the kit copy) refuses a run id whose run dirs already exist on NFS
  (exit 9, "REFUSE"). `after_alk11.sh` has the same guard for alk12.

### 3. Weights incomplete (v3-158, 12-05 03:53Z)
- What: A/B arm aln4 started right after validate and stopped "model incomplete" at 03:53:17Z (`pd/go_aln4.log`); the copy
  finished 24 s later; node idle 03:53-04:01Z until the lead relaunched rid 5 (team-polls.md 04:01:46Z).
- How fixed: `combined.sh` waits for `$MODEL/.complete` before the A/B (comment cites aln4).

### 4. Late / missing failure reporting
- What: alk9 (D died 07:51:01Z) and alk7 (D died 08:45:50Z) were not reported by the aklr-node teammate; the lead found them at
  08:51Z (mission.md 08:51:19Z "aklr-node did not report"). Earlier, on v3-136 12-04 13:49Z, the node was reported busy while
  idle (team-polls.md).
- Why: no watcher turned an arm's rc!=0 into a message. Pool refused an extension afterwards, so the overlay rerun had to fit
  in the remaining lease (alk11/alk12 did).
- How: lead polls the NFS `combined.log` / `pd/go_*.log`; run_ab.sh prints `STOP, arm <x> failed (rc=..)` lines that a poll can grep.

### 5. Overlay arm failures on the 0.5.23 image
- alk6 (07:40Z, rc=2): in-arm aiter top-k build failed (`results/run_dirs/s16-alk6-*/overlay_topk_build.log`: failed jit
  build module_aiter_core); mission.md 07:45Z calls it "known AITER_JIT_DIR bug"; fixed by forge2 (gate step a builds it first).
- alk9 / alk7 (rc=4): D died at startup: `/kfov6/_ov_topk.py` line 201 fallback passed 9 args to the image aiter
  `topk_gating()` ("takes from 3 to 8 positional arguments but 9 were given"; alk9 D log lines 574-578). The image aiter
  285579b6 has no `num_valid_rows`. Fixed by forge2 08:51Z (`_ov_topk.py` md5 65510dac); gate step (d)
  `smoke_topk_path_0523.py` exercises that path; gate_idx5 GATE_PASS 09:40:11Z (`gate_idx5/gate_driver.log`).
- gate_idx (first) GATE_FAIL 07:43:56Z: kf10 vendored headers missed `source_location.h`; activation KeyError('sglang')
  (mission.md 07:45:39Z).
- Consequence: `pd/all.5way.md` has no overlay column (alk9 died); the overlay numbers are in `all.r11.overlay.md`
  (3-op) and `all.r12.overlay.md` (5-op).

### 6. GEMM served 0 in rid 6 (#515)
See README section 4. Found 07:44Z by code read (mission.md 07:44:10Z). The knob to restore our route is
`AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`; that arm was not run. The PR would have to accept preshuffled weights or beat
aiter's preshuffled GEMM (mission.md); not decided.

### 7. Validate report base vs clone.txt (rid 4)
`validate/all.pr.20261205-035013/clone.txt` says `origin/main 13fecdce` but the report header says base `43c6b8b47640`:
the merged head c5d8d2ae was built on 43c6b8b4; clone.txt records the main fetched in the container. The rid 4 / rid 5
AKLR code therefore lacks #515 (git merge-base check in the mirror), which is why aln5 still served GEMM.

## Interpretation limits (suspend, don't conclude)
- single runs; arm order fixed (off -> on -> main, then native, then overlays) on one node; time-of-run effects not measured.
- aklr_off vs native: off still loads AKLR (main's hc_boundary schemas serve in both arms, preshuffled GEMM in r6); the
  +1.9% tok/s / -9.5% TPOT of off vs native is not attributable to our PRs.
- kfov counters in `all.r1{1,2}.overlay.md` count graph-capture forwards per bucket, not replays (mission.md 10:40Z).
- smla rid 6: 32 not_qualified + 12 inaccurate + 236 no_workload points; which serving rows these are is in the D log trace
  (`d0_server.log.tgz`), not tabulated here.

## Scratch written outside this part by this packup
None. This packup copied only (cp -a, tar streams, git format-patch, gh read-only). Inside this part, after copying, the kit
directory and KIT_LATEST were moved from `results/nfs_results/` to `scripts/` (own copies, not originals).
