# Part 22 notes (what / why / how / context)

## Small-pool benchmarks hid a wrong-result bug
- What: MX_QK at rows 180/192/240 was correct on small KV pools (36.7 dB) and wrong on full pools (~5 dB).
- Why: the pool size selects the load path. Pools > 2 GiB use the 64-bit gather instead of buffer loads; `EXACT` required
  `USE_BUFFER_LOAD`, and only the EXACT path stages MX_QK's raw K bytes and per-32 scales in LDS.
- How to avoid: any accuracy/timing check of a kernel with load-path variants must include a pool size above 2 GiB (the
  production D pool and AKLR validate both are). Forge round 3 used small pools.
- Context: part 21 (CPU emulation 36 dB vs validate 5 dB). Measured here: M3 q_no384 (no fp8 Q.K) gives MX on == off; each
  Q chunk alone ~9.3 dB; M2 kexp127 1.6 dB; small pool 36.7 dB. The `EXACT` code read plus the c02_exact64 A/B (5 -> 36 dB on
  full pools) is the evidence for the root cause.

## m1 failed twice over (kit 102029)
- `aklr validate` needs a git repo; trees unpacked from `git archive` tarballs have no `.git` -> rc=2. Later kits and
  validate3.sh run `git init` + commit in the unpacked (new) dir first.
- `mxqk_check.py` had an `output=None` bug (`assemble_call` left the optional output unallocated; SNR printed as None). Fixed in kit 120314 (`ensure_output`).

## Formal validate not run
- n06-33 lost ssh at ~12:12Z ("pam_slurm_adopt: no active jobs"); request r-1209175043-dcab released ~12:17Z. The
  validate of PR / F1 / fix (validate3) moves to the next crusoe run (part 23 pre-step). The fix's accuracy is per-op
  evidence from mxqk_check against the contract Reference, not AKLR's own validate verdict.

## Incident: root-owned dir on the dev host (not deleted)
- What: a docker self-test of `run_validate3.sh` on the dev host smc300x-ccs-aus-a16-19 auto-created
  `/mnt/m2m_nobackup/yihou/mxqk_validate3_20261209-122309` (owner root, subdirs cache/ cand/ out/, created 2026-12-09 12:23Z).
- Why: not established in this packup (the exact self-test command line is not recorded here). The committed
  `run_validate3.sh` has a host guard (`crsuse2-m2m-*` unless FORCE_HOST=1).
- Status: left in place; inside a yihou dir but root-owned, so removing it needs root/docker. The user decides.

## Process note for this packup
- The idx3 F1 overlay diff was not on the dev host; it was produced read-only on a crusoe login node via
  `spur_remote.sh` (`diff -u overlay6_0523_idx2/... overlay6_0523_idx3/...`). A raw capture of that output also sits at
  `/var/tmp/yihou/idx3_f1_diff.capture` (created by the packup agent; not deleted).
