# Part 22: smla MX_QK root cause and the c02_exact64 fix (2026-12-09, openai GPU)

**Time:** 2026-12-09 ~09:48-12:17Z (forge2; GPU runs on openai node smci355-ccs-aus-n06-33). **Status:** root cause found and
a 2-line fix measured per-op on GPU; the formal `aklr validate` of PR / F1 / fix did NOT run (moved to the next crusoe run).
Nothing pushed or committed in the AKLR clones.

## Purpose
Part 21 found that smla rows 180/192/240 (the round-3 scaled-e4m3 Q.K path, `_MX_QK_ROWS`) fail AKLR validate at ~5 dB output
SQNR (floor 25 dB), while a CPU emulation of the intended arithmetic gives ~36 dB. This part localizes the fault on GPU (M1-M3
of `../21_smla_aklr_gap/smla_aklr_gap.md`), fixes it, and times the fix against MX on (shipped) and MX off (F1).

## Root cause (first-hand: code read + GPU A/B below)
The MX path writes the raw K bytes and the per-32 K scales to LDS only under `fmt.EXACT`. `EXACT` required `USE_BUFFER_LOAD`.
KV pools larger than 2 GiB take the 64-bit gather (no buffer loads), so `EXACT` is off and MX_QK reads LDS that was never
written. Forge round 3 benchmarked small pools, where buffer loads are on, which hid it. AKLR validate (and production D) uses
full-size pools.

## Fix: c02_exact64 (two lines in sparse_mla.py; `patches/c02_exact64.diff`)
- `EXACT = ... and (USE_BUFFER_LOAD or cfg.MX_QK.value) ...` (was `and USE_BUFFER_LOAD`): MX_QK programs take the EXACT staging
  on > 2 GiB pools too.
- `_dsv4_scales`: `if fmt.NARROW_SCALE and not fmt.USE_BUFFER_LOAD and not fmt.EXACT:` (EXACT already gathers per-piece scales,
  so the narrow-scale unpack must not run again).
Full candidate files: `candidates/c00_orig/` (shipped, = PR #512 head 061ebd0e3 kernel) and `candidates/c02_exact64/`.

## GPU evidence (openai smci355-ccs-aus-n06-33, slurm job 37932, pool request r-1209175043-dcab, GPU 4,
image `lmsysorg/sglang@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5` = v0.5.23-rocm10-mi35x;
torch 2.11.0+rocm10.0.0, hip 7.15.26333, MI355X gfx950). Tool: `scripts/smla_mxqk_check/mxqk_check.py` via `loop_oai.sh try`.

| check | result | source |
|---|---|---|
| shipped kernel, full pool, inv_rope, extra page size 128/256/64 | MX on 5.0-5.15 dB (MX off 51.4 dB) | results/cand_results_l2_l3_121120/l2/try_c00_orig.* |
| shipped kernel, full pool, plain | MX on 4.60-4.62 dB (MX off 53.1 dB) | results/cand_results/try_c00_orig.* |
| shipped kernel, small pool | MX on 36.7 dB (passes) | l2/try_c00_orig.* (`small` rows) |
| M3 Q-chunk ablation | each of q_c0/q_c1/q_c2 ~9.3 dB; q_no384 (Q dims 0-383 zeroed) gives on == off (SNR on vs off = inf) | l2/try_c00_orig.jsonl |
| M2 kexp127 (all K scales 1) | MX on 1.6 dB | l2/try_c00_orig.jsonl |
| fix c02_exact64, full + small pool | MX on 36.0-36.7 dB (inv_rope 36.65-36.72, plain 36.03-36.06) | results/cand_results/try_c02_exact64.*, l2/try_c02_exact64.* |
| F1 (MX off) | 51-53 dB | every row's `mx_off` |
| timing (AKLR clock) | fix MX on: inv_rope 53.2-58.0 us, plain 48.1-52.0 us; F1 (off) 4-5% slower than fix; shipped broken kernel 2-3% slower than fix | results/timing_summary.md |

(The task brief quoted fix inv_rope as 53.2-57.7 us; the per-trial log maximum is 57.98 us at row 240 t1; medians 53.3-57.6.)
`results/cand_results/` and `cand_results_l2_l3_121120/l3/` are the same L3 run (byte-identical jsonl).

## Earlier GPU attempt m1 (FAILED, kit 102029): `results/m1_failed_102029/`
- validate lanes rc=2: `aklr validate` needs a git repo (`git rev-parse --show-toplevel`), and the tree came from a tar archive with
  no `.git`. Fixed in the later kits' `run_in_ctr.sh` (git init + commit in the unpacked tree) and in `validate3.sh`.
- mxqk lanes rc=0 but useless: an `output=None` bug in `mxqk_check.py` (every row `base on None dB`). Fixed in later kits.

## Patches (`patches/`; what / why / status in `notes.md`)
- `aklr_f1/aklr_f1.diff` (sha256 868b724b...; branch `dsv41-smla-f1-nomx`): F1, `_MX_QK_ROWS = frozenset()` + new schemas + negative
  control test. Audit report in `aklr_f1/audit/`.
- `aklr_mxfix/aklr_mxfix.diff` (786 KB, sha256 117d4905a514795d95ed9611c3d511b4e7647430b354ad04479aac667945b7a4; branch
  `dsv41-smla-mxqk-fix` off 061ebd0e3): c02_exact64 in AKLR. Schemas renamed by content hash: inv_rope 9312457f -> ca6f2449,
  plain 7052455b -> 3cc8e8e3; adds `tests/.../test_dsv4_sparse_decode_mx_exact.py`. Audit 0 findings (`aklr_mxfix/audit/`);
  pytest 647 passed / 345 skipped (reported by forge2; the pytest log is not in this packup).
- `overlay_idx/`: overlay diffs. `overlay6_0523_idx2.diff` (topk2tab JIT temp-file race fix, + `apply_fix.py`,
  `test_write_once_race.py`); `overlay6_0523_idx3_f1.diff` (F1 in the overlay; captured 2026-12-09 by diffing idx2 vs idx3 on
  crusoe NFS); `overlay6_0523_idx4.diff` (idx2 -> idx4: c02_exact64 in the overlay). Manifests `manifests/idx{2,3,4}_nfs.sha256`;
  idx4 manifest sha256 5fbeaa24bccb48f9fb42e0359d88cd23de33cbb5718043478d22bc68ea349a70 (verified).
- NFS overlay dirs (reference only, crusoe): `/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx{2,3,4}`.

## Large files referenced, not copied (> 4 MB)
| path | bytes | sha256 |
|---|---|---|
| /perf_apps/yihou/dsv41_decode_kf/mxqk_cand_20261209/v_all/aklr_pr_061ebd0e3.tgz (PR #512 head tree) | 17771401 | 17e480f9ae9a2c2bfb48b3dc31039c23d8ff30668977f9653ed8f14ca3414c18 |
| /perf_apps/yihou/dsv41_decode_kf/mxqk_cand_20261209/v_all/aklr_f1.tgz (F1 tree) | 18180903 | 328ce154dcd5604fd40f8e6bf169e9b367675843557460dba3d0c634e5150c46 |
| /perf_apps/yihou/dsv41_decode_kf/mxqk_cand_20261209/v_all/aklr_mxfix.tgz (fix tree; also v_mxfix/) | 18179357 | 6e1a0d2e2441cd6db70ec2804f6554abbbfcc85966fb659d1cca8167d97419fa |
The same three archives are copied in `/shared_nfs/yihou/aklr_node_20261204/mxqk_validate3_20261209/v_all/` (same hashes,
SHA256SUMS) and the PR/F1 ones in every `mxqk_kit_20261209-*/` dir (`archives.sha256`).

## Kits (on /perf_apps/yihou/dsv41_decode_kf/)
- `mxqk_kit_20261209-121548` (latest): its `kit/` is byte-identical to `forge/smla_mxqk_check/` and is copied as
  `scripts/smla_mxqk_check/` (+ `archives.sha256`, `AKLR_PR_COMMIT` = 061ebd0e34326124045fe79969960276990fc445; dry-run logs
  under `dryrun/`, generated tmp trees not copied).
- Earlier, referenced only: `-094852`, `-095415` (not in the brief; also on disk), `-102029` (m1 run), `-120314`, `-120712`.
  `-120712` -> `-121548` changed only `run_in_ctr.sh` (git init for validate).
- Candidate `c01_pf3` (prefetch 3 for MX_QK) exists in `mxqk_cand_20261209/` with no results; not copied.

## Reproduce
1. Candidate loop (openai node host, GPU not 6/7): `TAG=<t> KITN=<staged kit> CANDN=/perf_apps/yihou/dsv41_decode_kf/mxqk_cand_20261209
   GPU=4 bash scripts/smla_mxqk_check/loop_oai.sh start`, then `... loop_oai.sh try c00_orig <mxqk_check args>` and
   `... try c02_exact64 ...`, then `loop_oai.sh stop`. See `scripts/smla_mxqk_check/README.md`. The exact `try` argument
   strings were not saved; the jsonl headers/rows record what ran: L2 = schema inv_rope, rows 180/192/240, c00 2 trials /
   c02 1 trial, extra page size 128 (cases base, q_no384, q_c0-2, kexp127), 256 and 64 (c00 only; base), small pool (base);
   L3 = schemas inv_rope + plain, rows 180/192/240, 3 trials, page size 128, base case with timing.
2. Formal validate (pending, crusoe): `RES=<dir> GPU=0 bash scripts/validate3_prestep/run_validate3.sh` from
   `/shared_nfs/yihou/aklr_node_20261204/mxqk_validate3_20261209/` (it checks `SHA256SUMS`, copies v_all/ to a node-local
   `/mnt/m2m_nobackup/yihou/mxqk_validate3_<ts>`, runs container `yihou-dsv41-mxqk-v3` with `scripts/v_all/validate3.sh`).
   Refuses to run off a crusoe compute node unless FORCE_HOST=1.

## Status / next
- The formal `aklr validate --validators audit,bench` of PR / F1 / fix did NOT run: n06-33 lost ssh at ~12:12Z
  ("pam_slurm_adopt: no active jobs") and the request was released ~12:17Z. Moved to the next crusoe run as the validate3
  pre-step of part 23.
- Nothing pushed or committed in the AKLR clones (branches `dsv41-smla-f1-nomx`, `dsv41-smla-mxqk-fix` are local).
- Incident (dev host root-owned dir): see `notes.md`.
