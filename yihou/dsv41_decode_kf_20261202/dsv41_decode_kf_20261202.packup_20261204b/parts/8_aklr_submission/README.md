# Part 8: AKLR submission of the 5 DSv4.1 decode ops (incremental, 2026-12-04 ~08:00Z -> 15:48Z)

**Status: IN PROGRESS** (see `STATUS.md`). 5 draft PRs open + issue open; per-op GPU `aklr validate` PASSED on the
0.5.23 AKLR image; combined c320 2P1D e2e A/B (all-off vs all-on) still running on crusoe v3-221 (job 383883).
Earlier work (Forge rounds 1-2, overlay e2e, research inputs before 08:00Z): previous kit
`../../../dsv41_decode_kf_20261202.packup_20261204/` (infera commit 626535bab, branch dev/yihou/dsv41).

## What was done
1. Research (read-only, wf w29sy8pqc, done 09:20Z): `research/PLAN.md` + `aklr_process.md`, `change_map.md`,
   `sglang_need.md`. Finding recorded there: no op can serve via AKLR on the SGLang 1.0 nightly target today; CI and
   every DSv4 route are pinned to SGLang 0.5.23.
2. User decisions (~10:00Z): AKLR draft PRs first (one PR per op), only AKLR PRs unless strictly required, open an
   issue; then adapt/test on the newest AKLR-supported image (0.5.23). 10:34Z: AKLR e2e = the exact c320 2P1D AgentX
   config, only the image differs. 11:15Z: one combined test pass (all 5 merged locally, one validate, one c320 A/B
   all-off vs all-on) + per-op serving proof.
3. Issue AMD-AGI/AKLR#509 (09:44Z) asks maintainers about 1.0 nightly routes / 0.5.23 path / aiter.plugin / `ci:gpu`.
4. Port of 5 Forge ops to AKLR packages on 0.5.23 (wf wnqfq2a4s, clones under `/var/tmp/yihou/aklr_pr/<op>/AKLR`),
   adversarial review (`patches/REVIEW.md`), fixes (wf wxkzydpgc), re-review (same file, bottom section).
5. Draft PRs from fork `dorado269/AKLR` (base `main`, merge-base `61fb0fce4`):

| op | PR | head (= fork branch, verified `git ls-remote` 15:48Z) | commits | diffstat | review state |
|---|---|---|---|---|---|
| mHC boundary + norm | [#510](https://github.com/AMD-AGI/AKLR/pull/510) | `753e54610` dsv41-decode-mhc | 1 | 9 files +1232/-2 | no blocking defect by reading |
| MXFP8 GEMM | [#511](https://github.com/AMD-AGI/AKLR/pull/511) | `bdd656697` dsv41-decode-gemm | 1 | 11 files +1215 | no blocking defect by reading |
| sparse MLA decode | [#512](https://github.com/AMD-AGI/AKLR/pull/512) | `185aab284` dsv41-decode-smla | 3 | 9 files +1263/-9 | cross-call counter fixed (703629d65); baseline `kv_cache_layout` fixed (185aab284) after GPU fault |
| MoE EP4 (FlyDSL) | [#513](https://github.com/AMD-AGI/AKLR/pull/513) | `091875f20` dsv41-decode-moe | 2 | 4 files +646/-8 | kernel-less first commit fixed by FlyDSL kernel commit |
| DSA indexer | [#514](https://github.com/AMD-AGI/AKLR/pull/514) | `d37381b04` dsv41-decode-indexer | 2 | 9 files +2193 | sglang import replaced by aiter top-k; scope 8 layers; 2% e2e disclosed as unlikely |

All 5: draft, OPEN, 0 comments, 0 reviews, no labels; CI `code-lint` SUCCESS, `coverage-report` SUCCESS, GPU jobs
SKIPPED (no `ci:gpu` label). Live PR bodies equal `patches/<op>/PR_BODY.gh.md` byte-for-byte (checked 15:49Z).

## Key numbers (GPU `aklr validate --validators audit,bench`, 0.5.23 image, v3-221, 15:20-15:22Z, all 5 merged)
Source: `results/validate_v3-221/all.pr.20261204-151909/validation-report.log` (2 bench rounds per schema).

| op / schema | speedup range vs AKLR baseline | accuracy |
|---|---|---|
| mhc `302dc229` | 1.687-1.844, 1.808-1.984 | **8/11**, 10/10 |
| gemm n4608 k5120 / n5120 k2304 / n5120 k8192 / n1792 k5120 / n32768 k1280 | 1.086-1.227 / 1.133-1.730, 1.204-1.484 / 1.127-1.187 / 1.003-1.309, 1.042-1.201 / 1.047-1.264, 1.117-1.324 | all passed |
| smla `5072cd13` / `cc0f3d00` | 1.075-1.437, 1.000-1.181 / 1.106-1.432, **0.874**-1.187 | all passed |
| indexer plain / source / reindex | 1.716-2.707, 1.830-5.999 / 3.381-5.117, 4.002-7.375 / 1.232-1.397, 1.339-1.481 | all passed |
| moe `c670e725` | 1.020-1.125, **0.967**-1.071 | all passed |

audit passed (0 findings), bench passed (0 findings), RESULT `validate=0 check=0`. The mhc 8/11 accuracy appears in
every 11-workload mhc round so far (v3-136 13:37Z, 14:09Z, 14:40Z; v3-221 15:21Z); cause not investigated.

E2E (the PR acceptance bar is >= 2% with routes off vs on): **not measured yet** - see `STATUS.md`.

## Folder map
- `STATUS.md` - what is pending, where results will land, how to update this part.
- `REPRODUCE.md` - how to rebuild the branches from the patches and re-run validate.
- `patches/<op>/` - `git format-patch` of each branch vs `61fb0fce4`, `DIFFSTAT.txt`, PR bodies (all versions);
  `patches/README.md` - per-op what/why/fix history; `patches/REVIEW.md` - review + re-review.
- `results/` - `github/` (issue + PR JSON snapshots 15:49Z), `validate_v3-221/` (full report incl. measured schemas),
  `validate_v3-136/` (earlier rounds, schemas excluded), `cpu_checks/` (audit/pytest/precommit logs from porting),
  `bundle_20261204-151243.heads` + `merge_wt_*.merge_*.log` (the combined local merge `c5d8d2ae6`).
- `research/` - the 4 research docs (copied verbatim).
- `scripts/porting/` - schema generators / checkers written during porting and the review AST tools;
  `scripts/node_kit_subset/` - merge/stage/validate scripts of the AKLR node kit (copied; the e2e scripts belong to the
  AKLR e2e part).
- `notes.md`, `ASSETS.md`, `LARGE_FILES.md`.
