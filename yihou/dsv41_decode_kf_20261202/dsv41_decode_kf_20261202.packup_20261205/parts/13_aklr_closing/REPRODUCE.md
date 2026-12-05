# REPRODUCE - part 13 (AKLR closing)

All commands were run from the infera workstation; GPU work runs on a held crusoe MI355X node (8 GPUs) through the node kit.
Kit = `scripts/kit_20261205-085319/` (NFS `/shared_nfs/yihou/aklr_node_20261204/kit_20261205-085319`, named in
`/shared_nfs/yihou/aklr_node_20261204/KIT_LATEST`). Node layout: `env.sh` (LOC=/mnt/m2m_nobackup/yihou/aklr_node, RES,
MODEL=<LOC>/models/DeepSeek-V4.1-Flash, IMG = the AKLR 0.5.23 image digest). Earlier steps (how the node kit was built, the
6 image-forced differences, v3-136 runs): `../../../dsv41_decode_kf_20261202.packup_20261204b/parts/9_aklr_node_validation/REPRODUCE.md`.

## 0. Prerequisites
- A crusoe node held via the machine-pool skill (one crusoe node at a time, user rule 12-04 15:28Z). Burn only GPUs 6,7.
- Weights: copied node-local by `node_prep.sh` from crusoe NFS (source path in `env.sh`); engines must wait for
  `$MODEL/.complete` (combined.sh does since 12-05; see notes.md "weights incomplete").
- Secrets: none beyond the crusoe ssh/spur access (machine-pool skill) and `gh` auth for the PR snapshots. Docker Hub pull is
  anonymous (`env.sh` comment). No token is stored in the kit.

## 1. Rebuild the AKLR branch merge
```bash
# one clone per op: base AMD-AGI/AKLR main merge-base 61fb0fce43f81f892e4e28ade66fdd7e826a76a9
git clone https://github.com/AMD-AGI/AKLR.git && cd AKLR && git checkout -b dsv41-decode-mhc 61fb0fce4
git am ../patches/mhc/*.patch            # same for gemm smla moe indexer (or fetch fork dorado269/AKLR branches dsv41-decode-<op>)
# heads must equal: mhc ddc56a8ee, gemm 600448ee5, smla 061ebd0e3, moe 95d358ca2, indexer 9626d36fa
```
Then the kit's `merge_all.sh` merges the 5 branches onto current AKLR main into `local/dsv41-all` and writes a bundle
(rid 6 used merge 648f7597 on main 13fecdce; `results/local_merge/bundle_20261205-045217.heads`).

## 2. Validate + A/B (rid 6 shape)
```bash
K=scripts/kit_20261205-085319
bash $K/merge_all.sh                                  # HERE: local/dsv41-all = main + 5 branches (new worktree of the mirror)
bash $K/stage_src.sh                                  # HERE: push bundle (main + fork branches) to NFS src/, new names only
bash $K/launch.sh <job> node_prep.sh                  # image pull, weights copy, prep/ files
bash $K/launch.sh <job> combined.sh <job> "validate ab" 6
#   validate: validate_op.sh all pr 0-7 (aklr validate --validators audit,bench vs origin/main)
#   ab: pd/run_ab.sh <job> all 320 6 "off on" -> arm main auto-added when the on arm served main schemas
```
Prerequisite of `merge_all.sh` / `stage_src.sh` (added by the top-level verify pass, from `merge_all.sh` line 11): they expect
a bare mirror at `/var/tmp/yihou/aklr_node/mirror` and a python at `/var/tmp/yihou/aklr_pr/mhc/venv/bin/python` (override with
`PY=`). Both are workstation scratch, not in this kit (LARGE_FILES.md section 4). On a fresh machine create the mirror with
`git clone --mirror https://github.com/AMD-AGI/AKLR.git /var/tmp/yihou/aklr_node/mirror` and fetch the fork branches
`dsv41-decode-<op>` from `https://github.com/dorado269/AKLR.git` into it (or `git am patches/<op>/*.patch` as in section 1).
Output: `$RES/pd/all.r6.{off-on,main,3way}.md` synced to `/shared_nfs/yihou/aklr_node_20261204/results/<host>/pd/`.
Run ids must be unused on NFS (`combined.sh` refuses otherwise).

## 3. Native and overlay arms (rid 10, 11, 12)
```bash
# node side, inside after_alk9.sh (launched with launch.sh): bash $K/pd/run_ab.sh <job> native 320 10 native  -> native.r10.native.md
OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_notopk bash $K/launch.sh <job> combined.sh <job> overlay 11
# full 5-op: after_alk11.sh runs gate_only (gate_idx5: topk build, kfov5 smoke, idx smoke, step d topk-path smoke) then
OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx  combined.sh <job> overlay 12
bash $K/launch.sh <job> after_alk9.sh <job>   # waits for combined.sh, runs native r10, writes pd/all.5way.md (native/off/on/main columns)
```
The overlay (mounts.txt + env.txt in OVL_DIR, D only) comes from forge2's `forge/ab_overlay6` + `forge/port0523`; its
reproduction belongs to the Forge-overlay part of this packup. `_ov_topk.py` must be md5 65510dac or later (notes.md).

## 4. Summaries from the copied results (offline)
```bash
python3 -I scripts/tools/summarize_validate.py results/nfs_results/results/crsuse2-m2m-v3-158/validate/all.pr.*/validation-report/report.md
# preshuffle evidence (results/preshuffle_evidence.txt):
for d in results/run_dirs/s16-*/d0_server.log.tgz; do echo "$d $(tar xzf $d -O | grep -c 'mxscale bpreshuffle') $(tar xzf $d -O | grep -c mxfp8_linear)"; done
gh pr view 512 -R AMD-AGI/AKLR --json headRefOid,commits     # PR heads
```

## 5. AKLR export (rid 5)
`EXPORT=1` (+ `ARMS=on`) passed through launch.sh to `combined.sh <job> ab 5`; go_cru_aklr.sh then runs
`python3 -m aklr export --from /aklr_export --to /out/schemas --language ${EXPORT_LANG:-triton}` in the image (pd/go_cru_aklr.sh:59-63); output `results/.../crsuse2-m2m-v3-158/export/s16-aln5-*/` (export2.log =
the run with the fixed `--language`; 21 kernel-less schemas, "480 calls had no point").
