# REPRODUCE / how to resume (incremental kit 20261204b)

Everything up to 2026-12-04 ~08:00Z: `../dsv41_decode_kf_20261202.packup_20261204/REPRODUCE.md`. That includes the
baseline c320 2P1D e2e (Part C), tool2/tool3, Forge rounds 1-2 and overlay5q. This file only orders the steps added on
12-04. The exact commands are in each part's REPRODUCE.md.

Prerequisites: `secrets.md` (Spur access via the machine-pool skill, GitHub access to AMD-AGI/AKLR and
dorado269/*, and the Forge gateway env file). Nodes come only from a pool grant (`machine-pool` skill). Since 15:28Z the
rule is at most one crusoe node at a time.

## 1. Refresh the running parts (read-only, copy only)
1. **AKLR c320 A/B (part 9).** See `parts/9_aklr_node_validation/STATUS.md` "To update this part later". In short: pull
   `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-221` with
   `~/.claude/skills/machine-pool/scripts/spur_remote.sh '<tar cf - ...>' | tar xf -` into `results/nfs_results/`.
   Then copy the small files of run dirs `s16-{alf3,aln3}-2p1d4-stickyp2-mr1024-m085d084[-c320]` and fill the README
   off/on table. Node-local files need base64 between markers: plain `tar` through `spur exec` arrived corrupted.
2. **Forge round 3 (part 10).** See `parts/10_forge_r3/REPRODUCE.md` section A (one tar pull of
   `/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3`) and `STATUS.md` (pending items and landing paths).
3. **AKLR PRs (part 8).** Re-snapshot with `gh pr view 510..514 --repo AMD-AGI/AKLR --json ...` and
   `gh issue view 509` (`parts/8_aklr_submission/STATUS.md`).
4. **KB PRs (part 7).** `gh pr view 16..20 --repo dorado269/infera_knowledge` (`parts/7_kb_handoffs/STATUS.md`).

## 2. Re-run from scratch (pointers)
| step | where |
|---|---|
| Re-seal / back up / promote / release the 5 KB handoffs | `parts/7_kb_handoffs/REPRODUCE.md` |
| Rebuild the 5 AKLR op branches from patches; CPU checks (audit, pytest, pre-commit, export check) | `parts/8_aklr_submission/REPRODUCE.md`, `patches/<op>/` |
| Merge all 5 locally (`merge_all.sh`), stage the bundle, run `aklr validate` + native smoke + c320 A/B on one node (`combined.sh smoke ab`) | `parts/9_aklr_node_validation/REPRODUCE.md`, `scripts/kit/` |
| Swap round-3 Forge bests into the AKLR branches ("Round-3 swap" in `merge_all.sh`) | `parts/9_aklr_node_validation/STATUS.md` (not started) |
| Forge round 3 from the round-2 HEADs (`kit_r3`), and the round-3 tool3 A/B (`r3_t3ab.sh`, `ab_overlay6`) | `parts/10_forge_r3/REPRODUCE.md` B and C |
| Disk cleanup with literal paths and 3 review passes | `parts/11_ops_incidents/REPRODUCE.md` (record only; do not rerun `del_20261204.sh`) |

## 3. Things that must be true before a node run (from `notes.md`)
- The AKLR e2e must differ from the native c320 config only by the 6 image-forced differences
  (`parts/9_*/README.md`). Check the resolved image in `s3.log` (`img=`) for every engine before trusting an arm.
- Use a fresh run id or tag per node: `combined.sh` now refuses a run id whose NFS run dirs exist.
- Mount the measured schemas from the validate report on D (`AKLR_MEASURED_DIR`). Validate does not write them back.
- Set `safe.directory` (GIT_CONFIG_* in `env.sh`) for the root-owned checkout, otherwise "no contract ids".
- In the 0.5.23 image, `pip install fastokens==0.3.7` through PD_PRE (forced difference #6).
