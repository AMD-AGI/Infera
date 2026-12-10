# Reproduce part 24

## Prerequisites
- One crusoe MI355X node from the machine pool (start only on "granted").
- The model weights and the NFS kits as in the top-level `../../REPRODUCE.md`.
- External inputs on crusoe NFS:
  - overlays `/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx2` (broken MX_QK) and `.../overlay6_0523_idx4` (fixed; manifest sha256 5fbeaa24...);
  - staged kits `/shared_nfs/yihou/aklr_node_20261204/gap_20261209b/` (v3b) and part 20's `force_20261208b/` (kit_force_v2).
- Secrets: crusoe ssh via the configured spur hosts; nothing else.

All commands run from the dev host. `launch.sh` copies the kit node-local and runs it detached.

## 1. validate3
`../22_smla_mxqk_fix/scripts/validate3_prestep/` (run_validate3.sh). Results: `results/gap_20261209_results/v3-117/validate3/`.

## 2. alk16 (overlay idx4, no AKLR)
```bash
K=<worktree>/yihou/dsv41_decode_kf_20261202/aklr_force_20261208/kit_force_v2   # part 20 kit
PASS="FORCE_DRY_OVL" FORCE_DRY_OVL=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx4 \
  bash $K/launch.sh <job> force_pass.sh <job> 16 "overlay table"
bash $K/wait_force.sh <job> 16       # exit 0 on FORCE_PASS_DONE
```
The same chain is in `scripts/v3117_next_20261209.sh`.

## 3. rid 15 gap pass
```bash
K=scripts/as_run/kit_force_v3b       # or the staged NFS copy gap_20261209b/kit_force_v3b
bash $K/launch.sh <job> calib_build_only.sh   # optional: CPU build next to a running pass (~4 min)
bash $K/launch.sh <job> gap_pass.sh <job> 15  # prep calib_build calib_smoke arms(on,forces) overlay table, ~2 h 50 min
bash $K/wait_gap.sh <job> 15                  # 0 DONE, 1 FAIL, 2 dead, 3 job end, 4 STALL
```
**Known bug in the as-run kit.** `calib/node/calib_build.sh` appends `FORK_SO=` to `image_facts.env` from the host. That file is root-owned, because the build container writes it, so the append fails (`Permission denied`) and the build "does not verify".

Workaround used on 2026-12-09:
```bash
docker run --rm -v <LCP>:/lcp --entrypoint bash <IMG> -c \
  "echo FORK_SO=<LCP>/build/lib/librocprofiler-sdk.so.1.5.0 >> /lcp/image_facts.env"
```
LCP was `/mnt/m2m_nobackup/yihou/aklr_node/calib_gap`. The later kit writes FORK_SO inside the container.

## 4. Release the node yourself when the waiter exits
The kit does not release the node. On 2026-12-09 the daemon released it 23 min after the end.
