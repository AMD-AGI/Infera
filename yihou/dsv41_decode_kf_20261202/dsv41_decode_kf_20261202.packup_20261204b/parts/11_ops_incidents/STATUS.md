# STATUS (as of 2026-12-04 ~15:50Z) - IN PROGRESS

| item | state | where results will land | owner |
|---|---|---|---|
| v3-221 job 383883 (AKLR c320 A/B, agentx, r-1204231049-2b9d) | RUNNING. validate PASSED 15:22Z; combined 'smoke ab' rid 3 relaunched 15:41Z; util 0.0% at 15:48Z under excuse to 16:01:37Z | AKLR part of this packup; NFS `/shared_nfs/yihou/aklr_node_20261204`; local kit `/var/tmp/yihou/aklr_node/` | aklr-node |
| v3-194 job 383145 (Forge round 3, oai, r-1204165418-94dd) | RUNNING; lease to 20:54Z, wall 21:15Z; util avg ~31% at 15:48Z | NFS `/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/STATUS.md` + per-op dirs; Forge part of this packup | forge2 |
| /home/yihou quota | 76% (25G free) at 15:48Z; cause of the ~23G freed after 10:40Z unknown | - | lead |
| pool rule "one crusoe node at a time" | takes effect after both jobs above end | memory crusoe-one-node-at-a-time | lead |

Update this part when the two jobs end:
1. Add release time + cleanup evidence (no yihou containers, node scratch removed) to the README node table.
2. `grep -E 'r-1204165418-94dd|r-1204231049-2b9d' /home/yihou/machine-pool/events.log` and append the lines to
   `results/pool_events_dsv41_20261204.log` (re-extract; do not hand-edit).
3. Re-copy `/home/yihou/machine-pool/util-scan.json` as a new timestamped snapshot.
4. Re-run REPRODUCE step 4 (df) and record.
