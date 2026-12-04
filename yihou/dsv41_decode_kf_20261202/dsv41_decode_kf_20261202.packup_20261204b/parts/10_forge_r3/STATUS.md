# STATUS - Forge round 3 (IN PROGRESS) - snapshot 2026-12-04T15:48Z

Node crusoe `crsuse2-m2m-v3-194`, spur job 383145, lease end ~20:54Z (mission.md 09:20Z; = the request lease). Pool ledger (verify pass): Slurm start 09:15:57Z,
11.99 h wall (~21:15Z), pool expected_end 21:10:57Z. Campaigns started
09:37-09:41Z with `--max-hours 10`; forge.log "remaining" at ~15:40Z: mHC 252 min, GEMM 238 min, smla 244 min
(i.e. the Forge loops would stop ~19:35-19:55Z, before the lease end). Source: `results/nfs_forge_status_r3/STATUS.md`
(monitor tick 15:46:14Z), `live/*/state/logs/forge.log`, `remeasure/REMEASURE.log`.

## Per-op best so far (independent sealed re-measure on GPU 3, cumulative vs production baseline)

"vs r3-start" = vs the round-2 best that round 3 started from (BEST_FROM, final_r2_20261203). Forge score = the campaign's
own mean_case_speedup vs its start commit (search score, not the sealed number).

| op | phase | r3-start | best HEAD so far (re-measured) | S / M vs production | vs r3-start S / M | Forge score | rounds/KEEP | hand-off bar 1.5x | 2x |
|---|---|---|---|---|---|---|---|---|---|
| mHC boundary | FORGE (GPU 2) | 9046a06 (S 1.782 / M 1.749) | 2870e64 (iter-17) | 1.998 / 1.926 | 1.121 / 1.102 | 1.1131 | 17/14 | met both bins | not reached (S 1.998 is 0.002 short) |
| sparse MLA | FORGE (GPU 1) | c6cbc1b (1.450 / 1.539) | 442c518 (iter-7) | 1.479 / 1.570 | 1.020 / 1.020 | 1.0156 | 8/3 | bin M only | no |
| dense MXFP8 GEMM | FORGE (GPU 0) | fad269a (1.140 / 1.167) | ddd1583 (iter-18) | 1.163 / 1.179 | 1.020 / 1.010 | 1.0108 | 19/3 | no | no |
| routed MoE | WAIT_DATA since 09:36:03Z (GPU 4) | - | none | - | - | None | 0/0 | - | - |
| DSA indexer | WAIT_DATA since 09:36:03Z (GPU 5) | - | none | - | - | None | 0/0 | - | - |

All re-measures: correctness True. Noise column per line in `results/nfs_forge_status_r3/remeasure/REMEASURE.log`
(1.03-1.23). Min-case numbers per HEAD in `results/nfs_forge_status_r3/STATUS.md`. mHC per-bin max so far:
S 1.9979 (2870e64), M 1.9262 (2870e64). Full per-HEAD list: `results/per_op_best_20261204T1548Z.md`.

## Open observations (recorded, not diagnosed)
- MoE and indexer phase.txt still `WAIT_DATA .../forge/kfcap/DONE` at 15:46Z (6 h 10 min). kit.env `DATA_WAIT_MAX_S=28800`
  -> the wait would end ~17:36Z. `r3_node_prep.sh` (stages kfcap_v3121 and writes DONE) logs to
  `forge_status_r3/r3_node_prep.log`; that file does NOT exist on NFS at 15:48Z. Whether it was run is not known from here.
- `forge_status_r3/brief_say.log` (written by `round3/r3_brief_say.sh`) does not exist; the synced `events.jsonl` of
  mHC/GEMM/smla contain no `operator_message*` event. Whether the round-3 briefs reached the campaigns is not known.
- GPUs 0-5 showed 0 % use at the 15:46:14Z rocm-smi sample (single sample; GPUs 6-7 100 % = gpu-burn).
- Round-3 tool3 A/B (`round3/r3_t3ab.sh`, writes `forge_status_r3/t3ab_<TAG>/`) has not produced any directory yet.

## Pending and where results will land (crusoe NFS, read with spur_remote.sh)
| item | lands in | how to refresh this part |
|---|---|---|
| live Forge KEEPs (patch series, bundle, logs, events) | `/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/live/<op>/` (SYNC every ~10 min) | re-run the pull in REPRODUCE.md "Refresh" into `results/nfs_forge_status_r3/` |
| sealed re-measures | `.../forge_status_r3/remeasure/<op>_<sha10>.json` + `REMEASURE.log` | same pull; then update the table above |
| monitor summary | `.../forge_status_r3/STATUS.md` (every 5 min) | same pull |
| final pack at FORGE_EXIT (wrapup/ctr_pack.sh) | expected `.../forge_status_r3/final_*` (name not fixed yet) | copy README + patches + bundles only; list tgz in LARGE_FILES.md |
| round-3 tool3 A/B | `.../forge_status_r3/t3ab_<TAG>/ab_table_<TAG>.md`, `rc_lines.txt`, `check_hits.log` | copy the small files into `results/t3ab_<TAG>/` |
| MoE / indexer campaigns | `.../forge_status_r3/dsv41_{moe_experts,indexer}_decode/phase.txt` | check whether they leave WAIT_DATA |
