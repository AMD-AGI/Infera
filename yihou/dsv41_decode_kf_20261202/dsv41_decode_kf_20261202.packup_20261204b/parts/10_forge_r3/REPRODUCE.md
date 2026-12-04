# Reproduce / resume - Forge round 3

Environment (image, node, KB, gateway secret): same as previous kit `../../../dsv41_decode_kf_20261202.packup_20261204/environment.md`
and `secrets.md` (gateway env file `~/.yihou_forge.env` on the crusoe NFS home, mode 0600, variable names only there).
Image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (digest prefix sha256:324984b577c0); setup.txt in
`results/nfs_forge_status_r3/` records torch 2.11.0+rocm10.0.0, triton 3.8.0, amd-aiter 0.1.29.dev156+g581579ab5,
sglang 1.0.0.dev20261201+g5d521f0d2a, flydsl 0.4.2, hyperloom 7d51b4af, aklr 3e4ed985, claude 2.1.336.

## A. Refresh this part while round 3 runs (read-only on crusoe NFS)
From the local machine (writes only into this part):
```bash
P=<this part>/results/nfs_forge_status_r3
~/.claude/skills/machine-pool/scripts/spur_remote.sh 'cd /shared_nfs/yihou/dsv41_decode_kf/forge_status_r3 && { ls STATUS.md setup.txt */phase.txt */anchor.json remeasure/* live/SYNC.log live/*/BASE.txt live/*/remeasure.log live/*/*.bundle; find live/*/patches live/*/state -maxdepth 2 -type f -readable -size -1024k ! -name "*.lock"; find live/*/state/engine/forge_experiments -maxdepth 1 -type f -readable -size -1024k ! -name "*.lock"; ls -d t3ab_* final_* 2>/dev/null; } 2>/dev/null | tar -czf - -T - 2>/dev/null | base64 -w0; echo; echo ENDB64' \
  | awk '/ENDB64/{exit} {print}' | tr -d '\n' | base64 -d | tar -xzf - -C "$P"
```
(spur_remote merges stderr into stdout; keep the `2>/dev/null` inside the remote command or the base64 stream breaks.)
Then update the table in `STATUS.md` from `remeasure/REMEASURE.log`. Root-owned 0600 files under `forge_experiments/`
(best_result.json, run_state.json, experience.jsonl, ...) are not readable as yihou; they are not in this part.

## B. Rerun round 3 from scratch (needs one held 8-GPU crusoe MI355X node, "granted" first)
Kit = `scripts/kit_r3` (in the workspace: `forge/kit_r3`). Steps per `scripts/kit_r3/CHECKLIST.md`:
```bash
cd <workspace>/forge/kit_r3
WSK_DEVICE=cpu python3 -P tests/test_kit_cpu.py; bash tests/test_node_cpu.sh; bash tests/test_r3_best_from.sh
bash launch_all.sh 0 --dry-run
MAX_HOURS=10 KB_OPTION=A bash launch_all.sh <spur_job>          # stage -> setup -> launch -> burn (NODE_ROLE=consolidated)
# on the node host: stage capture data (kfcap_v3121 routing.pt + 63 indexer chains) so MoE/indexer leave WAIT_DATA
bash round3/r3_node_prep.sh
# on the node host: post the round-3 briefs once each campaign measured its baseline
REFS=/shared_nfs/yihou/dsv41_decode_kf/refs bash round3/r3_brief_say.sh
bash status.sh <spur_job>
```
The exact launch command line of 09:2xZ is not recorded (the `local_test/launch_all_*.log` files of 09:20-09:21Z are
empty or 255 B); the values above come from `scripts/kit_r3/node/kit.env` and
`results/nfs_forge_status_r3/live/<op>/state/logs/forge_cmd.txt` (10 h, Opus 5.5[1m], KB path).
Defaults that matter (kit.env): `BEST_FROM=.../forge_status_consolidated/final_r2_20261203`, `ROUND=3`,
`ANCHOR_RELAX_OPS="dsv41_mxfp8_gemm_decode dsv41_mhc_boundary_decode"`, `NS=.../forge_status_r3`, `NK=.../forge_kit_r3`.

## C. Round-3 tool3 decode-step A/B (after Forge; not run yet)
On the node host, from a node-local copy (never from NFS; incident 12-03 15:28Z):
```bash
TAG=r3a PACK=<dir with patches/<run>/*.patch + LOG.txt> GPUS=0,1,2,3 STOP_HHMM=<HHMM UTC> bash r3_t3ab.sh
```
Inputs on NFS: `round3/ab_overlay6` (= `scripts/ab_overlay6`), `round3/aiter_main_826369e9a_topk.tar`, `round2/kit_t3.tgz`,
`round3/ab_seq_v2.sh`, `round3/ab_table.py` (copies with equal sha256: `scripts/t3ab_inputs/` and `scripts/kit_r3/round2/ab_seq_v2.sh`). Output: `forge_status_r3/t3ab_<TAG>/ab_table_<TAG>.md`.
