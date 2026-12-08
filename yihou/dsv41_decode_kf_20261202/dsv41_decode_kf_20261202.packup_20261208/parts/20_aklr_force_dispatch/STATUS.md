# Part 20 status and how to refresh it (copy only)

## State at pack time
In the source column, `force_pass_r13.log`, `prep/...`, `pd/...` are under `results/nfs_snapshot_20261208/crsuse2-m2m-v3-027/`;
`kit_force_v2/...` and `RUNPLAN.md` under `aklr_force_20261208/`.

| item | value | source |
|---|---|---|
| pass | rid 13, arms in order on `aln13` -> forces `afs13` -> force `afo13` -> overlay `alk13` | `aklr_force_20261208/RUNPLAN.md`, `kit_force_v2/force_pass.sh` l.70 |
| node | crusoe `crsuse2-m2m-v3-027`, job 395795 (amd-spur-v2, agentx QOS), request r-1208175347-7a1e, granted 2026-12-08T10:07:37Z, request `until` 15:53:47Z | `/home/yihou/machine-pool/grants/r-1208175347-7a1e.json`, `requests/r-1208175347-7a1e.json` |
| launched | 2026-12-08T10:16:01Z (force_pass start), prep done 10:18:57Z | `results/nfs_snapshot_20261208/crsuse2-m2m-v3-027/force_pass_r13.log`, `prep/prep.log` |
| at snapshot 10:26:00Z | arm `on` (aln13) started 10:16:25Z; no result table yet | `force_pass_r13.log`, `pd/go_aln13.log` |
| expected duration | ~55 min per arm incl. boot + 2.3 min overlay gate, ~3 h 45 min after weights | RUNPLAN.md "Expected durations" (from v3-158 timings on 12-05) |

## Where the results will land
- NFS copy (synced by the pass, `cp -rup`, never deletes): `/shared_nfs/yihou/aklr_node_20261204/force_20261208b/results/crsuse2-m2m-v3-027/`
  (`force_pass_r13.log`, `pd/all.r13.on-forces-force.md`, `pd/all.r13.overlay.md`, `pd/all.r13.4way.md`, `pd/go_<tag>.log`, `gate_force_r13/`).
- Node: `/mnt/m2m_nobackup/yihou/aklr_node/results_force_20261208b/pd/all.r13.4way.md` (THE summary; also written on an
  arm failure with the arms that finished).
- Run dirs: `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-{aln13,afs13,afo13,alk13}-2p1d4-stickyp2-mr1024-m085d084[-c320]`.

## Refresh (after the waiter reports DONE / FAIL; do not touch the job, containers or node)
Read from NFS only, into a NEW dated dir inside this part; never overwrite or delete the 12-08 snapshot:
```bash
P=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261208/parts/20_aklr_force_dispatch
S=$P/results/nfs_snapshot_$(date -u +%Y%m%d-%H%M); mkdir "$S"     # fails if it exists: pick another name
R=/shared_nfs/yihou/aklr_node_20261204/force_20261208b/results/crsuse2-m2m-v3-027
# 1) hash list, 2) base64 tar of the text results (skip the 393 KB sglang help dump); stdout only, nothing sent to stdin
~/.claude/skills/machine-pool/scripts/spur_remote.sh "cd $R && find . -type f ! -name sglang_serve_help.txt | sort | xargs sha256sum" > "$S/snapshot_remote.sha256.txt"
~/.claude/skills/machine-pool/scripts/spur_remote.sh "cd $R && tar -cf - --exclude=sglang_serve_help.txt . | base64 -w0" > "$S/stream.b64"
mkdir "$S/crsuse2-m2m-v3-027" && base64 -d "$S/stream.b64" | tar -xf - -C "$S/crsuse2-m2m-v3-027"
(cd "$S/crsuse2-m2m-v3-027" && sha256sum -c ../snapshot_remote.sha256.txt)   # must be all OK (re-run both if a log grew in between)
```
Then: copy the D `server.log` of each run dir only if the user wants logs (they are large; ask), update `README.md`
"Status" and the top-level README with the `all.r13.4way.md` tables (cite file + line), and re-run
`python3 -I ../../scripts/make_git_slim.py ../..` and `bash ../../scripts/secret_scan.sh ../..`.
Note: `spur_remote.sh`'s probe ssh eats stdin (RUNPLAN.md l.16), so never pipe data INTO it; stdout streams are fine
(the 12-08 snapshot verified 11/11 hashes).
