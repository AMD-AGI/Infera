# Artefacts referenced, not copied (absolute paths; sha256 where recorded)

`PK3` = `${WORKSTATION_ARCHIVE}/muse_agentx_opt_20261027.packup_20261112` (phase-3 pack-up, has SHA256SUMS)
`PK2` = `${WORKSTATION_ARCHIVE}/muse_agentx_opt_20261027.packup_20261110` (phase-2 pack-up, has SHA256SUMS)
`NFS` = `${SHARED_ARCHIVE}/muse_agentx_opt_20261027` (cluster NFS; not mounted on the workstation)

## Scored results (InferenceX result json, phase 3)
| tag | sha256 |
|---|---|
| `PK3/results/json/infx1106-tp4-c40-o139nr-c40/inferencex_result.json` | d8b200611c820d6c52a5c3ef0fb0994db52fdf464d5ba377d880c7576917e97b |
| `PK3/results/json/infx1106-tp4-fooww-c40-o139nrf-c40/inferencex_result.json` | 7b87da6a69d1912fda7cbd0d46786b4efada18ae94637d31e23f726964d54cee |
| `PK3/results/json/infx1106-tp4-c40-b06a1-c40/inferencex_result.json` | 470120ff1dc72087be6707c90d7d20396d5091383f0086d76a2021a59f78d1b1 |
| `PK3/results/json/infx1106-tp4-fooww-c40-b06f1-c40/inferencex_result.json` | ada790270531929af9780d06922efe7c53769ac9b3b9bd6564e94d3a909f1810 |
| `PK3/results/json/infx1106-tp4-ms-nofoow-c40-v026m0-c40/inferencex_result.json` | b792347c82cd3e7a3a73f48c2354108ab42c75c36002452cfa6ad68702fe713d |
| `PK3/results/json/infx1106-tp4-ms-foow-c40-v026m1-c40/inferencex_result.json` | cb65417af67c707db5b1ef83a192a16538d05da5f587c8e9942695840bfe3cea |
| `PK3/results/json/infx1106-tp4-nb-c40-v117a1-c40/inferencex_result.json` | 3744e96a2f3d9eae034b2c472c3c5ebb73690d0ef505b2815fe65734385768fe |
| `PK3/results/json/infx1106-tp4-nb-c40-v117a2-c40/inferencex_result.json` | 2c7eff70937c4bb0e88d38f7b134f0952be96b69410d57efa702afd0e47dcc29 |
| `PK3/results/json/infx1106-tp4-nb-c40-v003a3-c40/inferencex_result.json` | b747cad34d5707baf67b8f591593ae5a76053526be9b928cf4afe085051bb16f |
Phase-2 openai runs (M1/F1b/F2/M2) have no copied json (node-local disks); numbers are from `PK2/results/summary.md`
(sha256 b576b65132a3510dfbf87125f4c12e4f5ac01401bd30851528558d35b74ee0c2) and the working log.

## Server logs (input of prefill_stats.py / match_stats.py; 3-20 MB each, sha256 not recorded)
- `NFS/iterations/<tag>/server.log` for the tags above (TP0 lines `Prefill batch` / `Decode batch` / `[kf2-match]`).
- Local copy of the crashed FOOWW run: `${WORKSTATION_ARCHIVE}/muse_agentx_opt_20261027/kf2/runs/tp4crash/infx1106-tp4-fooww-c40-o139r1b.log.gz`.
- Match-stats final lines copied here: `fooww_m0_last_matchstats.txt` (14186df2...), `fooww_m1_interim_matchstats.txt` (236aaf1e...).

## Overlay used for match stats (kf2-swamid-r0)
- `PK3/patches/kf2-swamid-r0/unified_radix_cache.py` sha256 8e398fa6fbe95c0fe697e5115a4bd669cbc1ba3347e9b8e39a787b1e8ac02ce3
  -> image `/sgl-workspace/sglang/python/sglang/srt/mem_cache/unified_radix_cache.py`
- `PK3/patches/kf2-swamid-r0/swa.py` sha256 0efdd91f28680fca59aabbd2a15074fcfc34bcc83ddcda743e7bf45a360451ce
  -> image `/sgl-workspace/sglang/python/sglang/srt/mem_cache/unified_cache/components/swa.py`
- README: `PK3/patches/kf2-swamid-r0/README.md` (env `SGLANG_YIHOU_KF2_SWA_MID`, `SGLANG_YIHOU_KF2_MATCH_STATS`).

## Analyses
- `${WORKSTATION_ARCHIVE}/muse_agentx_opt_20261027/kf2/tasks/phase3/ANALYSIS.md` (sha256 f8365e7a493e143803d8ccf259d03d7f7631973c9029339a5013e5d28bdb0e7d at reading) §1, §11.3, §13
  (snapshot in `PK3/research/kf2/ANALYSIS_phase3.md`).
- `PK2/research/kf2/SWA-PREFIX.md` (36980d695e35a599f0f2e946b07edfc56b83d1ad376fb03f9c03be81a5848be0) §2.2, §5-6: code mechanism.
- `PK2/research/model_arch/ANALYSIS.md` (04cb03543843f88a5e7cd8d811ffbf604bb12be411e0c250a45a4ee5c123ebec) §5-6: 600 s screen.
- Working log: `${WORKSTATION_ARCHIVE}/muse_agentx_opt_20261027/working_process.md` lines ~1841-1855 (phase-3 pair timeline).
