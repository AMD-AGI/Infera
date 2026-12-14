# D decode step time by running-request bin, node D same-node c320 (regenerated 2026-12-04 at packup)

Source: `decode_steps_regen_20261204.txt` = `scripts/node_tools/decode_steps_b20.py` and `decode_steps.py` run read-only on the
cluster A login node over the NFS run dirs (D rank "Decode batch" lines inside the AgentX 1200 s profiling window;
step_ms = running x accept_len / gen_tput per line, an estimate, not a measured kernel time). Numbers equal the ones in
mission.md (07:15Z FINAL entry).

| bin (running req / D rank) | A k5a182 native | X1 k5x182 (overlay NOT active) | X2 k5q182 (overlay5q active) | X2 vs A |
|---|---|---|---|---|
| 1-20 median ms (n) | 23.46 (1305) | 23.62 (1272) | 21.32 (1435) | -9.1% |
| 21-40 median ms (n) | 34.93 (2412) | 35.18 (2395) | 31.06 (2660) | -11.1% |
| 41-64 median ms (n) | 40.07 (151) | 40.28 (149) | 39.91 (141) | -0.4% |
| all lines median ms | 32.95 | 33.37 | 29.53 | -10.4% |
| lines in window | 3868 | 3816 | 4236 | |
| running mean / rank | 25.4 | 25.7 | 23.8 | |
| gen_tput / rank mean | 2735 | 2733 | 2807 | |
| accept len mean | 3.510 | 3.506 | 3.509 | |

Alternative bins (decode_steps.py, same window): 1-16 23.44 / 23.60 / 21.30; 17-32 33.16 / 33.28 / 30.31;
33-64 36.96 (n 1192) / 36.97 (n 1263) / 35.41 (n 717).

Observations only (no mechanism claimed):
- The running-request distribution differs between arms (X2 running mean 23.8 vs A 25.4; X2 has 717 lines in 33-64 vs
  A 1192). Bin medians therefore also mix in a within-bin composition difference; not separated here.
- The "mean" column of bin 1-20 (93.56 / 95.18 / 85.72 ms, see raw file) is dominated by outlier lines; medians are used.
- 41-64 rows exceed the overlay coverage (shape bins S <= 20, M 21-40 per PLAN.md); -0.4% there.
- X1 vs A: +0.7% / +0.7% / +0.5% per bin = two native-kernel runs on the same node (X1 overlay was not active, see notes.md N1).
- Single run per arm; run-to-run spread not measured.
