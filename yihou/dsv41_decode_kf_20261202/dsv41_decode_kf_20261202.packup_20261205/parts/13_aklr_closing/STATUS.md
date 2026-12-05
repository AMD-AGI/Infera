# STATUS - part 13 (2026-12-05 ~11:40Z)

CLOSED for this phase: no AKLR node held (v3-158 released 10:38Z per mission.md); no AKLR job running.

Open items (not started at pack time; owner = lead / user decision):
| item | evidence it is open | where a result would land |
|---|---|---|
| GEMM PR vs AKLR main #515 preshuffle (accept preshuffled weights, or set AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0 in the on arm) | README section 4; rid 6 gemm 0 served | new commit on #511; NFS results/<host>/pd/ |
| replicate of any e2e arm (run-to-run spread) | all numbers single-run | same |
| nightly-image comparison for the KPI rule "not worse than nightly" | not run in this phase | - |
| maintainer response on #509-#514 | 0 comments / 0 reviews (results/github/) | issue/PR threads |
| GSM8K on 0.5.23 | listed "Not run" in the PR bodies (04b part 8) | - |

To refresh: re-run the `gh pr view` / `gh issue view` commands in REPRODUCE.md section 4 into `results/github/`, and stream
new NFS results (copy only) as in REPRODUCE.md.
