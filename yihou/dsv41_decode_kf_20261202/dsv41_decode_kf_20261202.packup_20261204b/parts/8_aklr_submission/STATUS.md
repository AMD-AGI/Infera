# STATUS (as of 2026-12-04T15:49Z) - IN PROGRESS

## Done
- Issue AMD-AGI/AKLR#509 open, 0 comments (no maintainer answer yet).
- Draft PRs #510-#514 open, heads pushed and equal to the local clones (see README table). CI: lint + coverage only.
- CPU checks per op (audit, pytest vs main, precommit, export check): `results/cpu_checks/`.
- GPU `aklr validate` audit+bench of all 5 merged (`c5d8d2ae6`) PASSED on v3-221 at 15:22:16Z
  (`results/validate_v3-221/`).

## Pending (where each result will land)
| item | owner / where it runs | result location when done | how to fold in here |
|---|---|---|---|
| combined c320 2P1D AgentX A/B, routes all-off vs all-on, 5 ops (rid 3, relaunched 15:41Z by lead, nax3 up) | aklr-node teammate, crusoe v3-221 job 383883 (agentx, wall 8 h from ~15:19Z) | node `/mnt/m2m_nobackup/yihou/aklr_node/results/pd/` -> synced to `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-221/pd/`; summary by `kit/summarize_e2e.py`; mission.md line | copy the summary + small logs into `results/e2e_v3-221/`; add tok/s/GPU, TPOT p50, interactivity off/on to README "Key numbers"; logs > 1 MB go to LARGE_FILES.md |
| per-op serving proof (route hit counters on the D engine) | same node, after the A/B | same NFS dir | add per-op "fired: yes/no" column to README table |
| Forge round 3 bests -> re-port into the op branches | forge2 on v3-194 job 383145 (lease to ~20:54Z) | `yihou/dsv41_decode_kf_20261202/forge/` (round-3 kit `kit_r3`/`ab_overlay6`) | new commits on `dsv41-decode-<op>`; re-export `patches/<op>` with `git format-patch 61fb0fce4..HEAD`; re-run merge_all + validate |
| GSM8K on 0.5.23 | not started | - | listed as "Not run" in every PR body |
| maintainer answer on #509 (1.0 nightly routes, `aiter.plugin`, `ci:gpu`) | AKLR maintainers | issue thread | re-snapshot `gh issue view 509 --json ... > results/github/issue_509.json` |
| leaving draft | needs: GPU validate (done), DPA decode e2e >= 2% per route, GSM8K, `ci:gpu` label | - | - |

## Open questions recorded, not investigated
- mhc accuracy 8/11 in the 11-workload bench round, reproduced 4 times (v3-136 x3, v3-221 x1); 10/10 in the other round.
- smla `cc0f3d00` lower bound 0.874x and moe lower bound 0.967x in one round each (< 1.0x on some workloads).
- The per-call counter memset cost in smla (703629d65) vs Forge's self-reset counter: Forge's 1.45/1.53x was measured
  before the change; the AKLR bench above is after it, against a different baseline - not directly comparable.

## To update this part later
Re-run: `gh pr view <n> --repo AMD-AGI/AKLR --json ...` into `results/github/`, `git ls-remote
https://github.com/dorado269/AKLR.git 'refs/heads/dsv41-decode-*'`, re-export patches if heads moved, and stream new
small NFS results with `spur_remote.sh 'cd <dir> && tar cf - <files>' | tar xf - -C results/...`.
