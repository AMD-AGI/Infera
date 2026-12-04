# STATUS (as of 2026-12-04 ~15:50Z)

| item | state | where the result will land |
|---|---|---|
| 5 handoffs sealed + staged | DONE | `kb_handoffs_20261204/store`, KB `yihou/staging/handoffs/<name>` |
| release PRs #16-#20 (dorado269/infera_knowledge) | OPEN, not merged, 0 reviews, 0 comments, no checks | PR pages; on merge -> KB `release/handoffs/<name>/` |
| kf-campaign handoff vs round-3 Forge (v3-194 job 383145) and AKLR c320 A/B (v3-221 job 383883) | NOT covered; the handoff is round 1-2 only. Whether a v3 seal / new PR is wanted after round 3 is open (no decision recorded) | parts 10 (Forge round 3) and 8/9 (AKLR) of this packup |
| `/tmp/yihou_g2_files.txt` (4,127 B), `/tmp/yihou_dq.txt` (61,067 B) builder leftovers | still exist; user decision (REVIEW.md) | - |
| KB local clone `~/.cache/infera-agent-sys/knowledge` | `astk remote status`: ahead 1 (unpushed commit beda409 "draft kf task: trap, concurrent campaign starts skew the baseline anchor"), behind 14. Not part of these 5 PRs; origin not checked further | - |

To update: `gh pr view 16..20 -R dorado269/infera_knowledge --json state,mergedAt,reviews,comments` and refresh
`results/prs/`; if a handoff is resealed, copy the new `store/.../vN/{manifest,validation}.yaml` into `results/store_seals/`.
