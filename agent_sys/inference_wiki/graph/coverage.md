# Graph and source coverage

Generated from the published relationship records and source-disposition ledgers by `utils/route.py build-index`.

| Record | Count |
| --- | ---: |
| Canonical Handoffs | 138 |
| Native Tasks | 10 |
| Tool Tasks | 6 |
| Workflows | 2 |
| Cause/solution relationships | 267 |
| Distinct causes | 102 |
| Individual experience ratings | 489 |
| Relationships marked `unverified_by_experiment` | 36 |

## Model context

| Model tag | Relationships | Rated experiences |
| --- | ---: | ---: |
| `model:deepseek-v4-1-flash` | 87 | 141 |
| `model:glm-5-2` | 185 | 312 |
| `model:muse-spark-open` | 24 | 36 |

A relationship or experience can cover multiple model contexts. The per-model counts can therefore overlap. Each score refers to one recorded practice.

## Reviewed source material

| Ledger | Records | Connected to routes | Diagnostic or supporting observations | Duplicate evidence | Held |
| --- | ---: | ---: | ---: | ---: | ---: |
| [legacy-corpus](source-coverage/legacy-corpus.json) | 381 | 259 | 70 | 52 | 0 |
| [new-reviews](source-coverage/new-reviews.json) | 861 | 320 | 496 | 42 | 3 |
| [previously-held](source-coverage/previously-held.json) | 7 | 0 | 4 | 1 | 2 |

Read the [source review and migration notes](source-coverage/README.md) and the [source inventory](../workflows/reference/reviewed-evidence.md) for the provenance, publication boundaries and adoption decisions. The original record locators remain available in each ledger.
