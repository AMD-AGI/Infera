# Graph and source coverage

Generated from the published relationship records and source-disposition ledgers by `utils/route.py build-index`.

| Record | Count |
| --- | ---: |
| Canonical Handoffs | 196 |
| Native Tasks | 10 |
| Tool Tasks | 6 |
| Workflows | 2 |
| Cause/solution relationships | 155 |
| Distinct causes | 75 |
| Individual admitted positive experience ratings | 210 |
| Qualified experiences with missing Handoff | 64 |

## Model context

| Model tag | Relationships | Rated experiences |
| --- | ---: | ---: |
| `model:deepseek-v4-1-flash` | 50 | 74 |
| `model:glm-5-2` | 96 | 120 |
| `model:muse-spark-open` | 16 | 16 |

A relationship or experience can cover multiple model contexts. The per-model counts can therefore overlap. Each score refers to one recorded practice.

## Reviewed source material

| Ledger | Records | Connected to routes | Diagnostic or supporting observations | Duplicate evidence | Held |
| --- | ---: | ---: | ---: | ---: | ---: |
| [legacy-corpus](source-coverage/legacy-corpus.json) | 51 | 51 | 0 | 0 | 0 |
| [llying-original](source-coverage/llying-original.json) | 156 | 129 | 27 | 0 | 0 |
| [muse-accepted-runs](source-coverage/muse-accepted-runs.json) | 21 | 0 | 21 | 0 | 0 |
| [muse-qualified-original](source-coverage/muse-qualified-original.json) | 18 | 16 | 2 | 0 | 0 |
| [new-reviews](source-coverage/new-reviews.json) | 66 | 66 | 0 | 0 | 0 |
| [qualified-operator-evidence](source-coverage/qualified-operator-evidence.json) | 5 | 5 | 0 | 0 | 0 |

Read the [source review and migration notes](source-coverage/README.md) and the [source inventory](../workflows/reference/reviewed-evidence.md) for the provenance and adoption decisions. The [release exclusion table](../review/excluded-optimizations.zh-CN.md) records the omitted optimization and experiment identities and disposition reasons.
