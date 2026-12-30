# Graph and source coverage

Generated from the published relationship records and source-disposition ledgers by `utils/route.py build-index`.

| Record | Count |
| --- | ---: |
| Canonical Handoffs | 246 |
| Native Tasks | 10 |
| Tool Tasks | 6 |
| Workflows | 2 |
| Cause/solution relationships | 175 |
| Distinct causes | 85 |
| Individual admitted positive experience ratings | 226 |
| Qualified experiences with missing Handoff | 53 |

## Model context

| Model tag | Relationships | Rated experiences |
| --- | ---: | ---: |
| `model:deepseek-v3` | 2 | 2 |
| `model:deepseek-v3-2` | 1 | 1 |
| `model:deepseek-v4-1-flash` | 56 | 79 |
| `model:glm-5-2` | 98 | 118 |
| `model:kimi-k3` | 2 | 2 |
| `model:muse-spark-open` | 16 | 16 |
| `model:qwen-3-8-flash-next` | 10 | 10 |

A relationship or experience can cover multiple model contexts. The per-model counts can therefore overlap. Each score refers to one recorded practice.

## Reviewed source material

| Ledger | Records | Connected to routes | Diagnostic or supporting observations | Duplicate evidence | Held |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dsv41-expert-evidence](source-coverage/dsv41-expert-evidence.json) | 59 | 48 | 11 | 0 | 0 |
| [dsv41-native-tools](source-coverage/dsv41-native-tools.json) | 3 | 0 | 3 | 0 | 0 |
| [dsv41-original-qualifications](source-coverage/dsv41-original-qualifications.json) | 24 | 16 | 8 | 0 | 0 |
| [glm-kimi-original-qualifications](source-coverage/glm-kimi-original-qualifications.json) | 22 | 13 | 9 | 0 | 0 |
| [glm52-expert-evidence](source-coverage/glm52-expert-evidence.json) | 97 | 80 | 17 | 0 | 0 |
| [legacy-corpus](source-coverage/legacy-corpus.json) | 45 | 45 | 0 | 0 | 0 |
| [muse-accepted-runs](source-coverage/muse-accepted-runs.json) | 21 | 0 | 21 | 0 | 0 |
| [muse-qualified-original](source-coverage/muse-qualified-original.json) | 18 | 16 | 2 | 0 | 0 |
| [new-reviews](source-coverage/new-reviews.json) | 75 | 70 | 3 | 2 | 0 |
| [qualified-operator-evidence](source-coverage/qualified-operator-evidence.json) | 5 | 5 | 0 | 0 | 0 |
| [qwen38-mi455x](source-coverage/qwen38-mi455x.json) | 14 | 10 | 4 | 0 | 0 |

Read the [source review and migration notes](source-coverage/README.md) and the [source inventory](../workflows/reference/reviewed-evidence.md) for the provenance and adoption decisions.
