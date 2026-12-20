# GLM-5.2 router decode token demand

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:load-balance` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:router` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

September 24 R2 decode-demand router validation and October 10 historical B4/P8D4 tuned deployment; GLM-5.2 SGLang MI355X. The independent decision/ledger validation is a functional shadow experiment; delivery code applies in supported Infera version.

Original run identities: `R2/R3 shadow 1139`, `A0 versus R2 43-minute common window`, `P8D4 R2 20261010T0636Z`.

## Results

Shadow correctness audit matched 1,139 of 1,139 router decisions with engine records and 72.34% would choose a different rank; all candidates and ledger lifecycle checks passed. Historical performance sample with near same mean KV occupancy (32.26%→32.50%) reduced instantaneous per-rank KV CV 0.444→0.184 and allocation wait >1 s 21→0. A later tuned P8D4 R2 run recorded hot/cold co-occurrence 36%→0.2%, each D rank mean KV ~83–84%, source says nodes differ; component evidence is load balancing, not isolated serving gain.

Comparison: Shadow compare actual versus token-demand recommended candidates without changing actual routing, controlled concurrent bookkeeping and empty-ledger probes. Historical A0/R2 and later P8D4 comparisons changed D nodes, so use occupancy/cross-rank effect as causal corroboration but no matched throughput attribution.

Validation: Direct correctness.json passed=true for nine checks; decisions.jsonl and controlled probes survive. Retained occupancy CSV and comparison JSON demonstrate quantified component behavior. P8D4 R2 run has official score and summary but no specific real-acceptance gate; keep graph evidence scoped to router mechanism/observed KV distribution and recommend later serving gate.

### Retained output and validation examples

- [003-probes.json](content/items/artifacts/003-probes.json)
- [005-shadow_probes.py](content/items/artifacts/005-shadow_probes.py)
- [008-compare.py](content/items/artifacts/008-compare.py)
- [009-agentx_conc80.json](content/items/artifacts/009-agentx_conc80.json)
- [010-summary.json](content/items/artifacts/010-summary.json)
- [011-compare-p8d4tuned.json](content/items/artifacts/011-compare-p8d4tuned.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [004-analyze_observation.py](content/items/artifacts/004-analyze_observation.py)
- [005-shadow_probes.py](content/items/artifacts/005-shadow_probes.py)
- [008-compare.py](content/items/artifacts/008-compare.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `root=Path(os.environ["WIKI_PATH_001"]);run=root/'runs/r234-31699-control';out=root/'observation';out.mkdir(exist_ok=True)` | [004-analyze_observation.py](content/items/artifacts/004-analyze_observation.py) (line 6) |
| `WIKI_PATH_002` | `'A0': Path(os.environ["WIKI_PATH_002"]),` | [008-compare.py](content/items/artifacts/008-compare.py) (line 12) |
| `WIKI_PATH_003` | `'R2': Path(os.environ["WIKI_PATH_003"]),` | [008-compare.py](content/items/artifacts/008-compare.py) (line 13) |
| `WIKI_PATH_004` | `"model": "${WIKI_PATH_004}",` | [009-agentx_conc80.json](content/items/artifacts/009-agentx_conc80.json) (line 6) |

### Rank-load diagnostic replay

From this Handoff directory, execute `python3 -I ../../../utils/replay_diagnostics.py rank-skew content/items/artifacts/007-decode-occupancy.csv --hot 0.90 --spare 0.50`. It recomputes the actual eight-rank time-sampled source series. The complete A0/R2 series contain 1,272/1,275 samples; mean occupancy is 0.32259/0.32501, mean rank CV 0.44483/0.18409, and simultaneous hot (>90%) and spare (<50%) snapshots 38/0. The source used different D nodes; this is the measured rank-load result.

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-correctness.json](content/items/artifacts/001-correctness.json)
- [002-decisions.jsonl](content/items/artifacts/002-decisions.jsonl)
- [003-probes.json](content/items/artifacts/003-probes.json)
- [004-analyze_observation.py](content/items/artifacts/004-analyze_observation.py)
- [005-shadow_probes.py](content/items/artifacts/005-shadow_probes.py)
- [006-comparison.json](content/items/artifacts/006-comparison.json)
- [007-decode-occupancy.csv](content/items/artifacts/007-decode-occupancy.csv)
- [008-compare.py](content/items/artifacts/008-compare.py)
- [009-agentx_conc80.json](content/items/artifacts/009-agentx_conc80.json)
- [010-summary.json](content/items/artifacts/010-summary.json)
- [011-compare-p8d4tuned.json](content/items/artifacts/011-compare-p8d4tuned.json)
- [Rank skew reference arithmetic](content/rank-skew-reference.json)
- [Actual rank skew output](content/rank-skew-observations.json)
