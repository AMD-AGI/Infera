# GLM-5.2 SGLang router decode token-demand balancing

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:load-balance` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `method:router` `model:glm-5-2` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Check whether the router tracks reserved decode token demand.

## Run and environment

September 24 R2 decode-demand router validation and October 10 historical B4/P8D4 tuned deployment; GLM-5.2 SGLang MI355X. The independent decision/ledger validation is a functional shadow experiment; delivery code applies in supported Infera version. The P8D4 operating point used simulated acceptance 3.61. The shadow check used its own workload.

Original run identities: `R2/R3 shadow 1139`, `A0 versus R2 43-minute common window`, `P8D4 R2 20261010T0636Z`, `3P1D t1-r1aff/t1b-r2 C144`.

## Results

Shadow correctness audit matched 1,139 of 1,139 router decisions with engine records and 72.34% would choose a different rank; all candidates and ledger lifecycle checks passed. Historical performance sample with near same mean KV occupancy (32.26%→32.50%) reduced instantaneous per-rank KV CV 0.444→0.184 and allocation wait >1 s 21→0. A later tuned P8D4 R2 run recorded hot/cold co-occurrence 36%→0.2%, each D rank mean KV ~83–84%, source says nodes differ; component evidence is load balancing, not isolated serving gain. Serving outcomes, none isolating R2: in the A0/R2 C80 comparison (decode node changed), output over the same 43-minute window went 156.37→154.79 tok/s/GPU (−1.01%), mean TTFT 9.215→9.054 s and mean ITL 14.034→14.288 ms, and the source kept R2 optional rather than default; the P8D4 R2 run (different nodes) scored 21,081→23,051 tok/s/GPU (+9.3%); in the later SGLang v0.5.21 3P1D C144 tuning sequence, adding R2 scored 21,639→22,340 tok/s/GPU (+3.2%, one run per arm) with ITL p50 14.0→15.8 ms, and the author kept R2 in the best configuration.

Comparison: Shadow compare actual versus token-demand recommended candidates without changing actual routing, controlled concurrent bookkeeping and empty-ledger probes. Historical A0/R2 and later P8D4 comparisons changed D nodes, so use occupancy/cross-rank effect as causal corroboration but no matched throughput attribution.

Validation: Direct correctness.json passed=true for nine checks; decisions.jsonl and controlled probes survive. Retained occupancy CSV and comparison JSON demonstrate quantified component behavior. In the P8D4 R2 run, the real-acceptance placement probe stopped at its sixth known answer (record 396 answered wrong) before checking rank coverage; the source records that question as misread non-deterministically in earlier rounds, independently of transfer and decode radix. The answer check then passed 128/128 sampled requests (112 cross-rank) without transfer errors, while the hard-question replay of record 396 was wrong in 4 of 8. In the A0/R2 comparison, R2's warm-up returned 3 empty-content InvalidInferenceResultError responses out of 884 (none for A0); 8 independent smoke requests passed and the 6,987 requests of the 43-minute window had no errors, and the source left the warm-up anomaly unexplained. Keep graph evidence scoped to router mechanism/observed KV distribution and recommend later serving gate.

### Retained output and validation examples

- [003-probes.json](content/items/artifacts/003-probes.json)
- [005-shadow_probes.py](content/items/artifacts/005-shadow_probes.py)
- [008-compare.py](content/items/artifacts/008-compare.py)
- [009-agentx_conc80.json](content/items/artifacts/009-agentx_conc80.json)
- [010-summary.json.gz](content/items/artifacts/010-summary.json.gz)
- [011-compare-p8d4tuned.json](content/items/artifacts/011-compare-p8d4tuned.json)

## Reproduction

Use `gzip -dc` to inspect compressed payloads. Line numbers refer to the decompressed text.

Match each of the 1,139 shadow decisions to engine state. Compare instantaneous rank KV variation and allocation waits over the common 43 minutes. Review the later P8D4 run separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [004-analyze_observation.py](content/items/artifacts/004-analyze_observation.py)
- [005-shadow_probes.py](content/items/artifacts/005-shadow_probes.py)
- [008-compare.py](content/items/artifacts/008-compare.py)

### Rank-load diagnostic replay

From this Handoff directory, execute `python3 -I ../../../utils/replay_diagnostics.py rank-skew content/items/artifacts/007-decode-occupancy.csv --hot 0.90 --spare 0.50`. It recomputes the actual eight-rank time-sampled source series. The complete A0/R2 series contain 1,272/1,275 samples; mean occupancy is 0.32259/0.32501, mean rank CV 0.44483/0.18409, and simultaneous hot (>90%) and spare (<50%) snapshots 38/0. The source used different D nodes; this is the measured rank-load result.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `root=Path(os.environ["WIKI_PATH_001"]);run=root/'runs/r234-job3-control';out=root/'observation';out.mkdi` | [004-analyze_observation.py](content/items/artifacts/004-analyze_observation.py) (line 6) |
| `WIKI_PATH_002` | `'A0': Path(os.environ["WIKI_PATH_002"]),` | [008-compare.py](content/items/artifacts/008-compare.py) (line 12) |
| `WIKI_PATH_003` | `'R2': Path(os.environ["WIKI_PATH_003"]),` | [008-compare.py](content/items/artifacts/008-compare.py) (line 13) |
| `WIKI_PATH_004` | `"model": "${WIKI_PATH_004}",` | [009-agentx_conc80.json](content/items/artifacts/009-agentx_conc80.json) (line 6) |

## Limitations

An unchanged mean KV ratio can hide high instantaneous skew. The later run used different nodes.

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
- [010-summary.json.gz](content/items/artifacts/010-summary.json.gz)
- [011-compare-p8d4tuned.json](content/items/artifacts/011-compare-p8d4tuned.json)
- [Rank skew reference arithmetic](content/rank-skew-reference.json)
- [Actual rank skew output](content/rank-skew-observations.json)
