# GLM-5.2 vLLM router tokenization rca

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cpu` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `role:diagnostic` `scope:di` `stage:router` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/trace-analysis/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 P4D4 C104, early Python-router throughput limitation, Nov18. Actual source profile capture and matched operator context.

Original run identities: `s8-router-profile`, `s7b`, `s9`, `s10`.

## Results

Python router CPU one core100%, py-spy87% in tokenizer.encode (`pick_targets->hash_for`), /metrics stalled >60s while P API server samples idle. s9 skip-tokenization round-robin router ~15ms metrics and36,923 tok/s/GPU vs s8 31,384; s10 Rust+ordered dispatch 36,265 metrics~10ms, CPU24%. D queue remained5.08s after load-aware router, invalidating simple imbalance attribution. These comparisons differ routing and API count; source does not isolate threadpool U15 fix.

Comparison: Observe router process stack and HTTP metrics responsiveness before blaming engine/tokenizer. Config of s7b/s8/s9/s10 differs; successful s9/s10 demonstrate practical operating points but not isolated worker-pool fix.

Validation: Actual py-spy dump and score JSON committed. Qualify diagnostic observation and stage latency only. Standalone U15 threadpool change unit-tested, not deployed in target A/B.

### Retained output and validation examples

- [001-prefill-api2.txt](content/items/artifacts/001-prefill-api2.txt)
- [002-router-dump.txt](content/items/artifacts/002-router-dump.txt)
- [003-router-raw.txt](content/items/artifacts/003-router-raw.txt)
- [004-agentx_conc104.json](content/items/artifacts/004-agentx_conc104.json)
- [005-agentx_conc104.json](content/items/artifacts/005-agentx_conc104.json)
- [006-agentx_conc104.json](content/items/artifacts/006-agentx_conc104.json)
- [007-ttft_breakdown.txt](content/items/artifacts/007-ttft_breakdown.txt)
- [008-agentx_conc104.json](content/items/artifacts/008-agentx_conc104.json)
- [009-ttft_breakdown.txt](content/items/artifacts/009-ttft_breakdown.txt)

### Additional measured scope

Score s7b→s9 30,091.178→36,922.650 total tok/s/GPU (+22.7%), output 287.58→342.67 tok/s/GPU, throughput 2.511→3.001 req/s, TTFT p50 28.5→6.79 s, completed/dropped 4,593/5→5,489/3. Diagnostic s8 Python router one saturated core, 87% tokenizer.encode and /metrics >60 s; s9 /metrics approximately 15 ms. Prefix compute share approximately 5% unchanged. This is an operational bypass result, not a measurement of the standalone U15 threadpool patch.

Comparison: Source explicitly s9 = s7b + router policy round-robin. Score snapshots identical except RUN; manual corrected router args not fully captured. Sequential same-node operating points, not repeated matched A/B. s8 is additionally 4 API servers per leg, use only for router profile/HTTP responsiveness comparison.

Validation: s9 router startup initially failed after tokenizer-path removal; required tokenizer path restored, engines not restarted during correction, smoke passed and full score rc0. Source routing-only change leaves arithmetic unchanged. Original baseline model gate separately checked real acceptance, GSM8K/needle. Score limitations include simulated MTP and historical non-root dropped requests.

- Exact original hand-restarted s9 router command never fully snapshotted. Source README records corrected arguments and final launch script preserves required behavior. Current RCA Handoff needs both engine-config.env files, launch script and baseline gate projection to serve as deployment example.

## Reproduction

The supplemental artifacts use a distinct placeholder numbering and documentation-address range. Resolve shared deployment roles in the control and candidate configurations when reproducing the recorded runs.

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [010-render_cost.py](content/items/artifacts/010-render_cost.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `est-transport http --kv-event-transport zmq --router-tokenizer-path ${WIKI_PATH_001} --router-policy kv-aware --kv-prefill-overlap-weight 20 --kv-decode-ov` | [002-router-dump.txt](content/items/artifacts/002-router-dump.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-prefill-api2.txt](content/items/artifacts/001-prefill-api2.txt)
- [002-router-dump.txt](content/items/artifacts/002-router-dump.txt)
- [003-router-raw.txt](content/items/artifacts/003-router-raw.txt)
- [004-agentx_conc104.json](content/items/artifacts/004-agentx_conc104.json)
- [005-agentx_conc104.json](content/items/artifacts/005-agentx_conc104.json)
- [006-agentx_conc104.json](content/items/artifacts/006-agentx_conc104.json)
- [007-ttft_breakdown.txt](content/items/artifacts/007-ttft_breakdown.txt)
- [008-agentx_conc104.json](content/items/artifacts/008-agentx_conc104.json)
- [009-ttft_breakdown.txt](content/items/artifacts/009-ttft_breakdown.txt)
- [010-render_cost.py](content/items/artifacts/010-render_cost.py)
- [011-REPORT-upstream.zh-CN.md](content/items/artifacts/011-REPORT-upstream.zh-CN.md)
- [012-README.zh-CN.md](content/items/artifacts/012-README.zh-CN.md)
- [014-summary.out](content/items/artifacts/014-summary.out)
- [017-engine-config.env](content/items/artifacts/017-engine-config.env)
- [018-engine-config.env](content/items/artifacts/018-engine-config.env)
- [019-hit_timeline.txt](content/items/artifacts/019-hit_timeline.txt)
- [020-hit_timeline.txt](content/items/artifacts/020-hit_timeline.txt)
- [024-smoke.out](content/items/artifacts/024-smoke.out)
- [025-probe-stats.out](content/items/artifacts/025-probe-stats.out)
- [026-longctx.out](content/items/artifacts/026-longctx.out)
- [027-pd1_up.sh](content/items/artifacts/027-pd1_up.sh)
