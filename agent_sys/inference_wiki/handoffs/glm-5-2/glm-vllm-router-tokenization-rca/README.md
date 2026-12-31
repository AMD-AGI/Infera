# GLM-5.2 vLLM Python router tokenization CPU root-cause analysis

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cpu` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:router` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/trace-analysis/README.md).

## Purpose

Locate time spent synchronously tokenizing routing keys.

## Run and environment

GLM-5.2 vLLM v0.34 P4D4 C104, early Python-router throughput limitation, Nov 18. Actual source profile capture and matched operator context. The AgentX timing used simulated acceptance 2.99.

Original run identities: `s8-router-profile`, `s7b`, `s9`, `s10`.

## Results

Python router CPU one core 100%, py-spy 87% in tokenizer.encode (`pick_targets->hash_for`), /metrics stalled >60s while P API server samples idle. s9 skip-tokenization round-robin router ~15ms metrics and 36,923 tok/s/GPU vs s8 31,384; s10 Rust+ordered dispatch 36,265 metrics ~10ms, CPU 24%. D queue remained 5.08s after load-aware router, invalidating simple imbalance attribution. These comparisons differ routing and API count; source does not isolate threadpool U15 fix.

Comparison: Observe router process stack and HTTP metrics responsiveness before blaming engine/tokenizer. Config of s7b/s8/s9/s10 differs; successful s9/s10 demonstrate practical operating points but not isolated worker-pool fix.

Validation: The py-spy dump and measured scores document the s8 diagnostic and s7b to s9 operational bypass. The U15 thread-pool change was unit-tested separately and was not deployed in this comparison.

### Retained output and validation examples

- [001-prefill-api2.txt](content/items/artifacts/001-prefill-api2.txt)
- [002-router-dump.txt](content/items/artifacts/002-router-dump.txt)
- [003-router-raw.txt](content/items/artifacts/003-router-raw.txt)
- [glm-vllm-router-nofile-limit/001-agentx_conc104.json](../glm-vllm-router-nofile-limit/content/items/artifacts/001-agentx_conc104.json)
- [005-agentx_conc104.json](content/items/artifacts/005-agentx_conc104.json)
- [glm-vllm-rank-queue-little-law/001-agentx_conc104.json](../glm-vllm-rank-queue-little-law/content/items/artifacts/001-agentx_conc104.json)
- [glm-vllm-rank-queue-little-law/002-ttft_breakdown.txt](../glm-vllm-rank-queue-little-law/content/items/artifacts/002-ttft_breakdown.txt)
- [008-agentx_conc104.json](content/items/artifacts/008-agentx_conc104.json)
- [009-ttft_breakdown.txt](content/items/artifacts/009-ttft_breakdown.txt)

### Additional measured scope

Score s7b→s9 30,091.178→36,922.650 total tok/s/GPU (+22.7%), output 287.58→342.67 tok/s/GPU, throughput 2.511→3.001 req/s, TTFT p50 28.5→6.79 s, completed/dropped 4,593/5→5,489/3. Diagnostic s8 Python router one saturated core, 87% tokenizer.encode and /metrics >60 s; s9 /metrics approximately 15 ms. Prefix compute share approximately 5% unchanged. This is an operational bypass result, not a measurement of the standalone U15 threadpool patch.

Comparison: Source explicitly s9 = s7b + router policy round-robin. Score snapshots identical except RUN; manual corrected router args not fully captured. Sequential same-node operating points, not repeated matched A/B. s8 is additionally 4 API servers per leg, use only for router profile/HTTP responsiveness comparison.

Validation: s9 router startup initially failed after tokenizer-path removal; required tokenizer path restored, engines not restarted during correction, smoke passed and full score rc 0. Source routing-only change leaves arithmetic unchanged. Original baseline model gate separately checked real acceptance, GSM8K/needle. Score limitations include simulated MTP and historical non-root dropped requests.

- The exact manual s9 restart command was not captured. The source report gives the corrected arguments.

## Reproduction

Align the s8 Python stack samples with router CPU and metrics response times. Compare s7b with s9 under matching engine configs. Record s10 separately with its Rust router and ordered dispatch.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher. The supplemental files have their own alias namespace.

### Retained execution inputs

- [010-render_cost.py](content/items/artifacts/010-render_cost.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `est-transport http --kv-event-transport zmq --router-tokenizer-path ${WIKI_PATH_001} --router-policy kv-aware --kv-prefill-overlap-weight 20 --kv-decode-` | [002-router-dump.txt](content/items/artifacts/002-router-dump.txt) (line 1) |
| `WIKI_PATH_110` | `aa-off1250g-lru-desc512 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_110} IP=192.0.2.1 P_GEM=0 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [017-engine-config.env](content/items/artifacts/017-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |
| `WIKI_PATH_111` | `export MODEL=${MODEL:-${WIKI_PATH_111}}` | [027-pd1_up.sh](content/items/artifacts/027-pd1_up.sh) (line 18) |
| `WIKI_PATH_112` | `R=${R:-${WIKI_PATH_112}}` | [027-pd1_up.sh](content/items/artifacts/027-pd1_up.sh) (line 13) |

## Limitations

The s9 change bypassed tokenization. The result cannot be credited to a later thread-pool implementation.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-prefill-api2.txt](content/items/artifacts/001-prefill-api2.txt)
- [002-router-dump.txt](content/items/artifacts/002-router-dump.txt)
- [003-router-raw.txt](content/items/artifacts/003-router-raw.txt)
- [glm-vllm-router-nofile-limit/001-agentx_conc104.json](../glm-vllm-router-nofile-limit/content/items/artifacts/001-agentx_conc104.json)
- [005-agentx_conc104.json](content/items/artifacts/005-agentx_conc104.json)
- [glm-vllm-rank-queue-little-law/001-agentx_conc104.json](../glm-vllm-rank-queue-little-law/content/items/artifacts/001-agentx_conc104.json)
- [glm-vllm-rank-queue-little-law/002-ttft_breakdown.txt](../glm-vllm-rank-queue-little-law/content/items/artifacts/002-ttft_breakdown.txt)
- [008-agentx_conc104.json](content/items/artifacts/008-agentx_conc104.json)
- [009-ttft_breakdown.txt](content/items/artifacts/009-ttft_breakdown.txt)
- [010-render_cost.py](content/items/artifacts/010-render_cost.py)
- [011-REPORT-upstream.md](content/items/artifacts/011-REPORT-upstream.md)
- [012-README.md](content/items/artifacts/012-README.md)
- [014-summary.out](content/items/artifacts/014-summary.out)
- [017-engine-config.env](content/items/artifacts/017-engine-config.env)
- [018-engine-config.env](content/items/artifacts/018-engine-config.env)
- [glm-vllm-prefill-host-tier-capacity/008-hit_timeline.txt](../glm-vllm-prefill-host-tier-capacity/content/items/artifacts/008-hit_timeline.txt)
- [020-hit_timeline.txt](content/items/artifacts/020-hit_timeline.txt)
- [024-smoke.out](content/items/artifacts/024-smoke.out)
- [025-probe-stats.out](content/items/artifacts/025-probe-stats.out)
- [glm-vllm-gem-vmm-device-copy/011-longctx.out](../glm-vllm-gem-vmm-device-copy/content/items/artifacts/011-longctx.out)
- [027-pd1_up.sh](content/items/artifacts/027-pd1_up.sh)
