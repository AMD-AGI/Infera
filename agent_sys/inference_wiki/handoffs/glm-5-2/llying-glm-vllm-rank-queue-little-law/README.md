# GLM-5.2 vLLM rank queue little law

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:kv-transfer` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `role:diagnostic` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4 s9 C104; exact 120 complete scrapes per role in 05:49–06:09 UTC interior scoring interval Nov18. P one PP-group scheduler; D four DP ranks.

Original run identities: `s9-C104-05:49–06:09`.

## Results

Actual source s9 JSONL interval: P queue count Δ3688/1190s=3.0992/s; mean waiting14.25→Little-law4.598 s versus histogram mean4.751 s. D count Δ3627/1190s=3.0479/s; waiting22.008→7.221 s versus histogram6.811 s. D running66.517, KV waiting-to-start19.9, deferred2.067. P cache-accounting counters local hit48.61M/external301.89M/query373.46M, remainder22.96M assuming matched query semantics.

Comparison: One run diagnosed within matching counter/sample interval; distinct per-role crossing rates, no causal intervention.

Validation: Actual raw scrape samples projected by read-only audit code; full source compressed hash and source endpoint-role mapping in metadata, independent recomputation of closure and rank means. Approximate finite-window Little closure, not serving quality certification.

### Retained output and validation examples

- [001-agentx_conc104.json](content/items/artifacts/001-agentx_conc104.json)
- [002-ttft_breakdown.txt](content/items/artifacts/002-ttft_breakdown.txt)
- [003-samples.jsonl.gz](content/items/artifacts/003-samples.jsonl.gz)
- [004-engine-config.env](content/items/artifacts/004-engine-config.env)

### Sampled queue and counter replay


The s9 C104 interior window contains 120 complete samples for the single P scheduler population and four D DP ranks. P queue count delta 3,688 over 1,190 s yields 3.099 req/s; mean waiting 14.25 yields 4.598 s compared with the worker histogram mean 4.751 s. D count delta 3,627 yields 3.048 req/s and an estimated 7.221 s compared with 6.811 s. Distinct nested KV-fetch and deferred states remain separate observations.

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [004-engine-config.env](content/items/artifacts/004-engine-config.env)
- [005-metrics_sampler.py](content/items/artifacts/005-metrics_sampler.py)
- [006-metrics_snap.py](content/items/artifacts/006-metrics_snap.py)

### Sampled-counter replay


Run the following command from this Handoff directory. The timestamps are relative to the first actual scrape; the original UTC boundary is in the source reference. Histogram-matched crossing rates take precedence where present. The supplied global rate is an approximation for other aggregate queues.

```sh
python3 -I ../../../utils/residence.py content/replay/samples.tsv 1970-01-01 00:00:00 00:19:50 3.0992 --engine vllm --expect-ranks prefill=0 --expect-ranks decode=0,1,2,3 --json content/replay/observations.json
```

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [004-engine-config.env](content/items/artifacts/004-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `aa-off1250g-lru-desc512 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=0 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [004-engine-config.env](content/items/artifacts/004-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-agentx_conc104.json](content/items/artifacts/001-agentx_conc104.json)
- [002-ttft_breakdown.txt](content/items/artifacts/002-ttft_breakdown.txt)
- [003-samples.jsonl.gz](content/items/artifacts/003-samples.jsonl.gz)
- [004-engine-config.env](content/items/artifacts/004-engine-config.env)
- [005-metrics_sampler.py](content/items/artifacts/005-metrics_sampler.py)
- [006-metrics_snap.py](content/items/artifacts/006-metrics_snap.py)
- [007-README.zh-CN.md](content/items/artifacts/007-README.zh-CN.md)
- [Actual timestamped rank samples](content/replay/samples.tsv)
- [Independent reference arithmetic](content/replay/reference.json)
- [Actual CPU replay observations](content/replay/observations.json)
