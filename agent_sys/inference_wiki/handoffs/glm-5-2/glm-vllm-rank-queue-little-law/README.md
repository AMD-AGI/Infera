# GLM-5.2 vLLM per-role queue and residence closure with Little's law

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:kv-transfer` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `method:littles-law` `method:queue-analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Reconcile sampled queue lengths with stage residence per serving role.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4 s9 C104; exact 120 complete scrapes per role in 05:49–06:09 UTC interior scoring interval Nov 18. P one PP-group scheduler; D four DP ranks. The AgentX timing used simulated acceptance 2.99.

Original run identities: `s9-C104-05:49–06:09`.

## Results

Actual source s9 JSONL interval: P queue count Δ3688/1190s=3.0992/s; mean waiting 14.25→Little-law 4.598 s versus histogram mean 4.751 s. D count Δ3627/1190s=3.0479/s; waiting 22.008→7.221 s versus histogram 6.811 s. D running 66.517, KV waiting-to-start 19.9, deferred 2.067. P cache-accounting counters local hit 48.61M/external 301.89M/query 373.46M, remainder 22.96M assuming matched query semantics.

Comparison: One run diagnosed within matching counter/sample interval; distinct per-role crossing rates, no causal intervention.

Validation: Actual raw scrape samples projected by read-only audit code; full source compressed hash and source endpoint-role mapping in metadata, independent recomputation of closure and rank means. Approximate finite-window Little closure, not serving quality certification.

### Retained output and validation examples

- [001-agentx_conc104.json](content/items/artifacts/001-agentx_conc104.json)
- [002-ttft_breakdown.txt](content/items/artifacts/002-ttft_breakdown.txt)
- 003-samples.jsonl.gz (gzip parts) [01](content/items/artifacts/003-samples.jsonl.part001-of-003.gz) [02](content/items/artifacts/003-samples.jsonl.part002-of-003.gz) [03](content/items/artifacts/003-samples.jsonl.part003-of-003.gz)
- [004-engine-config.env](content/items/artifacts/004-engine-config.env)

### Sampled queue and counter replay


The s9 C104 interior window contains 120 complete samples for the single P scheduler population and four D DP ranks. P queue count delta 3,688 over 1,190 s yields 3.099 req/s; mean waiting 14.25 yields 4.598 s compared with the worker histogram mean 4.751 s. D count delta 3,627 yields 3.048 req/s and an estimated 7.221 s compared with 6.811 s. Distinct nested KV-fetch and deferred states remain separate observations.

## Reproduction

Each numbered set represents one logical stream. Concatenate the gzip members in numeric order before parsing. For example, from this directory run `gzip -dc content/items/artifacts/003-samples.jsonl.part*.gz` to stream the first set to stdout. [SOURCE.json](SOURCE.json) records the ordered paths, compressed member digests and SHA-256 of the unpacked projection.

Use `gzip -dc` to inspect compressed payloads. Line numbers refer to the decompressed text.

Run the sampled-counter replay below with one P scheduler and four D ranks. Divide each role’s waiting occupancy by its own matched crossing rate. Compare against the corresponding pooled histogram.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [004-engine-config.env](content/items/artifacts/004-engine-config.env)
- [005-metrics_sampler.py](content/items/artifacts/005-metrics_sampler.py)
- [006-metrics_snap.py](content/items/artifacts/006-metrics_snap.py)

### Sampled-counter replay


Set `TMPDIR` to an existing writable task scratch directory. From this Handoff directory, run `sh content/replay/replay.sh`. It runs the following command with `out` set to a new directory under `TMPDIR`, compares the regenerated file byte for byte with the retained `content/replay/observations.json`, and exits non-zero on a difference. The retained file is not modified. The timestamps are relative to the first actual scrape; the original UTC boundary is in the source reference. Histogram-matched crossing rates take precedence where present. The supplied global rate is an approximation for other aggregate queues.

```sh
python3 -I -B ../../../utils/residence.py content/replay/samples.tsv.gz 1970-01-01 00:00:00 00:19:50 3.0992 --engine vllm --expect-ranks prefill=0 --expect-ranks decode=0,1,2,3 --json "$out/observations.json"
```

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [004-engine-config.env](content/items/artifacts/004-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `aa-off1250g-lru-desc512 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=0 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [004-engine-config.env](content/items/artifacts/004-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |

## Limitations

The 120 observations span 1,190 seconds. Client throughput is not automatically the D crossing rate, and cache counter remainders require matching populations.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-agentx_conc104.json](content/items/artifacts/001-agentx_conc104.json)
- [002-ttft_breakdown.txt](content/items/artifacts/002-ttft_breakdown.txt)
- 003-samples.jsonl.gz (gzip parts) [01](content/items/artifacts/003-samples.jsonl.part001-of-003.gz) [02](content/items/artifacts/003-samples.jsonl.part002-of-003.gz) [03](content/items/artifacts/003-samples.jsonl.part003-of-003.gz)
- [004-engine-config.env](content/items/artifacts/004-engine-config.env)
- [005-metrics_sampler.py](content/items/artifacts/005-metrics_sampler.py)
- [006-metrics_snap.py](content/items/artifacts/006-metrics_snap.py)
- [007-README.md](content/items/artifacts/007-README.md)
- [Actual timestamped rank samples](content/replay/samples.tsv.gz)
- [Independent reference arithmetic](content/replay/reference.json)
- [CPU replay](content/replay/replay.sh)
- [Actual CPU replay observations](content/replay/observations.json)
