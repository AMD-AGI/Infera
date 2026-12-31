# PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:mtp` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/README.md)

**Producing task** Historical informal deployment recorded in the primary evidence. The [serving experiment Task](../../../tasks/serving-experiment/README.md) covers the corresponding procedure.

## Purpose

What it is: a pitfall of prefill/decode (PD) disaggregation with speculative decoding (EAGLE / NextN MTP). In SGLang PD the prefill and decode are separate servers. If only the decode is started with `--speculative-algorithm EAGLE ...`, the prefill has no NextN (draft) layer and no draft KV pool, so the KV transfer carries no draft-layer KV, no draft DSA index-K and no draft seed (top-k / hidden state / DSA top-k seed). Nothing errors. The decode's draft layer then reads whatever its pool rows held for the prompt positions (zeros in a fresh process, stale rows of earlier requests later), and the first draft step of every new request has no seed and runs eager. The fix is to give the prefill the same EAGLE flags as the decode ("prefill MTP", called "mode S" in the DCP design notes; without it = "mode N").

When it applies: any PD deployment where the decode runs a draft model that consumes per-token state the prefill is supposed to produce (MTP/NextN, EAGLE heads, DSA indexer keys of the draft layer). It shows up as (a) a decode that is slow when fresh and gets "faster" as it runs ("cold/warm drift"), (b) a low real acceptance length, (c) eager draft steps that the server log does not report. It is invisible to throughput benchmarks that force the acceptance length (`SGLANG_SIMULATE_ACC_LEN`), except through its timing effects.

The observed 2P1D comparison used identical speculative settings on both legs after the repair.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/items/env/environment.md)

### Additional run details

`a4-spf`, `a4-spf2`, `a5-pmtp`, `a5-pmtp2`.

## Results

- **a5-pmtp vs a4-spf (teammate, fresh decode, prefill MTP on vs off)** — 34582 (reference: 33,793).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/items/result/summary.json)

### Additional checks

At the same busiest-rank load of six requests, decode steps fell from 48.7 to 36.5 ms. Cold k_scatter calls of 887–3,188 μs fell to 19–24 μs with draft KV seeded, then 16–25 μs in the following round. The prefill cost was about 4.6 GB/GPU and 3% more component work.

The cold control a4-spf, a fresh decode with the prefill started without MTP, is retained: its k_scatter tally [008-kscatter_calls.txt](content/items/artifacts/008-kscatter_calls.txt) has per-rank medians of 887.2–3,187.9 μs, and its engine pace [009-engine_pace.txt](content/items/artifacts/009-engine_pace.txt) shows 48.7 ms per decode step at six running requests on the busiest rank. The a5-pmtp files are [007-kscatter_calls.txt](content/items/artifacts/007-kscatter_calls.txt) (18.6–23.8 μs) and [005-engine_pace.txt](content/items/artifacts/005-engine_pace.txt) (36.5 ms). [010-kscatter_calls.txt](content/items/artifacts/010-kscatter_calls.txt) is the a5-pmtp2 tally of the following round (15.6–24.8 μs).

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/items/command)

### Additional replay inputs

Add the EAGLE flags on P only. Compare cold and next-round scatter times across ranks, then compare D steps at six requests on the busiest rank.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:2810` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `s --endpoint-type chat --streaming --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_002} --concurrency 176 --benchmark-duration 3600 --stats-interval 30 --ra` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:26357/metrics http://192.0.2.2:26613/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |

## Limitations

The benchmark used simulated acceptance. The arm with missing draft state is a mechanism control and cannot establish a native throughput gain.

### Additional scope limits

Stale draft state invalidates the earlier hot score. The repair used additional prefill space and compute.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/prefill-mtp-seed/README.md)

### Additional measurements and inputs

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-stage-b6-spf-pmtp.sh](content/items/artifacts/001-stage-b6-spf-pmtp.sh)
- [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt)
- [003-agentx_conc176.json](content/items/artifacts/003-agentx_conc176.json)
- [004-profile_export_aiperf.json](content/items/artifacts/004-profile_export_aiperf.json)
- [005-engine_pace.txt](content/items/artifacts/005-engine_pace.txt)
- [006-breakdown.txt](content/items/artifacts/006-breakdown.txt)
- [007-kscatter_calls.txt](content/items/artifacts/007-kscatter_calls.txt)
- [008-kscatter_calls.txt](content/items/artifacts/008-kscatter_calls.txt) (a4-spf cold control)
- [009-engine_pace.txt](content/items/artifacts/009-engine_pace.txt) (a4-spf cold control)
- [010-kscatter_calls.txt](content/items/artifacts/010-kscatter_calls.txt) (a5-pmtp2 following round)
