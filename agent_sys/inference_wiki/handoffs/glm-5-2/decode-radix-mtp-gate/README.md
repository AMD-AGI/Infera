# Decode radix reuse with EAGLE and native accuracy checks

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cache` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:cache` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:router` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Decode radix reuse with EAGLE and native accuracy checks.

## Run and environment

GLM-5.2, two MI355X nodes with TP4/DP4 DPA on each leg, EAGLE 5/1/6, CAR disabled, prefill HiCache, chunk 8192/rank, fp8 KV page 64, SGLang v0.5.19-derived image nextnfix-hicache-decrad. Actual output gates use native acceptance.

### Additional run details

`B decode radix correctness gate`, `B/B2 true GSM8K 1319`, `B2 real local reuse/answer gate`.

## Results

Stock decode radix+MTP rejected; patched startup enabled radix and KV events, and the router subscribed to all four decode DP ranks. Two real-output GSM8K (1319 prompts, concurrency 64) strict 0.9682 random few-shot and 0.9757 fixed few-shot; 95.1% of fixed few-shot requests reused a decode prefix. Router cache probe hit 169/170 blocks on second request and zero after decode-only flush; all semantic probe answers correct.

[Structured evidence](content/items/result/summary.json).

### Additional checks

The September 28 follow-up recorded 24/24 known answers with a separate positive local-reuse check. The earlier strict text-equality gate still reports false.

## Reproduction

Apply the original SGLang EAGLE topk=1 decode-radix permission and Infera wrapper/harness flags. Set SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1 on decode and enable KV events; verify actual engine dispatch and router subscriptions. Run original gate_probe and InferenceX full native GSM8K both random/fixed few-shot.

### Additional replay inputs

Check the opt-in guards and KV event subscription. Measure repeat-prefix hits before and after a decode-only flush. Compare the separate native answer and local reuse checks.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `MODEL = (os.environ.get("MODEL") or os.environ["WIKI_PATH_001"])` | [003-repro_decode_args.py](content/items/artifacts/003-repro_decode_args.py) (line 25) |
| `WIKI_PATH_003` | `"out": "${WIKI_PATH_003}",` | [007-b-gate.json](content/items/artifacts/007-b-gate.json) (line 7) |

## Limitations

Raw initial probe pass=false on token-exact prefix equality only; even two no-reuse controls differed across DP ranks, semantic answers were correct, and full GSM8K passed threshold. No bitwise identity claim. Compatibility and accuracy gates only; single-run serving comparisons established no throughput gain and are not retained.

### Additional scope limits

Even cold controls differed in text. The successful semantic checks do not imply token-exact parity.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/native-gates.txt)
- [Source artifact 2](content/items/result/source/b-gate.json)
- [Source artifact 3](content/items/result/source/gsm8k-random.json)
- [Source artifact 4](content/items/result/source/gsm8k-fixed.json)
- [Source artifact 5](content/items/code/01-sglang-decode-radix-allow-eagle.patch)
- [Source artifact 6](content/items/code/02-infera-decode-radix-spec-opt-in.patch)
- [Source artifact 7](content/items/code/gate_probe.py.txt)

### Additional measurements and inputs

- [Recorded result and validation scope](content/result.json)
- [001-01-sglang-decode-radix-allow-eagle.patch](content/items/artifacts/001-01-sglang-decode-radix-allow-eagle.patch)
- [002-02-infera-decode-radix-spec-opt-in.patch](content/items/artifacts/002-02-infera-decode-radix-spec-opt-in.patch)
- [003-repro_decode_args.py](content/items/artifacts/003-repro_decode_args.py)
- [004-gate_probe.py](content/items/artifacts/004-gate_probe.py)
- [005-repro-patched.txt](content/items/artifacts/005-repro-patched.txt)
- [006-repro-unpatched.txt](content/items/artifacts/006-repro-unpatched.txt)
- [007-b-gate.json](content/items/artifacts/007-b-gate.json)
- [008-results_2026-09-24T09-13-24.334558.json](content/items/artifacts/008-results_2026-09-24T09-13-24.334558.json)
- [009-results_2026-09-24T10-09-38.156438.json](content/items/artifacts/009-results_2026-09-24T10-09-38.156438.json)
- [010-radix-answer-gate.json](content/items/artifacts/010-radix-answer-gate.json)
- [011-radix-local-reuse-check.json](content/items/artifacts/011-radix-local-reuse-check.json)
