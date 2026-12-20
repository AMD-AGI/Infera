# GLM-5.2 decode radix mtp compatibility

**Tags** `agent_sys_type:handoff` `arch:mtp` `attention:dsa` `bottleneck:cache` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-copy` `main_propose:e2e` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

September 24/28 GLM-5.2 SGLang v0.5.19 era, P/D TP4/DP4, EAGLE 5/1/6, DSA, FP8 KV, verified compatible no-CAR path. Patched opt-in and actual UnifiedRadixCache with native KV events. No claim of maximum serving throughput gain.

Original run identities: `B decode radix correctness gate`, `B/B2 true GSM8K 1319`, `B2 real local reuse/answer gate`.

## Results

Guarded decode radix enablement restored real D-local prefix reuse under EAGLE topk=1: repeated ~11K prefix hit 169/170 blocks and after decode-only flush hit 0. Genuine GSM8K strict 0.9682 random/fixed 0.9757, both above declared 0.9 gate. Follow-up independent local-reuse and answer gate passed all 24 known answers; strict text-parity was false, even for cold/cold, and is explicitly retained. Scope is working cache reuse and compatibility.

Comparison: Original startup rejects decode radix with speculation; guard permits only compatible EAGLE topk=1. Probe identical shared prefix, compare genuine hit versus decode-only flush, controlled answer and full GSM8K; follow-up corrected parity acceptance method.

Validation: Original b-gate.json has coherence=true, echo_exact=true, prefix_reuse_equal=false, no_degenerate=true, pass=false for strict textual parity. The full actual GSM8K results and independent later radix-answer-gate.json passed=true (24 answers) and radix-local-reuse-check.json passed=true with real acceptance. These prove target functionality, not text parity or speedup.

### Retained output and validation examples

- [004-gate_probe.py](content/items/artifacts/004-gate_probe.py)
- [007-b-gate.json](content/items/artifacts/007-b-gate.json)
- [008-results_2026-09-24T09-13-24.334558.json](content/items/artifacts/008-results_2026-09-24T09-13-24.334558.json)
- [009-results_2026-09-24T10-09-38.156438.json](content/items/artifacts/009-results_2026-09-24T10-09-38.156438.json)
- [010-radix-answer-gate.json](content/items/artifacts/010-radix-answer-gate.json)
- [011-radix-local-reuse-check.json](content/items/artifacts/011-radix-local-reuse-check.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-01-sglang-decode-radix-allow-eagle.patch](content/items/artifacts/001-01-sglang-decode-radix-allow-eagle.patch)
- [002-02-infera-decode-radix-spec-opt-in.patch](content/items/artifacts/002-02-infera-decode-radix-spec-opt-in.patch)
- [003-repro_decode_args.py](content/items/artifacts/003-repro_decode_args.py)
- [004-gate_probe.py](content/items/artifacts/004-gate_probe.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `MODEL = (os.environ.get("MODEL") or os.environ["WIKI_PATH_001"])` | [003-repro_decode_args.py](content/items/artifacts/003-repro_decode_args.py) (line 25) |
| `WIKI_PATH_002` | `File "${WIKI_PATH_002}", line 517, in _decode_radix_cache_unsupported_reason` | [005-repro-patched.txt](content/items/artifacts/005-repro-patched.txt) (line 2) |
| `WIKI_PATH_003` | `"out": "${WIKI_PATH_003}",` | [007-b-gate.json](content/items/artifacts/007-b-gate.json) (line 7) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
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
