# Muse public accepted C40 and C58 recipe bundle

## Purpose

Document the accepted public throughput operating point using the complete C58 recipe.

## Tree position

Public recipe result, reusable comparison example.

## Propose reason

Compare the selected public operating points under the same declared model, engine, image and workload while preserving the throughput/interactivity trade-off.

## How to run

Use the [merged public recipe](https://github.com/SemiAnalysisAI/InferenceX/pull/5193) in the InferenceX workflow. Recompute the preserved source comparison with `sh items/command`.

## Result

Official accepted workflow C40 48,417.83903 to C58 57,685.76332 tok/s/GPU (+19.14%), with different concurrency and bundled recipe parameters. The two workflow runs concluded SUCCESS, and PR #5193 merged on 2026-11-26. Both projected raw results show one common invalid-response adapter drop and separately report warmup exclusions. The result qualifies the combined public operating point and declared benchmark contract.

## Environment

SGLang Muse 1106 image `sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2`; MI355X TP4/EP4; public AgentX dataset semianalysisai/cc-traces-weka-062126; aggregated model amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4.

## Watch out

Operating-point throughput/interactivity trade-off; the public bundle combines runtime and cache configuration with concurrency. Preserve the complete recipe. Native public workflow qualification measures the declared score contract.

## Feed back

Use the published recipe and repeat the accepted public workflow when transferring to an applicable environment.

## Sources

- [Public C40 workflow](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42879019953).
- [Public C58 workflow](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45324251770).
- [Merged recipe PR](https://github.com/SemiAnalysisAI/InferenceX/pull/5193).
- [Public qualification status](items/result/public-qualification.json).
- [Selected source artifact hashes](../SOURCE.json).
