# InferenceX #5589 CI: DSv4.1-Flash MI355X SGLang P/D on Infera router 0.3.4 (2026-12-13)

**Links**
- PR: https://github.com/SemiAnalysisAI/InferenceX/pull/5589
  - Branch: `amd/dsv41flash-mi355x-infera-router-0.3.4`
  - Head: `fe0f660c`
  - Label: `full-sweep-fail-fast`
- Unofficial run: https://inferencex.semianalysis.com/inference?unofficialRun=49083567384

**CI run:** cluster mi355x-amds, image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111@sha256:190c60d4...`.

## Timeline

| Run | Slurm job | Result | Root cause | Fix |
|---|---|---|---|---|
| sweep 49062845021 (head 281d6cde) | 57241 | canary FAILED | All 210 warmup requests got 503 `no active worker for model="deepseek-ai/DeepSeek-V4.1-Flash"`. Workers registered as `DeepSeek-V4.1-Flash` (srtctl default = checkpoint dir name); the Infera router matches the model name exactly. | Commit `fe0f660c`: `served-model-name: deepseek-ai/DeepSeek-V4.1-Flash`, both roles, as #5485 does. |
| sweep 49083567384 attempt 1 | 57260 | canary FAILED | `infera_router_0` exited at startup: tokenizer `snapshot_download` got HF API 429 (shared quota of 1000 requests per 5 min). Infra flake; run 1 resolved fine. | Rerun only (`gh run rerun --failed`). |
| attempt 2 | 57262 | canary FAILED | Run aborted on a root warmup failure. Three long-ISL warmup requests (343k-444k tokens) ran 800-950 s; the engines answered 200 OK, but the client got no content (`InvalidInferenceResultError`). 812 of 853 warmup requests were ok. #5345 used the same thinking/reasoning-parser env and passed, so this is not the recipe. Exact cause not established. | Rerun only. Did not reproduce. |
| attempt 3 | 57265 | **SUCCESS** | Canary, c896, c1024 and eval all passed. | — |

## Attempt 3 results

Per-point JSON is in `attempt3_bmk/`.

| Conc | tok/s/GPU | TTFT p50 / p90 s | TPOT p50 ms | Intvty p50 / p90 | Engine cache hit GPU / overall | Empty-content errors |
|---:|---:|---|---:|---|---|---:|
| 768 | 297,895 | 12.6 / 34.9 | 14.9 | 67 / 47 | 0.478 / 0.532 | 24 |
| 896 | 278,676 | 19.0 / 48.4 | 14.1 | 71 / 49 | 0.461 / 0.523 | 35 |
| 1024 | 272,613 | 22.8 / 63.5 | 14.0 | 71 / 48 | 0.453 / 0.525 | 37 |

## Finding: low engine cache hit (open)

On the same InferenceX metric (`server_metrics.cache`), the cache hit rate is far below the trace's theoretical 96.7%, which CI flags as a warning:

| Run | Router | GPU / overall cache hit |
|---|---|---|
| CI | Infera | ~0.47 / ~0.53 |
| Local, n01-29 (`../inf1b`) | Infera | 0.579 / 0.636 |
| Local, n01-29 (`../e1bsgl`) | Old gateway | 0.872 / 0.956 |

The earlier claim of "same P hit 0.910 vs 0.913" used a different counter.

What the CI router log shows:
- The render probe was verified.
- Session-affinity picks: 64,532 hit and 10,681 new, out of 75,213.
- kv-aware picks with `cache_hits>0`: 60,794 of 75,213.

The Infera source aligns `bootstrap_room % dp_size` to the chosen prefill DP rank (`rust/router/src/dp.rs`), so a DP-rank mismatch is ruled out at code level. The cause is not established.

TTFT grows with concurrency, which is consistent with prefill recompute.

## Files

- `attempt3_bmk/*.json`: per-point InferenceX results.
- `attempt3_config.yaml`: the resolved srt-slurm config.
- `attempt2_failure/`: `failures.jsonl` and the error records from aiperf.
- `pr/pr5589_body.md`: the current PR body. The lead updated it with the CI table and corrected the router notes.
- `pr/pr5589.diff`: the PR diff against main.

The full CI artifacts were not committed (server logs 205 MB). Fetch them with `gh api repos/SemiAnalysisAI/InferenceX/actions/runs/49083567384/artifacts`. Local copy: `/var/tmp/yihou/ifx5589/run{2,3}/`.
