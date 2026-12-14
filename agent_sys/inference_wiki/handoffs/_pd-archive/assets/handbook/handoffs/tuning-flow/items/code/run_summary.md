# run_summary.py - one comparable row per run

What: prints score (tok/s/chip), qps, mean ISL, TTFT p50/p90, TPOT, GPU/CPU prefix-hit rate and dropped-error count
from an AgentX/AIPerf result json, one row per run directory.

Why: every step of the tuning flow compares a run against a named reference; the score alone is not enough because the
closed-loop mix varies > 3 % between runs (score ~ qps x mean ISL). The row puts qps, ISL, TTFT and hit rates next to
the score so a "gain" from a lighter mix or a TTFT trade is visible at once. It is a desensitized reduction of the
summary script used in the 4+4 reproduction campaign (that version also appended KV-transfer latency, prefill queue
time and decode transfer-stage quantiles from the AIPerf server-metrics export; add those for step 5).

How: `python3 -I run_summary.py ${WORK}/runs/ref ${WORK}/runs/lever1`. The json keys are those of the AIPerf version
pinned by InferenceX 918524ff; check them on a new client version. Under PP/DCP verify the GPU denominator of
`per_gpu` against the real number of P+D GPUs.
