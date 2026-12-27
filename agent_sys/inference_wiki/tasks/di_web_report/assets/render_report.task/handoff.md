# Muse Spark AgentX Web report

## Purpose

Render the original checked Muse Spark TP4/EP4 InferenceX comparison so a
reader can trace each plotted number back to the two public workflow runs.

## How to run

Run `./items/command "$OUTPUT_DIR"` with a dedicated artifact directory and
Python 3.10 or newer. The input is the embedded evidence summary. The
projection CSV contains the values checked independently by the validator.

## Result

The C40 and C58 rates are 48,417.83903 and 57,685.76332 total tok/s/GPU.
Their +19.14% difference is an operating-point comparison across two sweeps.
Model correctness was unmeasured. Open `items/result/report.html` and
`items/result/summary.json` for the rendered and machine-readable results.
See `items/result/evidence.json` for the evidence links and detailed scope.

## Environment

Rendering requires a CPU and the standard Python library. The producing
environment is in `items/env/environment.md`. The original measurements
used the SGLang aggregate TP4/EP4 recipe on four MI355X GPUs.

## Watch out

Keep the source operating-point classification when using these points.
Their effective overrides differ. A same-load, one-change causal attribution
or a correctness claim needs its own evidence.
