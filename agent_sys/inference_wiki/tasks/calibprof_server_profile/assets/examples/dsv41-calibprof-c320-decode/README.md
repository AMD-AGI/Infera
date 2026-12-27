# DeepSeek-V4.1 Flash C320 calibrated served GPU profile

## Purpose

Four real TP ranks, twenty VERIFY steps each, in the served SGLang PD decode pool at AgentX C320. Captured attribution passes the calibration gates.

## Result

4/4 ranks captured; twenty VERIFY steps per rank; zero unattributed, causality-violation and missing-symbol counts; worst unassigned share 1.69%; smoke window passed. VERIFY kernel time approximately 33.46 ms per step.

- [Measured summary](items/result/summary.json) records the expected/observed rank counts and attribution gates.
- [Per-rank table](items/result/table.json) contains VERIFY and DRAFT timing by recorded rank.
- [Derived phase-family table](items/result/calib_families.md) provides the per-step attribution used in the independent workset comparison.
- [Window smoke verdict](items/result/smoke/validate-window.json) and [trace hashes](items/result/traces.sha256) identify the captured window.
- [Readable rank table](items/result/table.md) is the human-facing view of the measurements.

## How to run

Use the [recorded procedure](items/command) with the supplied kit.

Set `MODE=prepare OUT=/path/to/owned/run` to stage the complete source kit without modifying the example. GPU mode builds the recorded profiler revision using the configured fork and requires the external PD launch chain, scheduler adapter, model and image.

## Environment

See the [recorded environment](items/env/environment.md) for pinned software, image and hardware conditions.

## Watch out

1. Activate the profiler in each decode worker via the .pth hook. The recorded SGLang 1.0 launch lost environment settings supplied only to the outer container.
2. Check profiler library resolution in the target image. A foreign ROCPROFILER_REGISTER_LIBRARY can abort ROCm 10 wheels during startup.
3. Read the archived config for rank count and CALIB_STEPS. Recover PYTHONPATH and registration settings from the effective worker environment before replay.
4. The family generator was reconstructed on December 4 and checked against the archived December 2 tables. It replays attribution from table.json. Collect new traces to assess different dispatches.
