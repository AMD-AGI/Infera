# DeepSeek-V4.1 Flash C320 calibrated served GPU profile

## Purpose

Four real TP ranks, twenty VERIFY steps each, in the served SGLang PD decode pool at AgentX C320. Captured attribution passes the calibration gates.

## Result

4/4 ranks captured; twenty VERIFY steps per rank; zero unattributed, causality-violation and missing-symbol counts; worst unassigned share 1.69%; smoke window passed. VERIFY kernel time approximately 33.46 ms per step.

[Selected measured result](items/result/summary.json).

## Reproduction

Use the [recorded procedure](items/command) with the supplied kit.

## Boundary

Profiler-loaded observation within the captured window and recorded dispatch, establishing diagnostic attribution.
