# Actual calibrated capture-mode serving profile, Muse TP4 C40

## Purpose

Demonstrate capture-to-replay attribution on the serving path.

## Tree position

- Related: Muse live window profiler example.

## Propose reason

Capture API correlation is required to resolve GPU graph-replay dispatches to the originally captured HIP operation.

## How to run

Run `sh items/command` to replay the saved aggregate calculation and validate the retained attribution records. For a new live capture follow the calibrated profiling Task with the captured image, four ranks, C40, 20 VERIFY steps, and the successful capture settings.

## Result

The captured graph replay contains 21,900 VERIFY and 2,680 DRAFT graph dispatches per rank across four actual server processes. All resolve to captured HIP API records. The saved profile has 20 VERIFY steps per rank, zero unattributed dispatches, zero causality violations, zero missing symbols and about 4.64% maximum other/unassigned VERIFY time. Both window and capture smoke gates passed.

## Environment

See [source environment](items/env/environment.md) and [capture config](items/kit/config/calibprof-tp4-c40-v180p3.json).

## Watch out

Keep the successful capture window separate from other profiler runs. Raw traces are external; the CPU replay verifies the saved attribution totals and aggregate arithmetic. It requires the original traces to independently rerun raw capture correlation.

## Feed back

Use distinct launch-capture and replay identifiers and retain all process-level counts so graph attribution can be checked after capture.

## Sources

- [Source revision and file digests](../SOURCE.json)
- [Capture attribution](items/result/capture_attrib.jsonl)
- [Saved aggregate](items/result/summary.json)
- [Raw GPU-trace hashes](items/result/traces.sha256)
