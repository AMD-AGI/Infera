# Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance)

## Purpose

Completed diagnostic/reproduction procedure and selected observed outputs.

A scheduler-free benchmark and profiler for **steady-state speculative decode** of one model. A plain Python driver (`bench/profile_decode.py`) builds the engine's own target `TpModelWorker` and MTP `EAGLEWorkerV2` on every TP rank (it spawns its own ranks with `torch.multiprocessing.spawn`), fills the KV pools with physically valid random data, and calls `worker.forward_batch_generation(batch)` in a loop on one fixed `ScheduleBatch`. No Scheduler, no HTTP server, no PD transfer path. The tool's README states ~6 min per data point instead of a full server bring-up; the measured fixed cost depends on the JIT cache (TP4 C4 `load_pool_capture` 823.9 s cold vs 62.2 s warm, decode 62.46 s).

It answers: **"what does one full speculative decode iteration (draft -> target verify -> draft extend) cost at batch C and context L on this topology, and which kernels make it up?"** It does not answer serving throughput, TTFT, scheduling, KV transfer, or output correctness.

Transferability: [arch:MTP] [arch:MLA] [arch:DSA] for the code as written (GLM-5.2-MXFP4, SGLang 402df1e1); the method (drive the engine's worker objects, make every synthetic part explicit, gate on a deterministic quantity, count the fast path) is [agnostic].

## Environment

Original recorded handoff: `tool-inprocess-step-bench`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

## Result

The retained code, configuration and measured task output document the successful diagnostic/reproduction procedure.

## Interface

Use the [code pointer](items/codes/POINTER.md) for the in-process implementation and matching port. Invoke the retained profile_decode.py entry point inside the pinned serving container with model path, result directory, graph settings and the forwarded SGLang ServerArgs. It exports iteration timing and operator data.

## Boundary

1. Check the worker revision and EAGLEWorkerV2 path, TP/DP placement and cache layout before replay. Count target and draft graph launches separately.
2. Keep synthetic KV and acceptance settings in the run record. Use unprofiled iterations for step timing and compare the matching served batch before attributing TPOT.
