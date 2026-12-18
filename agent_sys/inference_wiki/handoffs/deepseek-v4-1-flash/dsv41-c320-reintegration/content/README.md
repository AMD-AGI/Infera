# DeepSeek-V4.1-Flash C320 Forge reintegration and MX_QK guard

**Tags** `agent_sys_type:handoff` `main_propose:e2e` `main_propose:kernel-forge` `scope:di` `kind:handoff` `stage:d` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `attention:csa2` `attention:swa` `moe:routed` `main-kernel:sparse-mla` `main-kernel:routed-moe`

## Purpose

Record a same-node, D-only overlay A/B and the separate numerical and
routing checks that determine whether to adopt a candidate.

## Schema

[Measured summary](items/text.json) contains the reported serving
delta, repeat band, acceptance and routing guard. The source is
pinned to the reviewed revision and original summary digest. Engine
versions and kernel packages are part of each measurement basis.

## Result

The nightly SGLang 1.0 overlay timed at 8.68 ms TPOT p50 versus
9.93 ms native, a 12.6% decline. The native repeat band on that node
was 0.9%. The profile-off headline comparison used one run per arm
and simulated acceptance. The routing guard was unmeasured on that
exact nightly kernel set. Its recorded adoption status is **open**.

Two earlier SGLang 0.5.23 Forge overlay results at 8.03 and 8.05 ms
from a different test arm used the accuracy-invalid sparse MLA
MX_QK path. It collapsed MoE routing. The broken pooled L1 distance
was 0.8126. With exact64 the distance was 0.0773, and SQNR on the
production-sized KV pools recovered from 4.6–5.1 dB to 36.0–36.7 dB.
The corrected 0.5.23 overlay recorded 8.54 ms in the later same-node
comparison against AKLR 8.39 ms and an older AKLR reference at 8.68 ms.

## Boundary

Apply the staged qualification on the same code and image. While
iterating, use a lightweight native curl and known-answer needle.
For adoption, check production pool correctness, native acceptance,
per-rank dispatch and fallback, and a same-node repeat with the exact
candidate. See the [workflow](../../../../workflows/dsv41-c320-decode-kernels/README.md).
