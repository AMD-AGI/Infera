# DeepSeek-V4.1 Flash full speculative decode benchmark tools

## Purpose

Actual in-process target and draft forwards with real model weights, TP4 attention-DP4 EP4 and DSPARK MTP shape. Tool 3 target/draft graph counters equal measured verify counts; Tool 2 measures per-op graph forwards.

## Result

Recompute the archived B32/L128K point from this directory with
`python3 items/codes/regen/step_table.py items/result/t3g_b32_l128k`.
The table excludes iterations 1–3 and the instrumented window 38–46.
Check the measured acceptance and 72 target and draft graph launches in
[the recorded counts](items/result/t3g_b32_l128k/result_yihou.json).
A fresh run writes to the separate `t3r_b32_l128k` directory.

25 successful tool and server-control records retained. Tool 3 B32/L128k measured 33.33 ms step p50 with all graph gates passing. Tool 2 records per-op rollup ratio and actual graph-forward time.

[Selected measured result](items/result/summary.json).

## How to run

Use the [recorded procedure](items/command) with the supplied kit.

The copied scripts are desensitized editions of the Infera `626535bab` kit, not byte-identical to it. Kept as recorded because renaming would break the artifact: the `patches/*.diff` files are recorded against the originals at Infera `02a3ff5f8` and keep their literal owner guards and `_yihou` identifiers, and the `*_yihou` output and script names are the real names at `626535bab`. Renamed for publication: `scripts/nfs_chain/go_cru_nightly.sh` exports `ALLOCATION_ID` instead of the original scheduler job variable. The unshipped launcher it calls reads the original name, so with that launcher no allocation label is added.

Set `MODE=prepare WORK=/path/to/wiki-artifact-run` to assemble the complete source kit on CPU. The default GPU mode requires the stated image, model and idle devices.

## Interface

Use the full speculative benchmark [Tool 3](items/codes/dsv41_decode_bench_tool_nightly.packup_20261204/scripts/tool3_nt/README.md) and per-operator [Tool 2](items/codes/dsv41_decode_bench_tool_nightly.packup_20261204/scripts/tool2_nt/README.md). The [command](items/command) configures the matching image and model and reproduces the measurement calls. The tools produce timing and operator data for the configured full step.

## Boundary

The synthetic-prefix boundary and simulated acceptance are explicit. The retained evidence establishes a measurement harness output, with separate native output and deployed candidate qualification.
