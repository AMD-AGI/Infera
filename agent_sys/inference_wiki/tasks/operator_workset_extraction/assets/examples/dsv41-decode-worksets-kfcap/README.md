# DeepSeek-V4.1 actual decode workset input capture

## Purpose

Actual served decode input capture and workset extraction for the measured C320 operating point. Preserves live batch distributions, tensor layouts, route and operator input provenance.

## Result

The source capture recorded 71 files and 63 indexer chains. Live rank occupancy and operator shapes establish sampled case scope; the source lists reference methods and numerical gates per operator.

[Selected measured result](items/result/summary.json).

## How to run

Use the [recorded procedure](items/command) with the supplied kit.

Set `MODE=prepare WORK=/path/to/owned/run` to assemble the source kit on CPU. The historical routing tensor is external; supply `ROUTING_PT` with the recorded SHA-256. The omitted indexer chains must be recovered from the original capture or recaptured before building its cases. Set `FORGE_SKILL_ASSETS` to the installed kernel-forge skill assets. See the bundled capture reference and original capture launcher configuration. The restored original `tests/test_capture_cpu.py` exercises capture and replay with CPU fixtures. The full `tests/test_kit_cpu.py` also needs the compatible AKLR knowledge-book checkout at `forge/src/aklr/harness/skills/kernel-optimization-book` for its Forge dry-run checks; the original editable engine stage sources and protected worksets are provided.

## Interface

Follow the [workset preparation procedure](items/command). The retained generator in items/codes builds the ws_<op> workset and matching engine source, refreshes cases after captured data is staged, and verifies protected-file digests. The output is consumed by the sealed independent reference gate.

## Boundary

The shipped worksets are staged inputs. Run independent reference and seal checks before claiming qualified optimization workloads; external captured tensors are identified by source provenance.
