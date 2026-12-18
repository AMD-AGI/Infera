# DeepSeek-V4.1 actual decode workset input capture

## Purpose

Actual served decode input capture and workset extraction for the measured C320 operating point. Preserves live batch distributions, tensor layouts, route and operator input provenance.

## Result

The source capture recorded 71 files and 63 indexer chains. Live rank occupancy and operator shapes establish sampled case scope; the source lists reference methods and numerical gates per operator.

[Selected measured result](items/result/summary.json).

## Reproduction

Use the [recorded procedure](items/command) with the supplied kit.

## Boundary

The shipped worksets are staged inputs. Run independent reference and seal checks before claiming qualified optimization workloads; external captured tensors are identified by source provenance.
