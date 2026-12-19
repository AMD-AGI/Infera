# DeepSeek-V4.1 Flash full speculative decode benchmark tools

## Purpose

Actual in-process target and draft forwards with real model weights, TP4 attention-DP4 EP4 and DSPARK MTP shape. Tool 3 target/draft graph counters equal measured verify counts; Tool 2 measures per-op graph forwards.

## Result

25 successful tool and server-control records retained. Tool 3 B32/L128k measured 33.33 ms step p50 with all graph gates passing. Tool 2 records per-op rollup ratio and actual graph-forward time.

[Selected measured result](items/result/summary.json).

## Reproduction

Use the [recorded procedure](items/command) with the supplied kit.

## Boundary

The synthetic-prefix boundary and simulated acceptance are explicit. The retained evidence establishes a measurement harness output, with separate native output and deployed candidate qualification.
