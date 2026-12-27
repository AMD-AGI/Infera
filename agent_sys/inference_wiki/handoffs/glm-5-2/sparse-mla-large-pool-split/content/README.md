# Exact split-buffer sparse MLA operator measurement

Recorded historical evidence; no additional experiments were run during publication.

## Result

Original microbench 60.6–61.0→56.8–57.3 us (−6–7%) bitwise equal. Later 4.09M pool all cases bitwise equal, 60/72/88/96-row times 38.6→36.7,47.2→43.5,60.9→57.3,61.6→57.7 us. The source called this a partial operator gain only; most of the gap to compact-pool performance remained.

[Structured result](items/result/summary.json)

## Environment

GLM-5.2 gfx950 sparse MLA production-shaped large KV pool. Compare incumbent global-load path and complementary masked buffer-loads over two sub-2GiB views, merged with bitwise OR.

## Reproduce

Measure the production large-pool shape and dispatch. Compare the split-view masked buffer-load implementation recorded in the source with an unchanged reference and require bitwise output equality. Preserve physical row/addressing, pool size and mask semantics; reproduce the recorded cases before timing any alternative.

## Limitations

Operator-only timing, never deployed end-to-end. The approach did not close the full production gap. Do not infer a serving gain or general reduction of required KV capacity.

## Evidence

- [split-buffer-comparison.txt](items/result/source/split-buffer-comparison.txt)

[Source manifest](../SOURCE.json)
