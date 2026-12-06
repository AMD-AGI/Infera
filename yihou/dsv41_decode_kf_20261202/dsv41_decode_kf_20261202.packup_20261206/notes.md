# Notes (packup 20261206)

Details per part: `parts/16_r3_tool3_openai/notes.md` (T1-T5, node state, data notes), `parts/17_ops_20261205b/README.md`.

## N1. Reading the progress tables in README
- Per-op Forge numbers are op-level micro-benchmarks vs the nightly incumbent (bin S / M); tool3 numbers are whole
  decode steps in one process; e2e rows are single PD runs. Rows differ in node, image (1.0 nightly vs 0.5.23) and heads,
  so only rows of the same type and image are comparable. The tool3 r5 (crusoe v3-182) and r3o (openai n04-29) rows also
  differ in node and cluster.
- The brief for this packup quoted r5 B32 as -5.73%; packup_20261204 part 5 README states -5.69% (33.373 -> 31.475). This
  kit uses -5.69%.

## N2. LOO is not additive
r5 LOO savings summed to 2.538 ms against a total of 1.898 ms at B32 (packup_20261204 part 5). The r3n LOO measured only
indexer and top-k; no total-vs-sum check exists for round-3 heads.

## N3. check_hits exit code is not evidence on this kit
See part 16 notes T3: `kfov_state_*` files make every run "not clean". Use the hit keys (or `loo_table.py`'s arm check).

## N4. Scratch created by this packup
`/tmp/yihou_pk16/` (an extract of `kit_t3.tgz`, 119 entries, to read `lib_t3.sh`). The rm at the end of packing was denied by the permission system, so it is still there; delete it only with the user's OK.
