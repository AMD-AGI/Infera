# items/code

`assert_decode_backend.sh` — the 3-state backend gate used on every point of the round.

- What: reads a run's `runtime.log` (or `.gz`) and answers "which DSA decode kernel executed?" with
  PROVEN (0) / PROVEN OTHER (3) / NOT REQUESTED (4) / NO EVIDENCE (5) / usage (2).
- Why: one 64-head DPA shape made FlyDSL decline silently, triton decline with a log line and AITER
  abort; the published "FlyDSL" baseline had run TileLang (0 engagements, 16 declines).
- Validation: the round shipped a self-test with five cases (three real logs with known answers, two
  synthetic logs built from the logger format strings); not copied here.
- Results: p0 flydsl -> exit 5 (NO EVIDENCE) with 16 declines listed (recorded in the p0 write-up).
  p3's log carries 8 `decode using triton` lines (one per rank, the PROVEN condition) and 16
  `triton_shape_gate` extend fallbacks (log extract; the gate's own p3 output was not re-read here).
  Round-2 aiter points return exit 5 by design.
- For a new model: replace the grep markers with your backend's kernel-choice log lines; if the
  backend has none, gate on a kernel-histogram count from the profile (expected 0 vs baseline count).
