# check_recomputed_parity

Recompute graph-bucket parity, Tool 2 and Tool 3 evidence, exact shapes and Forge scope.

Hand-written; see check.py. Judges `workset_parity`.

## Calibration

The archived C320 B40 comparison should pass the bounded partial contract. A widened scope, a different bucket, missing Tool 2 timings, or altered timing should fail. The check measures internal evidence consistency, with artifact authenticity checked when collecting the stage inputs.
