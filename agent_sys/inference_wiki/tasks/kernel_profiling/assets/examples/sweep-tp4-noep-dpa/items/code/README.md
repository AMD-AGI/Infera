# items/code

- `collect_noep_sweep.py` — the gate/collector that produced `items/result/ep1_sweep_summary.csv`
  (desensitized: per-point dir and result-file names generalized; logic unchanged). What: turns per-point
  result json + launch_status.json into a CSV and a pass/fail exit code. Why: a point without the
  deterministic invariants or the launcher's exit-code attestation is not a measurement of the requested
  configuration. How: `python3 -B collect_noep_sweep.py <iterations-dir> --output summary.csv; echo $?`.
- The sweep driver, the EP4 control driver and the per-point launcher are reproduced in `items/command`
  (placeholders instead of hosts, allocation checks reduced to comments). Original driver args per point:
  `--tp-size 4 --ep-size 1 --enable-dp-attention --batch-size C --input-len 70000 --output-len 10000
  --accept-length 3.61 --warmup-steps 10 --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope
  --mem-fraction-static 0.85`; the control differs only by `--ep-size 4`.
- No source patch: EP1 + DPA ran on the unmodified bench (`--ep-size` defaults to 1; `server_cli` forces
  `--moe-a2a-backend none`).
