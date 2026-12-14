# Per-GPU denominator under PP (harness fix, no patch file)

What: the AgentX harness writes a `runtime.env` (TP, PREFILL_TP, DECODE_TP, DP sizes) that the scorer uses to divide
total throughput by the number of GPUs. It derived the prefill GPU count from `--tp-size`. With TP1 x PP4 it counted 1
prefill GPU, so per_gpu = total / 5 instead of total / 8.

Fix (as made in the harness's `agentx_env.py`): parse `--pp-size` from the launch command and report
`TP = tp * pp` and `PREFILL_TP = tp * pp`:

```python
"pp": int(command_value(command, "--pp-size", "1")),
...
"TP": str(p["tp"] * p.get("pp", 1)),
"PREFILL_TP": str(p["tp"] * p.get("pp", 1)),
```

Check after every run with a changed layout. Print total vs per-GPU throughput from the result JSON and the GPU-count
lines of `runtime.env`; `PREFILL_TP` must be 4 for a PP4 prefill. `items/command` has a `check_denominator`
function that does this.

Related trap: the AgentX result JSON metadata stayed wrong even after this fix. For the best-stack run it reported
tp 8, prefill_tp 4, prefill_pp 1, prefill_dp_attention true for a PP4 prefill + DPA4 decode. Keep the engine
config (env and command line) next to each result and read the shape from there.
