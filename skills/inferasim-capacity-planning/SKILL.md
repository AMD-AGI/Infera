---
name: inferasim-capacity-planning
description: >-
  Plans LLM serving capacity on AMD Instinct GPUs with ROCm InferaSim (the
  projection tools in AMD Infera): turns a sizing question into CPU-only
  projections, Pareto sweeps and a latency-budget search, then a shortlist to
  confirm on GPUs. Use when the user mentions InferaSim, Infera projection,
  inferasim or inferasim-tune, or asks how many GPUs, which TP/EP/DP layout,
  precision, batch size or prefill/decode split meets a TTFT or TPOT target or a
  throughput goal on MI355X, MI325X or MI300X before benchmarking.
---

# InferaSim capacity planning

InferaSim predicts serving latency, throughput, memory fit and GPU counts on CPU in a couple of seconds per projection.
Short GPU measurements, called anchors, calibrate it.
Use it to aim hardware runs at a shortlist, not to replace them.

## Workflow

Copy this checklist and track progress:

```text
- [ ] 1. Frame the question
- [ ] 2. Check setup
- [ ] 3. Quick projection
- [ ] 4. Sweep and shortlist
- [ ] 5. Prefill/decode split (only when considering disaggregation)
- [ ] 6. Search under latency budgets
- [ ] 7. Calibrate with anchors (GPU)
- [ ] 8. Confirm on hardware
- [ ] 9. Report
```

### 1. Frame the question

Fill `templates/sizing_brief.md` with the user, asking for any missing row.
Never invent latency targets or a prefix-cache hit rate.
Without latency budgets, a throughput search picks the largest batch that fits and never shows an interactive configuration.

### 2. Check setup

Run `bash scripts/check_env.sh --smoke` and fix every `FIX` line; the install steps are in reference.md, Install.
The two common traps:

- **Origami missing.** It is required, and the path printed by InferaSim's error is outdated. The bindings are `rocm-origami` at `bindings/python/rocm-origami` in `ROCm/rocm-libraries`, they need Python 3.12+, and a ROCm without `liborigami` needs `shared/origami` built first.
- **`liborigami.so.1: cannot open shared object file`.** Export `LD_LIBRARY_PATH` with the Origami install's `lib` folder.

Steps 3 to 6 need no GPU and no serving engine.

### 3. Quick projection

```bash
EX=$(python -c "import infera, os; print(os.path.dirname(infera.__file__))")/projection/examples
INFERASIM_MODEL=<preset> inferasim inference --config $EX/workloads/deepseek_r1-FP8-serving.yaml \
  --inference-mode performance --serving-model continuous \
  --input-len <prompt tokens> --output-len <output tokens> --max-concurrency <in flight> \
  --gpu-arch <mi355x|mi325x|mi300x> --hbm-capacity-gb <288|256|192> --profiling-mode simulate \
  --weight-dtype <bf16|fp8> --kv-cache-dtype <bf16|fp8>
```

Set `--weight-dtype` to the checkpoint's format: it defaults to bf16 even with the FP8 example workload, which doubles the weight memory and slows TPOT.

Pick the preset from `<package>/projection/configs/models/megatron/`; the shipped workload file works for dense and MoE presets.
First check the `Features:` line matches the deployment. For sparse-attention models it should show `sparse_attn_topk`; amd-infera 0.3.4 needs `--sparse-attention-topk` (GLM-5: 2048) passed explicitly, newer versions take it from the preset.
Read: max sustainable concurrency (memory fit), TTFT, TPOT, interactivity, TPOT pollution and throughput per GPU.
If max sustainable concurrency prints `n/a (HBM/KV sizing unavailable)`, rerun with `--inference-mode both` and read `Fits:`. Usually the weights do not fit, and the latency numbers then describe a configuration that cannot run.
Add `--gpu-cost-per-hour <price>` for cost per million tokens, and `--request-rate <R> --arrival-model poisson --des-num-requests 120` for p50/p90/p99 latency and queue wait.

### 4. Sweep and shortlist

```bash
bash scripts/run_pareto.sh "$PWD/pareto_out" --model <preset> --engine <sglang|vllm> \
  --precision <bf16|fp8|fp4|mxfp4> --parallelism tp8 tp8ep8 tp8ep8dp8 --mode simulate \
  --spec none mtp:golden --concurrency 1 4 16 64 256 --scenario <1k/1k 8k/1k>
inferasim mix pareto_out --top 3                                    # one pick per latency tier
python scripts/shortlist.py pareto_out --top 5 --ttft-ms <budget> --tpot-ms <budget>
```

Run sweeps through `scripts/run_pareto.sh`, not `inferasim pareto` directly: it caps `--jobs` at 16 (the default, half the CPU threads, exhausts a 1024-file limit on large hosts) and stops a sweep that writes its outputs but never exits.
Open `pareto_out/pareto.html` to see the frontier.
`inferasim mix` picks per latency tier (realtime, interactive, responsive and bulk by default; `--tiers FILE` for the user's own); `shortlist.py` applies explicit TTFT and TPOT budgets.
For vLLM the sweep gives attention-DP candidates 1/DP of their step budget, so treat its DP-versus-TP ranking as provisional and confirm DP picks on hardware.

### 5. Prefill/decode split

Only when step 3 shows large TPOT pollution, or the user asks about disaggregation.
Use a measured or trace-replayed prefix-cache hit rate, project both pools with `--disaggregate` (examples.md, example 3), and sweep the replica counts until neither pool is the clear bottleneck.

### 6. Search under latency budgets

```bash
cp templates/target_cluster_slo.yaml my_cluster.yaml   # edit the EDIT lines
inferasim-tune --inference --seed-only --workload <workload.yaml> \
  --target-cluster my_cluster.yaml --out-dir "$PWD/runs/<name>"
python scripts/shortlist.py runs/<name>
```

- Pass an absolute `--out-dir`; a relative one makes every trial fail.
- Stay on `--seed-only`. The search's second stage sends the workload and cluster description to an outside AI model (by default `openai/gpt-4o`). Run it only when the user asks and has configured an endpoint approved for that data.
- Leave `--op-bringup` at its default; `auto` writes and executes generated code.

### 7. Calibrate with anchors (GPU)

Simulate mode ranks candidates; it does not predict absolute numbers.
For numbers worth quoting, harvest one anchor per combination of model, dtype, attention and collective backend, graph mode and speculation:

```bash
inferasim anchor --model <hf-id> --serving-backend <sglang|vllm> --tp 8 --benchmark-gpus 8 --save anchors/<name>.json
inferasim inference <same flags as step 3> --profiling-mode benchmark --anchor-store anchors/
```

Ask the user before starting any GPU job, and use their team's usual way of getting GPU nodes.

### 8. Confirm on hardware

Benchmark the top one to three picks per latency tier with the real engine.
Compare measured against predicted, and save those runs as anchors so the next sweep is better calibrated.

### 9. Report

Fill `templates/report.md`.
Label every number `simulate`, `anchored` or `measured`, list the assumptions, and keep the caveats.

## Guardrails

- Simulate mode ranks candidates within one engine; quote absolute numbers only from anchored mode or measurements.
- An anchor certifies one regime: a new dtype, attention backend, graph mode or speculation setting needs a new anchor.
- Disaggregation is analytical only, so it gives no tail latency for split pools.
- Server flags outside the serving spec project to the same number: do not rank kernel or scheduler flags with InferaSim.
- Memory is computed, not calibrated: confirm borderline fits on hardware.
- Some gaps can change answers silently: multi-node EP may be priced too slow, disaggregated trace replay ignores sessions and routing and drops requests past `--max-context-len`, and TP decode anchors at batch > 1 can overstate decode. Read reference.md, Known issues, before trusting those cases.
- The published validation covers MI355X only. MI300X and MI325X are accepted, but anchor on the target GPU before quoting numbers, and treat FP4 picks on gfx942 (no native FP4 matrix support) as unconfirmed.
- Results are planning estimates, not performance claims: confirm on hardware before publishing a number, and keep confidential workloads out of shared files.

## Additional resources

- [reference.md](reference.md): install, every flag used here, objectives, latency budgets, tunable settings, anchors, environment variables, known issues and published accuracy.
- [examples.md](examples.md): three worked studies with real outputs.
- `templates/`: the sizing brief, the cluster-and-budget YAML and the report.
- `scripts/check_env.sh` checks setup and runs a smoke projection; `scripts/run_pareto.sh` runs a sweep safely; `scripts/shortlist.py` ranks a tuning run or a Pareto sweep.
