# Worked examples

Outputs below came from this repository at eff9271 in simulate mode on a CPU host; numbers shift slightly between versions. They rank candidates and are not absolute performance numbers.
`$EX` is the package's examples folder (reference.md, Install).

## 1. Does a model fit, and how fast is it? (DeepSeek-R1 FP8, 8x MI355X, 1k/1k)

```bash
inferasim inference --config $EX/workloads/deepseek_r1-FP8-serving.yaml \
  --inference-mode performance --serving-model continuous \
  --input-len 1024 --output-len 1024 --max-concurrency 32 \
  --gpu-arch mi355x --hbm-capacity-gb 288 --profiling-mode simulate --weight-dtype fp8
```

Output, abridged:

```text
Max sustainable concurrency: 1564  (HBM=288 GB via --hbm-capacity-gb)
TTFT (time to first token):      62.70 ms
ITL / TPOT (per token):          22.14 ms
Mixed-step fraction:           3.12%  → TPOT pollution: 8.4%
Total throughput / GPU:          361.6 tok/s/gpu   (in+out over 8 GPU)
```

Without `--weight-dtype fp8` the same command sizes BF16 weights despite the workload's name: 981 sequences and 34.10 ms TPOT.

Reading it: the recipe fits with room to spare (1564 sequences against 32 in flight), and prefill adds 8.4% to TPOT, so a prefill/decode split is unlikely to pay at this load.
Next: sweep layouts and concurrency (example 2) instead of tuning this one point by hand.

## 2. Best layout under latency targets (TTFT ≤ 500 ms, TPOT ≤ 25 ms)

```bash
bash scripts/run_pareto.sh "$PWD/pareto_out" --model deepseek_v3 --engine sglang --precision fp8 \
  --parallelism tp8 tp8ep8 tp8ep8dp8 --mode simulate --spec none mtp:golden \
  --concurrency 1 4 16 64 256 --scenario 1k/1k 8k/1k
python scripts/shortlist.py pareto_out --top 3 --ttft-ms 500 --tpot-ms 25
inferasim mix pareto_out
```

Output, abridged (the sweep takes about 15 seconds):

```text
270 feasible points, 155 within TTFT <= 500.0 ms, TPOT <= 25.0 ms.

Scenario 1k/1k:
rank  layout   conc  spec  ttft_ms  tpot_ms  tok/s/user  tok/s/gpu  mode
1     TP8      64    none  295.4    22.0     45.5        718.5      simulate
2     TP8 EP8  64    none  223.7    22.7     44.1        699.8      simulate
3     TP8      16    MTP   69.9     8.6      116.6       459.6      simulate

model        scenario  tier         configuration                  clients  tok/s/user  TTFT ms  tok/s/GPU
deepseek_v3  1k/1k     realtime     sglang fp8 TP8 MTP:3           4        176.2       42       174
deepseek_v3  1k/1k     interactive  sglang fp8 TP8 EP8 DPA8 MTP:5  64       96.1        1090     1365
deepseek_v3  1k/1k     responsive   sglang fp8 TP8 EP8 DPA8 MTP:2  256      69.9        2873     3610
```

Reading it: under the explicit budgets, rank 1 maximizes throughput per GPU near the TPOT limit and rank 3 trades throughput for 2.6x the per-user speed.
`mix` answers per latency tier instead: TP8 with MTP for realtime, and attention-DP layouts once the tier allows lower per-user speed.
Which one wins depends on the latency tier the user serves, so report the tier picks.
Next: anchor this engine and dtype once (`inferasim anchor`), re-run with `--mode benchmark --anchors "anchors/*.json"`, then confirm the top picks on GPUs.

The tuning agent answers the same question as a search instead of a grid:

```bash
cp templates/target_cluster_slo.yaml my_cluster.yaml   # edit GPU, HBM, lengths, budgets
inferasim-tune --inference --seed-only --workload $EX/workloads/deepseek_r1-FP8-serving.yaml \
  --target-cluster my_cluster.yaml --out-dir "$PWD/runs/tune-1"
python scripts/shortlist.py runs/tune-1 --top 3
```

The shortlist prints the legal trials ranked by the objective, and groups the rejected ones by reason, such as "misses latency SLO" or "inference memory".

## 3. An MI300X deployment, and whether to split prefill and decode

Projecting example 1 on MI300X (`--gpu-arch mi300x --hbm-capacity-gb 192 --weight-dtype fp8`) gives a maximum sustainable concurrency of 848, against 1564 on MI355X, so memory caps the batch far sooner.
If a tuning run on MI300X ranks FP4 weights first, treat that pick as unconfirmed: gfx942 has no native FP4 matrix support, so anchor an FP4 configuration on MI300X, or compare against FP8, before reporting it.

When the colocated recipe shows large TPOT pollution, project the two pools (the launch blog's agentic case, plus `--weight-dtype fp8`):

```bash
INFERASIM_MODEL=deepseek_v4_pro inferasim inference \
  --config $EX/workloads/deepseek_r1-FP8-serving.yaml \
  --inference-mode performance --serving-model continuous \
  --gpu-arch mi355x --hbm-capacity-gb 288 --profiling-mode simulate --weight-dtype fp8 \
  --disaggregate --input-len 130000 --output-len 900 --prefix-cache-hit-rate 0.92 \
  --prefill-tp 8 --prefill-ep 8 --prefill-replicas 1 \
  --decode-tp 8 --decode-ep 8 --decode-attention-dp 8 --decode-replicas 3
```

```text
Mode: prefill/decode DISAGGREGATED
Max sustainable concurrency: 56  (HBM=288 GB via --hbm-capacity-gb)
TTFT (time to first token): 977.20 ms
ITL / TPOT (per token): 20.04 ms
Prefill pool: 1 replica(s) x 8 GPU
Decode pool: 3 replica(s) x 8 GPU
```

The blog's command has no `--weight-dtype`: with BF16 weights DeepSeek-V4-Pro does not fit, the memory line reads `n/a`, and its 571 ms TTFT and 14 ms TPOT describe a deployment that cannot run.

Sweep `--decode-replicas` and `--prefill-replicas` until neither pool is the clear bottleneck.
Disaggregation is analytical only, so report mean latencies and say that tail latency needs a hardware run.
