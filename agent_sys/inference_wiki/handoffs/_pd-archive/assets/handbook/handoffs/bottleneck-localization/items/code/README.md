# Code for bottleneck localization

Desensitized copies of the analysis scripts used on GLM-5.2. They are measurement tools, not engine patches.

| file | what | why | how |
|---|---|---|---|
| `metrics_sampler.py` | polls SGLang `/metrics` of both legs every N s, writes per-DP gauges as TSV | the queue gauges are the raw material of the five-state read and of Little's law; time sampling is unbiased, unlike per-batch log lines that only print when a batch runs | `python3 metrics_sampler.py ${RUN_DIR}/metrics.tsv 3900 5 decode=http://<decode-node>:<port> prefill=http://<prefill-node>:<port>` started before the benchmark |
| `residence.py` | Little's-law residence per stage over the profiling window | turns queue depths into seconds per request; closure against client latency validates the window and the gauges | `python3 residence.py metrics.tsv <YYYY-MM-DD> <start> <end> <qps>` |
| `busiest_rank_binning.py` | matched-load per-token decode cost, residual vs a reference curve | TPOT moves with load in a closed loop; this compares cost at equal busiest-rank load | `python3 busiest_rank_binning.py --ref ref_A1.tsv ref_A2.tsv --cand cand_A1.tsv` |

Faithfulness: `metrics_sampler.py` and `residence.py` are the original logic (docstrings reworded, hosts removed).
`busiest_rank_binning.py` generalizes the original analysis script (it selected the reference runs by a hard-coded file
prefix; now `--ref` / `--cand`, plus guards for empty reference buckets and for a busiest-rank count >= 25, which the original did not handle); the binning and the prediction are unchanged.

Per-rank batch-line statistics (`bneck`), the five-state extractor (`extract_pd_stats`) and step quantiles live in
the `analysis-toolkit` handoff. For other engines, change the metric names and the label regex.
