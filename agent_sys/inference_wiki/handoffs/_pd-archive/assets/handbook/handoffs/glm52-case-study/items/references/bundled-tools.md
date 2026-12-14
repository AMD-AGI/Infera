# tools/ - per-run analysis, probe and run-automation scripts

Desensitized scripts from a historical PD serving campaign
(`llrepro` / `llrNN` / `llsum` are opaque campaign, run-series and tool labels: the campaign reproduced a reference
4+4 PD kit and then extended it to the 48k stack). Latest version
of each script was taken; all copies of a script across the pack-ups were byte-identical except `run_llr` (the
2026-10-25 version with node-local WORK_DIR support is shipped). Background and reading rules:
`handoff:analysis-toolkit` (log tools), `handoff:bottleneck-localization` (how the queue readout is used),
`handoff:measurement-discipline` (judge beyond the score), `handoff:tools` (probes, run automation, supervision).

All Python tools are stdlib-only (python3 >= 3.8); run them with `python3 -I`. No data files are shipped.

## Analysis (log-only, run after a run)

| tool | purpose | inputs | outputs | origin (pack-up) |
|---|---|---|---|---|
| `llsum.py` (+ `hist.py`) | one comparable row per run: score, qps, ISL mean, TTFT p50/p90, TPOT mean, GPU/CPU hit, dropped errors, KV-transfer latency / prefill transfer stage / prefill queue / decode transferred stage p50/p90 | `${RUN_DIR}` with `agentx/agentx_conc<C>.json` (+ `agentx/**/server_metrics_export.csv`) | stdout header + row | llrepro-c104-tail (2026-10-28); hist from v0521-baseline-xnode-g3g4 (2026-10-22) |
| `hist.py` | SGLang Prometheus histograms (KV transfer, per-stage latency, queue time, DP-attention sync wait, TTFT) per role: n / avg / p50 / p90 | `<label> server_metrics_export.csv` | stdout JSON | v0521-baseline-xnode-g3g4 (2026-10-22) |
| `bneck.py` | steady-window per-decode-rank running / KV usage / prealloc / transfer / queue / gen tok/s / implied step ms; prefill PP0 batches/s, new / cached tok/s, hit, queue / bootstrap / inflight / pending tokens | `${RUN_DIR}` with `logs/${CTR}-decode.log`, `logs/${CTR}-prefill0.log`; `[skip_min=10] [tail_min=3]`; env `PREFILL_RANK` (default `PP0`; `TP0` for a TP prefill); accept = 1 when `accept len` is absent (no spec decoding); WARNING line on a 0-row section | stdout table | llrepro-c104-tail (2026-10-28) |
| `bneckw.py` | same as bneck over an explicit window minus an optional excluded sub-window (matched-load comparisons) | `${RUN_DIR} '<start>' '<end>' ['<ex start>' '<ex end>']` | stdout table | llrepro-atomdyn-tune (2026-10-25) |
| `qseries.py` | the same counters per time bucket: decode summed over 4 DP ranks on a 10 s grid, rank running min-max; prefill PP0 line means and tok/s | `${RUN_DIR} <HH:MM:SS> <HH:MM:SS> [bucket_min=5]` | stdout tables | llrepro-c104-tail (2026-10-28) |
| `isl_series.py` | workload drift: per bucket of request start count, ISL mean / p90, OSL mean, sum ISL | `profile_export.jsonl [bucket_min=10]` | stdout table | llrepro-c104-tail (2026-10-28) |
| `jsonl_score.py` | recompute the score (and TTFT p50/p90, ISL mean) when the result JSON is lost | `profile_export.jsonl [n_gpus=8]` | stdout line | llrepro-c96-bottleneck (2026-10-26) |
| `argdiff.py` | effective `server_args` keys that differ between two server logs (defaults included) | `<log A> <log B> [labelA labelB]` | stdout lines | llrepro-c96-bottleneck (2026-10-26) |
| `extract_pd_stats.py` | five-state PD queue verdict inputs + Mooncake throughput (needs `MC_TE_METRIC=1`) + transfer error scan | `--prefill <logs> --decode <logs> [--rank DP0] [--run-min 15] [--json f]` | stdout report (+ JSON) | teammate DCP S1/S3 pack-up (2026-10-22); PD bottleneck-finder skill script |

## Probes (read-only, run ON a node during a run)

| tool | purpose | inputs | outputs | origin |
|---|---|---|---|---|
| `node_probe1s.sh` | 1-s RDMA hw counters per NIC (tx/rx bytes, retx, ACK timeout), per-core CPU over the window, rocm-smi every 10 s, `top -H` threads > 30 % | `<outprefix> [seconds=120]`; env `RDMA_DEVS` (default ionic_0..7) | `<out>.<host>.{rdma1s,cpu,gpu,topH,done}` | llrepro-c96-bottleneck (2026-10-26) |
| `probe_mem.sh` | every 10 s VRAM / use / power (rocm-smi JSON), docker stats of `${CTR}*`, `free -g`; starts node_probe1s.sh in parallel | `<outprefix> [seconds=180]`; env `CTR` | `<out>.<host>.{vram,dstats,memdone}` | llrepro-c96-bottleneck (2026-10-26) |

## Run automation and supervision (run ON the prefill node)

| tool | purpose | inputs | outputs | origin |
|---|---|---|---|---|
| `run_llr.sh` | one point: wait both nodes container-free (<= 2 h) -> remove only our EXITED `${CTR}-*` containers -> kit `engine/up.sh` -> kit `engine/agentx/agentx.sh` -> save every `${CTR}-*` log on both nodes -> docker stop (containers kept) -> copy compact results (no `agentx/tmp`, no file > 300 MB) to `${WORK}/work/runs/<run-id>` | `<site.env> <run-id>`; env `WORK`, `KIT_DIR` | `<run>/logs/<container>.log`, stdout ending `RUN_LLR_DONE` | llrepro-c104-tail (2026-10-28) |
| `guard_llr.sh` | arms when the run log shows `Phase profiling (profiling) started`; then stops our `${CTR}-agentx` client if `${CTR}-decode` logs no `Decode batch` in 300 s or an HSA/HIP fatal in 90 s | `<tag>`; env `WORK`, `DECODE_SSH`, `CTR` | stdout (`armed`, `GUARD: ...`, `GUARD_DONE`) | llrepro-c104-tail (2026-10-28) |
| `queue_runs.sh` | keep nodes busy: after `<prev-tag>` is done, run each `<tag>:<site.env>` (run_llr + guard), one after another; `${WORK}/STOP_QUEUE` stops before the next launch | `<prev-tag> <tag>:<site> ...`; env `WORK`, `KIT_DIR`, `DECODE_SSH`, `CTR`; run_llr.sh / guard_llr.sh copied into `${WORK}` | `${WORK}/run_llr.<tag>.log`, `${WORK}/guard.<tag>.log` | llrepro-c104-tail (2026-10-28) |
| `site.env.example` | template of the per-run site file (variable names of the source campaign; all values are placeholders, kit-specific values like SIM_ACCEPT_LEN 3.61 / CONC 96 are the llr25 ones) | - | - | llrepro-c96-bottleneck (2026-10-26), run llr25 site file |

## Order of use per run

1. Before: copy `site.env.example` -> `<run>.site.env`, change ONE variable vs the reference, state it in line 1.
2. `queue_runs.sh <prev> <tag>:<site>` (or `run_llr.sh` + `guard_llr.sh <tag>` by hand). Optional during the run:
   `probe_mem.sh` on each node for a few minutes inside the profiling phase.
3. After: `llsum.py ${RUN_DIR}` -> append to the campaign summary; `bneck.py ${RUN_DIR}`; `qseries.py` +
   `isl_series.py` for drift; `argdiff.py` when reproducing a reference; `extract_pd_stats.py` for a formal verdict;
   `jsonl_score.py` only if the result JSON is missing (validate it on an intact run first).
4. Judge by the whole row (score AND qps AND ISL AND TTFT/TPOT AND hits AND stage percentiles) against a named
   reference and the noise band (`handoff:measurement-discipline`), not by the score alone.

## Conventions and assumptions to change for a new deployment

| item | value in these copies | where |
|---|---|---|
| container-name prefix | `${CTR}` (default `pd-llr`); run_llr.sh saves logs as `logs/<container>.log`, so the parsers read `logs/${CTR}-decode.log` and `logs/${CTR}-prefill0.log` (override with `DECODE_LOG` / `PREFILL_LOG`) | bneck, bneckw, qseries, run_llr, guard_llr, probe_mem |
| decode DP size | 4 (hard-coded) | qseries |
| prefill rank tag | `PP0` (PP prefill) | bneck, bneckw, qseries |
| steady window | first decode line with `#running-req >= 8`, + 10 min .. last such line - 3 min | bneck |
| decode rank filter | `--rank DP0` (DPA decode); `--run-min 15` is high: per-rank running mean was 12-13 at C96 on DPA4 (`handoff:analysis-toolkit`; set ~half the per-rank running - an inference) | extract_pd_stats |
| role fallback | endpoint port 29101 = prefill (only when the CSV has no `engine_type`) | hist |
| status-line format | SGLang `[YYYY-mm-dd HH:MM:SS DP<r> TP<t>] Decode batch, #running-req: ...` with the default `--decode-log-interval` | all log parsers |
| aiperf schema | `request_metrics.throughput.per_gpu.total_tput_tps`, `server_metrics.cache`, `metadata.benchmark_phase`, ... | llsum, isl_series, jsonl_score |
| NIC counters | `/sys/class/infiniband/<dev>/ports/1/hw_counters/{tx,rx}_rdma_ucast_bytes, tx_rdma_retx_pkts, tx_rdma_ack_timeout` (ionic driver) | node_probe1s |
| kit entry points | `${KIT_DIR}/engine/up.sh`, `${KIT_DIR}/engine/agentx/agentx.sh`; the kit writes the run dir to `${WORK_DIR}/current_run` | run_llr |

## Desensitization and verification (2026-10-29)

- Replaced: shared-filesystem workspace / kit / disk paths -> `${WORK}`, `${KIT_DIR}`, `${WORK_DIR}`; decode host ->
  `${DECODE_SSH}`; node numbers in messages -> prefill / decode; user-named container and file prefixes -> `${CTR}` /
  no suffix; the hard-coded hist path in llsum -> next to the script; NIC list -> `${RDMA_DEVS}` (same default).
  Everything else (logic, thresholds, output formats) is unchanged: non-comment lines differ from the originals only
  in those substitutions (checked with diff).
- Python: `py_compile` OK for all 9 files; shell: `bash -n` OK for all 5 files (re-checked by review 2026-10-29; the
  review also re-derived the llr37r2 llsum row and hist.json from the archived files: identical). A `__pycache__/` left
  by py_compile is not part of the tools.
- Equivalence runs: bneck, bneckw and qseries produced byte-identical output to the originals on a synthetic
  4-rank decode + PP0 prefill log; hist.py reproduced the archived `hist.json` of run llr37r2 (second replicate of
  the best stack llr37) and llsum.py reproduced its archived summary row (score 47,795, qps 3.188, ISL 118,974) from
  the archived result JSON and metrics CSV (pack-up llrepro-c104-tail, results/llr/llr37r2-c104 and summary.txt).
  The shell scripts were not executed (they need the 2-node stack and the kit).
- Not shipped: the borrowed kit's own scripts (`up.sh`, `agentx.sh`, worker/common scripts), the pack-up gather
  scripts, and the DCP-specific decode tools (`decode_stats_dcp.py`, `step_quantiles.py`, `agentx_context_load.py`,
  available in `handoff:analysis-toolkit` items/code).
