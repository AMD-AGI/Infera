# Environment (placeholder form)

The tools are stdlib-only Python 3 scripts (run as `python3 -I <tool> ...`), read-only on run directories. They were
used from 2026-10-19 (hist) to 2026-10-28 (gather of the C104 runs) on the runs listed in the README.

## Where they ran
- On the node that held the run directory (<prefill-node>, which hosted the run's work dir) or on a tuning host
  against copied logs. No GPU needed. Inputs can be large (decode logs of a 3600 s run are hundreds of MB; read them
  line by line, as the tools do).

## What produced the inputs
- Serving: GLM-5.2 MXFP4 at ${MODEL_DIR}, PD-disaggregated, <prefill-node> -> <decode-node> (8x AMD MI355X each),
  Mooncake RDMA KV transfer. Shapes analysed: 4+4 = prefill TP1 x PP4 (`PP<s>` log tags) + decode TP4 / DPA4
  (`DP<r> TP<t>` tags); DCP4 decode TP4 EP4 (`TP<t> EP<t>` tags); earlier TP4/DP4 DPA prefill.
- ${IMAGE} = SGLang v0.5.21- and v0.5.22-based ROCm images + local patches. Scheduler status lines
  `Prefill batch, #new-seq: .., #new-token: .., #cached-token: .., token usage: .., #running-req: ..,
  #queue-req: .., #pending-token: .., #bootstrap-req: .., #inflight-req: .., input throughput (token/s): ..` and
  `Decode batch, #running-req: .., #token: .., token usage: .., accept len: .., cuda graph: .., gen throughput
  (token/s): .., #queue-req: .., #prealloc-req: .., #transfer-req: .., #retracted-req: ..` every
  `--decode-log-interval` (40) decode steps; one `server_args=ServerArgs(...)` line at start-up.
- Client: InferenceX AgentX closed-loop agentic replay on aiperf, 3600 s profiling phase after warm-up; outputs
  `agentx_conc<C>.json` (aggregate; keys used: `request_metrics.throughput.per_gpu.total_tput_tps`,
  `request_metrics.qps.mean`, `request_metrics.tokens.input.mean`, `request_metrics.latency.{ttft,tpot}`,
  `server_metrics.cache.{gpu,cpu}_cache_hit_rate`, `request_accounting.records_error_dropped`),
  `profile_export.jsonl` (per request: `metadata.benchmark_phase`, `request_start_ns`, `request_end_ns`,
  `was_cancelled`; `metrics.input_sequence_length`, `output_sequence_length`, `time_to_first_token`) and
  `server_metrics_export.csv` (Prometheus histograms of both legs with `count`, `sum`, `p50_estimate`,
  `p90_estimate`, `engine_type`, `stage` columns).
- SGLang histograms read: `kv_transfer_latency_ms`, `kv_transfer_total_mb`, `kv_transfer_speed_gb_s`,
  `kv_transfer_bootstrap_ms`, `kv_transfer_alloc_ms`, `per_stage_req_latency_seconds` (stages
  `prefill_transfer_kv_cache`, `decode_transferred`, ...), `queue_time_seconds`, `dp_attention_sync_wait_seconds`,
  `time_to_first_token_seconds`.
- Speculative decoding: decode EAGLE MTP with simulated acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 / 2.99), so the
  logged `accept len` is the forced value.

## Paths (placeholders)
- ${RUN_DIR} = one run: `agentx/` (client outputs), `logs/decode.log`, `logs/prefill0.log`, `engine-config.env`,
  `workers.json`.
- ${WORK} = campaign workspace (ledger, site env files, scripts); ${KIT_DIR} = the reproduced teammate kit.
