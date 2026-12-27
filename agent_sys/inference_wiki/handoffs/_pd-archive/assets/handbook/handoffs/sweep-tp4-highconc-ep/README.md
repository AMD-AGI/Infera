# TP4 / DP-attention high-concurrency decode sweep: EP off (ep1) vs EP on (ep4), C = 64 / 96 / 128 (+ C >= 160 infeasibility)

Completed diagnostic/reproduction procedure and selected observed outputs.

An example `decode_bench_sweep`: extend a TP4 / DP-attention decode sweep from C=48 to high global concurrency and measure **both** MoE layouts — expert parallelism off (`--ep-size 1`, plain TP MoE) and on (`--ep-size 4`) — with the in-process, scheduler-free decode bench (tool 3, `bench/profile_decode.py`, drives SGLang `TpModelWorker` + `EAGLEWorkerV2`; no HTTP server, no Scheduler, no PD fake-input path). Model GLM-5.2-MXFP4 (MoE + DSA sparse attention + MLA + EAGLE MTP), 4x MI355X on one node, ISL 70000, OSL 10000, simulated acceptance 3.61.

Transferability: [arch:MoE] [arch:MTP] for the EP question; [agnostic] for the method (same-node single-variable pairs, deterministic validity gate, pool-size model, measured infeasibility).

Takeaways for a new model (priors, not rules):

1. **A hidden 48-request cap, not memory, ends a speculative-decoding sweep at C=48.** The pinned SGLang resets `max_running_requests` to 48 when speculative decoding is on; the per-rank request pool is `max_running_requests // attn_dp_size` (12 slots at dp4). Pass `--max-running-requests <C>` (global) for every point above 48. A CPU-only probe of `ServerArgs` shows the resolved value in seconds. 2. **EP off was faster in every same-node pair, but the gap decays with concurrency**: -2.2/-2.5 % at C=64, -1.0/-1.7 % at C=96, -1.0/-0.5 % at C=128 (two nodes), after -13.3 % at C=4 and -6.1 % at C=48 in the prior sweep. Higher concurrency needs a different parallelism (e.g. TP8, see handoff:sweep-tp8-ep8-vs-ep1), which is a different curve.

## Source and conditions

Original recorded handoff: `sweep-tp4-highconc-ep`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| C64 node-A |  |  |
| C64 node-B |  |  |
| C96 node-A |  |  |
| C96 node-B |  |  |
| C128 node-A |  |  |
| C128 node-B |  |  |

## Procedure

`items/command` is the full driver (placeholders, faithful to what ran). Ordered procedure:

**0. Cheap analysis before any GPU time (seconds to minutes, no GPU).**

| Question | Cheap check | What makes the GPU run unnecessary / decisive |
|---|---|---|
| Will the engine actually admit C requests? | CPU-only `ServerArgs.from_cli_args(...)` probe (see `items/command`, `probe_reqpool`) printing `max_running_requests`; read the per-rank pool sizing in the pinned `kv_cache_configurator.py` (`max_running_requests // attn_dp_size`) with LSP/serena | If it prints 48 with spec decoding on, every point > 48 will die in `alloc_req_slots` no matter the KV pool |
| Does C fit at all? | Arithmetic per rank: device bytes - target weights - draft weights = free; per-request KV = (ISL + OSL + slack) x KV bytes/token; local batch = C / attn_dp_size | If local_batch x KV/request > free, do not run it (here C >= 192) |
| Which mem-fraction gives the needed pool? | Two-point linear fit of pool tokens vs `--mem-fraction-static` from two `#tokens` log lines; write the prediction down before the run | A prediction that matches to the token (it did here) turns a later failure into a result, not a mis-sizing |
| Graph capture headroom | Read the draft-extend graph runner (`eagle_draft_extend_cuda_graph_runner.py`) and the indexer workspace (`aiter_paged_mqa_logits`) allocation size | A ~1 GiB contiguous workspace on top of a near-full pool predicts capture OOM |
| Prior art | `gh search issues/prs` in sgl-project/sglang for "max running requests reset speculative", "ep-size dp-attention decode" | An upstream change to the reset would remove step 1's trap |

**1. Node preflight.** Hold an allocation; confirm the node is free of foreign GPU work
(`docker ps` and `ls /sys/class/kfd/kfd/proc | wc -l` = 0); check no peer allocation shares the node.
Record versions from the container itself (`git -C /sglang rev-parse HEAD`, `git -C /aiter rev-parse HEAD`;
not the image `AITER_COMMIT` env var).

**2. Container.** Image pinned by digest (`${IMAGE}`), 4 GPUs (`HIP_VISIBLE_DEVICES=0,1,2,3`), persistent
`AITER_JIT_DIR` keyed to the image, env listed in `items/env/environment.md`.

**3. One arm, then the other, on the SAME node** (the single variable is `--ep-size`):

```
EP_SIZE=1 run_highconc 64:0.85 96:0.85 128:0.88   # EP off
EP_SIZE=4 run_highconc 64:0.85 96:0.85 128:0.88   # EP on
```

Points are `C:MEM_FRACTION`; mem-fraction is given per point on purpose (0.85 at C=64/96; 0.88 at
C=128 because 0.85 gives 2,436,864 pool tokens < 2,562,048 required). Per point the bench runs:

```
python3 bench/profile_decode.py --model-path ${MODEL_DIR} --result-dir <OUT> \
  --tp-size 4 --ep-size <1|4> --enable-dp-attention --batch-size <C> \
  --input-len 70000 --output-len 10000 --accept-length 3.61 \
  --warmup-steps 10 --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope \
  --mem-fraction-static <MF> --max-running-requests <C>
```

EAGLE steps 5 / draft tokens 6 / topk 1, `--kv-cache-dtype fp8_e4m3`, DSA backends flydsl/flydsl/aiter
and `--moe-a2a-backend none` are fixed inside the harness's server CLI; the harness also derives
`--cuda-graph-bs-decode <C/4> --cuda-graph-max-bs-decode <C/4>` per point (one captured decode batch size
= the local batch). `--batch-size` and
`--max-running-requests` are GLOBAL (SGLang divides by attn_dp_size); C must divide by 4.
Each point goes through the per-point launcher (`run_decode.sh`), which refuses an existing
iteration dir, re-asserts allocation/image digest, snapshots git HEAD + diff + sha256 of bench code,
and writes `launch_status.json`.

**4. Replicate on a second node** (both arms again) to measure node-to-node spread.

**5. Collect with a gate, not a formatter** (`collect_highconc` in `items/command`): a row counts only
if `complete: true`, `useful_output_tokens == C x 10000`, `(batch, ISL, OSL)` as requested,
`(ep, tp, dp, dpa) == (ep, 4, 4, True)`, `launch_status.exit_code == 0`; plus the deterministic
`verify_iterations == 2768` and `realized_accept_length == 3.6134393063583814` (bit-exact). Exit
non-zero on any non-pass row.

**Measurement to read:** `effective_token_latency_ms_per_user` (TPOT) per point; EP delta =
(ep1 - ep4) / ep4 per same-node pair. `tok/s = C x 1000 / TPOT` is an identity — do not report it as
a second finding.

**Decision rule (guidance):** treat a same-node delta below the measured node-to-node spread (~1 %
here) as unresolved; a consistent sign across many pairs is the claimable part.

## Applicability

1. Read the resolved request cap before running high concurrency. Check KV headroom per rank and record the effective batch.
2. Hold the TP4 deployment, input distribution and acceptance fixed across EP settings. Confirm the selected expert backend and graph coverage before comparing timings.
