# TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench)

Completed diagnostic/reproduction procedure and selected observed outputs.

A concurrency sweep of the decode loop of GLM-5.2-MXFP4 on 4 MI355X GPUs with **expert parallelism off** (`--ep-size 1`, i.e. TP-sharded MoE, `--moe-a2a-backend none`) and **DP attention on** (`--enable-dp-attention`, `dp_size = tp_size = 4`), global concurrency C = 4, 8, 16, 20, 24, 32, 40, 48, ISL 70000 / OSL 10000, EAGLE 5/6/1 with simulated acceptance 3.61. It was measured with the in-process, scheduler-free decode bench (`bench/profile_decode.py`, see handoff:tool-inprocess-step-bench). A second arm, **EP4 on the same node, same container, same allocation**, was run at C = 4/16/24/32/40/48 so the EP1-vs-EP4 comparison is single-variable.

Questions it answers: 1. What is the decode operating curve (TPOT and tok/s vs C) at TP4 + DPA with EP off? 2. Is EP off faster than EP4 at small per-rank batches, and how does the gap move with C? 3. Does EP1 + DPA need any code change in the bench? (No: it ran on the first attempt.)

Transferability: [arch:MoE] for the EP question (any MoE model whose expert weights fit TP-sharded on the node); [agnostic] for the sweep design (per-point provenance, deterministic validity gate, same-node control arm, prediction-before-run memory arithmetic); [specific] for the numbers.

## Source and conditions

Original recorded handoff: `sweep-tp4-noep-dpa`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| ep1_c4 | 6.245638818759471 | 7.205778215173632 |
| ep1_c8 | 7.814737337362021 |  |
| ep1_c16 | 9.821627188567073 | 10.968558615352958 |
| ep1_c20 | 10.714399154949934 |  |
| ep1_c24 | 11.361972574423998 | 12.321297877002507 |
| ep1_c32 | 12.757144562341272 | 13.397673799656332 |
| ep1_c40 | 14.3613898829557 | 15.2487355905585 |
| ep1_c48 | 15.429530137684196 | 16.43082824163139 |

## Procedure

The script `items/command` is a desensitized, placeholder version of the exact driver, launcher and
collector that ran (`items/code/` holds the driver and collector).

Knobs (bench CLI, global C):

| Flag | Value used | Note |
|---|---|---|
| `--tp-size` | 4 | 4 of 8 GPUs, `HIP_VISIBLE_DEVICES=0,1,2,3` |
| `--ep-size` | 1 (sweep) / 4 (control) | 1 = TP MoE; bench `server_cli` forces `--moe-a2a-backend none` in both arms |
| `--enable-dp-attention` | on | `dp_size = tp_size = 4`, local batch = C/4, C must be divisible by 4 |
| `--batch-size` | C = 4..48 | GLOBAL; the CUDA-graph bs is the local value C/4 |
| `--input-len` / `--output-len` | 70000 / 10000 | synthetic physically-initialized FP8 KV prefix |
| `--accept-length` | 3.61 | simulated acceptance (`match-expected`, `real-draft-token`) |
| `--warmup-steps` | 10 | excluded from timing |
| `--enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope` | on | same as serving config |
| `--mem-fraction-static` | 0.85 | never changed across points (see KV headroom below) |

Resolved by the bench (from the per-point config json `server_cli`, same for every point except bs / ep):
`--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-num-draft-tokens 6
--speculative-eagle-topk 1 --kv-cache-dtype fp8_e4m3 --dsa-decode-backend flydsl --dsa-prefill-backend flydsl
--dsa-topk-backend aiter --cuda-graph-bs-decode <C/4> --cuda-graph-max-bs-decode <C/4> --random-seed 1234
--disable-radix-cache --skip-tokenizer-init --disable-overlap-schedule --trust-remote-code`.

Procedure (as run):
1. Confirm the node is yours and clean: `docker ps` and GPU VRAM at 0 % before the first point (a stale
   foreign container held all 8 GPUs at setup; it was stopped, not deleted, and VRAM re-checked).
2. Create one container from the image pinned **by digest**; mount the bench repo and the model
   read-only; set the env in `items/env/environment.md`.
3. Run the EP1 driver over C = 4 8 16 20 24 (later extended to 32 40 48 by a waiter script that started
   after the EP4 control finished). One point = one iteration dir; the launcher refuses an existing dir,
   re-asserts image digest and container owner, and snapshots git HEAD, `git diff`, sha256 of
   `bench/*.py` and the whole `bench/` tree per point, then writes `launch_status.json`
   (`exit_code`, `launch_wall_seconds`).
4. Run the EP4 control on the **same container** at C = 4 16 24 32 40 48 (identical args except
   `--ep-size 4`).
5. Collect with the gate (`items/code/collect_noep_sweep.py`): a row is `pass` only if `complete` is true,
   `useful_output_tokens == C*10000`, `batch_size/input_len/output_len` match, `(ep_size, tp_size,
   dp_size, enable_dp_attention) == (1, 4, 4, True)` and `launch_status.exit_code == 0`; otherwise
   `missing / incomplete / configuration_mismatch / topology_mismatch / process_failed /
   process_unconfirmed`; the collector exits non-zero if any row is not `pass`.
6. Additionally check by hand (done for every reported row): `realized_accept_length ==
   3.6134393063583814` and `verify_iterations == 2768` (deterministic given the parameters, so a
   mismatch means a different run, not a slow run).

Measurement to read: `effective_token_latency_ms_per_user` (TPOT) in the per-point result json (`result_<suffix>.json`). Note the
harness defines `tok/s = useful/elapsed` and `TPOT = elapsed*1000*C/useful`, so **tok/s = C*1000/TPOT is
an identity**: one measurement in two units.

Decision rule used: report EP1 vs EP4 only for same-node pairs; treat a delta as a finding only above
the measured noise floor (~0.2 % within a node, up to ~1.0 % between nodes, from later campaigns); keep
failed or unattested points as evidence, never tune or relax a gate to make a point pass.

Cheap analysis before spending GPU time on this sweep for a new model:
- Read the bench `topology.py` (global vs local batch, `ep_size` must divide `tp_size`) and the resolved
  `server_cli` (`--moe-a2a-backend none` forced) to confirm `--ep-size 1` is a pure TP-MoE path with no new
  code: that is what made "no code change needed" predictable here.
- Compute KV headroom before each point (see Result, KV headroom): if `local_batch * reserved_tokens`
  approaches the pool, the sweep will fail on memory, not on speed.
- Resolve `max_running_requests` CPU-only before choosing the C range: the pinned SGLang resets it to 48
  under speculative decoding, so this sweep could not go past C=48 without an explicit
  `--max-running-requests` (found only afterwards, see Watch out).
- Grep the SGLang tree for the FlyDSL sparse-MLA decline condition (`FlyDSL sparse MLA decode declined`)
  and compare the model's local Q-head count with what the kernel accepts; under DPA with attn_tp=1 each
  rank holds all heads, so the requested kernel may not be the one that runs.

## Watch out

1. In the recorded speculative runner, the default request cap resets to 48. Pass --max-running-requests explicitly above C48 and read back the resolved value.
2. Check pool headroom per local batch and verify the effective sparse-MLA kernel. The scheduler-free simulated-KV test measures decode work only.
