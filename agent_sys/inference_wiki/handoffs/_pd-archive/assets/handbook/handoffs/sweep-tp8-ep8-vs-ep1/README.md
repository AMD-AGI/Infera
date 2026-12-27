# TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles

Completed diagnostic/reproduction procedure and selected observed outputs.

A concurrency sweep with the in-process (scheduler-free) decode bench that answers one layout question for a MoE + DSA/MLA + MTP model on one 8-GPU node: **with TP8 and DP-attention on, does expert parallelism (EP8) or plain TP MoE (EP1) give the lower decode TPOT, and does the answer hold from low to high concurrency?** It also shows how a sweep is tied to a kernel profile at one of its points (C=256), so that a TPOT gap can be followed down to the kernel rows that move.

Transferability: the method is **[agnostic]** (same-node, same-container, back-to-back single-variable sweep; deterministic validity gate; capacity arithmetic; sweep-to-profile link). The numbers are **[arch:MoE MXFP4 + DSA + EAGLE/MTP]** priors for GLM-5.2-MXFP4 on 8x MI355X, not rules.

Takeaway for a new model: on GLM-5.2 at TP8/DPA, EP1 was faster than EP8 at 9 of 10 concurrencies, by -12.62 % TPOT at C=48 shrinking to -1.17 % at C=320 (C=224: +0.19 %). Every point is a single run, so differences of a few percent are inside unmeasured run-to-run variation. Treat "EP on" as a lever to measure per model and per concurrency, not as a default; and keep curves of different TP sizes as separate curves.

What the bench is (see handoff:tool-inprocess-step-bench): `bench/profile_decode.py` drives SGLang's `TpModelWorker` + `EAGLEWorkerV2` directly (no HTTP server, no Scheduler, no PD path). Real target and draft weights, real MoE routing, real kernels; synthetic FP8 prefix KV and **simulated acceptance** (accept length 3.61). It measures the decode loop, not serving and not correctness.

## Source and conditions

Original recorded handoff: `sweep-tp8-ep8-vs-ep1`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| C48 | 10.558470914000646 | 12.083191042300314 |
| C64 | 11.97458934430033 | 13.142841791105457 |
| C96 | 14.912221134098946 | 16.237883286201395 |
| C128 | 17.323120285704498 | 17.847756853699686 |
| C160 | 19.727783564303536 | 20.842523304204224 |
| C192 | 21.995037140295608 | 22.725100385496624 |
| C224 | 24.26225534059922 | 24.21575831020018 |
| C256 | 25.674006026703864 | 26.251939422101714 |
| C288 | 28.373165712103948 | 28.91812167810276 |
| C320 | 30.410779193398774 | 30.771934552298625 |

## Procedure

Full command sketch: `items/command`. Procedure (what ran on GLM-5.2, generalized):

1. **Cheap analysis first (no GPU).**
   - Resolve the request-slot cap CPU-only: with speculative decoding the pinned SGLang resets
     `max_running_requests` to 48 ("Max running requests is reset to 48 for speculative decoding"),
     and `kv_cache_configurator.py:1880-1883` sizes the per-rank `ReqToTokenPool` as
     `max_running_requests // attn_dp_size` (48 // 8 = 6 slots at DP8). Any local batch above 6
     fails at `alloc_req_slots` with a message that reads like memory. Pass
     `--max-running-requests C` (global; SGLang divides by the attention-DP size).
   - Capacity arithmetic: per-request reservation (here 80,064 tokens = ISL 70000 + OSL 10000 +
     speculative reserve 12 = 80,012, rounded up to page 64) x local batch must fit the per-rank KV pool (here 3,448,128 EP8 /
     3,471,936 EP1). That bounds the top of the sweep before any run (C=320 needs 3,202,560 = 92.9 %
     of the EP8 pool; C=352 would need 3,522,816 and exceed both).
   - Read the MoE dispatch path for `--ep-size N` with `--moe-a2a-backend none` (serena/LSP: the
     fused-MoE layer's EP branch and the collective it issues) to predict which collectives change.
     On GLM-5.2 this read was not done before the sweep; the profiles below show what changed.
   - Search upstream sglang issues/PRs for "ep-size 1 vs ep dp-attention decode" and for the MoE
     kernel family your model uses; a known regression or a2a backend change can make the run
     unnecessary.
2. **Build one container and keep it.** Pin the image by digest, carry the image's tuned GEMM CSVs
   byte-for-byte if you relocate `/tmp/aiter_configs`, warm the AITER JIT cache with one discarded
   point at the heaviest config.
3. **Arm A sweep (EP8)**, then **arm B sweep (EP1)** in the same container, back to back, every other
   flag byte-identical: `run_tp8_ep8_dpa.sh 48 64 96 128 160 192 224 256 288 320`, then
   `run_tp8_noep_dpa.sh <same list>`. Each point goes through a per-point launcher that refuses an
   existing output dir (sweep is resumable), snapshots code hashes, and records the exit code.
   (Better, see Open directions: interleave arms per C, ABBA, instead of two blocks.)
4. **Gate every point** with the collector (exit non-zero on any problem): `complete == true`,
   `useful_output_tokens == C x 10000`, `verify_iterations == 2768`,
   `realized_accept_length == 3.6134393063583814` bit-exact, topology `(tp, dp, dpa) == (8, 8, true)`
   with `ep` as requested, `local_batch_size == C/8`, `moe_a2a_backend == none`, driver exit 0.
5. **Read** `tpot_ms` per C per arm; delta = (EP1 - EP8) / EP8. Do not count tok/s as a second
   result: the harness defines `tok/s = C x 1000 / TPOT`.
6. **Link to a profile at one point** (here C=256): profile both arms at the same point with the
   bench's opt-in torch.profiler window (graph ON, full OSL, window at the mean context, rank 0,
   `top_by_self_device_time_device_kernels_only`), then diff the kernel rows (section "C=256
   profiling link"). See handoff:profile-ep8-c256-decode and handoff:profile-pr51-50-54-c256.
7. **Decision rule (guidance).** Keep the faster layout at the concurrency you will serve, if the gap
   exceeds the measured noise floor (here ~0.2 % within a node, up to ~1 % between nodes, from the
   TP4 sweeps; within-run upward drift +0.47 to +0.66 % first-vs-last quartile, +0.35 to +0.61 %
   thirds split, measured in a later TP8/EP1 C=256 session on another node). Below that, repeat
   with ABBA interleaving before choosing.

## Applicability

1. The 20 measured points are single runs. Repeat matched controls on the same node before ranking small gaps.
2. Check EP placement, actual routing load and per-rank batch. Keep TP8 and the replay window fixed across both expert layouts.
