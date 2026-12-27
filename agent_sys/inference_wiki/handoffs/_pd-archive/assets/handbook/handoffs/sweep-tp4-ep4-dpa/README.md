# TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process decode bench, GLM-5.2)

Completed diagnostic/reproduction procedure and selected observed outputs.

A `decode_bench_sweep` instance: the first topology sweep run with the scheduler-free in-process decode bench (handoff:tool-inprocess-step-bench). Question: on one 4-GPU TP4 / EP4 decode instance, does attention data parallelism (DPA: `--enable-dp-attention`, DP4 / attention-TP1) beat plain attention TP4 (DP1), and where does the preference flip as global concurrency C grows from 4 to 24?

Transferability: [arch:MLA|DSA|MoE|MTP] for the numbers, [agnostic] for the method. The numbers only hold for GLM-5.2-MXFP4 at ISL 70000 / OSL 10000 with EAGLE 5/6/1 under simulated acceptance 3.61 on MI355X.

Takeaway for a new model: 1. DPA vs attention-TP is a concurrency-dependent choice, not a fixed rule. Here DPA off was faster at C = 4..20 (by 14.57 % of the DPA-on TPOT at C4, shrinking to 1.19 % at C20) and DPA on was faster at C24 (DPA-off TPOT 2.90 % above DPA-on). Sweep past your intended operating point before you choose. 2. Requested kernel != executed kernel. Every DPA-on point declined the FlyDSL sparse-MLA decode kernel (each rank carries 64 local Q heads; the decline message asks for 8 or 16) and fell back to the stack's non-FlyDSL path; DPA-off C20/C24 verify (120/144 rows, message asks for 1..96) fell back too. Which kernel the fallback ran was NOT established: the pinned SGLang source was not read, and `Loading tilelang libs` is logged on all ranks in every point (also DPA-off C4, which has no decline), so it is not a fallback marker. So this sweep compares the pinned stack's dispatch/fallback policy, not DPA alone. Grep the decline and `FlyDSL sparse MLA decode engaged` lines from the runtime log for every point. 3. Per-rank KV demand differs 4x: the bench reserves 80,064 tokens per local request, so 1,921,536 tokens per rank at DPA-off C24 (local bs 24) vs 480,384 at DPA-on C24 (local bs 6). The per-rank KV pool is not the same in both arms either (target KV + DSA index buffer bytes per rank: 136.43 GB off vs 115.30 GB on, constant over C). The maximum C each arm can hold was not measured; for a KV-bound decode leg compute it before comparing TPOT.

## Source and conditions

Original recorded handoff: `sweep-tp4-ep4-dpa`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| dpa_off_c4 | 6.150485536899941 | dpa_on_c4 7.199073620900163 |
| dpa_off_c8 | 7.99908359490073 | dpa_on_c8 8.870461466099368 |
| dpa_off_c16 | 10.286110925300454 | dpa_on_c16 10.98085749430029 |
| dpa_off_c20 | 11.667058517300756 | dpa_on_c20 11.807832517800852 |
| dpa_off_c24 | 12.632195279200095 | dpa_on_c24 12.276834153399978 |
| dpa_on_c4..c24 | 7.199074 / 8.870461 / 10.980857 / 11.807833 / 12.276834 |  |

## Procedure

The full command set is in `items/command` (placeholders; faithful to what ran). Procedure:

1. Container: one 4-GPU container from `${IMAGE}`, model mounted read-only, env as in the table below.
   Keep the image's tuned AITER config CSVs as they are (they are part of the measured configuration).
2. Smoke both arms at a tiny shape (ISL 1024, OSL 32, warmup 3, max-steps 4, C=4) to pay the cold JIT
   cost once (the first cold smoke took 891 s, of which load/pool/capture 802.27 s; hot points 153-217 s).
3. Sweep: for `dpa in off on`, for `C in 4 8 16 20 24`, one point per iteration directory, sequentially on
   the same node and container (DPA off first, then DPA on). Each point:
   `profile_decode.py --tp-size 4 --ep-size 4 --batch-size C --input-len 70000 --output-len 10000
   --accept-length 3.61 --warmup-steps 10 --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope
   --mem-fraction-static 0.85 [--enable-dp-attention]`.
   `--batch-size` is GLOBAL; with DPA the bench sets local batch = C/4. In both arms it captures exactly
   one decode graph size = local batch (`--cuda-graph-bs-decode <local>` and `--cuda-graph-max-bs-decode <local>`).
4. Gate every point (collector, exit non-zero on any miss): `complete: true`; `useful_output_tokens == C*10000`;
   `verify_iterations == 2768`; `realized_accept_length == 3.6134393063583814`; all ranks executed 2768
   target / draft / draft-extend graphs; resolved tp/ep/dp/local batch as requested; launcher exit 0.
5. Kernel identity per point: count `FlyDSL sparse MLA decode declined`, `FlyDSL sparse MLA decode engaged`
   and `gfx950 fused DSA indexer enabled` lines in `runtime.log` (grep, never `tail`: the log has multi-MB
   single-line progress bars).
6. Read `tpot_ms` (= elapsed*1000*C/useful). `tok/s = C*1000/TPOT` is an identity in this harness, so it is
   one number, not two.

Decision rule: keep the topology that wins at your target C by more than the noise floor of your host
(measured later on this harness from opportunistic repeats: about 0.2 % within a node, up to about 1.0 %
between nodes, plus one unexplained 4.75 % gap on another node, see handoff:sweep-tp4-highconc-ep) AND that runs the same attention kernel in both arms; if the arms run
different kernels, report it as a dispatch comparison and run the kernel-matched control (Open directions).

Bench-side changes that made DPA measurable (no SGLang/AITER patch): a `DecodeTopology` object that maps
global C to per-rank `ParallelState` (`attn_tp_size = tp/dp`, `attn_dp_rank = rank` under DPA) and counts
outputs once per DP shard (all 4 ranks under DPA, rank 0 only without); base-request DP token metadata
(`global_num_tokens = [local_bs]*dp`, the pinned ForwardBatch scales it per speculative phase, so do not
multiply by 6 again); a shared acceptance RNG seed (1234) plus a 7-integer cross-rank progress all-gather
every iteration, because divergent per-DP completion would deadlock the collective loop. Copy:
`items/code/topology.py`.

Cheap analysis before a GPU run on a new model:
- Read the attention backend's shape gates (here, per its decline messages, the FlyDSL sparse-MLA decode
  accepts q heads 8 or 16 and rows 1..96) and compute local heads = num_heads / attn_tp and
  verify rows = local_bs * draft_tokens for each arm. If one arm falls outside the gate, the A/B is a kernel A/B; you know it before launching.
- Resolve the config CPU-only (server_args + topology) and print the per-rank KV reservation and graph bs.
- Check `max_running_requests` resolution (spec decoding reset it to 48 on this stack, see
  handoff:sweep-tp4-highconc-ep) if you go above C=48.

## Applicability

1. Check the local attention head count and backend dispatch for both DPA states. Identical requested FlyDSL flags can execute different kernels.
2. Hold EP4 and the global token mix fixed, then record the batch per DP rank. Use the same acceptance regime in both arms.
