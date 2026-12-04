# Part 1 "measure": decode-step measurement of DeepSeek-V4.1-Flash D engine (SGLang 1.0 nightly PD, MI355X)

Packed 2026-12-04 from the task workspace `yihou/dsv41_decode_kf_20261202` (mission.md, PLAN.md, measure/, research/; mission/PLAN copies: `../../spec/`).
This part covers mission step 2 ("measure: bench + profile, select the top hot ops, cross-validate three tools").
GEMM retune (step 3), worksets/Forge (step 4) and the overlay e2e (step 5) are other parts; only the step-2 artefacts and the
node_v3200_final checkpoint (which also carries the step-3 GEMM sweep files) are here.

## What / why
- Goal of the mission (user, 2026-12-02/03): cut DECODE step time of the PD D engine at medium concurrency (D running/rank
  < 40, bins S = 1-20 and M = 21-40) by >= 30% (first stated as -33% / interactivity +50%), via kernel work on 5 ops.
  Step 2 had to say which ops are hot, at which shapes, and whether the target is reachable (Amdahl), before any KF spend.
- Three measurement sources, cross-checked (ops AND shapes):
  1. tool3 (whole DSPARK step, in-process, no server) - ported from the 11-11 image (sglang 6be0d75ae) to the nightly
     (5d521f0d2a): 18 changes, `results/PORTING.md`, diffs in `patches/`.
  2. tool2 (per-op graph replay roll-up + AKLR-style shape export) - ported the same way.
  3. E2E D-engine profile of the real c320 AgentX PD stack with jiejing's calibrated rocprofiler-sdk fork
     (`jiejingzhangamd/rocm-systems` branch `diag/rocm72-capture-node-map-v35` @ `ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b`),
     run v200c2, after a baseline reproduction e2e v200mp (no profiler).
- Op shapes from a code read of 5d521f0d2a: `results/decode_op_shapes.md` (verify rows T = 6B, draft 5B; only the DSA
  indexer depends on context L).

## When / where
- 2026-12-02 ~08:00Z-19:15Z. Node crusoe `crsuse2-m2m-v3-200`, Spur job 377723 (burst-p2), 8x MI355X; released 19:15Z.
- v200mp e2e 13:52-14:39Z; tool3 parity 15:32Z; tool3 grid 15:32-16:00Z; calibprof build/smoke 15:38Z; v200cp (failed)
  15:59-16:33Z; v200c2 16:35-17:05Z (window 17:02:13Z); tool2 t2m4_l4k ~17:26Z; HOT_OPS v1 17:20Z, cross-checked 17:45Z;
  checkpoint node_v3200_final 19:03Z.

## Results (against the bar)
| item | number | source |
|---|---|---|
| e2e v200mp (repro of baseline v226nq 187,917.9) | 187,697.8 tok/s/GPU, ITL p50 9.85 / p90 10.61 ms, TTFT p50 1.114 s, 14,253/14,921 ok, 2 errors | `results/e2e_runs_nfs/ledger_v200mp_v226nq.csv`, `results/e2e_v200mp/` |
| v200mp D-log step (bench window 14:13-14:33) | running 1-20: 23.63 ms (running 11.9, ctx 163k); 21-40: 34.63 ms (running 31.8, ctx 197k); accept 3.51 | `results/e2e_v200mp/steptime_bins.txt` |
| tool3 parity | B32/L128k step 33.33 ms (t3g) / 34.96 ms (t3p, host busy compiling) vs D log 34.6 ms | `results/t3_grid_steptime.md` |
| tool3 grid B{8,16,24,32,40} x L{32k,128k,300k} | step p50 21.14 (B8 L32k) .. 37.93 ms (B40 L300k); L moves only the indexer | `results/t3_grid_steptime.md`, `results/t3_grid_families.md`, `results/t3/` |
| calib e2e v200c2 VERIFY (bs median 36-38/rank, 20 steps x 4 ranks) | 33.46 ms kernel/step: MoE experts 33.9%, collectives 20.3%, dense FP8 GEMM 13.3%, sparse MLA 8.4%, mHC/norm 6.2%; DRAFT 2.67 ms; gates: 4 ranks, unattributed 0, causality 0, worst other-frac 1.7%, provisional false | `results/calib_v200c2/` |
| tool2 t2m4_l4k (ISL 4096, B 8..40) | roll-up/forward 0.985-0.995; MoE 11.05 (B8) .. 12.65 ms (B40) | `results/t2_perop_l4k.md`, `results/t2/` |
| top-4 families (bin M) | MoE experts 34-36%, collectives 17-20%, dense FP8 GEMM 13%, sparse MLA 8% (next mHC 6%) | `results/HOT_OPS.md` |
| Amdahl | top-4 at 2x incl. collectives: -37% (tool3 B32) / -35% (calib); compute-only top-4 (MoE, GEMM, smla, mHC) 64% -> -32% | `results/HOT_OPS.md` s0 |
- Bar: the mission bar for this step was "measure the top-4 share first; if < ~67%, report the ceiling". The measured top-4
  share is 70-75% only when collectives are counted; the compute-only set is 64%. Later user decisions (mission.md log
  2026-12-03): KF on 5 ops (dense FP8 GEMM, sparse MLA, mHC chain, routed MoE, DSA indexer), collectives deferred, target -30%.
- Open disagreement recorded in HOT_OPS s6: MoE at B8 tool2 11.05 ms vs tool3 7.94 ms (balanced vs model routing on random
  ids); not resolved in this part (later capture on 12-03 measured real routing - other part).

## Environment
- Image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`, digest `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`
  (HOT_OPS records image id `sha256:324984b577c0`), SGLang `5d521f0d2a`, aiter `581579ab`, ROCm 10.0.0 (TheRock wheels;
  `_rocm_sdk_core` / `_rocm_sdk_devel` under /opt/venv/lib/python3.12/site-packages).
- Engram GTT overlay bind-mounted ro over `sglang/srt/layers/engram.py`: `patches/engram_gtt_overlay/engram.py`
  (sha256 d7f00d1b...a8db; NFS `/shared_nfs/yihou/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py`).
- PD stack (v200mp/v200c2): 2P1D on one node, P0 GPUs 0-1, P1 2-3 (TP2 DPA2 EP2, HiCache ratio 1.5), D GPUs 4-7 (TP4 attn-DP4
  EP4, DSPARK block 5, mem 0.84, MRD 1024, graph max bs 256), sgl-router sticky + power_of_two, Mooncake over ionic_2, GEM
  allocator `gem_main_r10`, simulated accept `SGLANG_SIMULATE_ACC_LEN=3.51` (s3_pd_lib8.sh). Commands: `results/e2e_runs_nfs/*/.../cmd.txt`, `s3.log`.
- Workload: AgentX, dataset `semianalysisai/cc-traces-weka-062126` (393 entries), c320.
- Model: `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` staged to node `/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash`.
- Repo: infera branch `dev/yihou/dsv41`, HEAD `02a3ff5f880bb4be0e228e682e2f9b6a4557637a`. The task workspace itself is
  UNTRACKED in git at that HEAD. Original tools (pre-port) are tracked at that HEAD:
  `yihou/inproc_bench_20261125/sglang_inproc/{tool3_spec_step,tool2_perop}` and `yihou/inproc_bench_20261125/common`.
- GAP: host driver / amdgpu / firmware versions and RDMA driver versions of v3-200 were not captured.

## Navigation
- `REPRODUCE.md` ordered steps. `notes.md` gotchas and wrong turns. `patches/` port diffs + overlay. `scripts/` verbatim
  copies of what ran. `results/` numbers. `LARGE_FILES.md` files not copied. `ASSETS.md` where every asset lives.
