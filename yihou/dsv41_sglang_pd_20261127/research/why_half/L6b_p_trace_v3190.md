# L6b - first SGLang P serving trace (DSv4.1-Flash, MI355X), 2026-11-29

Capture [FH]: v3-190 single-node default config (run s9-v3190-base2-c768f, P TP4 DPA4 EP4, bounded replay ON, GEM, chunk
16,384/rank), during client warmup at P waiting ~30, `POST :6100/start_profile` {num_steps 8, profile_by_stage, CPU+GPU,
no stack/shapes, detailed_annotations} at 08:14:53Z. Traces (4 DP ranks, ~4.3 MB gz each):
NFS `runs/s9-v3190-base2-c768f/prof_p0/`, local `research/why_half/traces_v3190/`. Attribution script: `L6b_scripts/attr.py`
(bucket regexes listed there; top unbucketed names printed and checked: aiter topk_gating, silu_and_mul, sglang topk_main_kernel
(indexer top-k, ~9 ms/step, counted as "other"), small page-table kernels).

## Per-step result (8 steps, all `step[EXTEND bs=1 toks=16384 ...]`, context sum c_sqsk 3.2M -> 5.1M)
Steady steps 2-6, rank 0 (ms/step) [FH]: wall 509-521; GPU busy union 506-518 (99.5%); idle inside step 2.5-3.1; gap to next
step 0.3. Buckets: comm 175-178, moe_routed 95, sparse_mla 73, dense_gemm 62, mhc 33, quant 22, indexer 23-30 (grows with
context), other 14-16 (+ sglang topk_main ~9), engram 5, copy/memset 4.6.
Ranks 1-3 steady steps: 507-521 ms wall, same split within ~1% [FH]. Step 1 on rank 0 (800 ms) and rank 3 (800 ms) carried comm
467 ms: a collective's time includes waiting for the slowest rank, so these are rank-skew waits (inference) [2H].
Step 7 wall 2,479 ms = profiler teardown (busy 523 ms) - excluded.
Comm = 100% `ncclDevKernel_Generic_1`, 82 calls per step (~2 per layer), 176 ms/step [FH].

## Reading (observations; comparisons are 2H)
- SGLang's ~510 ms per full 16k step is GPU kernel time, not CPU/scheduler gaps (busy 99.5%, inter-step gap 0.3 ms) [FH].
  So the L3 hypothesis "host sync at hip_radix.py:2266 costs GPU idle per batch" shows ~0.3 ms here, i.e. not material [FH].
- Communication is the largest bucket (34%). Compute (non-comm kernels) is ~335 ms per 16k tokens per GPU.
- vLLM R14 reference (llying rank-0 profile, BASELINE §2): comm 42% of a 5.38 s profile, routed MoE ~830 ms, sparse MLA 256 ms
  over that profile; vLLM full-chunk step 346 ms. Bucket-per-step comparison with vLLM needs the same attribution on llying's
  trace (L6 section 3) - not done here; any "SGLang compute is Nx slower" claim is not established.
- Candidates for the 175 ms comm (code facts, effect unmeasured): TP4 DPA4 EP4 with MoE a2a backend `none` (all-gather/reduce
  -scatter over 4 ranks) vs vLLM DP2 x MoE-TP2 (2 ranks); rank skew from uneven per-rank work.
Next measurements: (1) per-collective min-over-ranks vs max (transfer vs skew wait) by aligning the 82 calls across ranks;
(2) same attribution on llying's vLLM P trace; (3) a 2-GPU P engine (TP2 DPA2 EP2) A/B, which halves the collective group.
