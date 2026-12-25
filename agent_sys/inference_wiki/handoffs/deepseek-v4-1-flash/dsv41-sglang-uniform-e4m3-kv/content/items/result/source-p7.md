   through the vendored `_sparse_mla_fp8` under SGLang's own CUDA graphs** [FH]: decode, target-verify and draft graphs
   captured with the env on (non-spec and DSpark block 5), all `--full-step 32` points and all 4 graph sanity runs completed;
   op-level graph test: replay after in-place metadata rewrites == eager, bitwise.
2. **Decode step time, in-process, D preset TP2 DPA2 EP2, graphs (V4 -> P7)** [FH, section 3]:
   CONC 256 (128/rank) ISL 6,900: non-spec 30.62 -> 30.02 ms (mean of 2 runs each, -2.0%); DSpark (SIM acc 3.51)
   62.67 -> 58.47 ms (-6.7%; run-to-run spread 2.4 ms in both arms, ranges do not overlap).
   CONC 64 (32/rank) ISL 27,000 (1 run each): non-spec 19.64 -> 19.89 ms min (+1.3%), median 20.03 -> 20.01;
   DSpark 32.35 -> 30.03 ms (-7.2%). CONC 12 (6/rank) ISL 131,072: non-spec 11.89 -> 12.33 ms (+3.8%); DSpark fails in
   BOTH arms (FlyDSL int32 overflow in the kit's DSpark prefill bootstrap). ISL ~128k at CONC 64/256 does not fit the
   kit (its synthetic batch needs one SWA slot per context token), see section 3.
   Kernel traces (one eager step, rank 0): CONC 256 attention kernels 1,570 -> 972 us/step but the per-forward CSR build
   adds ~370 us (9 builds of ~9 small kernels); CONC 12 attention 508 -> 471 us + reduce 144 -> 164 us, CSR +~420 us.
3. **Token capacity +16.8% (non-spec) / +17.6% (DSpark target)** at the same mem-fraction [FH, section 4].
4. **Numerics** [FH, section 2]: decode attention vs fp32 rel_fro 0.065-0.069 (P7) vs 0.057-0.062 (V4 path), P7 vs V4
   0.033, no NaN; e4m3 saturation not exercised by the test rows. Generate / needle with decode graphs: P7 = V4 answers
   (391; primes; French candidate "Il fait beau aujourd'hui et nous irons au parc."; needle 48213), non-spec and DSpark (real acceptance: 3.90 vs 3.98 tokens/verify on 4 prompts).
5. **HiCache (P)**: no non-page-aligned backup/load occurs in our config [FH code read + in-process probe]: every SWA

| T64 swa | 0.0658 | 0.0579 | 0.0330 | 80.4 | 48.7 | 131.8 |
| T64 topk | 0.0663 | 0.0577 | 0.0338 | 118.9 | 60.0 | 240.8 |
| T128 swa | 0.0673 | 0.0593 | 0.0332 | 80.6 | 47.7 | 133.6 |
| T128 topk | 0.0691 | 0.0617 | 0.0333 | 91.6 | 60.0 | 242.3 |
| T640 swa | 0.0647 | 0.0573 | 0.0328 | 82.2 | 48.3 | 131.2 |
| T640 topk | 0.0689 | 0.0604 | 0.0336 | 176.3 | 60.2 | 247.0 |
No NaN in either arm. Stored rows alone (no attention) vs bf16: V4 rel_fro 0.02656, uniform 0.02661, uniform NaN 0.
P7's attention error vs fp32 is 0.007-0.009 (rel_fro) above V4's in every case. Both arms show max_abs 44-82 / max_rel
92-555 vs fp32 on the sampled rows (same order in both arms; not examined further).
e4m3 q (DSpark draft) vs bf16 q, same lists: rel_fro 0.046-0.048; e4m3 q vs fp32 0.064-0.071.
The CSR build is per forward and per list, not per layer: one SWA CSR per forward, one top-k CSR per index-source rewrite
(DSv4.1-Flash: index sources at layers 2, 8, 14 (c2) and 20, 24, 28, 32, 36 (c1), from the tool2 layer table), reused by
the layers below each source. Per-call timings above are eager (launch overhead included).

**Graph check** [FH]: `_p6_forward_generic` captured in a `torch.cuda.CUDAGraph` (after 2 eager warmups, cache reset as
`init_forward_metadata_in_graph` does), then the index/length buffers and q rewritten in place (new ids, 20% -1 inside the
length, 8 zero-length rows): replay output == eager output on the new metadata, bitwise, for swa and swa+topk; the replay
output changed vs the first replay; no NaN; zero-length rows output exactly 0.

## 3. In-process decode, tool2 `--full-step 32` (SGLang's own decode graphs), D preset [FH]
Preset `dsv41_p2_tp2_dpa2_ep2.args` (TP2 DPA2 EP2, shared-experts fusion, mem 0.85) +, for DSPARK, `dsv41_dspark.args`
(block 5, max-running 256, graph max bs 128) with the CI SIM env (acc 3.51). Prefill-only P3/P4/P5 env set in both arms.
Synthetic random KV. "min" = fastest synced step of 32 (tool2's number), "med" = median of steps 3..34.
| shape (per engine; per rank) | mode | V4 min / med ms | P7 min / med ms | P7 vs V4 (min) | points |
|---|---|---|---|---|---|
| ISL 6,900 x CONC 256 (128/rank) | non-spec | 30.601 / 30.791; 30.633 / 30.830 | 29.953 / 30.225; 30.084 / 30.248 | -2.0% (means 30.62 -> 30.02) | d_v4_s1, d_v4_s1r / d_p7_s1b, d_p7_s1r |
| ISL 6,900 x CONC 256 | DSpark | 61.495 / 61.864; 63.847 / 64.305 | 59.655 / 59.931; 57.278 / 57.577 | -6.7% (means 62.67 -> 58.47) | s_v4_s1, s_v4_s1r / s_p7_s1b, s_p7_s1r |
| ISL 27,000 x CONC 64 (32/rank) | non-spec | 19.636 / 20.026 | 19.887 / 20.005 | +1.3% (median -0.1%) | d_v4_s2b / d_p7_s2b |
| ISL 27,000 x CONC 64 | DSpark | 32.351 / 32.781 | 30.028 / 30.502 | -7.2% | s_v4_s2b / s_p7_s2b (+ s_p7_s2 at ISL 28,600: 29.315) |
| ISL 131,072 x CONC 12 (6/rank) | non-spec | 11.885 / 12.026 | 12.333 / 12.473 | +3.8% | d_v4_s3 / d_p7_s3 |
| ISL 131,072 x CONC 12 | DSpark | fails (both arms) | fails (both arms) | - | s_v4_s3 / s_p7_s3: `struct.error: 'i' format requires ...` in a FlyDSL launch during the kit's DSpark prefill bootstrap |
DSpark phase split (CUDA events): CONC 256 draft 4.60 / 4.64 -> 4.63 / 4.56 ms, verify 56.29 / 58.61 -> 54.43 / 52.13 ms;
CONC 64 draft 2.40 -> 2.46, verify 29.48 -> 27.12 ms. The DSpark difference is in verify (the target forward over 5 tokens
per request), not in the draft. Spread: the non-spec S1 repeats agree within 0.13 ms per arm; the DSpark S1 repeats differ by
2.4 ms in each arm (P7 got faster, V4 slower on the repeat, opposite run order), so the DSpark delta has a large error bar.
Raw: `results/summary.tsv` (collect_p7.py), node `work/iterations/<point>/runtime.log`.
