# Roofline report — GLM-5.2 MXFP4 decode MoE, best solution 5536f6c9 (iter 8), T60_bs10 / T72_bs12

Copy of the report KernelForge wrote in iteration 12 in response to the operator's "roofline first" directive
(`items/code/steering/roofline_directive.md`). Desensitized: node names replaced by <kf-node-1> / <kf-node-2> (KF campaign nodes of another cluster, not the e2e nodes <node-A>..<node-D>); analysis
bundle paths shortened. Numbers unchanged.

Operator request (2026-10-21): first-hand roofline per kernel and for the op, then rank the directions.
Written in iter 12 (2026-10-22, <kf-node-1>, GPU 0). Sources are labelled:
**[M12]** measured in this session; **[B8]** measured by the 5536f6c9 analysis bundle
(`analysis/5536f6c9.../generation-001`, GPU 1 of <kf-node-2>, 2026-10-21); **[A]** assumption / derived, not measured.

## 0. Summary

| kernel (current best) | bs10 time | bs12 time | binding limit | measured vs that limit |
|---|---|---|---|---|
| prologue `glm52_moe_sort_fill` (sort + zero-fill) | 5.2 us [B8] | 5.1-5.3 us [B8] | launch + latency chain (33 CTAs) | empty 1024-thr launch ~2.3 us warm [B8/iter 8]; fill-only 2.9-3.2 us [B8] |
| activation MXFP4 quant | 0 (fused: gemm1 `inline_quant`) | 0 | - | - |
| gemm1 (`gemm1_a4w4_port...bm16_iq_hpf...bn128_xcd2`) | 133.3 us eager [M12], 134.4-134.7 scored [B8] | 134.6 eager [M12], 134.8-135.8 scored [B8] | fabric read bandwidth | 906.7 / 917.8 MB at 6.80 / 6.82 TB/s [M12] = **100-101 % of the measured streaming ceiling (6.70-6.74 TB/s)**, 85 % of 8 TB/s |
| gemm2 (`gemm2_a4w4_port...bm16_bn128_bk128_nt_atomic...spart4x1`) | 67.2-76.4 us scored (multi-modal) [B8], 73.4 eager [M12] | 67.6-76.6 [B8], 73.9 eager [M12] | fabric read bandwidth | fast mode 434.8 MB / 67.2 us = 6.47 TB/s = **~100 % of the w2-stream ceiling (6.44-6.48 TB/s)**; slow mode 5.69 TB/s = 88 % |
| op (sum of kernels, scored) | 212.1 us framework [B8] | 213.3 us [B8] | bytes / stream ceiling | min bytes 1295.6 MB [B8] at 6.74 TB/s = 192 us (+ >= 2.3 us launch floor for the prologue) |

Bottom line: both GEMMs already stream at the measured achievable read bandwidth of this GPU for this
access pattern; the op is bytes-bound. The only remaining levers are fewer bytes (gemm1's duplicate reads
of the fused shared expert, gemm2's atomic writes), gemm2's slow placement-dependent mode, and the
prologue's latency. Compute is at ~4 % of the FP4 matrix peak and is not a factor.

## 1. Memory

### 1.1 Bytes per kernel (raw TCC counters, 128 B fabric line; `tools/raw_counters.py` on rocprof-compute `pmc_perf.csv`)

| kernel | bs10 read | bs10 write | bs12 read | bs12 write | L2 hit | source |
|---|---|---|---|---|---|---|
| prologue | 0.2 MB | 3.0 MB | 0.2 MB | 3.6 MB | 60 % | [B8] |
| gemm1 (stock mapping, local copy = aiter bitwise) | **906.7 MB** | 1.3 MB | **917.8 MB** | 1.3 MB | 20.0 / 22.9 % | [M12] |
| gemm2 | 434.7 MB | 26.5 MB (bf16 atomics) | 435.5 MB | 31.9 MB | 16.3 / 16.8 % | [M12], = [B8] |

Provable minimum (weights only; all 257 experts are routed every call): w13 + w13_scale = 858.98 MB,
w2 + w2_scale = 429.49 MB [B8, from shapes]. gemm1's excess = 47.7 / 58.8 MB, which is exactly the
shared expert's re-reads: 2168 / 2200 tiles x 417,792 B (B + B-scale per tile) = 905.8 / 919.1 MB, and the
hidden-state reads (~1.8 M L2 requests) are all L2 hits in this driver (same `x` for every call — in the
model each layer's hidden state is new, so this is an optimistic case) [M12, counter arithmetic].

### 1.2 DRAM vs MALL vs L2

`TCC_EA0_RDREQ_DRAM` is not collected by this rocprof-compute build's `-b 2` set, and no counter for MALL
(Infinity Cache) hits was available through `rocpc_profile.py` [B8]. The split was therefore measured
indirectly with a streaming microbenchmark (hiprtc, `forge_experiments/tmp_stream_bw.py`, eager, CUDA events,
weights-sized buffers, 4 rotating sets of 1.29 GB, 2048 WG x 256 threads, 32 KB contiguous chunk per WG
iteration, dwordx4, 8 loads in flight per thread) [M12]:

| stream | policy | time | TB/s |
|---|---|---|---|
| w13 + w13_scale (859 MB) | non-temporal (`__builtin_nontemporal_load`) | 127.5-128.1 us | **6.70-6.74** |
| w13 + w13_scale | temporal | 137.7-138.9 us | 6.18-6.24 |
| w2 + w2_scale (429.5 MB) | non-temporal | 66.3-66.7 us | **6.44-6.48** |
| w2 + w2_scale | temporal | 71.1-72.1 us | 5.96-6.04 |
| 200 MB, 2nd pass right after the 1st (MALL-resident) | temporal | 31.1 us (pass 1: 37.9) | 6.74 (5.53) |
| 200 MB, 2nd pass | non-temporal | 33.5 us (pass 1: 35.5) | 6.26 (5.91) |
| one XCD alone (other 7 idle), 400 MB | either | 343-347 us | 1.21-1.22 per XCD (x8 = 9.7) |
| grid-stride (every wave touches 1 KB pieces spread over the whole buffer) | nt / temporal | - | 5.72 / 5.37 |

Readings:
* gemm1 (6.80-6.82 TB/s eager, 6.74-6.78 scored) runs **at** the best streaming rate this microbenchmark
  reaches; the rocprof-compute "empirical HBM roof" of 6.258 TB/s [B8] is not a ceiling for this pattern.
* In the driver's rotation nothing of the weight stream can be MALL-resident (5.2 GB per replay vs 256 MB).
  A MALL-resident second pass is only ~+22 % faster (temporal) and NT gains almost nothing, so the
  ~6.7 TB/s ceiling is a fabric/HBM-side limit for this access pattern, not a cache effect [M12; the exact
  DRAM/MALL counter split remains unmeasured — assumption that gemm1's weight bytes come from DRAM].
* One XCD can pull 1.21 TB/s on its own, far above 1/8 of the aggregate (0.84): the limit is aggregate,
  not per XCD [M12]. Workgroup i runs on XCC i % 8 (recorded `HW_REG_XCC_ID` of WG 0..63) [M12].
* vs the 8 TB/s HBM3E spec: gemm1 at 85 %, gemm2 fast mode 81 %, slow mode 71 %.

## 2. Compute

`SQ_INSTS_VALU_MFMA_MOPS_F6F4` [M12 = B8]: gemm1 106,561,536 (bs10) / 108,134,400 (bs12); gemm2 53,280,768 /
54,067,200. x 512 FLOP per unit = 2 * rows_padded * N * K exactly (e.g. bs10 gemm1 2 x 4336 x 1024 x 6144 =
54.56 GFLOP), so the counter unit is 512 FLOP [M12, arithmetic].

| kernel | GFLOP (padded rows) | useful GFLOP (valid rows) | time | achieved | % of 10 PF FP4 | AI (FLOP / fabric byte) |
|---|---|---|---|---|---|---|
| gemm1 bs10 | 54.6 | 27.2 | 133.3 us | 0.41 PF/s | 4.1 % | 60 |
| gemm1 bs12 | 55.4 | 32.6 | 134.6 us | 0.41 PF/s | 4.1 % | 60 |
| gemm2 bs10 | 27.3 | 13.6 | 73.4 us | 0.37 PF/s | 3.7 % | 59 |
| gemm2 bs12 | 27.7 | 16.3 | 73.9 us | 0.37 PF/s | 3.7 % | 59 |

Ridge point: 10 PF / 8 TB/s = 1250 FLOP/B (1480 at the measured 6.74 TB/s). Both GEMMs sit at ~60 FLOP/B:
memory-bound by a factor of ~20. MFMA utilisation 7.6 % / VALU low single digits in SoL [inherited from the
a88280ad bundle for the same binaries' predecessors; SoL CU rows are not XCD-normalised on this build].
Prologue: VALU utilisation 1.7-1.9 %, IPC 0.43-0.45 [B8] — latency-bound.

## 3. Workgroups

| | bs10 | bs12 |
|---|---|---|
| m-blocks (BM 16): routed + shared = total | 256 + 15 = 271 | 257 + 18 = 275 |
| gemm1 valid tiles (x 8 n-blocks of 128) / launched WGs | 2168 / 3008 | 2200 / 3224 |
| gemm1 resident slots (8 WG/CU x 256 CU, VGPR 56, LDS 12 KB) | 2048 -> 120 tiles in a 2nd round | 2048 -> 152 |
| gemm1 tiles per XCD (aiter `_xcd`, contiguous T per XCD) | 271 | 275 |
| shared-expert tiles: all on XCD 7 (stock mapping) | 120 | 144 |
| gemm2 valid / launched WGs | 13008 / 18048 | 13200 / 19344 |
| prologue WGs | 33 sort + 180 fill (1024 thr) | 33 + 216 |

Token-per-expert histogram (routed experts 0..255; the shared expert 256 gets every token) [M12, from `data/`]:

| bs | M | routed rows min/med/max | 0 rows | 1-4 | 5-8 | 9-16 | >16 | padded rows / pad fraction |
|---|---|---|---|---|---|---|---|---|
| 8 | 192 | 1 / 6 / 13 | 0 | 69 | 155 | 32 | 0 | 4288 / 0.60 |
| 10 | 240 | 1 / 7 / 15 | 0 | 27 | 139 | 90 | 0 | 4336 / 0.50 |
| 12 | 288 | 2 / 9 / 17 | 0 | 13 | 98 | 144 | 1 (e230: 17) | 4400 / 0.41 |
| 14 | 336 | 3 / 11 / 19 | 0 | 8 | 58 | 183 | 7 | 4544 / 0.34 |

Tail: time is proportional to tile count, not to rounds — 2048 tiles 128.0 us vs 2168 tiles 135.5 us
= 62.5 ns per tile both ways [iter 10]; the 2nd-round tiles stream at full machine bandwidth. Padding rows
cost MFMA work (free at 4 % utilisation) but no weight bytes.

## 4. Occupancy

Rule (hardware card `shared/wavefront_simd_vgpr_agpr.md`): waves/SIMD = min(8, floor(512 / VGPR rounded),
LDS limit, block size limit) [A: documented rule, not a counter].

| kernel | threads/WG | VGPR | LDS/WG | WG/CU | waves/SIMD | limiter |
|---|---|---|---|---|---|---|
| gemm1 stock | 256 | 56 | 12,288 B | 8 | 8 | wave slots (100 %) |
| gemm1 iter-12 V2 (two bodies) | 256 | 72 | 12,288 B | 6-7 | 6-7 | VGPR |
| gemm2 | 256 | 24 | 4,096 B | 8 | 8 | wave slots |
| prologue | 1024 | 20 | 8,704 B | 2 | 8 | wave slots |

Occupancy is not a lever for gemm1: builds at 7, 6 (iter 10: kStages 3/4) and 4 WG/CU (iter 12 V23: 36 KB LDS)
run as fast as 8 WG/CU [M12/iter 10]. SoL occupancy rows are not XCD-normalised on this build (caveat [B8]).

## 5. Gap to the limits, per kernel and op

| item | bs10 | bs12 | attributable to |
|---|---|---|---|
| gemm1 measured - min bytes at 6.74 TB/s (127.5 us) | +5.8 us eager | +7.1 us | shared-expert B re-read 47.7 / 58.8 MB (~ all of it) |
| gemm2 scored - w2 stream ceiling (66.5 us) | +0.7 ... +9.9 us, mean ~ +4 | +1.1 ... +10.1, mean ~ +3.6 | placement-dependent slow mode (follows the moe_buf allocation, iter 10); 26.5 / 31.9 MB atomics |
| prologue - empty-launch floor | ~ +2.9 us | ~ +2.9 us | 33-CTA latency chain (load -> LDS atomics -> 4 barriers -> scan -> scattered stores) |
| inter-kernel gaps (untraced graph) | ~1.5 us per kernel boundary [iter 10] | same | launch |
| op floor (min bytes at 6.74 TB/s + prologue floor) | ~194 us -> <= 1.09x over 212 us | ~194 us -> <= 1.10x | |

## 6. Ranked directions (us per call against the limits above)

1. **gemm1: stop re-reading the shared expert's w13** (<= 7 / 8.7 us). Measured this session:
   * Placement alone (V5: shared tiles spread one n-block per XCD, dispatched first; aiter body unchanged,
     bitwise-identical output): -10 MB fabric, gemm1 -2.3 ... -2.7 us eager.
   * Plus temporal loads for the shared tiles only (V2): -11 / -12 MB, -3.25 us eager at bs10 and bs12
     (PMC: 895.5 / 905.4 MB, 130.5 / 131.2 us).
   * Why L2 does not catch the rest: run alone (only the shared tiles), the same mapping reads 27.3 / 32.0 MB
     — perfect B dedup — with both NT and temporal loads. In the full kernel, readers of one slice issue the
     same line while the first miss is still outstanding and the L2 does not merge them; even 3 tiles of one
     slice inside one barrier-locked workgroup (V23) read 906 MB. Any cache policy without the NT bit makes the
     routed stream 12 % slower (~146 us); NT variants (nt, sc0|nt, sc1|nt, all) are identical.
   * Remaining real dedup needs one B load feeding several m-blocks in registers (grouped body); bound
     ~3.4 / 4.4 us (G = 2) or 4.8 / 5.8 us (G = 3) at 6.9 TB/s.
   * **Kept (iter 12 candidate): V2.** Driver `--bench-mode`, untraced, interleaved with aiter's launcher on
     this node: 7 reps — mean paired case_ms -2.5 / -1.4 / -2.7 / -2.5 us (bs8/10/12/14), score median
     1.0869 vs 1.0752; 9 reps after cleanup — -1.7 / -0.5 / -2.6 / -2.1 us, 1.0866 vs 1.0792. SNR 49.2 dB.
   * Also measured, not kept: one B stream feeding 2-3 shared m-blocks in registers (bitwise-exact grouped
     body; L2 requests -0.31 M lines but fabric bytes unchanged at 905.9 MB, i.e. V2's shared B was already
     served by L2; time +0.1...+1.5 us); barrier-locked multi-tile workgroups (+6 / +22 us); 2-D (m x n) split of
     the shared tiles over the XCDs (-0.4 us, noise level); NT B-scale loads (+1...+2 us).
   * Note on this node: the incumbent scores 1.068-1.093 (median 1.075-1.079) here against the fixed pristine
     case times, vs 1.097 recorded on <kf-node-2>.
2. **gemm2 slow mode** (~4.0 / 3.6 us mean): physical-placement dependent (iter 10); cause not established.
   bf16 atomics (`global_atomic_pk_add_bf16`) execute memory-side with every cache-policy combination
   (none / sc1 / nt / sc1 nt): all give correct sums when every XCD hits every row, ~33 us for 31.9 MB of
   payload (~0.95 TB/s) whether or not rows are XCD-partitioned [M12, `tmp_atomic_bw.py`]. So the
   26.5 / 31.9 MB of gemm2 atomics cannot be moved into L2 by policy bits or by an XCD-partitioned mapping.
3. **Prologue** (<= ~3 us above the launch floor) — only by removing the launch (fold the sort into gemm1).
4. **gemm2 atomic writes** (<= 3.5 / 4.2 us at stream rate) — would trade away gemm2's per-expert weight reuse.

Commands used in this session (GPU 0, <kf-node-1>):
```
python3 forge_experiments/tmp_stream_bw.py                         # 1.2 microbenchmark (temporary script, deleted after use)
GLM52_MOE_G1=<v> MOE_PROFILE_BS=<bs> MOE_PROFILE_ITERS=6 python3 -I <bundle>/tools/rocpc_profile.py \
    --driver <bundle>/tools/profile_case.py --out forge_experiments/it12_pmc/v<v>_bs<bs>
python3 -I <bundle>/tools/raw_counters.py forge_experiments/it12_pmc/v<v>_bs<bs>/workloads/run/MI355/pmc_perf.csv
python3 forge_experiments/tmp_g1_check.py <variants> 5 10          # bitwise vs aiter + gemm1-only eager timing
```

Follow-up (not part of the report; from the iter-14 patch comments): iter 14 kept V2-style spreading plus
pre-quantized activations (gemm1 alone, eager, bs10 / bs12: aiter 133.0 / 133.9 us -> spread 129.7 / 130.7 ->
spread + pre-quant 126.9 / 127.3 us), and fixed the gemm2 slow mode empirically by allocating the output buffer in
whole 4 MiB blocks (gemm2 71.4-73.2 us in all four calls vs 75.0-76.0 us for calls at a non-4-MiB offset;
mechanism not established).
