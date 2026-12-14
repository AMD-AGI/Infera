# Best candidate (KF iter 14, commit 9cd51e60): what changed, as documented in its own comment blocks

The full iter-14 patch (`forge.patch`, ~64 KB, single file `moe_mxfp4_kernel.py`) is not copied here; see
`POINTER.md`. Below: the design notes KF wrote into the kernel file (quoted, node names replaced), in the order
they appear, plus one code excerpt. All measurements are KF's own (driver shapes, MI355X).

## 1. Tuned-config key for the decode leg (from iter 2, +4.2 %)

> aiter keys its tuned 2-stage MoE table on get_padded_M(M) = nextPow2(M) (fused_moe.py:1857); the value is
> used for nothing but that lookup ... For our M = 24*bs in [192, 336] that lands on the token=256 / token=512
> rows, which select the block_m=32 flydsl_moe1_afp4_wfp4_bf16_t32x64x256_w3_fp4 + t32x{128,256}x{256,128}
> stage-2 pair. The token=128 row of the same (gfx950, 6144, 512, 257, topk9, bf16, fp4x2/fp4x2, per_1x32) key
> selects a block_m=16 pair (flydsl_mxmoe_g1_a4w4_16x128x256_f16in_hpf_nt +
> flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x128_atomic_nt_sbm16). Halving block_m halves the number of padded
> sorted rows that both GEMMs gather ... Measured in-process, interleaved A/B (3 reps, 4-weight-set rotation):
> +3.5 % (bs10) and +3.9 % (bs12) over the stock key, with block_m=32 keys (256/512/1024) all within noise of
> each other.

```python
_DECODE_KEY_M = 128               # tuned-table row to use for the decode leg
_DECODE_M_LO, _DECODE_M_HI = 97, 512   # row counts this override is validated for (M = 24*bs, bs 4..21)


def _install_decode_cfg_key():
    f = getattr(_aiter_fused_moe, "get_padded_M", None)
    if f is None or getattr(f, "_glm52_wrapped", False):
        return
    def get_padded_M(M, _orig=f):
        if _ACTIVE and _DECODE_M_LO <= M <= _DECODE_M_HI:
            return _DECODE_KEY_M
        return _orig(M)
    get_padded_M._glm52_wrapped = True
    get_padded_M._glm52_orig = f
    _aiter_fused_moe.get_padded_M = get_padded_M
```

Transferable point: the same lever is available without KF — check which tuned_fmoe row your decode M buckets
hit and A/B the neighbouring rows (pdx:aiter-gemm-retune).

## 2. Fused prologue sort (iter 6)

> _aux_uses_opus picks Opus as soon as routed_rows >= num_experts ... That crossover was measured on a much
> larger MoE (NE=896, topk=16); for this layer routed_rows is only 2160-3024, and the single-CTA scan is cheaper
> than 257 CTAs each scanning the full id list: rocprofv3, bs12, 6 calls: Opus P0_v2 5.77 us + P23 5.06 us =
> 10.83 us vs fused 8.89 us (one launch). Both GEMMs are byte-identical across the two paths.

## 3. Multi-CTA HIP sort + zero fill, one launch (iter 8, then refined in iter 14)

> aiter's fused sort ... runs the whole sort in CTA 0 of a 128-CTA launch ... All ~16k scattered dword stores
> leave through that one CU. Measured: 8.2-8.9 us cold-L2, 7.0-7.5 us warm.
> Replacement, same buffers and the same output contract: ceil(NE/EPC) sort CTAs of 1024 threads ... Each expert
> segment is owned by exactly one CTA ... Measured standalone (rocprofv3): 5.0-5.3 us cold-L2 / 5.5-5.7 us warm.
> Validated against aiter's sort on the workset routings and on uniform / skewed / sparse / duplicate / exact-16
> routings for M in 1..455 ... Falls back to aiter's sort for shapes outside the kernel's limits (M*topk > 4096,
> > 1024 experts), when hiprtc is unavailable, or when a graph capture would be the first use.

Iter-14 refinements (each measured on rocprofv3 graph traces, sub-0.3 us): 512 threads per CTA, one returning LDS
atomic, zero fill done by the pre-quant CTAs (78 instead of ~258 CTAs at bs10), non-temporal zero stores.

## 4. Output buffer in whole 4 MiB blocks (iter 14; fixes gemm2 "slow mode")

> gemm2 accumulates the 9 weighted expert outputs of every token into moe_buf with bf16 atomics. In the driver's
> graph (4 calls per replay, the previous call's output still alive) a plain torch.empty puts consecutive calls'
> 2.4-4.1 MB outputs at alternating offsets of the caching allocator's 20 MiB segments, and the calls whose buffer
> starts at a non-4-MiB offset ran gemm2 ~3.5 us slower (rocprofv3 graph trace: 75.0-76.0 vs 71.6-72.2 us at
> bs8..12). Requesting the buffer in whole 4 MiB blocks keeps every call's moe_buf on a 4 MiB boundary of its
> segment and all four calls in the fast mode (71.4-73.2 us); a 2 MiB offset inside an 8 MiB block made every
> call slow (73.4-79.6 us). The mechanism (which physical property of the placement the atomics depend on) is not
> established. Interleaved driver A/B (4 reps): mean case speedup 1.0905 -> 1.0965.
> GLM52_MOE_MOEBUF_ROUND_MIB=0 restores the plain allocation.

## 5. gemm1 with the shared expert's tiles spread over the XCDs + pre-quantized activations (iter 14)

> aiter's mapping hands every XCD a contiguous run of total_m_blocks tiles. The fused shared expert (id 256,
> every token, sorted last) owns the final S = ceil(M/16) m-blocks, so all of its 8*S tiles land on XCD 7. Here
> XCD xc (= workgroup id % 8, verified with HW_REG_XCC_ID) first runs the S shared m-blocks of n-block xc ... The
> shared tiles load B with the temporal policy, all other tiles keep aiter's non-temporal B loads ... any S keeps
> the mapping a bijection onto [0, 8 * total_m_blocks), so correctness does not depend on the routing.
> Pre-quantized activations (variant 3, default): ... The HIP prologue now quantizes hidden_states once
> (token-major MXFP4 + e8m0, same rule, bitwise-identical result).
> Measured on MI355X (gfx950), this shape (<kf-node>):
>   gemm1 alone, eager, 4 rotating weight sets, bs10 / bs12: aiter 133.0 / 133.9 us -> spread 129.7 / 130.7
>     -> spread + pre-quant 126.9 / 127.3 us
>   rocprof-compute PMC, spread: fabric reads 906.7 -> 895.5 MB (bs10), 917.8 -> 905.4 MB (bs12)
>   scored benchmark, traced (graph replay): gemm1 137.0 / 137.9 us -> 132.2 / 131.2 us; prologue unchanged
> Tried and not kept: several shared m-blocks per workgroup (+6 / +22 us) or one B stream feeding 2-3 m-blocks in
> registers (fabric bytes unchanged); other cache policies for the routed B (any policy without the NT bit +12 %);
> NT B scales (+1..2 us); a 2-D (m x n) split of the shared tiles (within 0.5 us); gemm2 partitioner in n-major
> order (+7..10 us).
> GLM52_MOE_G1: 0 = aiter's own launcher, 1 = local copy with aiter's mapping (control), 2 = spread,
> 3 = spread + pre-quantized activations (default).

## 6. gemm2 BK 256 instead of BK 128 (iter 14)

> K of gemm2 is only I = 512, so a BK-128 tile runs four short K steps per 16x128 output tile; the t16x128x256
> instance of the same aiter kernel ... runs two. Measured, driver --bench-mode, 5 interleaved reps on top of the
> gemm1 change: mean case speedup 1.0918 -> 1.0981 (every case faster, -0.4 .. -1.8 us). Tried with it, not
> better: t16x256x128, t16x256x256 (equal), t16x512x256 (-1.5 %), persist (-0.3 %), SPART 201/402/801, the
> non-atomic "reduce" epilogue (gemm2 80.3 us + 5.6 us reduction vs 77.0 us atomic, eager).

Also in the file (iteration of origin not traced; iter 6's plan names a gemm2 partitioner retune): FlyDSL gemm2 code-gen knobs `MXFP4_G2_SPART=401`, `MXFP4_G2_BHOIST=0`
(compile-time, select a different compiled instance; +0.4 % alone, ~+1 % together, interleaved A/B).
