# c320 5-way, v3-158, AKLR image (single runs)
Note: AKLR main #515 (b2bea5af) makes AKLR set SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE by default when it loads, so the AKLR
arms (aklr_off/aklr_on/aklr_main) run aiter's preshuffled MXFP8 GEMM; native and overlay run the image's default
GEMM path. The overlay covers smla/mhc/gemm/topk; the AKLR PRs cover mhc/indexer/smla/moe/gemm (gemm 0 served there).

| metric | native | aklr_off | aklr_on | aklr_main |
|---|---|---|---|---|
| tok/s/GPU | 189,254.00 | 192,914.23 | 193,782.99 | 191,489.15 |
| out tok/s/GPU | 1,418.79 | 1,441.44 | 1,444.31 | 1,433.36 |
| TPOT p50 ms | 9.94 | 9.00 | 8.71 | 9.10 |
| TPOT p90 ms | 11.13 | 10.58 | 10.39 | 10.62 |
| ITL p50 ms | 9.94 | 9.00 | 8.71 | 9.10 |
| ITL p90 ms | 11.13 | 10.58 | 10.39 | 10.62 |
| intvty p50 | 84.30 | 88.16 | 91.00 | 88.34 |
| TTFT p50 s | 1.00 | 1.10 | 1.05 | 1.05 |
| TTFT p90 s | 1.69 | 1.79 | 1.74 | 1.78 |
| qps mean | 11.68 | 11.85 | 11.86 | 11.77 |
| OSL mean | 972.76 | 973.53 | 974.60 | 974.55 |
| duration s | 1,227.10 | 1,222.11 | 1,229.97 | 1,229.52 |
