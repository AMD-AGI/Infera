| N | K | M values seen (graph capture) | untuned M (default config) | table | kernel |
|---|---|---|---|---|---|
| 25600 | 6144 | 51: 6..1536 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 5120 | 15360 | 50: 6..300 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 5120 | 8192 | 93: 5..1536 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 32768 | 1280 | 93: 5..1536 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 4608 | 5120 | 93: 5..1536 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 5120 | 2304 | 93: 5..1536 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 1792 | 5120 | 51: 6..1536 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 1536 | 5120 | 50: 6..300 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 1280 | 5120 | 51: 5..1280 | 51: [5, 10, 15, 20, 25, 30]... | a8w8_blockscale_group32_tuned_gemm.csv | ? |
| 4096 | 1280 | 51: 6..1536 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 512 | 5120 | 51: 5..1280 | 0: [] | a8w8_blockscale_group32_tuned_gemm.csv | triton |
| 384 | 5120 | 49: 72..6144 | 0: [] | bf16.00435ef199dddd70.csv | flydsl_hgemm_abf16_wbf16_bf16_t128x96x64 |
| 128 | 5120 | 51: 20..5120 | 0: [] | bf16.00435ef199dddd70.csv | flydsl_hgemm_abf16_wbf16_bf16_t32x32x64x |
| 32 | 5120 | 42: 72..1536 | 0: [] | bf16.00435ef199dddd70.csv | flydsl_hgemm_abf16_wbf16_bf16_t16x32x128 |
