| run | rc | step ms p50 | mean | accept | overlay hits (rank-0 pid sample) |
|---|---|---|---|---|---|
| ababc2_b8_1_A | 0 | 21.15 | 21.169 | 3.569 | - |
| ababc2_b8_2_mhc-smla-gemm | 0 | 20.464 | 20.532 | 3.569 | {"gemm": 1464, "mhc_boundary": 444, "mhc_norm": 444, "smla_n48": 228} |
| ababc2_b8_3_C | 0 | 21.061 | 21.103 | 3.569 | - |
| ababc2_b32_1_A | 0 | 33.2 | 33.212 | 3.569 | - |
| ababc2_b32_2_mhc-smla-gemm | 0 | 32.246 | 32.302 | 3.569 | {"gemm": 1464, "mhc_boundary": 444, "mhc_norm": 444} |
| ababc2_b32_3_C | 0 | 32.934 | 32.938 | 3.569 | - |
| ababc2_b32_4_C | 0 | 33.049 | 33.067 | 3.569 | - |
| ababc2_b32_5_mhc-smla-gemm | 0 | 32.195 | 32.245 | 3.569 | {"gemm": 1464, "mhc_boundary": 444, "mhc_norm": 444} |
| ababc2_b32_6_A | 0 | 33.368 | 33.373 | 3.569 | - |
| ababc2_b40_1_A | 0 | 37.223 | 37.231 | 3.569 | - |
| ababc2_b40_2_mhc-smla-gemm | 0 | 36.076 | 36.111 | 3.569 | {"gemm": 1464, "mhc_boundary": 444, "mhc_norm": 444} |
| ababc2_b40_3_C | 0 | 36.96 | 36.963 | 3.569 | - |

| B/rank | arm | runs | step ms (mean of mirrored p50) | delta vs A |
|---|---|---|---|---|
| 8 | A | 1 | 21.150 | +0.00% |
| 8 | mhc-smla-gemm | 1 | 20.464 | -3.25% |
| 8 | C | 1 | 21.061 | -0.42% |
| 32 | A | 2 | 33.284 | +0.00% |
| 32 | mhc-smla-gemm | 2 | 32.221 | -3.19% |
| 32 | C | 2 | 32.991 | -0.88% |
| 40 | A | 1 | 37.223 | +0.00% |
| 40 | mhc-smla-gemm | 1 | 36.076 | -3.08% |
| 40 | C | 1 | 36.960 | -0.71% |
