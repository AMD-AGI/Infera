| run | rc | step ms p50 | mean | accept | overlay hits (rank-0 pid sample) |
|---|---|---|---|---|---|
| ababr2_b8_1_A | 0 | 21.143 | 21.225 | 3.569 | - |
| ababr2_b8_2_mhc-smla-gemm | 0 | 20.099 | 20.103 | 3.569 | {"gemm": 1464, "mhc_boundary": 444, "mhc_norm": 444, "smla_n48": 228} |
| ababr2_b32_1_A | 0 | 33.315 | 33.345 | 3.569 | - |
| ababr2_b32_2_mhc-smla-gemm | 0 | 31.784 | 31.796 | 3.569 | {"gemm": 1464, "mhc_boundary": 444, "mhc_norm": 444} |
| ababr2_b32_3_mhc-smla-gemm | 0 | 31.81 | 31.848 | 3.569 | {"gemm": 1464, "mhc_boundary": 444, "mhc_norm": 444} |
| ababr2_b32_4_A | 137 | None | None | None | - |
| ababr2_b40_1_A | 0 | 37.074 | 37.097 | 3.569 | - |
| ababr2_b40_2_mhc-smla-gemm | 0 | 35.329 | 35.392 | 3.569 | {"gemm": 1464, "mhc_boundary": 444, "mhc_norm": 444} |

| B/rank | arm | runs | step ms (mean of mirrored p50) | delta vs A |
|---|---|---|---|---|
| 8 | A | 1 | 21.143 | +0.00% |
| 8 | mhc-smla-gemm | 1 | 20.099 | -4.94% |
| 32 | A | 1 | 33.315 | +0.00% |
| 32 | mhc-smla-gemm | 2 | 31.797 | -4.56% |
| 40 | A | 1 | 37.074 | +0.00% |
| 40 | mhc-smla-gemm | 1 | 35.329 | -4.71% |
