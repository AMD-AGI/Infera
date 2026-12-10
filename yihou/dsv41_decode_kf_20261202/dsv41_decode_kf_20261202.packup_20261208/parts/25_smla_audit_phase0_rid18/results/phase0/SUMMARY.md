# dsv4_sparse_decode MX_QK check

lanes rc: idx2_inv_rope 0; idx4_inv_rope 0; idx2_plain 0; idx4_plain 0;  

## mxqk_idx2_inv_rope.jsonl  device AMD Instinct MI355X host crsuse2-m2m-v3-155 image lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| schema | n_tokens | case | MX on SQNR dB (min over trials) | on passed | MX off SQNR dB | off passed | on vs off SQNR |
|---|---|---|---|---|---|---|---|
| inv_rope eps128 | 180 | base | 5.09 | 0/3 | 51.36 | 3/3 | 5.09 |
| inv_rope eps128 | 192 | base | 5.07 | 0/3 | 51.38 | 3/3 | 5.07 |
| inv_rope eps128 | 240 | base | 5.09 | 0/3 | 51.38 | 3/3 | 5.09 |
| inv_rope eps128 small | 180 | base | 36.7 | 3/3 | 51.37 | 3/3 | 36.64 |
| inv_rope eps128 small | 192 | base | 36.68 | 3/3 | 51.38 | 3/3 | 36.63 |
| inv_rope eps128 small | 240 | base | 36.65 | 3/3 | 51.37 | 3/3 | 36.59 |
| inv_rope eps256 | 180 | base | 5.08 | 0/3 | 51.37 | 3/3 | 5.08 |
| inv_rope eps256 | 192 | base | 5.02 | 0/3 | 51.37 | 3/3 | 5.02 |
| inv_rope eps256 | 240 | base | 5.06 | 0/3 | 51.38 | 3/3 | 5.06 |
| inv_rope eps64 | 180 | base | 5.08 | 0/3 | 51.37 | 3/3 | 5.08 |
| inv_rope eps64 | 192 | base | 5.03 | 0/3 | 51.4 | 3/3 | 5.03 |
| inv_rope eps64 | 240 | base | 5.11 | 0/3 | 51.38 | 3/3 | 5.11 |

| schema | n_tokens | MX on us (median) | MX off us (median) | off / on time (>1: F1 slower) | trials |
|---|---|---|---|---|---|
| inv_rope eps128 | 180 | 54.11 | 54.57 | 1.035 | 3 |
| inv_rope eps128 | 192 | 54.22 | 55.02 | 1.015 | 3 |
| inv_rope eps128 | 240 | 58.76 | 58.82 | 1.005 | 3 |

## mxqk_idx2_plain.jsonl  device AMD Instinct MI355X host crsuse2-m2m-v3-155 image lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| schema | n_tokens | case | MX on SQNR dB (min over trials) | on passed | MX off SQNR dB | off passed | on vs off SQNR |
|---|---|---|---|---|---|---|---|
| plain eps128 | 180 | base | 4.6 | 0/3 | 53.05 | 3/3 | 4.6 |
| plain eps128 | 192 | base | 4.6 | 0/3 | 53.06 | 3/3 | 4.6 |
| plain eps128 | 240 | base | 4.6 | 0/3 | 53.05 | 3/3 | 4.6 |
| plain eps128 small | 180 | base | 36.05 | 3/3 | 53.05 | 3/3 | 36.02 |
| plain eps128 small | 192 | base | 36.05 | 3/3 | 53.06 | 3/3 | 36.02 |
| plain eps128 small | 240 | base | 36.06 | 3/3 | 53.05 | 3/3 | 36.04 |
| plain eps256 | 180 | base | 4.59 | 0/3 | 53.05 | 3/3 | 4.59 |
| plain eps256 | 192 | base | 4.6 | 0/3 | 53.04 | 3/3 | 4.6 |
| plain eps256 | 240 | base | 4.61 | 0/3 | 53.06 | 3/3 | 4.61 |
| plain eps64 | 180 | base | 4.61 | 0/3 | 53.07 | 3/3 | 4.61 |
| plain eps64 | 192 | base | 4.64 | 0/3 | 53.08 | 3/3 | 4.64 |
| plain eps64 | 240 | base | 4.61 | 0/3 | 53.08 | 3/3 | 4.61 |

| schema | n_tokens | MX on us (median) | MX off us (median) | off / on time (>1: F1 slower) | trials |
|---|---|---|---|---|---|
| plain eps128 | 180 | 49.22 | 49.74 | 1.044 | 3 |
| plain eps128 | 192 | 49.60 | 50.36 | 1.013 | 3 |
| plain eps128 | 240 | 52.32 | 52.90 | 1.012 | 3 |

## mxqk_idx4_inv_rope.jsonl  device AMD Instinct MI355X host crsuse2-m2m-v3-155 image lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| schema | n_tokens | case | MX on SQNR dB (min over trials) | on passed | MX off SQNR dB | off passed | on vs off SQNR |
|---|---|---|---|---|---|---|---|
| inv_rope eps128 | 180 | base | 36.65 | 3/3 | 51.36 | 3/3 | 36.59 |
| inv_rope eps128 | 192 | base | 36.65 | 3/3 | 51.38 | 3/3 | 36.59 |
| inv_rope eps128 | 240 | base | 36.66 | 3/3 | 51.38 | 3/3 | 36.61 |
| inv_rope eps128 small | 180 | base | 36.7 | 3/3 | 51.37 | 3/3 | 36.64 |
| inv_rope eps128 small | 192 | base | 36.68 | 3/3 | 51.38 | 3/3 | 36.63 |
| inv_rope eps128 small | 240 | base | 36.65 | 3/3 | 51.37 | 3/3 | 36.59 |
| inv_rope eps256 | 180 | base | 36.67 | 3/3 | 51.37 | 3/3 | 36.61 |
| inv_rope eps256 | 192 | base | 36.6 | 3/3 | 51.37 | 3/3 | 36.55 |
| inv_rope eps256 | 240 | base | 36.65 | 3/3 | 51.38 | 3/3 | 36.6 |
| inv_rope eps64 | 180 | base | 36.67 | 3/3 | 51.37 | 3/3 | 36.61 |
| inv_rope eps64 | 192 | base | 36.65 | 3/3 | 51.4 | 3/3 | 36.6 |
| inv_rope eps64 | 240 | base | 36.69 | 3/3 | 51.38 | 3/3 | 36.63 |

| schema | n_tokens | MX on us (median) | MX off us (median) | off / on time (>1: F1 slower) | trials |
|---|---|---|---|---|---|
| inv_rope eps128 | 180 | 52.71 | 54.89 | 1.075 | 3 |
| inv_rope eps128 | 192 | 53.23 | 54.87 | 1.033 | 3 |
| inv_rope eps128 | 240 | 56.36 | 58.84 | 1.040 | 3 |

## mxqk_idx4_plain.jsonl  device AMD Instinct MI355X host crsuse2-m2m-v3-155 image lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| schema | n_tokens | case | MX on SQNR dB (min over trials) | on passed | MX off SQNR dB | off passed | on vs off SQNR |
|---|---|---|---|---|---|---|---|
| plain eps128 | 180 | base | 36.04 | 3/3 | 53.05 | 3/3 | 36.01 |
| plain eps128 | 192 | base | 36.03 | 3/3 | 53.06 | 3/3 | 36.0 |
| plain eps128 | 240 | base | 36.05 | 3/3 | 53.05 | 3/3 | 36.02 |
| plain eps128 small | 180 | base | 36.05 | 3/3 | 53.05 | 3/3 | 36.02 |
| plain eps128 small | 192 | base | 36.05 | 3/3 | 53.06 | 3/3 | 36.02 |
| plain eps128 small | 240 | base | 36.06 | 3/3 | 53.05 | 3/3 | 36.04 |
| plain eps256 | 180 | base | 36.04 | 3/3 | 53.05 | 3/3 | 36.01 |
| plain eps256 | 192 | base | 36.03 | 3/3 | 53.04 | 3/3 | 36.0 |
| plain eps256 | 240 | base | 36.05 | 3/3 | 53.06 | 3/3 | 36.02 |
| plain eps64 | 180 | base | 36.03 | 3/3 | 53.07 | 3/3 | 36.0 |
| plain eps64 | 192 | base | 36.09 | 3/3 | 53.08 | 3/3 | 36.06 |
| plain eps64 | 240 | base | 36.08 | 3/3 | 53.08 | 3/3 | 36.05 |

| schema | n_tokens | MX on us (median) | MX off us (median) | off / on time (>1: F1 slower) | trials |
|---|---|---|---|---|---|
| plain eps128 | 180 | 47.90 | 49.93 | 1.075 | 3 |
| plain eps128 | 192 | 48.20 | 50.12 | 1.041 | 3 |
| plain eps128 | 240 | 50.28 | 52.73 | 1.047 | 3 |

## validate_mx_on

report missing (/out/validate_mx_on/report.md)

## validate_mx_off

report missing (/out/validate_mx_off/report.md)

