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
