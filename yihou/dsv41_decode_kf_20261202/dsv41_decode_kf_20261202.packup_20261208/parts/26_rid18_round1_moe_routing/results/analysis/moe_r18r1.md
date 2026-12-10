# MoE expert load per arm (moe_load.py; SGLang expert distribution recorder, mode stat)

| arm | run | dump | passes | routed tokens | imbalance max/mean (mean over layers) | worst layer | EP4 max-rank / mean (mean over layers) | worst layer |
|---|---|---|---|---|---|---|---|---|
| on | 1 | expert_distribution_recorder_1796872288.4410844.pt | 2000 | 239431680 | 33.201 | 47.381 | 1.3198 | 1.6931 |
| on | 1 | expert_distribution_recorder_1796872506.2181544.pt | 2000 | 212751360 | 35.455 | 50.425 | 1.3275 | 1.7804 |
| on | 1 | expert_distribution_recorder_1796872717.227661.pt | 2000 | 243256320 | 32.072 | 46.389 | 1.3116 | 1.6853 |
| **on** | all | sum | | 695439360 | 33.468 | 47.965 | 1.3184 | 1.7084 |
| ovl2 | 1 | expert_distribution_recorder_1796875476.583081.pt | 2000 | 258186240 | 37.642 | 52.813 | 1.4119 | 1.9661 |
| ovl2 | 1 | expert_distribution_recorder_1796875687.4151742.pt | 2000 | 245537280 | 40.357 | 56.841 | 1.4292 | 2.0245 |
| ovl2 | 1 | expert_distribution_recorder_1796875898.1212869.pt | 2000 | 252702720 | 38.707 | 53.434 | 1.4189 | 1.9858 |
| **ovl2** | all | sum | | 756426240 | 38.766 | 54.328 | 1.4169 | 1.9916 |
| ovl4 | 1 | expert_distribution_recorder_1796878603.6955826.pt | 2000 | 224248320 | 35.292 | 49.907 | 1.3226 | 1.7427 |
| ovl4 | 1 | expert_distribution_recorder_1796878814.3510675.pt | 2000 | 245237760 | 33.872 | 47.809 | 1.3258 | 1.6825 |
| ovl4 | 1 | expert_distribution_recorder_1796879024.786517.pt | 2000 | 256757760 | 32.529 | 46.045 | 1.3178 | 1.6674 |
| **ovl4** | all | sum | | 726243840 | 33.802 | 47.833 | 1.3214 | 1.6916 |
| ovl3 | 1 | expert_distribution_recorder_1796881587.4498696.pt | 2000 | 241136640 | 34.008 | 48.482 | 1.3191 | 1.6628 |
| ovl3 | 1 | expert_distribution_recorder_1796881798.0172372.pt | 2000 | 226437120 | 35.926 | 51.465 | 1.3273 | 1.7369 |
| ovl3 | 1 | expert_distribution_recorder_1796882008.5467625.pt | 2000 | 254545920 | 32.720 | 47.351 | 1.3117 | 1.7128 |
| **ovl3** | all | sum | | 722119680 | 34.122 | 49.019 | 1.3179 | 1.7037 |

## Routing distribution distance to arm on (per-layer L1 of normalized expert counts; 0 = identical, 2 = disjoint)

| arm | mean L1 over layers | max L1 (layer) |
|---|---|---|
| ovl2 | 0.8133 | 1.0825 (36) |
| ovl4 | 0.1081 | 0.1393 (38) |
| ovl3 | 0.0729 | 0.1039 (38) |
