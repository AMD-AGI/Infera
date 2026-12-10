# MoE expert load per arm (moe_load.py; SGLang expert distribution recorder, mode stat)

| arm | run | dump | passes | routed tokens | imbalance max/mean (mean over layers) | worst layer | EP4 max-rank / mean (mean over layers) | worst layer |
|---|---|---|---|---|---|---|---|---|
| on | 1 | expert_distribution_recorder_1796872288.4410844.pt | 2000 | 239431680 | 33.201 | 47.381 | 1.3198 | 1.6931 |
| on | 1 | expert_distribution_recorder_1796872506.2181544.pt | 2000 | 212751360 | 35.455 | 50.425 | 1.3275 | 1.7804 |
| on | 1 | expert_distribution_recorder_1796872717.227661.pt | 2000 | 243256320 | 32.072 | 46.389 | 1.3116 | 1.6853 |
| on | 2 | expert_distribution_recorder_1796885156.5989475.pt | 2000 | 239155200 | 33.291 | 47.543 | 1.3190 | 1.6892 |
| on | 2 | expert_distribution_recorder_1796885367.374988.pt | 2000 | 222750720 | 36.192 | 52.126 | 1.3304 | 1.7638 |
| on | 2 | expert_distribution_recorder_1796885577.8493302.pt | 2000 | 252057600 | 34.391 | 49.184 | 1.3186 | 1.7170 |
| **on** | all | sum | | 1409402880 | 34.025 | 48.769 | 1.3194 | 1.7122 |
| ovl2 | 1 | expert_distribution_recorder_1796875476.583081.pt | 2000 | 258186240 | 37.642 | 52.813 | 1.4119 | 1.9661 |
| ovl2 | 1 | expert_distribution_recorder_1796875687.4151742.pt | 2000 | 245537280 | 40.357 | 56.841 | 1.4292 | 2.0245 |
| ovl2 | 1 | expert_distribution_recorder_1796875898.1212869.pt | 2000 | 252702720 | 38.707 | 53.434 | 1.4189 | 1.9858 |
| ovl2 | 2 | expert_distribution_recorder_1796888159.1809323.pt | 2000 | 231275520 | 37.817 | 54.889 | 1.3988 | 2.0480 |
| ovl2 | 2 | expert_distribution_recorder_1796888369.9641242.pt | 2000 | 244224000 | 41.377 | 57.191 | 1.4408 | 2.0910 |
| ovl2 | 2 | expert_distribution_recorder_1796888580.429843.pt | 2000 | 264084480 | 37.321 | 51.598 | 1.4139 | 1.9607 |
| **ovl2** | all | sum | | 1496010240 | 38.706 | 54.400 | 1.4166 | 2.0111 |
| ovl4 | 1 | expert_distribution_recorder_1796878603.6955826.pt | 2000 | 224248320 | 35.292 | 49.907 | 1.3226 | 1.7427 |
| ovl4 | 1 | expert_distribution_recorder_1796878814.3510675.pt | 2000 | 245237760 | 33.872 | 47.809 | 1.3258 | 1.6825 |
| ovl4 | 1 | expert_distribution_recorder_1796879024.786517.pt | 2000 | 256757760 | 32.529 | 46.045 | 1.3178 | 1.6674 |
| ovl4 | 2 | expert_distribution_recorder_1796891307.425188.pt | 2000 | 258232320 | 32.231 | 46.417 | 1.3137 | 1.6851 |
| ovl4 | 2 | expert_distribution_recorder_1796891517.9944112.pt | 2000 | 208650240 | 36.018 | 51.730 | 1.3235 | 1.7483 |
| ovl4 | 2 | expert_distribution_recorder_1796891728.481464.pt | 2000 | 258048000 | 35.322 | 49.670 | 1.3209 | 1.7024 |
| **ovl4** | all | sum | | 1451174400 | 34.096 | 48.468 | 1.3196 | 1.6918 |
| ovl3 | 1 | expert_distribution_recorder_1796881587.4498696.pt | 2000 | 241136640 | 34.008 | 48.482 | 1.3191 | 1.6628 |
| ovl3 | 1 | expert_distribution_recorder_1796881798.0172372.pt | 2000 | 226437120 | 35.926 | 51.465 | 1.3273 | 1.7369 |
| ovl3 | 1 | expert_distribution_recorder_1796882008.5467625.pt | 2000 | 254545920 | 32.720 | 47.351 | 1.3117 | 1.7128 |
| ovl3 | 2 | expert_distribution_recorder_1796894301.3021328.pt | 2000 | 233118720 | 33.922 | 47.676 | 1.3099 | 1.7010 |
| ovl3 | 2 | expert_distribution_recorder_1796894511.8197598.pt | 2000 | 223718400 | 35.666 | 51.702 | 1.3259 | 1.7465 |
| ovl3 | 2 | expert_distribution_recorder_1796894722.2785594.pt | 2000 | 254361600 | 33.663 | 47.485 | 1.3185 | 1.6792 |
| **ovl3** | all | sum | | 1433318400 | 34.238 | 48.935 | 1.3175 | 1.7002 |

## Routing distribution distance to arm on (per-layer L1 of normalized expert counts; 0 = identical, 2 = disjoint)

| arm | mean L1 over layers | max L1 (layer) |
|---|---|---|
| ovl2 | 0.8126 | 1.0714 (36) |
| ovl4 | 0.0773 | 0.1045 (38) |
| ovl3 | 0.0491 | 0.0778 (0) |
