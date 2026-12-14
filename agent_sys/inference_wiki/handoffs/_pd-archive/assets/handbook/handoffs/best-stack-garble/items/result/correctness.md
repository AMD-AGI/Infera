# Correctness results (teammate, real acceptance; second-hand)

probe = correct / garbled / hit-max-tokens; long context = needle / long-prefix GSM8K.

| config | smoke | probe | long context |
|---|---|---|---|
| llr35 unpatched | 5/6 | 200: 0.945 / 10 / 10 | 16k x128: 13/64 / 1/64; 100k x32: 2/16 / 1/16 |
| round 1 ref (HiCache off) | cold prefix garbled | 200: 0.945 / 7 / 10 | 16k x32: 2/16 / 1/16 |
| round 1 no-car | cold prefix garbled | 200: 0.960 / 1 / 6 | 3/16 / 0/16 |
| round 1 no-ppcomm | 6/6 | 200: 0.975 / 0 / 3 | 2/16 / 3/16 |
| round 2 clean-k3 | 6/6 | 200: 0.985 / 0 | 16/16 / 15/16 |
| round 2 no-async | 6/6 | 200: 0.975 / 3 / 3 | 16/16 / 15/16 |
| clean-k3 + async | - | 200: 0.990 / 0 | 2/16 / 2/16 |
| clean-k3 + overlap | 5/6 | 200: 0.970 / 0 | 2/16 / 1/16 |
| clean-k3 + overlap + v1 | 5/6 | 200: 0.960 / 1 | 3/16 / 0/16 |
| clean-k3 + overlap + v2 | 5/6 | 200: 0.965 / 0 | 1/16 / 0/16 |
| clean-k3 + overlap + v3 | 6/6 | 200: 0.980 / 0 | 13.9k: 16/16 / 15/16; 26k: 8/8 / 8/8 |
| clean-k5 + async + v3 | - | 200: 0.980 / 0 | 13.9k: 16/16 / 15/16; 26k: 8/8 / 8/8 |
| full llr35 + v3 | 6/6 | 1319: 0.972 / 0, bad-start 0 | 16k x128: 64/64 / 63/64; 100k x32: 16/16 / 16/16 |
| v3, prefill pool capped 300k tokens/stage (gate control) | - | 200: 0.965, 4 garbled, 6 bad-start | long context clean |
