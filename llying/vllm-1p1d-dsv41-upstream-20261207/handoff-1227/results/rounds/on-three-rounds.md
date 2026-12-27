| round | total tok/s/GPU | output tok/s/GPU | interactivity p50 / p90 | TTFT p50 / p90 | prefix hit | steady window tok/s/GPU | GSM8K / needles | measured requests, errors |
|---|---|---|---|---|---|---|---|---|
| cr-N25-020-n25-c1152-1225T2105 | **825,708** | 6,161 | 36.1 / 33.9 | 4.78 / 23.67 s | 0.981 | 890,837 | 0.965 / 96 of 96 | 94,643, 0 (369 in flight at the end) |
| cr-N26-010-n26-c1152-1226T0054 | **862,384** | 6,407 | 35.5 / 33.9 | 3.54 / 12.36 s | 0.981 | 911,645 | 0.980 / 96 of 96 | 98,730, 0 (328 in flight at the end) |
| cr-N27-010-n27-c1152-1226T0550 | **805,664** | 6,010 | 35.4 / 33.0 | 4.99 / 30.02 s | 0.981 | 852,567 | 0.965 / 96 of 96 | 92,380, 0 (441 in flight at the end) |

mean 831,252 of 3 (-2.0% vs u16 847,824); range 805,664-862,384 (7.0%); u16 rounds 839,043-856,251
