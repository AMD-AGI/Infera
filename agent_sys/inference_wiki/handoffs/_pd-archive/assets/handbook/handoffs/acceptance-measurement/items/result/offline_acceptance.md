# Offline real EAGLE acceptance, GLM-5.2, single TP4/DP4 server, bf16 draft, no simulation (2026-10-26)

Produced by items/code/acc_analyze.py. agentx = 40 AgentX-like synthetic requests (AIPerf-style Shakespeare filler, ignore_eos); real = 16 real coding requests. greedy = temperature 0; sampled = temperature 1.0, top_p 0.95. 8-way concurrency. accept len = completion tokens / verify steps (pooled). Single measurement per cell.

| K | set | mode | reqs | tokens | verify steps | accept len (tok/step) | hist mean (correct+1) | per-req p10/p50/p90 | implied const p | empirical step-wise accept P(d_i ok given d_{i-1} ok) |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | agentx | greedy | 40 | 24146 | 9270 | 2.605 | 2.606 | 2.16/2.72/2.99 | 0.718 | 0.76 0.68 0.65 |
| 3 | agentx | sampled | 40 | 24146 | 10423 | 2.317 | 2.317 | 1.96/2.53/2.76 | 0.641 | 0.69 0.57 0.59 |
| 3 | real | greedy | 16 | 16384 | 5053 | 3.242 | 3.244 | 3.02/3.25/3.51 | 0.861 | 0.88 0.84 0.83 |
| 3 | real | sampled | 16 | 16384 | 5245 | 3.124 | 3.123 | 2.82/3.15/3.63 | 0.837 | 0.86 0.81 0.80 |
| 5 | agentx | greedy | 40 | 24146 | 8604 | 2.806 | 2.810 | 2.28/2.91/3.27 | 0.678 | 0.73 0.63 0.63 0.66 0.67 |
| 5 | agentx | sampled | 40 | 24146 | 9055 | 2.667 | 2.668 | 2.24/2.89/3.24 | 0.654 | 0.73 0.60 0.57 0.59 0.63 |
| 5 | real | greedy | 16 | 16384 | 4180 | 3.920 | 3.925 | 3.37/4.11/4.41 | 0.826 | 0.86 0.81 0.80 0.79 0.80 |
| 5 | real | sampled | 16 | 16384 | 4298 | 3.812 | 3.817 | 3.56/3.79/4.36 | 0.814 | 0.85 0.80 0.79 0.78 0.76 |
