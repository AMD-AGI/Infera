3: ### 1. Raising concurrency: P and allocation waits worsen first, with no gain in system throughput
4: 
5: C80→C112: output throughput fell from 2568.35 to 2498.18 token/s, TTFT mean 10.65→30.01 s; P queueing 5.58→22.41 s, D allocation wait 34.09→793.20ms. P miss rose from 5.09% to 7.30%, and D requests blocked on the KV budget rose from 38 to 268. More concurrency brought more waiting and more new computation, and did not turn into a higher completion rate.
6: 
7: The ITL drop from 14.18 to 13.30ms cannot on its own be taken as a system speedup: requests already in decode being faster does not mean that requests waiting for prefill/KV are faster. The two runs also differ in closed-loop request composition and warm-up counts, so it cannot be inferred from this that the optimal concurrency is exactly 80; it can only be confirmed that, on this configuration at the time, raising it directly to 112 brought no gain.
