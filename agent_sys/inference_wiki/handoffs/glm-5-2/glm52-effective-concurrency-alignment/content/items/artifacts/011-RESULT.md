89: **Effect of window length (1800 s vs 3600 s)**: each AgentX lane replays one session sequentially, and later turns have longer contexts; an 1800 s window only gets through the first half.
90: In the per-request records of the same 3600 s round (Cluster B 2P1D C176):
91: 
92: | Same round | tok/s/GPU | rps | tokens per request | intvty p90 |
93: |---|---|---|---|---|
94: | a5-pmtp first 1800 s / full 3600 s | 32,485 / 34,635 (−6.2%) | 4.58 / 4.27 | 113,441 / 129,857 | 45.9 / 46.1 |
95: | a4-spf2 first 1800 s / full 3600 s | 32,616 / 34,894 (−6.5%) | 4.62 / 4.31 | — | 44.8 / 45.6 |
96: 
97: So the 1800 s point's tok/s/GPU is about 6% lower, while p90 interactivity is essentially unchanged. The 26,462 of `ka9-pmtp-w0` is below PR 210's 27,453 for exactly this reason: its request rate
98: 2.867 req/s is actually 3.5% higher than PR 210's 2.769, while its tokens per request, 110,770 vs 118,953, are 6.9% fewer; converted to 3600 s with 6.6%, it is about 28,200.
