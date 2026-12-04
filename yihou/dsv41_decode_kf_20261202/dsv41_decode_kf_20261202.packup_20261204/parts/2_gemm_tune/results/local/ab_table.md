tool3 A/B, L=131072, OSL 256, no profiler; step ms p50 (iterations 4..end). A = shipped tiles, B = tuned W32X32 copy (read-only mount).

| B/rank | A pass1 | B pass1 | B pass2 | A pass2 | A mean | B mean | delta B vs A |
|---|---|---|---|---|---|---|---|
| 8 | 21.07 | 21.14 | 21.16 | 21.25 | 21.16 | 21.15 | -0.05% |
| 16 | 25.64 | 25.60 | 25.56 | 25.70 | 25.67 | 25.58 | -0.35% |
| 32 | 33.30 | 32.99 | 33.26 | 33.27 | 33.28 | 33.13 | -0.47% |
| 40 | 37.14 | 37.64 | 37.60 | 37.34 | 37.24 | 37.62 | +1.03% |
