# D-step gap attribution, bs 21-40 (gap_attrib.py)

us per DSPARK iteration (VERIFY t0 to next VERIFY t0, per D rank), matched over common batch sizes. Kernel times are summed per iteration (overlap double counts; see busy). Arithmetic only, no conclusion.

- arm on: ['/c/on_1', '/c/on_2']; run ['/n/s16-gn18-2p1d4-stickyp2-mr1024-m085d084', '/n/s16-gn18b-2p1d4-stickyp2-mr1024-m085d084']
- arm ovl2: ['/c/ovl2_1', '/c/ovl2_2']; run ['/n/s16-k218-2p1d4-stickyp2-mr1024-m085d084', '/n/s16-k218b-2p1d4-stickyp2-mr1024-m085d084']
- arm ovl4: ['/c/ovl4_1', '/c/ovl4_2']; run ['/n/s16-k418-2p1d4-stickyp2-mr1024-m085d084', '/n/s16-k418b-2p1d4-stickyp2-mr1024-m085d084']
- arm ovl3: ['/c/ovl3_1', '/c/ovl3_2']; run ['/n/s16-k318-2p1d4-stickyp2-mr1024-m085d084', '/n/s16-k318b-2p1d4-stickyp2-mr1024-m085d084']
- common bs: [25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35] (unmatched=False); iterations kept per arm {'on': 936, 'ovl2': 936, 'ovl4': 936, 'ovl3': 936}; matched {'on': 843, 'ovl2': 933, 'ovl4': 887, 'ovl3': 805}; mean bs {'on': '31.9', 'ovl2': '30.1', 'ovl4': '30.8', 'ovl3': '30.9'}

## Ranks

| arm | run | pid | ranks | windows | window ms (first open to last close) | close | VERIFY bs min/med/max | iterations kept/all | wall us | kernel us | dispatches | unattributed | outside-iter | causality | missing sym |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 1 | 31101 | {'gpu_id': 0} | 3 | 431048 | steps | 25/30.0/34 | 117/117 | 36265.0 | 35453.4 | 232123 | 0 | 5664 | 0 | 0 |
| on | 1 | 31102 | {'gpu_id': 1} | 3 | 431006 | steps | 27/30.0/34 | 117/117 | 35725.1 | 35502.3 | 232167 | 0 | 5664 | 0 | 0 |
| on | 1 | 31103 | {'gpu_id': 2} | 3 | 431007 | steps | 28/31.0/36 | 117/117 | 35723.9 | 35491.7 | 231939 | 0 | 5664 | 0 | 0 |
| on | 1 | 31104 | {'gpu_id': 3} | 3 | 431005 | steps | 28/31.0/33 | 117/117 | 35644.2 | 35521.6 | 231767 | 0 | 5664 | 0 | 0 |
| on | 2 | 31101 | {'gpu_id': 0} | 3 | 423260 | steps | 27/33.0/37 | 117/117 | 37342.9 | 36359.4 | 232537 | 0 | 5667 | 0 | 0 |
| on | 2 | 31102 | {'gpu_id': 1} | 3 | 423296 | steps | 30/34.0/40 | 117/117 | 36730.1 | 36361.7 | 231811 | 0 | 5667 | 0 | 0 |
| on | 2 | 31103 | {'gpu_id': 2} | 3 | 423251 | steps | 29/34.0/36 | 117/117 | 36410.5 | 36349.2 | 231991 | 0 | 5667 | 0 | 0 |
| on | 2 | 31104 | {'gpu_id': 3} | 3 | 423225 | steps | 28/33.5/36 | 117/117 | 36951.7 | 36289.6 | 232245 | 0 | 5664 | 0 | 0 |
| ovl2 | 1 | 30595 | {'gpu_id': 0} | 3 | 423663 | steps | 27/29.0/33 | 117/117 | 33659.8 | 33188.7 | 238170 | 0 | 5784 | 0 | 0 |
| ovl2 | 1 | 30596 | {'gpu_id': 1} | 3 | 423662 | steps | 26/30.0/35 | 117/117 | 33366.4 | 33198.7 | 238219 | 0 | 5772 | 0 | 0 |
| ovl2 | 1 | 30597 | {'gpu_id': 2} | 3 | 423452 | steps | 27/32.0/35 | 117/117 | 33921.2 | 33142.2 | 237827 | 0 | 5784 | 0 | 0 |
| ovl2 | 1 | 30598 | {'gpu_id': 3} | 3 | 423456 | steps | 23/29.0/32 | 117/117 | 33871.2 | 33182.2 | 238374 | 0 | 5784 | 0 | 0 |
| ovl2 | 2 | 30595 | {'gpu_id': 0} | 3 | 422992 | steps | 27/31.0/34 | 117/117 | 33313.4 | 32612.8 | 237517 | 0 | 5796 | 0 | 0 |
| ovl2 | 2 | 30596 | {'gpu_id': 1} | 3 | 423030 | steps | 25/28.0/32 | 117/117 | 33154.0 | 32567.4 | 237885 | 0 | 5796 | 0 | 0 |
| ovl2 | 2 | 30597 | {'gpu_id': 2} | 3 | 423017 | steps | 28/31.0/33 | 117/117 | 33203.9 | 32607.2 | 237598 | 0 | 5766 | 0 | 0 |
| ovl2 | 2 | 30598 | {'gpu_id': 3} | 3 | 423046 | steps | 26/29.0/32 | 117/117 | 32642.8 | 32599.8 | 238211 | 0 | 5790 | 0 | 0 |
| ovl4 | 1 | 30595 | {'gpu_id': 0} | 3 | 423588 | steps | 27/31.0/35 | 117/117 | 35389.5 | 34993.4 | 238385 | 0 | 5796 | 0 | 0 |
| ovl4 | 1 | 30596 | {'gpu_id': 1} | 3 | 423479 | steps | 24/30.0/33 | 117/117 | 35711.3 | 35199.8 | 239229 | 0 | 5784 | 0 | 0 |
| ovl4 | 1 | 30597 | {'gpu_id': 2} | 3 | 423430 | steps | 27/29.0/36 | 117/117 | 35391.0 | 35079.7 | 238336 | 0 | 5796 | 0 | 0 |
| ovl4 | 1 | 30598 | {'gpu_id': 3} | 3 | 423464 | steps | 26/30.0/36 | 117/117 | 35139.3 | 35086.8 | 238344 | 0 | 5796 | 0 | 0 |
| ovl4 | 2 | 30595 | {'gpu_id': 0} | 3 | 422869 | steps | 25/34.0/36 | 117/117 | 36718.1 | 35644.9 | 238366 | 0 | 5790 | 0 | 0 |
| ovl4 | 2 | 30596 | {'gpu_id': 1} | 3 | 422672 | steps | 26/31.0/36 | 117/117 | 36017.6 | 35648.7 | 238690 | 0 | 5790 | 0 | 0 |
| ovl4 | 2 | 30597 | {'gpu_id': 2} | 3 | 422862 | steps | 25/32.0/36 | 117/117 | 36111.1 | 35628.1 | 238592 | 0 | 5790 | 0 | 0 |
| ovl4 | 2 | 30598 | {'gpu_id': 3} | 3 | 422710 | steps | 25/33.0/36 | 117/117 | 35710.6 | 35643.2 | 238550 | 0 | 5802 | 0 | 0 |
| ovl3 | 1 | 30595 | {'gpu_id': 0} | 3 | 423036 | steps | 28/30.0/35 | 117/117 | 36576.2 | 35603.6 | 238505 | 0 | 5802 | 0 | 0 |
| ovl3 | 1 | 30596 | {'gpu_id': 1} | 3 | 423030 | steps | 27/31.0/37 | 117/117 | 35948.9 | 35586.9 | 238072 | 0 | 5802 | 0 | 0 |
| ovl3 | 1 | 30597 | {'gpu_id': 2} | 3 | 422847 | steps | 26/32.0/38 | 117/117 | 35585.7 | 35450.3 | 238290 | 0 | 5805 | 0 | 0 |
| ovl3 | 1 | 30598 | {'gpu_id': 3} | 3 | 422847 | steps | 26/31.0/36 | 117/117 | 35598.6 | 35433.1 | 238543 | 0 | 5805 | 0 | 0 |
| ovl3 | 2 | 30595 | {'gpu_id': 0} | 3 | 423038 | steps | 27/30.0/38 | 117/117 | 34983.6 | 34842.4 | 238008 | 0 | 5796 | 0 | 0 |
| ovl3 | 2 | 30596 | {'gpu_id': 1} | 3 | 423047 | steps | 23/28.0/36 | 117/117 | 35843.3 | 34889.4 | 238361 | 0 | 5796 | 0 | 0 |
| ovl3 | 2 | 30597 | {'gpu_id': 2} | 3 | 423122 | steps | 24/29.5/36 | 117/117 | 35594.7 | 34858.3 | 238216 | 0 | 5796 | 0 | 0 |
| ovl3 | 2 | 30598 | {'gpu_id': 3} | 3 | 423047 | steps | 27/30.0/38 | 117/117 | 35546.0 | 34857.7 | 238198 | 0 | 5784 | 0 | 0 |

## D log KPI (bin step ms = running * accept / gen_tput per D-log line; windows = calib window_wall.txt +-5 s)

Arm row = mean over its runs of the per-run statistic. ref = part-20 bin median (no profiler); KPI_SHIFT = |median excl. window - ref| > 0.3 ms (possible CALIB=1 overhead).

| arm | run | lines in bin | median ms | mean ms | lines excl. windows | median ms excl. | mean ms excl. | ref ms | median excl. - ref | flag | D-log running in window by DP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 1 | 2260 | 35.39 | 35.56 | 2094 | 35.44 | 35.61 | | | | {'0': [28, 28, 28, 31, 31, 31, 32, 30, 30, 29, 30, 29, 30, 29, 29, 29, 25, 30, 29, 27, 28, 30, 28, 26, 28, 28, 27, 31, 33, 33, 33, 33, 31, 28, 32, 32, 34, 36, 30, 36, 38, 37], '1': [33, 31, 30, 29, 29, 32, 30, 28, 26, 34, 30, 31, 29, 27, 29, 29, 27, 28, 26, 25, 26, 29, 28, 30, 29, 33, 29, 34, 33, 33, 34, 31, 30, 28, 27, 32, 35, 33, 36, 36, 39], '2': [27, 34, 33, 29, 29, 31, 30, 31, 29, 34, 30, 34, 27, 28, 27, 29, 30, 28, 27, 26, 31, 28, 28, 29, 29, 33, 31, 34, 30, 33, 35, 32, 24, 29, 33, 31, 34, 35, 36, 35, 39], '3': [27, 30, 31, 32, 33, 32, 33, 31, 30, 31, 32, 30, 31, 28, 28, 28, 28, 30, 27, 27, 28, 27, 30, 23, 26, 30, 28, 32, 33, 30, 37, 32, 31, 29, 29, 32, 31, 34, 33, 34, 37, 39]} |
| on | 2 | 2317 | 35.08 | 34.97 | 2136 | 35.15 | 35.01 | | | | {'0': [30, 31, 31, 32, 31, 33, 27, 21, 26, 28, 33, 29, 28, 25, 31, 27, 27, 29, 23, 29, 28, 30, 29, 32, 27, 30, 31, 32, 30, 23, 27, 33, 32, 33, 35, 32, 36, 39, 35, 34, 39, 35, 34, 27, 31, 28], '1': [29, 27, 32, 34, 34, 34, 28, 29, 28, 29, 33, 36, 32, 31, 25, 24, 28, 28, 29, 32, 33, 31, 29, 32, 28, 29, 30, 33, 28, 27, 28, 38, 34, 35, 35, 38, 36, 37, 37, 38, 41, 37, 36, 36, 31, 32], '2': [28, 29, 32, 33, 35, 34, 33, 31, 30, 27, 31, 34, 32, 30, 33, 28, 28, 28, 26, 29, 30, 29, 27, 29, 32, 28, 30, 31, 29, 26, 27, 30, 36, 35, 34, 36, 35, 38, 35, 36, 42, 35, 30, 34, 31, 34], '3': [29, 28, 33, 34, 36, 32, 27, 28, 28, 29, 29, 34, 33, 26, 28, 29, 27, 29, 31, 31, 29, 29, 30, 29, 25, 28, 26, 24, 30, 29, 29, 27, 31, 35, 36, 34, 30, 34, 34, 34, 36, 31, 32, 26, 28]} |
| **on** | mean | 4577 | 35.24 | 35.26 | 4230 | 35.29 | 35.31 | 30.11 | +5.18 | KPI_SHIFT | see runs |
| ovl2 | 1 | 2521 | 31.55 | 31.99 | 2331 | 31.57 | 31.87 | | | | {'0': [30, 31, 31, 30, 28, 31, 33, 31, 28, 30, 32, 27, 30, 29, 29, 26, 27, 23, 26, 28, 30, 29, 32, 29, 32, 29, 29, 30, 29, 30, 27, 28, 25, 28, 25, 25, 27, 28, 30, 29, 31, 28, 27, 32, 31, 37, 42, 36], '1': [32, 30, 24, 28, 30, 33, 33, 32, 32, 32, 28, 29, 30, 33, 31, 26, 25, 25, 25, 28, 29, 29, 32, 31, 32, 29, 28, 30, 31, 31, 30, 32, 30, 35, 30, 25, 28, 33, 29, 26, 26, 30, 32, 30, 32, 27, 37, 38], '2': [32, 31, 31, 25, 33, 34, 34, 33, 29, 32, 30, 28, 29, 28, 28, 25, 27, 23, 26, 26, 29, 32, 33, 32, 27, 31, 28, 31, 32, 29, 26, 21, 30, 29, 28, 28, 29, 27, 33, 32, 27, 28, 30, 30, 34, 35, 40], '3': [29, 28, 26, 26, 23, 27, 31, 26, 32, 32, 29, 23, 25, 31, 33, 29, 25, 24, 25, 28, 28, 30, 31, 29, 30, 31, 29, 29, 31, 30, 30, 30, 31, 26, 26, 23, 25, 30, 32, 28, 27, 29, 27, 31, 32, 27, 39, 38]} |
| ovl2 | 2 | 2563 | 31.44 | 31.84 | 2360 | 31.45 | 31.86 | | | | {'0': [31, 32, 29, 29, 30, 32, 30, 29, 28, 26, 27, 31, 30, 29, 28, 32, 32, 28, 26, 30, 30, 30, 31, 32, 30, 30, 27, 30, 30, 29, 30, 30, 30, 30, 31, 26, 32, 35, 30, 29, 32, 32, 31, 34, 35, 35, 32, 32, 32, 32, 28], '1': [29, 29, 33, 29, 28, 28, 30, 27, 27, 27, 28, 25, 26, 28, 28, 28, 26, 29, 31, 29, 30, 31, 29, 29, 30, 29, 29, 30, 29, 29, 28, 30, 26, 31, 35, 35, 29, 27, 30, 31, 33, 34, 32, 33, 33, 27, 32, 31, 33], '2': [31, 28, 31, 29, 32, 30, 30, 32, 30, 24, 26, 25, 29, 29, 29, 31, 30, 29, 27, 30, 25, 31, 29, 29, 29, 30, 29, 33, 29, 31, 30, 29, 28, 30, 28, 31, 34, 32, 31, 29, 30, 29, 29, 27, 36, 33, 31, 31, 30, 31, 31], '3': [28, 27, 26, 28, 31, 28, 30, 29, 25, 27, 26, 28, 29, 26, 28, 28, 33, 26, 28, 28, 30, 31, 31, 30, 29, 28, 32, 29, 29, 31, 29, 28, 27, 26, 27, 21, 27, 34, 32, 29, 26, 31, 30, 31, 30, 31, 32, 29, 31, 29, 30, 32]} |
| **ovl2** | mean | 5084 | 31.50 | 31.92 | 4691 | 31.51 | 31.86 | - | - |  | see runs |
| ovl4 | 1 | 2394 | 34.46 | 34.53 | 2210 | 34.50 | 34.54 | | | | {'0': [31, 31, 30, 26, 28, 30, 30, 30, 29, 30, 24, 31, 33, 36, 30, 29, 28, 30, 27, 30, 34, 30, 33, 28, 31, 32, 34, 30, 31, 30, 30, 27, 29, 31, 33, 34, 34, 35, 38, 33, 26, 31, 34, 33, 36, 34], '1': [33, 29, 29, 29, 25, 29, 25, 25, 28, 28, 23, 28, 27, 30, 30, 31, 29, 28, 28, 30, 30, 30, 32, 28, 27, 30, 32, 30, 32, 26, 26, 31, 32, 33, 34, 32, 33, 35, 35, 32, 32, 34, 36, 33, 33, 30], '2': [33, 29, 31, 28, 26, 29, 28, 26, 30, 29, 29, 31, 27, 29, 33, 27, 31, 30, 28, 28, 30, 30, 32, 30, 28, 34, 32, 31, 32, 31, 29, 28, 27, 32, 35, 35, 34, 34, 32, 33, 35, 29, 32, 28, 36, 35], '3': [36, 28, 31, 26, 28, 31, 28, 28, 28, 32, 31, 27, 26, 33, 32, 30, 28, 29, 29, 28, 32, 32, 33, 32, 30, 32, 32, 31, 32, 30, 30, 27, 28, 34, 33, 36, 34, 34, 33, 35, 35, 33, 34, 37, 37, 35]} |
| ovl4 | 2 | 2379 | 33.94 | 34.09 | 2195 | 33.92 | 34.08 | | | | {'0': [34, 32, 31, 30, 32, 35, 31, 35, 33, 34, 34, 32, 32, 30, 29, 30, 31, 31, 29, 29, 24, 28, 28, 25, 26, 27, 29, 28, 29, 29, 29, 33, 33, 32, 26, 34, 36, 35, 34, 35, 35, 37, 37, 32, 35, 30], '1': [31, 33, 29, 28, 34, 35, 28, 34, 34, 38, 33, 34, 33, 34, 33, 31, 30, 27, 26, 28, 24, 27, 25, 26, 24, 25, 26, 25, 26, 31, 32, 34, 33, 31, 29, 34, 33, 34, 35, 35, 33, 37, 37, 34, 30, 29], '2': [31, 31, 32, 27, 31, 36, 33, 35, 32, 35, 32, 33, 29, 31, 31, 30, 32, 30, 27, 28, 26, 28, 27, 26, 27, 27, 28, 29, 29, 31, 29, 32, 31, 30, 32, 33, 36, 32, 33, 34, 38, 38, 34, 31, 30, 29], '3': [33, 33, 29, 32, 33, 33, 34, 34, 32, 37, 33, 34, 34, 33, 32, 32, 29, 29, 28, 26, 27, 27, 29, 25, 26, 25, 30, 32, 30, 26, 31, 34, 30, 29, 29, 34, 34, 36, 36, 34, 33, 35, 34, 31, 29, 31]} |
| **ovl4** | mean | 4773 | 34.20 | 34.31 | 4405 | 34.21 | 34.31 | 30.14 | +4.07 | KPI_SHIFT | see runs |
| ovl3 | 1 | 2369 | 34.33 | 34.36 | 2186 | 34.35 | 34.37 | | | | {'0': [31, 32, 30, 35, 30, 32, 32, 28, 30, 32, 27, 34, 35, 31, 28, 28, 29, 29, 26, 28, 29, 30, 30, 30, 29, 30, 32, 31, 27, 28, 27, 32, 28, 30, 31, 31, 33, 35, 35, 36, 33, 34, 34, 34, 33, 30], '1': [26, 33, 33, 32, 34, 26, 34, 25, 29, 26, 31, 31, 30, 28, 29, 27, 27, 26, 29, 29, 31, 28, 31, 30, 31, 27, 29, 28, 29, 29, 29, 31, 32, 34, 31, 34, 32, 37, 37, 36, 32, 38, 31, 32, 31], '2': [29, 34, 36, 34, 32, 28, 35, 30, 27, 29, 30, 34, 34, 33, 26, 22, 29, 28, 29, 26, 31, 28, 30, 29, 29, 30, 29, 30, 28, 28, 30, 31, 29, 34, 30, 38, 35, 37, 37, 35, 33, 36, 35, 37, 34, 33], '3': [32, 33, 33, 33, 30, 29, 30, 32, 31, 33, 33, 37, 33, 32, 29, 25, 28, 29, 27, 29, 29, 29, 28, 24, 31, 26, 30, 30, 27, 26, 23, 33, 33, 31, 34, 33, 36, 37, 37, 36, 37, 33, 37, 36, 36, 34]} |
| ovl3 | 2 | 2301 | 34.59 | 34.67 | 2117 | 34.63 | 34.71 | | | | {'0': [26, 28, 30, 30, 27, 30, 29, 30, 27, 30, 32, 30, 35, 36, 34, 29, 31, 30, 32, 30, 29, 28, 28, 26, 27, 27, 31, 30, 29, 31, 31, 37, 29, 33, 37, 37, 29, 34, 38, 32, 34, 31, 32, 29, 29, 33], '1': [30, 33, 23, 29, 29, 28, 31, 32, 28, 31, 29, 26, 35, 34, 33, 30, 31, 30, 28, 28, 26, 31, 27, 28, 26, 29, 29, 33, 30, 30, 30, 35, 37, 33, 35, 31, 36, 34, 34, 32, 35, 28, 29, 26, 27, 34], '2': [28, 27, 30, 28, 26, 31, 34, 30, 33, 27, 31, 28, 31, 34, 32, 30, 31, 32, 31, 29, 31, 32, 30, 31, 31, 30, 31, 33, 30, 30, 29, 35, 36, 35, 37, 36, 34, 33, 34, 36, 34, 33, 33, 28, 31, 31], '3': [31, 28, 31, 26, 29, 29, 32, 34, 30, 28, 28, 32, 33, 32, 33, 30, 32, 31, 29, 31, 28, 31, 28, 26, 27, 29, 26, 31, 28, 29, 28, 32, 34, 35, 37, 36, 35, 33, 31, 37, 33, 32, 25, 29, 28, 30]} |
| **ovl3** | mean | 4670 | 34.46 | 34.52 | 4303 | 34.49 | 34.54 | - | - |  | see runs |

KPI_SHIFT: on +5.18 ms vs part-20 30.11, ovl4 +4.07 ms vs part-20 30.14

## Components (us/iteration, matched)

| component | on | ovl2 | ovl4 | ovl3 | on-ovl2 | on-ovl4 | on-ovl3 | ovl2-ovl4 | ovl4-ovl3 | share of KPI gap on-ovl2 | share of KPI gap on-ovl4 | share of KPI gap on-ovl3 | share of KPI gap ovl2-ovl4 | share of KPI gap ovl4-ovl3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moe | 10116.2 | 8283.3 | 10047.8 | 10068.7 | +1832.9 | +68.4 | +47.5 | -1764.5 | -20.9 | 48% | 6% | 6% | 65% | 7% |
| smla | 2760.6 | 1735.3 | 1755.7 | 1841.1 | +1025.3 | +1004.9 | +919.4 | -20.4 | -85.4 | 27% | 93% | 115% | 1% | 30% |
| gemm | 6578.4 | 7027.5 | 6971.4 | 6947.2 | -449.2 | -393.1 | -368.8 | +56.1 | +24.3 | -12% | -36% | -46% | -2% | -9% |
| indexer | 751.6 | 1157.9 | 1172.4 | 1204.9 | -406.3 | -420.8 | -453.3 | -14.5 | -32.5 | -11% | -39% | -57% | 1% | 12% |
| other | 230.3 | 25.7 | 26.5 | 25.7 | +204.6 | +203.8 | +204.6 | -0.8 | +0.8 | 5% | 19% | 26% | 0% | -0% |
| collective | 6661.4 | 6777.0 | 6926.0 | 6601.3 | -115.6 | -264.6 | +60.1 | -149.0 | +324.7 | -3% | -24% | 7% | 6% | -115% |
| router_topk | 310.0 | 213.2 | 216.5 | 212.6 | +96.8 | +93.5 | +97.5 | -3.3 | +4.0 | 3% | 9% | 12% | 0% | -1% |
| elementwise | 4528.1 | 4591.9 | 4748.8 | 4693.3 | -63.8 | -220.8 | -165.3 | -156.9 | +55.5 | -2% | -20% | -21% | 6% | -20% |
| engram | 123.2 | 83.5 | 124.1 | 119.2 | +39.6 | -0.9 | +4.0 | -40.5 | +4.9 | 1% | -0% | 1% | 1% | -2% |
| mhc | 1561.9 | 1601.0 | 1621.0 | 1598.8 | -39.1 | -59.1 | -36.9 | -20.0 | +22.2 | -1% | -5% | -5% | 1% | -8% |
| sampling | 217.4 | 196.3 | 198.8 | 194.8 | +21.2 | +18.6 | +22.7 | -2.6 | +4.1 | 1% | 2% | 3% | 0% | -1% |
| kv_write | 280.9 | 299.5 | 298.7 | 297.1 | -18.5 | -17.7 | -16.1 | +0.8 | +1.6 | -0% | -2% | -2% | -0% | -1% |
| copy | 533.7 | 543.7 | 551.1 | 543.7 | -10.1 | -17.5 | -10.1 | -7.4 | +7.4 | -0% | -2% | -1% | 0% | -3% |
| act_silu | 215.4 | 223.0 | 224.4 | 223.1 | -7.7 | -9.0 | -7.7 | -1.4 | +1.3 | -0% | -1% | -1% | 0% | -0% |
| act_quant | 329.3 | 336.2 | 338.5 | 332.5 | -6.9 | -9.2 | -3.2 | -2.3 | +6.0 | -0% | -1% | -0% | 0% | -2% |
| recorder | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | 0% | 0% | 0% | -0% | -0% |
| **kernel sum** | 35198.4 | 33095.0 | 35221.9 | 34904.1 | +2103.4 | -23.5 | +294.3 | -2126.8 | +317.8 |  |  |  |  |  |
| mhc + act_quant (merged view) | 1891.2 | 1937.2 | 1959.5 | 1931.3 | -45.9 | -68.3 | -40.1 | -22.3 | +28.2 |  |  |  |  |  |

## Statistics: component diff with SE and 95% CI (us/iteration)

Unit = (run, rank, window). diff = matched mean difference (as above); SE = sqrt(SE_A^2 + SE_B^2) over unit means of kept iterations (not bs-matched); CI = diff +- t(Welch df) * SE. 'unit diff' = difference of the unit means (unmatched), for comparison.

### on-ovl2 (units 24 / 24)

| quantity | diff | SE | 95% CI | unit diff |
|---|---|---|---|---|
| wall | +2042.5 | 455.7 | [+1131.2, +2953.9] | 2957.6 |
| ksum | +2103.4 | 421.2 | [+1260.9, +2945.9] | 3028.7 |
| moe | +1832.9 | 109.1 | [+1614.7, +2051.2] | 2041.6 |
| smla | +1025.3 | 28.1 | [+967.7, +1082.9] | 1084.2 |
| gemm | -449.2 | 64.4 | [-579.4, -319.0] | -317.4 |
| indexer | -406.3 | 36.0 | [-479.1, -333.4] | -354.2 |
| other | +204.6 | 5.9 | [+192.5, +216.7] | 217.3 |
| collective | -115.6 | 177.6 | [-470.8, +239.7] | 266.1 |
| router_topk | +96.8 | 1.1 | [+94.6, +99.1] | 97.9 |
| elementwise | -63.8 | 20.9 | [-105.6, -22.0] | -38.4 |
| engram | +39.6 | 3.1 | [+33.3, +45.9] | 44.8 |
| mhc | -39.1 | 16.5 | [-72.5, -5.6] | -6.4 |
| sampling | +21.2 | 3.7 | [+13.6, +28.7] | 29.5 |
| kv_write | -18.5 | 1.5 | [-21.6, -15.5] | -16.7 |
| copy | -10.1 | 3.2 | [-16.5, -3.7] | -10.5 |
| act_silu | -7.7 | 0.9 | [-9.5, -5.9] | -7.5 |
| act_quant | -6.9 | 3.0 | [-12.8, -0.9] | -1.6 |
| recorder | +0.0 | 0.0 | [+0.0, +0.0] | 0.0 |

### on-ovl4 (units 24 / 24)

| quantity | diff | SE | 95% CI | unit diff |
|---|---|---|---|---|
| wall | +198.7 | 536.0 | [-873.3, +1270.6] | 575.6 |
| ksum | -23.5 | 500.8 | [-1025.1, +978.2] | 550.5 |
| moe | +68.4 | 128.5 | [-188.7, +325.4] | 174.6 |
| smla | +1004.9 | 28.8 | [+946.0, +1063.7] | 1051.0 |
| gemm | -393.1 | 92.5 | [-578.0, -208.2] | -283.1 |
| indexer | -420.8 | 44.4 | [-511.4, -330.2] | -429.0 |
| other | +203.8 | 5.9 | [+191.7, +215.9] | 216.3 |
| collective | -264.6 | 203.5 | [-671.6, +142.4] | -10.7 |
| router_topk | +93.5 | 1.1 | [+91.3, +95.7] | 95.1 |
| elementwise | -220.8 | 18.5 | [-257.8, -183.7] | -211.0 |
| engram | -0.9 | 3.8 | [-8.5, +6.8] | 2.3 |
| mhc | -59.1 | 18.9 | [-96.9, -21.3] | -33.5 |
| sampling | +18.6 | 4.6 | [+9.4, +27.8] | 24.5 |
| kv_write | -17.7 | 1.6 | [-21.0, -14.5] | -14.7 |
| copy | -17.5 | 3.3 | [-24.1, -10.8] | -16.4 |
| act_silu | -9.0 | 1.2 | [-11.5, -6.6] | -8.8 |
| act_quant | -9.2 | 3.1 | [-15.5, -2.9] | -5.9 |
| recorder | +0.0 | 0.0 | [+0.0, +0.0] | 0.0 |

### on-ovl3 (units 24 / 24)

| quantity | diff | SE | 95% CI | unit diff |
|---|---|---|---|---|
| wall | +146.6 | 521.7 | [-896.8, +1189.9] | 639.5 |
| ksum | +294.3 | 490.3 | [-686.3, +1275.0] | 725.9 |
| moe | +47.5 | 127.0 | [-206.5, +301.4] | 117.0 |
| smla | +919.4 | 29.6 | [+859.7, +979.1] | 965.3 |
| gemm | -368.8 | 82.6 | [-534.0, -203.6] | -276.8 |
| indexer | -453.3 | 39.8 | [-533.8, -372.9] | -423.9 |
| other | +204.6 | 5.9 | [+192.5, +216.7] | 216.9 |
| collective | +60.1 | 195.4 | [-330.7, +450.9] | 202.8 |
| router_topk | +97.5 | 1.0 | [+95.4, +99.5] | 98.7 |
| elementwise | -165.3 | 17.7 | [-200.7, -129.8] | -156.4 |
| engram | +4.0 | 3.7 | [-3.4, +11.4] | 5.7 |
| mhc | -36.9 | 17.9 | [-72.7, -1.1] | -17.8 |
| sampling | +22.7 | 4.4 | [+13.9, +31.4] | 27.3 |
| kv_write | -16.1 | 1.5 | [-19.2, -13.1] | -14.0 |
| copy | -10.1 | 3.1 | [-16.2, -4.0] | -10.7 |
| act_silu | -7.7 | 0.9 | [-9.4, -6.0] | -7.5 |
| act_quant | -3.2 | 3.1 | [-9.3, +3.0] | -0.8 |
| recorder | +0.0 | 0.0 | [+0.0, +0.0] | 0.0 |

### ovl2-ovl4 (units 24 / 24)

| quantity | diff | SE | 95% CI | unit diff |
|---|---|---|---|---|
| wall | -1843.9 | 470.8 | [-2785.5, -902.2] | -2381.9 |
| ksum | -2126.8 | 436.1 | [-2999.1, -1254.6] | -2478.2 |
| moe | -1764.5 | 120.4 | [-2005.2, -1523.8] | -1867.0 |
| smla | -20.4 | 12.7 | [-45.8, +4.9] | -33.2 |
| gemm | +56.1 | 78.2 | [-102.0, +214.2] | 34.3 |
| indexer | -14.5 | 52.3 | [-119.2, +90.2] | -74.8 |
| other | -0.8 | 0.4 | [-1.7, +0.1] | -1.0 |
| collective | -149.0 | 191.4 | [-531.8, +233.8] | -276.8 |
| router_topk | -3.3 | 0.9 | [-5.1, -1.5] | -2.7 |
| elementwise | -156.9 | 19.0 | [-194.9, -119.0] | -172.7 |
| engram | -40.5 | 3.4 | [-47.4, -33.6] | -42.5 |
| mhc | -20.0 | 15.3 | [-50.6, +10.6] | -27.1 |
| sampling | -2.6 | 3.9 | [-10.4, +5.3] | -5.0 |
| kv_write | +0.8 | 0.9 | [-1.1, +2.6] | 2.0 |
| copy | -7.4 | 3.2 | [-13.9, -1.0] | -6.0 |
| act_silu | -1.4 | 1.2 | [-3.8, +1.0] | -1.3 |
| act_quant | -2.3 | 3.0 | [-8.4, +3.8] | -4.3 |
| recorder | +0.0 | 0.0 | [+0.0, +0.0] | 0.0 |

### ovl4-ovl3 (units 24 / 24)

| quantity | diff | SE | 95% CI | unit diff |
|---|---|---|---|---|
| wall | -52.1 | 535.0 | [-1122.0, +1017.8] | 63.9 |
| ksum | +317.8 | 503.2 | [-688.5, +1324.1] | 175.4 |
| moe | -20.9 | 136.7 | [-294.4, +252.6] | -57.6 |
| smla | -85.4 | 15.6 | [-116.6, -54.3] | -85.7 |
| gemm | +24.3 | 93.8 | [-163.3, +211.8] | 6.4 |
| indexer | -32.5 | 55.0 | [-142.5, +77.5] | 5.2 |
| other | +0.8 | 0.5 | [-0.1, +1.7] | 0.6 |
| collective | +324.7 | 208.0 | [-91.4, +740.8] | 213.5 |
| router_topk | +4.0 | 0.8 | [+2.4, +5.5] | 3.6 |
| elementwise | +55.5 | 15.4 | [+24.7, +86.3] | 54.6 |
| engram | +4.9 | 3.9 | [-3.0, +12.8] | 3.5 |
| mhc | +22.2 | 16.8 | [-11.3, +55.7] | 15.7 |
| sampling | +4.1 | 4.5 | [-4.9, +13.1] | 2.8 |
| kv_write | +1.6 | 1.0 | [-0.3, +3.5] | 0.8 |
| copy | +7.4 | 3.1 | [+1.2, +13.6] | 5.7 |
| act_silu | +1.3 | 1.1 | [-1.0, +3.6] | 1.3 |
| act_quant | +6.0 | 3.1 | [-0.3, +12.3] | 5.1 |
| recorder | +0.0 | 0.0 | [+0.0, +0.0] | 0.0 |


## Gap lines per pair (us/iteration)

| line | on-ovl2 | on-ovl4 | on-ovl3 | ovl2-ovl4 | ovl4-ovl3 |
|---|---|---|---|---|---|
| KPI gap (D log bin median, window excluded) | 3785.8 | 1084.2 | 801.6 | -2701.6 | -282.6 |
| KPI gap as mean (D log bin mean, window excluded) | 3446.4 | 998.4 | 773.3 | -2448.0 | -225.1 |
| KPI gap incl. window | 3740.1 | 1035.3 | 776.3 | -2704.8 | -259.0 |
| reference gap (part-20 bin medians) | - | -30.0 | - | - | - |
| window wall gap (iteration wall) | 2042.5 | 198.7 | 146.6 | -1843.9 | -52.1 |
| kernel-sum gap (= sum of component diffs) | 2103.4 | -23.5 | 294.3 | -2126.8 | 317.8 |
| busy gap (kernel interval union) | 2085.1 | -36.0 | 279.5 | -2121.1 | 315.5 |
| host residual = wall gap - kernel-sum gap | -60.8 | 222.1 | -147.8 | 283.0 | -369.9 |
| bin/noise residual = KPI gap - wall gap | 1743.3 | 885.5 | 655.1 | -857.8 | -230.4 |
| named components (all but other) | 1898.8 | -227.2 | 89.7 | -2126.0 | 317.0 |
| named components without collective | 2014.4 | 37.3 | 29.6 | -1977.0 | -7.7 |
| sum of |component diff| | 4337.5 | 2801.8 | 2417.1 | 2240.6 | 595.6 |
| noise floor: sum |diff| of kernels in noise families present in all arms | 50.8 | 20.9 | 16.9 | 50.5 | 16.4 |
| smla share (smla diff / KPI gap, or wall gap if no KPI) | 0.27 | 0.93 | 1.15 | 0.01 | 0.30 |
| smla share of wall gap | 0.50 | 5.06 | 6.27 | 0.01 | 1.64 |
| smla share of kernel-sum gap | 0.49 | -42.82 | 3.12 | 0.01 | -0.27 |
| attributed = named / gap (target >= 0.90) | 0.50 | -0.21 | 0.11 | 0.79 | -1.12 |
| attributed without collective | 0.53 | 0.03 | 0.04 | 0.73 | 0.03 |
| attributed incl. host residual | 0.49 | -0.00 | -0.07 | 0.68 | 0.19 |
| overlap (kernel sum - busy) per arm | on 28.4, ovl2 10.1 | on 28.4, ovl4 15.8 | on 28.4, ovl3 13.5 | ovl2 10.1, ovl4 15.8 | ovl4 15.8, ovl3 13.5 |
| share base | kpi_gap | kpi_gap | kpi_gap | kpi_gap | kpi_gap |

## Phase (us/iteration)

| phase | on | ovl2 | ovl4 | ovl3 | on-ovl2 | on-ovl4 | on-ovl3 | ovl2-ovl4 | ovl4-ovl3 |
|---|---|---|---|---|---|---|---|---|---|
| VERIFY | 32408.2 | 30178.6 | 32243.0 | 31974.8 | +2229.6 | +165.2 | +433.4 | -2064.4 | +268.2 |
| DRAFT | 2405.2 | 2482.1 | 2530.5 | 2498.7 | -77.0 | -125.3 | -93.5 | -48.4 | +31.8 |
| OUTSIDE | 385.1 | 434.3 | 448.4 | 430.6 | -49.3 | -63.3 | -45.6 | -14.0 | +17.7 |
| wall | 35629.8 | 33587.2 | 35431.1 | 35483.2 | +2042.5 | +198.7 | +146.6 | -1843.9 | -52.1 |
| busy | 35170.0 | 33084.9 | 35206.0 | 34890.5 | +2085.1 | -36.0 | +279.5 | -2121.1 | +315.5 |
| span | 36908.2 | 34909.0 | 37004.0 | 36826.6 | +1999.1 | -95.8 | +81.6 | -2094.9 | +177.4 |
| n_draft | 1.00 | 1.00 | 1.00 | 1.00 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| bs | 30.37 | 30.37 | 30.37 | 30.37 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |

## Families (us/iteration)

| family | component | on | ovl2 | ovl4 | ovl3 | on-ovl2 | on-ovl4 | on-ovl3 | ovl2-ovl4 | ovl4-ovl3 |
|---|---|---|---|---|---|---|---|---|---|---|
| moe_experts | moe | 10116.2 | 8283.3 | 10047.8 | 10068.7 | +1832.9 | +68.4 | +47.5 | -1764.5 | -20.9 |
| collective | collective | 6661.4 | 6777.0 | 6926.0 | 6601.3 | -115.6 | -264.6 | +60.1 | -149.0 | +324.7 |
| wo_a_batched | gemm | 5292.1 | 1829.8 | 1842.7 | 1846.6 | +3462.3 | +3449.4 | +3445.5 | -12.9 | -3.9 |
| elementwise_misc | elementwise | 4528.1 | 4591.9 | 4748.8 | 4693.3 | -63.8 | -220.8 | -165.3 | -156.9 | +55.5 |
| gemm_fp8_dense | gemm | 0.0 | 3928.6 | 3840.2 | 3826.1 | -3928.6 | -3840.2 | -3826.1 | +88.4 | +14.1 |
| sparse_attention | smla | 2760.6 | 1735.3 | 1755.7 | 1841.1 | +1025.3 | +1004.9 | +919.4 | -20.4 | -85.4 |
| mhc_norm | mhc | 1561.9 | 1601.0 | 1621.0 | 1598.8 | -39.1 | -59.1 | -36.9 | -20.0 | +22.2 |
| gemm_bf16_hipblaslt | gemm | 1286.3 | 1269.2 | 1288.6 | 1274.5 | +17.1 | -2.3 | +11.7 | -19.4 | +14.0 |
| indexer_logits_q | indexer | 505.3 | 851.3 | 873.9 | 893.6 | -346.1 | -368.7 | -388.4 | -22.6 | -19.7 |
| copy | copy | 533.7 | 543.7 | 551.1 | 543.7 | -10.1 | -17.5 | -10.1 | -7.4 | +7.4 |
| act_quant | act_quant | 329.3 | 336.2 | 338.5 | 332.5 | -6.9 | -9.2 | -3.2 | -2.3 | +6.0 |
| indexer_topk_select | indexer | 246.4 | 306.6 | 298.5 | 311.3 | -60.2 | -52.1 | -65.0 | +8.1 | -12.8 |
| moe_router_topk | router_topk | 310.0 | 213.2 | 216.5 | 212.6 | +96.8 | +93.5 | +97.5 | -3.3 | +4.0 |
| kv_write_rope_compress | kv_write | 280.9 | 299.5 | 298.7 | 297.1 | -18.5 | -17.7 | -16.1 | +0.8 | +1.6 |
| other | other | 230.3 | 25.7 | 26.5 | 25.7 | +204.6 | +203.8 | +204.6 | -0.8 | +0.8 |
| act_silu | act_silu | 215.4 | 223.0 | 224.4 | 223.1 | -7.7 | -9.0 | -7.7 | -1.4 | +1.3 |
| sampling_accept_draft_head | sampling | 217.4 | 196.3 | 198.8 | 194.8 | +21.2 | +18.6 | +22.7 | -2.6 | +4.1 |
| engram | engram | 123.2 | 83.5 | 124.1 | 119.2 | +39.6 | -0.9 | +4.0 | -40.5 | +4.9 |

## Kernels per component (us/iteration and calls/iteration; '-' = absent in that arm)

### moe

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` | moe_experts | 5913.2 (40.0) | 4704.5 (40.0) | 5879.8 (40.0) | 5890.8 (40.0) |
| `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7` | moe_experts | 3087.3 (40.0) | 2503.1 (40.0) | 3051.4 (40.0) | 3066.8 (40.0) |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProblemMpIifhLi16ELb1ELb0` | moe_experts | 414.8 (43.0) | 407.4 (43.0) | 413.2 (43.0) | 411.5 (43.0) |
| `_ZN5aiter22opus_moe_sorting_entryINS_32MoeSortingMultiPhaseKernel_P0_v2INS_19MoeSortingProblemMpIifhLi4ELb1ELb` | moe_experts | 217.3 (43.0) | 213.9 (43.0) | 218.1 (43.0) | 215.2 (43.0) |
| `_ZN5aiter21mxfp4_moe_sort_kernelILi256ELi32ELi24ELi32EEEvPhS1_PKiS3_iiiii` | moe_experts | 204.4 (41.2) | 204.9 (41.1) | 208.1 (41.5) | 205.0 (41.1) |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33` | moe_experts | 165.7 (3.0) | 146.4 (3.0) | 167.5 (3.0) | 166.1 (3.0) |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | moe_experts | 80.7 (3.0) | 70.6 (3.0) | 80.6 (3.0) | 80.1 (3.0) |
| `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi16EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii` | moe_experts | 19.7 (3.0) | 19.2 (3.0) | 18.8 (3.0) | 19.6 (3.0) |
| `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi32EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii` | moe_experts | 12.9 (1.8) | 13.2 (1.9) | 10.4 (1.5) | 13.6 (1.9) |

### smla

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_sparse_mla_BLOCK_M_64_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | - | 1584.3 (38.0) | 1602.6 (38.0) | 1690.4 (38.0) |
| `_sparse_mla_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | 1577.8 (25.6) | 66.9 (3.1) | 52.1 (2.5) | 67.5 (3.2) |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | 1171.7 (17.2) | 44.8 (1.9) | 61.7 (2.5) | 44.0 (1.8) |
| `_init_compressed_attn_metadata_kernel` | sparse_attention | - | 39.3 (1.0) | 39.3 (1.0) | 39.2 (1.0) |
| `_sparse_mla` | sparse_attention | 11.1 (0.3) | - | - | - |

### gemm

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_batched_gemm_bf16_fp8_grid_kernel` | wo_a_batched | 1842.0 (43.0) | 1829.8 (43.0) | 1842.7 (43.0) | 1846.6 (43.0) |
| `_gemm_afp8wfp8_ragged_ring_kernel` | gemm_fp8_dense | - | 1055.4 (69.7) | 1229.7 (80.3) | 1055.2 (69.4) |
| `_gemm_afp8wfp8_ring_kernel` | gemm_fp8_dense | - | 676.7 (67.8) | 903.3 (75.8) | 909.5 (78.8) |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCA` | gemm_fp8_dense | - | 723.4 (23.1) | 213.7 (6.8) | 394.4 (12.6) |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_S` | gemm_fp8_dense | - | 432.0 (14.8) | 591.1 (20.2) | 430.0 (14.7) |
| `bmm_a8w8_mxscale_t64x64x256_w4x2_nb4_sk1_b1_s32_32x32_xcd` | wo_a_batched | 581.3 (25.2) | - | - | - |
| `bmm_a8w8_mxscale_t64x64x256_w1x4_nb5_sk1_b1_s32_32x32_bd2_xcd` | wo_a_batched | 570.8 (49.2) | - | - | - |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCA` | gemm_fp8_dense | - | 468.3 (24.6) | 321.7 (17.0) | 464.5 (24.5) |
| `bmm_a8w8_mxscale_t96x128x128_w1x4_nb4_sk2_b1_s32_32x32_bd2_xcd` | wo_a_batched | 425.8 (16.0) | - | - | - |
| `hgemm_bf16_t64x96x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0` | gemm_bf16_hipblaslt | 350.0 (27.7) | 219.3 (16.9) | 420.4 (33.2) | 344.2 (27.4) |
| (67 more) | | 2808.5 | 1622.7 | 1448.8 | 1502.9 |

### indexer

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `pa_mqa_logits_fp4_rowgroup_kernel_0` | indexer_logits_q | 443.8 (8.0) | 789.6 (8.0) | 811.7 (8.0) | 831.7 (8.0) |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | - | 207.6 (3.0) | 201.5 (3.0) | 213.6 (3.0) |
| `_ZN6sglang16topk_main_kernelILb0ELi2ELNS_8TopKModeE2EEEvNS_15TopKPagedParamsE` | indexer_topk_select | 198.0 (3.0) | - | - | - |
| `_ZN6sglang21topk_short2tab_mode_116topk_main_kernelILb0ELi1ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | - | 44.7 (4.0) | 44.2 (4.0) | 44.0 (4.0) |
| `_index_q_rope_pack_kernel` | indexer_logits_q | 41.0 (8.0) | 40.5 (8.0) | 40.8 (8.0) | 40.8 (8.0) |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE0EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | - | 26.1 (1.0) | 24.8 (1.0) | 25.7 (1.0) |
| `_map_compact_selection_kernel` | indexer_topk_select | 26.0 (5.0) | - | - | - |
| `_ZN6sglang26flash_index_k_split_kernelILb0ELl128ELl64ELj64ELj2ELb0ElEEvNS_17IndexKSplitParamsE` | indexer_logits_q | 15.3 (3.0) | 15.9 (3.0) | 16.0 (3.0) | 15.8 (3.0) |
| `_ZN6sglang11topk_mode_116topk_cand_kernelILi1EEEvNS0_15TopKPagedParamsENS0_13CandMapParamsE` | indexer_topk_select | - | 11.3 (1.0) | 11.1 (1.0) | 11.2 (1.0) |
| `_gather_candidate_blocks_kernel` | indexer_topk_select | 11.2 (1.0) | 11.2 (1.0) | 11.2 (1.0) | 11.1 (1.0) |
| (3 more) | | 16.3 | 11.0 | 11.0 | 11.0 |

### other

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `radix_topk_one_block_decode_mixed_k512_b1024_w64_v0_s0` | other | 68.6 (5.0) | - | - | - |
| `_boundary_kernel` | other | 39.5 (5.0) | - | - | - |
| `radix_topk_one_block_decode_mixed_k2048_b1024_w64_v0_s0` | other | 28.4 (1.0) | - | - | - |
| `flydsl_mxpsh_32x64x512_F8_F8_B16_w2_x4_sk1_slrr_wb32x32` | other | 20.2 (1.2) | - | - | - |
| `_block_meta_kernel` | other | 14.1 (1.0) | - | - | - |
| `flydsl_mxpsh_96x256x256_F8_F8_B16_w0_x4_sk6_slrr_wb32x32` | other | 13.1 (0.4) | - | - | - |
| `flydsl_mxpsh_96x128x256_F8_F8_B16_w2_x4_sk6_slrr_wb32x32` | other | 11.3 (0.4) | - | - | - |
| `flydsl_mxpsh_skreduce_sk6_B16` | other | 5.8 (1.0) | - | - | - |
| `flydsl_mxpsh_128x128x256_F8_F8_B16_w0_x4_sk6_slrr_wb32x32` | other | 5.7 (0.2) | - | - | - |
| `_ZN12_GLOBAL__N_116swa_store_kernelILb0EEEvNS_6ParamsE` | other | 5.1 (1.0) | - | - | - |
| (15 more) | | 18.4 | 25.7 | 26.5 | 25.7 |

### collective

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | collective | 4306.1 (48.0) | 4355.1 (48.0) | 4370.5 (48.0) | 4244.9 (48.0) |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | collective | 2355.3 (43.0) | 2421.9 (43.0) | 2555.5 (43.0) | 2356.5 (43.0) |

### router_topk

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li384ELb1ELi0EEEvPKT_PKT0_PfPimiifii` | moe_router_topk | 295.4 (40.0) | - | - | - |
| `_ZN5aiter28topk_gating_kernel_opt_vwaveI12hip_bfloat16S1_Li384ELi1ELb1ELi0ELb0EEEvPKT_PKT0_PfPimiifiiPKi` | moe_router_topk | - | 198.5 (40.0) | 201.7 (40.0) | 197.8 (40.0) |
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li128ELb1ELi0EEEvPKT_PKT0_PfPimiifii` | moe_router_topk | 14.7 (3.0) | 14.7 (3.0) | 14.9 (3.0) | 14.8 (3.0) |

### elementwise

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_ZN2at6native34_scatter_gather_elementwise_kernelILi256ELi4EZNS0_36_cuda_scatter_gather_internal_kernelILb1Eil` | elementwise_misc | 1295.5 (40.0) | 1199.7 (40.0) | 1291.0 (40.0) | 1292.6 (40.0) |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_21compare_scalar_kernelIiEEvRNS_18TensorIteratorBaseENS0` | elementwise_misc | 382.7 (80.2) | 385.3 (81.2) | 389.0 (81.2) | 384.3 (81.2) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GLOBAL__N_114CompareFu` | elementwise_misc | 337.6 (43.0) | 265.7 (43.0) | 283.0 (43.0) | 271.6 (43.0) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23direct_copy_kernel_c` | elementwise_misc | 270.4 (43.1) | 281.2 (48.1) | 286.3 (48.1) | 283.6 (48.1) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23direct_copy_kernel_c` | elementwise_misc | 243.3 (41.9) | 251.9 (45.9) | 259.1 (46.1) | 253.0 (45.8) |
| `apply_rotary_emb_flat_kernel` | elementwise_misc | 232.3 (43.7) | 243.7 (46.0) | 245.3 (46.0) | 243.0 (46.0) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZZNS0_12_GLOBAL__N_11` | elementwise_misc | 238.7 (43.0) | 232.0 (43.0) | 235.1 (43.0) | 232.5 (43.0) |
| `_ZN2at6native29vectorized_elementwise_kernelILi8ENS0_15CUDAFunctor_addIN3c108BFloat16EEESt5arrayIPcLm3EEEEviT0` | elementwise_misc | 229.4 (43.0) | 228.4 (43.0) | 231.6 (43.0) | 229.3 (43.0) |
| `_ZN2at6native29vectorized_elementwise_kernelILi16EZNS0_23bitwise_not_kernel_cudaERNS_18TensorIteratorBaseEEUlb` | elementwise_misc | 205.2 (40.0) | 203.7 (40.0) | 209.0 (40.0) | 204.7 (40.0) |
| `_ZN12_GLOBAL__N_141elementwise_kernel_with_index_grid_strideIiZZZN2at6native15arange_cuda_outERKN3c106ScalarES` | elementwise_misc | 208.1 (43.0) | 206.6 (43.0) | 207.1 (43.0) | 207.5 (43.0) |
| (53 more) | | 884.8 | 1093.7 | 1112.4 | 1091.4 |

### engram

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_engram_gather_kernel` | engram | 94.4 (2.0) | 54.8 (2.0) | 94.7 (2.0) | 90.5 (2.0) |
| `_engram_gate_kernel` | engram | 16.3 (2.0) | 16.2 (2.0) | 16.7 (2.0) | 16.1 (2.0) |
| `_engram_hash_kernel` | engram | 7.5 (1.0) | 7.5 (1.0) | 7.6 (1.0) | 7.6 (1.0) |
| `_engram_commit_history_kernel` | engram | 5.0 (1.0) | 5.0 (1.0) | 5.0 (1.0) | 5.0 (1.0) |

### mhc

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_hc_boundary_partial_kernel_gl_persist` | mhc_norm | 346.3 (44.4) | 380.7 (46.6) | 294.0 (36.7) | 377.4 (46.8) |
| `_hc_boundary_partial_kernel_gl_persist2` | mhc_norm | 275.6 (29.6) | 252.4 (27.4) | 348.7 (37.3) | 251.9 (27.2) |
| `_k2_kernel_kw` | mhc_norm | 254.8 (51.2) | 141.8 (27.4) | 194.7 (37.3) | 141.1 (27.2) |
| `_k2_kernel` | mhc_norm | 113.1 (22.8) | 219.5 (42.8) | 65.4 (12.6) | 119.5 (23.4) |
| `_rmsnorm_fake_quant_fp8_kernel` | mhc_norm | 200.9 (40.0) | 206.8 (40.0) | 209.1 (40.0) | 206.9 (40.0) |
| `_k2_kernel_kw2` | mhc_norm | - | 20.1 (3.8) | 124.5 (24.1) | 120.9 (23.4) |
| `_hc_mix_stats_partial_kernel` | mhc_norm | 89.7 (6.0) | 88.9 (6.0) | 91.1 (6.0) | 89.1 (6.0) |
| `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii` | mhc_norm | 78.2 (12.0) | 69.0 (12.0) | 70.2 (12.0) | 69.7 (12.0) |
| `_rmsnorm_sinkhorn_kernel` | mhc_norm | 49.1 (6.0) | 39.6 (6.0) | 39.8 (6.0) | 39.5 (6.0) |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS4_S4_S4_dbiiiiiiibb` | mhc_norm | 47.7 (9.0) | 48.1 (9.0) | 48.3 (9.0) | 48.1 (9.0) |
| (5 more) | | 106.5 | 134.2 | 135.3 | 134.5 |

### sampling

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_markov_sample_partial_kernel` | sampling_accept_draft_head | 115.5 (5.0) | 115.5 (5.0) | 117.1 (5.0) | 114.1 (5.0) |
| `softcap_inplace_logits_kernel` | sampling_accept_draft_head | 26.3 (1.0) | 25.9 (1.0) | 26.2 (1.0) | 25.6 (1.0) |
| `_markov_sample_finish_kernel` | sampling_accept_draft_head | 24.0 (5.0) | 24.1 (5.0) | 24.5 (5.0) | 24.2 (5.0) |
| `_verify_meta_kernel` | sampling_accept_draft_head | 20.6 (1.0) | - | - | - |
| `_medium_argmax_partial_kernel` | sampling_accept_draft_head | 15.4 (1.0) | 15.6 (1.0) | 15.6 (1.0) | 15.6 (1.0) |
| `_build_out_tokens_kernel` | sampling_accept_draft_head | 5.4 (1.0) | 5.1 (1.0) | 5.3 (1.0) | 5.2 (1.0) |
| `_medium_argmax_final_kernel` | sampling_accept_draft_head | 5.3 (1.0) | 5.2 (1.0) | 5.2 (1.0) | 5.2 (1.0) |
| `_finalize_accept_lens_kernel` | sampling_accept_draft_head | 4.9 (1.0) | 4.9 (1.0) | 4.9 (1.0) | 4.9 (1.0) |

### kv_write

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0ELb0ELb1EEE` | kv_write_rope_compress | 244.9 (40.0) | 243.5 (40.0) | 242.3 (40.0) | 241.0 (40.0) |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0ELb0ELb0EEE` | kv_write_rope_compress | 15.0 (3.0) | 29.6 (6.0) | 29.9 (6.0) | 29.7 (6.0) |
| `_ZN6sglang22flash_c2_decode_kernelILNS_6C2ModeE1ELl512ELl64ELi7EliLNS_11deepseek_v48KVLayoutE0ELb0EEEvNS_21Com` | kv_write_rope_compress | 15.8 (3.0) | 15.9 (3.0) | 16.0 (3.0) | 16.0 (3.0) |
| `_ZN6sglang22flash_c1_decode_kernelILl512ELl64ELi8EliLNS_11deepseek_v48KVLayoutE0ELb0EEEvNS_21Compress1DecodePa` | kv_write_rope_compress | 5.2 (1.0) | 5.3 (1.0) | 5.3 (1.0) | 5.3 (1.0) |
| `_low_ratio_compression_metadata_kernel` | kv_write_rope_compress | - | 5.2 (1.0) | 5.1 (1.0) | 5.1 (1.0) |

### copy

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `__amd_rocclr_copyBuffer` | copy | 533.7 (106.7) | 543.7 (109.6) | 551.1 (110.0) | 543.7 (109.4) |

### act_silu

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_silu_and_mul_clamp_kernel` | act_silu | 215.4 (43.0) | 223.0 (43.0) | 224.4 (43.0) | 223.1 (43.0) |

### act_quant

| kernel | family | on us (calls) | ovl2 us (calls) | ovl4 us (calls) | ovl3 us (calls) |
|---|---|---|---|---|---|
| `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi32ELb0ELi64ELb1ELb0ELi0ELb0ELb0ELb0ELb0ELb0EE` | act_quant | 230.2 (41.2) | 233.4 (41.1) | 236.2 (41.5) | 230.5 (41.1) |
| `_mxfp8_quant_kernel` | act_quant | 99.1 (19.0) | 102.8 (19.0) | 102.3 (19.0) | 102.0 (19.0) |

