# D-step gap attribution, bs 21-40 (max-over-DP graph bs key; gap_attrib.py)

us per DSPARK iteration (VERIFY t0 to next VERIFY t0, per D rank), matched over common batch sizes. Kernel times are summed per iteration (overlap double counts; see busy). Arithmetic only, no conclusion.

- arm on: ['/var/tmp/yihou/r18_analysis/s16-gn18-2p1d4-stickyp2-mr1024-m085d084/calib']; run ['/var/tmp/yihou/r18_analysis/s16-gn18-2p1d4-stickyp2-mr1024-m085d084']
- arm ovl4: ['/var/tmp/yihou/r18_analysis/s16-k418-2p1d4-stickyp2-mr1024-m085d084/calib']; run ['/var/tmp/yihou/r18_analysis/s16-k418-2p1d4-stickyp2-mr1024-m085d084']
- arm ovl3: ['/var/tmp/yihou/r18_analysis/s16-k318-2p1d4-stickyp2-mr1024-m085d084/calib']; run ['/var/tmp/yihou/r18_analysis/s16-k318-2p1d4-stickyp2-mr1024-m085d084']
- arm ovl2: ['/var/tmp/yihou/r18_analysis/s16-k218-2p1d4-stickyp2-mr1024-m085d084/calib']; run ['/var/tmp/yihou/r18_analysis/s16-k218-2p1d4-stickyp2-mr1024-m085d084']
- common bs: [30, 32, 40] (unmatched=False); iterations kept per arm {'on': 432, 'ovl4': 428, 'ovl3': 436, 'ovl2': 420}; matched {'on': 424, 'ovl4': 428, 'ovl3': 436, 'ovl2': 416}; mean bs {'on': '35.2', 'ovl4': '34.7', 'ovl3': '36.0', 'ovl2': '35.0'}

## Ranks

| arm | run | pid | ranks | windows | window ms (first open to last close) | close | VERIFY bs min/med/max | iterations kept/all | wall us | kernel us | dispatches | unattributed | outside-iter | causality | missing sym |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 1 | 31101 | {'gpu_id': 0} | 3 | 431048 | steps | 25/30.0/34 | 108/117 | 35644.2 | 35541.8 | 232123 | 0 | 5664 | 0 | 0 |
| on | 1 | 31102 | {'gpu_id': 1} | 3 | 431006 | steps | 27/30.0/34 | 108/117 | 35647.6 | 35550.6 | 232167 | 0 | 5664 | 0 | 0 |
| on | 1 | 31103 | {'gpu_id': 2} | 3 | 431007 | steps | 28/31.0/36 | 108/117 | 35641.6 | 35535.5 | 231939 | 0 | 5664 | 0 | 0 |
| on | 1 | 31104 | {'gpu_id': 3} | 3 | 431005 | steps | 28/31.0/33 | 108/117 | 35637.1 | 35533.8 | 231767 | 0 | 5664 | 0 | 0 |
| ovl4 | 1 | 30595 | {'gpu_id': 0} | 3 | 423588 | steps | 27/31.0/35 | 107/117 | 35044.4 | 35045.4 | 238385 | 0 | 5796 | 0 | 0 |
| ovl4 | 1 | 30596 | {'gpu_id': 1} | 3 | 423479 | steps | 24/30.0/33 | 107/117 | 35033.4 | 35106.4 | 239229 | 0 | 5784 | 0 | 0 |
| ovl4 | 1 | 30597 | {'gpu_id': 2} | 3 | 423430 | steps | 27/29.0/36 | 107/117 | 35041.9 | 35032.0 | 238336 | 0 | 5796 | 0 | 0 |
| ovl4 | 1 | 30598 | {'gpu_id': 3} | 3 | 423464 | steps | 26/30.0/36 | 107/117 | 35039.0 | 35053.7 | 238344 | 0 | 5796 | 0 | 0 |
| ovl3 | 1 | 30595 | {'gpu_id': 0} | 3 | 423036 | steps | 28/30.0/35 | 109/117 | 35569.3 | 35581.4 | 238505 | 0 | 5802 | 0 | 0 |
| ovl3 | 1 | 30596 | {'gpu_id': 1} | 3 | 423030 | steps | 27/31.0/37 | 109/117 | 35584.9 | 35559.1 | 238072 | 0 | 5802 | 0 | 0 |
| ovl3 | 1 | 30597 | {'gpu_id': 2} | 3 | 422847 | steps | 26/32.0/38 | 109/117 | 35586.2 | 35564.9 | 238290 | 0 | 5805 | 0 | 0 |
| ovl3 | 1 | 30598 | {'gpu_id': 3} | 3 | 422847 | steps | 26/31.0/36 | 109/117 | 35605.5 | 35569.5 | 238543 | 0 | 5805 | 0 | 0 |
| ovl2 | 1 | 30595 | {'gpu_id': 0} | 3 | 423663 | steps | 27/29.0/33 | 105/117 | 33214.3 | 33217.0 | 238170 | 0 | 5784 | 0 | 0 |
| ovl2 | 1 | 30596 | {'gpu_id': 1} | 3 | 423662 | steps | 26/30.0/35 | 105/117 | 33242.5 | 33226.3 | 238219 | 0 | 5772 | 0 | 0 |
| ovl2 | 1 | 30597 | {'gpu_id': 2} | 3 | 423452 | steps | 27/32.0/35 | 105/117 | 33238.2 | 33218.2 | 237827 | 0 | 5784 | 0 | 0 |
| ovl2 | 1 | 30598 | {'gpu_id': 3} | 3 | 423456 | steps | 23/29.0/32 | 105/117 | 33221.1 | 33235.5 | 238374 | 0 | 5784 | 0 | 0 |

## D log KPI (bin step ms = running * accept / gen_tput per D-log line; windows = calib window_wall.txt +-5 s)

Arm row = mean over its runs of the per-run statistic. ref = part-20 bin median (no profiler); KPI_SHIFT = |median excl. window - ref| > 0.3 ms (possible CALIB=1 overhead).

| arm | run | lines in bin | median ms | mean ms | lines excl. windows | median ms excl. | mean ms excl. | ref ms | median excl. - ref | flag | D-log running in window by DP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **on** | 1 | 2260 | 35.39 | 35.56 | 2094 | 35.44 | 35.61 | 30.11 | +5.33 | KPI_SHIFT | {'0': [28, 28, 28, 31, 31, 31, 32, 30, 30, 29, 30, 29, 30, 29, 29, 29, 25, 30, 29, 27, 28, 30, 28, 26, 28, 28, 27, 31, 33, 33, 33, 33, 31, 28, 32, 32, 34, 36, 30, 36, 38, 37], '1': [33, 31, 30, 29, 29, 32, 30, 28, 26, 34, 30, 31, 29, 27, 29, 29, 27, 28, 26, 25, 26, 29, 28, 30, 29, 33, 29, 34, 33, 33, 34, 31, 30, 28, 27, 32, 35, 33, 36, 36, 39], '2': [27, 34, 33, 29, 29, 31, 30, 31, 29, 34, 30, 34, 27, 28, 27, 29, 30, 28, 27, 26, 31, 28, 28, 29, 29, 33, 31, 34, 30, 33, 35, 32, 24, 29, 33, 31, 34, 35, 36, 35, 39], '3': [27, 30, 31, 32, 33, 32, 33, 31, 30, 31, 32, 30, 31, 28, 28, 28, 28, 30, 27, 27, 28, 27, 30, 23, 26, 30, 28, 32, 33, 30, 37, 32, 31, 29, 29, 32, 31, 34, 33, 34, 37, 39]} |
| **ovl4** | 1 | 2394 | 34.46 | 34.53 | 2210 | 34.50 | 34.54 | - | - |  | {'0': [31, 31, 30, 26, 28, 30, 30, 30, 29, 30, 24, 31, 33, 36, 30, 29, 28, 30, 27, 30, 34, 30, 33, 28, 31, 32, 34, 30, 31, 30, 30, 27, 29, 31, 33, 34, 34, 35, 38, 33, 26, 31, 34, 33, 36, 34], '1': [33, 29, 29, 29, 25, 29, 25, 25, 28, 28, 23, 28, 27, 30, 30, 31, 29, 28, 28, 30, 30, 30, 32, 28, 27, 30, 32, 30, 32, 26, 26, 31, 32, 33, 34, 32, 33, 35, 35, 32, 32, 34, 36, 33, 33, 30], '2': [33, 29, 31, 28, 26, 29, 28, 26, 30, 29, 29, 31, 27, 29, 33, 27, 31, 30, 28, 28, 30, 30, 32, 30, 28, 34, 32, 31, 32, 31, 29, 28, 27, 32, 35, 35, 34, 34, 32, 33, 35, 29, 32, 28, 36, 35], '3': [36, 28, 31, 26, 28, 31, 28, 28, 28, 32, 31, 27, 26, 33, 32, 30, 28, 29, 29, 28, 32, 32, 33, 32, 30, 32, 32, 31, 32, 30, 30, 27, 28, 34, 33, 36, 34, 34, 33, 35, 35, 33, 34, 37, 37, 35]} |
| **ovl3** | 1 | 2369 | 34.33 | 34.36 | 2186 | 34.35 | 34.37 | - | - |  | {'0': [31, 32, 30, 35, 30, 32, 32, 28, 30, 32, 27, 34, 35, 31, 28, 28, 29, 29, 26, 28, 29, 30, 30, 30, 29, 30, 32, 31, 27, 28, 27, 32, 28, 30, 31, 31, 33, 35, 35, 36, 33, 34, 34, 34, 33, 30], '1': [26, 33, 33, 32, 34, 26, 34, 25, 29, 26, 31, 31, 30, 28, 29, 27, 27, 26, 29, 29, 31, 28, 31, 30, 31, 27, 29, 28, 29, 29, 29, 31, 32, 34, 31, 34, 32, 37, 37, 36, 32, 38, 31, 32, 31], '2': [29, 34, 36, 34, 32, 28, 35, 30, 27, 29, 30, 34, 34, 33, 26, 22, 29, 28, 29, 26, 31, 28, 30, 29, 29, 30, 29, 30, 28, 28, 30, 31, 29, 34, 30, 38, 35, 37, 37, 35, 33, 36, 35, 37, 34, 33], '3': [32, 33, 33, 33, 30, 29, 30, 32, 31, 33, 33, 37, 33, 32, 29, 25, 28, 29, 27, 29, 29, 29, 28, 24, 31, 26, 30, 30, 27, 26, 23, 33, 33, 31, 34, 33, 36, 37, 37, 36, 37, 33, 37, 36, 36, 34]} |
| **ovl2** | 1 | 2521 | 31.55 | 31.99 | 2331 | 31.57 | 31.87 | - | - |  | {'0': [30, 31, 31, 30, 28, 31, 33, 31, 28, 30, 32, 27, 30, 29, 29, 26, 27, 23, 26, 28, 30, 29, 32, 29, 32, 29, 29, 30, 29, 30, 27, 28, 25, 28, 25, 25, 27, 28, 30, 29, 31, 28, 27, 32, 31, 37, 42, 36], '1': [32, 30, 24, 28, 30, 33, 33, 32, 32, 32, 28, 29, 30, 33, 31, 26, 25, 25, 25, 28, 29, 29, 32, 31, 32, 29, 28, 30, 31, 31, 30, 32, 30, 35, 30, 25, 28, 33, 29, 26, 26, 30, 32, 30, 32, 27, 37, 38], '2': [32, 31, 31, 25, 33, 34, 34, 33, 29, 32, 30, 28, 29, 28, 28, 25, 27, 23, 26, 26, 29, 32, 33, 32, 27, 31, 28, 31, 32, 29, 26, 21, 30, 29, 28, 28, 29, 27, 33, 32, 27, 28, 30, 30, 34, 35, 40], '3': [29, 28, 26, 26, 23, 27, 31, 26, 32, 32, 29, 23, 25, 31, 33, 29, 25, 24, 25, 28, 28, 30, 31, 29, 30, 31, 29, 29, 31, 30, 30, 30, 31, 26, 26, 23, 25, 30, 32, 28, 27, 29, 27, 31, 32, 27, 39, 38]} |

KPI_SHIFT: on +5.33 ms vs part-20 30.11

## Components (us/iteration, matched)

| component | on | ovl4 | ovl3 | ovl2 | on-ovl4 | ovl4-ovl2 | ovl3-ovl4 | share of KPI gap on-ovl4 | share of KPI gap ovl4-ovl2 | share of KPI gap ovl3-ovl4 |
|---|---|---|---|---|---|---|---|---|---|---|
| smla | 2826.5 | 1760.1 | 1865.9 | 1757.0 | +1066.5 | +3.0 | +105.8 | 113% | 0% | -71% |
| indexer | 793.3 | 1201.1 | 1268.1 | 1175.3 | -407.8 | +25.9 | +67.0 | -43% | 1% | -45% |
| gemm | 6703.2 | 7110.7 | 7100.4 | 7086.3 | -407.5 | +24.4 | -10.4 | -43% | 1% | 7% |
| other | 241.6 | 26.6 | 26.3 | 26.1 | +215.0 | +0.5 | -0.3 | 23% | 0% | 0% |
| elementwise | 4534.5 | 4729.5 | 4715.2 | 4647.7 | -195.0 | +81.8 | -14.2 | -21% | 3% | 10% |
| moe | 10386.9 | 10222.7 | 10228.8 | 8530.3 | +164.2 | +1692.5 | +6.0 | 17% | 58% | -4% |
| router_topk | 311.0 | 214.9 | 213.1 | 214.4 | +96.2 | +0.5 | -1.7 | 10% | 0% | 1% |
| collective | 6947.6 | 7027.1 | 6914.3 | 7114.1 | -79.5 | -87.0 | -112.8 | -8% | -3% | 76% |
| mhc | 1593.2 | 1631.7 | 1627.0 | 1630.6 | -38.5 | +1.1 | -4.7 | -4% | 0% | 3% |
| sampling | 224.3 | 202.9 | 202.3 | 202.3 | +21.4 | +0.6 | -0.6 | 2% | 0% | 0% |
| kv_write | 283.2 | 298.9 | 298.4 | 299.9 | -15.8 | -1.0 | -0.5 | -2% | -0% | 0% |
| copy | 532.4 | 547.4 | 546.8 | 547.7 | -14.9 | -0.4 | -0.6 | -2% | -0% | 0% |
| act_silu | 214.8 | 223.4 | 224.4 | 224.8 | -8.6 | -1.4 | +1.0 | -1% | -0% | -1% |
| act_quant | 333.2 | 339.9 | 338.6 | 342.9 | -6.6 | -3.0 | -1.3 | -1% | -0% | 1% |
| engram | 128.3 | 126.6 | 124.4 | 91.0 | +1.7 | +35.6 | -2.3 | 0% | 1% | 2% |
| recorder | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 | +0.0 | +0.0 | 0% | 0% | -0% |
| **kernel sum** | 36054.1 | 35663.5 | 35694.0 | 33890.4 | +390.7 | +1773.0 | +30.5 |  |  |  |
| mhc + act_quant (merged view) | 1926.4 | 1971.6 | 1965.7 | 1973.5 | -45.1 | -1.9 | -5.9 |  |  |  |

## Statistics: component diff with SE and 95% CI (us/iteration)

Unit = (run, rank, window). diff = matched mean difference (as above); SE = sqrt(SE_A^2 + SE_B^2) over unit means of kept iterations (not bs-matched); CI = diff +- t(Welch df) * SE. 'unit diff' = difference of the unit means (unmatched), for comparison.

### on-ovl4 (units 12 / 12)

| quantity | diff | SE | 95% CI | unit diff |
|---|---|---|---|---|
| wall | +533.8 | 616.4 | [-744.6, +1812.2] | 583.0 |
| ksum | +390.7 | 620.7 | [-896.7, +1678.1] | 456.4 |
| smla | +1066.5 | 40.6 | [+980.1, +1152.9] | 1035.1 |
| indexer | -407.8 | 62.6 | [-541.2, -274.4] | -396.8 |
| gemm | -407.5 | 109.7 | [-635.0, -180.0] | -355.7 |
| other | +215.0 | 6.3 | [+201.3, +228.7] | 207.5 |
| elementwise | -195.0 | 20.7 | [-238.2, -151.8] | -201.1 |
| moe | +164.2 | 184.3 | [-218.0, +546.4] | 123.1 |
| router_topk | +96.2 | 1.3 | [+93.3, +99.0] | 94.7 |
| collective | -79.5 | 238.5 | [-577.0, +418.0] | 11.4 |
| mhc | -38.5 | 22.5 | [-85.2, +8.2] | -38.1 |
| sampling | +21.4 | 5.8 | [+9.4, +33.4] | 22.0 |
| kv_write | -15.8 | 1.9 | [-19.8, -11.7] | -16.9 |
| copy | -14.9 | 3.8 | [-22.8, -7.0] | -15.5 |
| act_silu | -8.6 | 0.9 | [-10.5, -6.6] | -9.2 |
| act_quant | -6.6 | 3.5 | [-13.8, +0.5] | -5.2 |
| engram | +1.7 | 4.7 | [-8.1, +11.4] | 1.2 |
| recorder | +0.0 | 0.0 | [+0.0, +0.0] | 0.0 |

### ovl4-ovl2 (units 12 / 12)

| quantity | diff | SE | 95% CI | unit diff |
|---|---|---|---|---|
| wall | +1778.4 | 610.0 | [+513.2, +3043.5] | 1865.6 |
| ksum | +1773.0 | 621.0 | [+485.1, +3061.0] | 1893.5 |
| smla | +3.0 | 19.8 | [-38.1, +44.1] | 7.0 |
| indexer | +25.9 | 73.2 | [-126.0, +177.8] | 15.0 |
| gemm | +24.4 | 94.9 | [-173.6, +222.4] | -54.1 |
| other | +0.5 | 0.7 | [-1.1, +2.0] | 1.3 |
| elementwise | +81.8 | 27.5 | [+24.8, +138.9] | 116.3 |
| moe | +1692.5 | 167.7 | [+1344.7, +2040.2] | 1717.9 |
| router_topk | +0.5 | 1.2 | [-2.1, +3.1] | 1.9 |
| collective | -87.0 | 283.0 | [-674.0, +499.9] | 41.9 |
| mhc | +1.1 | 21.6 | [-43.8, +45.9] | 7.7 |
| sampling | +0.6 | 5.4 | [-10.7, +11.8] | 0.5 |
| kv_write | -1.0 | 1.1 | [-3.2, +1.2] | -1.8 |
| copy | -0.4 | 3.9 | [-8.5, +7.8] | 4.5 |
| act_silu | -1.4 | 1.0 | [-3.4, +0.7] | 0.5 |
| act_quant | -3.0 | 4.4 | [-12.2, +6.3] | -1.2 |
| engram | +35.6 | 4.2 | [+26.8, +44.4] | 36.2 |
| recorder | +0.0 | 0.0 | [+0.0, +0.0] | 0.0 |

### ovl3-ovl4 (units 12 / 12)

| quantity | diff | SE | 95% CI | unit diff |
|---|---|---|---|---|
| wall | +94.2 | 611.9 | [-1174.9, +1363.3] | 562.8 |
| ksum | +30.5 | 611.9 | [-1238.5, +1299.6] | 517.8 |
| smla | +105.8 | 21.4 | [+61.5, +150.2] | 119.2 |
| indexer | +67.0 | 74.1 | [-86.7, +220.7] | 95.0 |
| gemm | -10.4 | 110.3 | [-239.2, +218.5] | 79.0 |
| other | -0.3 | 0.8 | [-1.9, +1.3] | -0.8 |
| elementwise | -14.2 | 22.5 | [-60.9, +32.4] | -8.8 |
| moe | +6.0 | 160.9 | [-327.6, +339.7] | 111.7 |
| router_topk | -1.7 | 0.9 | [-3.6, +0.1] | -1.5 |
| collective | -112.8 | 258.9 | [-649.7, +424.1] | 104.4 |
| mhc | -4.7 | 20.7 | [-47.5, +38.2] | 12.7 |
| sampling | -0.6 | 5.5 | [-12.0, +10.8] | 3.8 |
| kv_write | -0.5 | 1.0 | [-2.5, +1.4] | -0.2 |
| copy | -0.6 | 3.9 | [-8.7, +7.5] | 1.1 |
| act_silu | +1.0 | 0.8 | [-0.6, +2.6] | 0.6 |
| act_quant | -1.3 | 3.8 | [-9.0, +6.5] | 1.9 |
| engram | -2.3 | 4.6 | [-11.9, +7.3] | -0.1 |
| recorder | +0.0 | 0.0 | [+0.0, +0.0] | 0.0 |


## Gap lines per pair (us/iteration)

| line | on-ovl4 | ovl4-ovl2 | ovl3-ovl4 |
|---|---|---|---|
| KPI gap (D log bin median, window excluded) | 941.4 | 2932.0 | -148.2 |
| KPI gap as mean (D log bin mean, window excluded) | 1070.7 | 2670.8 | -171.5 |
| KPI gap incl. window | 926.1 | 2913.8 | -133.1 |
| reference gap (part-20 bin medians) | - | - | - |
| window wall gap (iteration wall) | 533.8 | 1778.4 | 94.2 |
| kernel-sum gap (= sum of component diffs) | 390.7 | 1773.0 | 30.5 |
| busy gap (kernel interval union) | 378.0 | 1764.0 | 40.9 |
| host residual = wall gap - kernel-sum gap | 143.1 | 5.3 | 63.7 |
| bin/noise residual = KPI gap - wall gap | 407.6 | 1153.6 | -242.4 |
| named components (all but other) | 175.7 | 1772.6 | 30.8 |
| named components without collective | 255.2 | 1859.6 | 143.6 |
| sum of |component diff| | 2739.1 | 1958.5 | 329.1 |
| noise floor: sum |diff| of kernels in noise families present in all arms | 18.6 | 36.7 | 3.9 |
| smla share (smla diff / KPI gap, or wall gap if no KPI) | 1.13 | 0.00 | -0.71 |
| smla share of wall gap | 2.00 | 0.00 | 1.12 |
| smla share of kernel-sum gap | 2.73 | 0.00 | 3.47 |
| attributed = named / gap (target >= 0.90) | 0.19 | 0.60 | -0.21 |
| attributed without collective | 0.27 | 0.63 | -0.97 |
| attributed incl. host residual | 0.34 | 0.61 | -0.64 |
| overlap (kernel sum - busy) per arm | on 30.2, ovl4 17.5 | ovl4 17.5, ovl2 8.4 | ovl3 7.1, ovl4 17.5 |
| share base | kpi_gap | kpi_gap | kpi_gap |

## Per-call kernel time (matched means; us per call = us per iteration / calls per iteration)

| component | on us/iter | on calls/iter | on us/call | ovl4 us/iter | ovl4 calls/iter | ovl4 us/call | ovl3 us/iter | ovl3 calls/iter | ovl3 us/call | ovl2 us/iter | ovl2 calls/iter | ovl2 us/call |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| smla | 2826.5 | 43.0 | 65.73 | 1760.1 | 44.0 | 40.00 | 1865.9 | 44.0 | 42.41 | 1757.0 | 44.0 | 39.93 |
| moe | 10386.9 | 218.0 | 47.65 | 10222.7 | 218.0 | 46.89 | 10228.8 | 218.0 | 46.92 | 8530.3 | 218.0 | 39.13 |
| router_topk | 311.0 | 43.0 | 7.23 | 214.9 | 43.0 | 5.00 | 213.1 | 43.0 | 4.96 | 214.4 | 43.0 | 4.99 |
| indexer | 793.3 | 31.0 | 25.59 | 1201.1 | 31.0 | 38.75 | 1268.1 | 31.0 | 40.91 | 1175.3 | 31.0 | 37.91 |
| mhc | 1593.2 | 239.0 | 6.67 | 1631.7 | 244.0 | 6.69 | 1627.0 | 244.0 | 6.67 | 1630.6 | 244.0 | 6.68 |
| gemm | 6703.2 | 336.5 | 19.92 | 7110.7 | 341.4 | 20.83 | 7100.4 | 341.4 | 20.80 | 7086.3 | 341.4 | 20.76 |

## Phase (us/iteration)

| phase | on | ovl4 | ovl3 | ovl2 | on-ovl4 | ovl4-ovl2 | ovl3-ovl4 |
|---|---|---|---|---|---|---|---|
| VERIFY | 33220.9 | 32668.0 | 32707.9 | 30919.6 | +552.9 | +1748.4 | +39.9 |
| DRAFT | 2449.7 | 2548.3 | 2546.5 | 2523.8 | -98.6 | +24.5 | -1.9 |
| OUTSIDE | 383.5 | 447.1 | 439.6 | 447.0 | -63.6 | +0.1 | -7.5 |
| wall | 36184.1 | 35650.3 | 35744.5 | 33872.0 | +533.8 | +1778.4 | +94.2 |
| busy | 36023.9 | 35646.0 | 35686.9 | 33882.0 | +378.0 | +1764.0 | +40.9 |
| span | 37821.8 | 37424.2 | 37499.8 | 35596.6 | +397.7 | +1827.6 | +75.6 |
| n_draft | 1.00 | 1.00 | 1.00 | 1.00 | +0.0 | +0.0 | +0.0 |
| bs | 36.55 | 36.55 | 36.55 | 36.55 | +0.0 | +0.0 | +0.0 |

## Families (us/iteration)

| family | component | on | ovl4 | ovl3 | ovl2 | on-ovl4 | ovl4-ovl2 | ovl3-ovl4 |
|---|---|---|---|---|---|---|---|---|
| moe_experts | moe | 10386.9 | 10222.7 | 10228.8 | 8530.3 | +164.2 | +1692.5 | +6.0 |
| collective | collective | 6947.6 | 7027.1 | 6914.3 | 7114.1 | -79.5 | -87.0 | -112.8 |
| wo_a_batched | gemm | 5389.9 | 1844.8 | 1843.3 | 1838.8 | +3545.1 | +6.0 | -1.5 |
| elementwise_misc | elementwise | 4534.5 | 4729.5 | 4715.2 | 4647.7 | -195.0 | +81.8 | -14.2 |
| gemm_fp8_dense | gemm | 0.0 | 3960.7 | 3953.7 | 3953.2 | -3960.7 | +7.5 | -7.0 |
| sparse_attention | smla | 2826.5 | 1760.1 | 1865.9 | 1757.0 | +1066.5 | +3.0 | +105.8 |
| mhc_norm | mhc | 1593.2 | 1631.7 | 1627.0 | 1630.6 | -38.5 | +1.1 | -4.7 |
| gemm_bf16_hipblaslt | gemm | 1313.3 | 1305.2 | 1303.4 | 1294.3 | +8.1 | +10.9 | -1.8 |
| indexer_logits_q | indexer | 531.8 | 901.9 | 951.4 | 873.2 | -370.1 | +28.7 | +49.5 |
| copy | copy | 532.4 | 547.4 | 546.8 | 547.7 | -14.9 | -0.4 | -0.6 |
| act_quant | act_quant | 333.2 | 339.9 | 338.6 | 342.9 | -6.6 | -3.0 | -1.3 |
| indexer_topk_select | indexer | 261.6 | 299.2 | 316.8 | 302.1 | -37.6 | -2.9 | +17.5 |
| moe_router_topk | router_topk | 311.0 | 214.9 | 213.1 | 214.4 | +96.2 | +0.5 | -1.7 |
| kv_write_rope_compress | kv_write | 283.2 | 298.9 | 298.4 | 299.9 | -15.8 | -1.0 | -0.5 |
| other | other | 241.6 | 26.6 | 26.3 | 26.1 | +215.0 | +0.5 | -0.3 |
| act_silu | act_silu | 214.8 | 223.4 | 224.4 | 224.8 | -8.6 | -1.4 | +1.0 |
| sampling_accept_draft_head | sampling | 224.3 | 202.9 | 202.3 | 202.3 | +21.4 | +0.6 | -0.6 |
| engram | engram | 128.3 | 126.6 | 124.4 | 91.0 | +1.7 | +35.6 | -2.3 |

## Kernels per component (us/iteration and calls/iteration; '-' = absent in that arm)

### smla

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | 1739.3 (25.5) | 72.9 (3.0) | 71.4 (3.0) | 72.1 (3.0) |
| `_sparse_mla_BLOCK_M_64_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | - | 1605.4 (38.0) | 1711.6 (38.0) | 1602.7 (38.0) |
| `_sparse_mla_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | sparse_attention | 1087.2 (17.5) | 42.5 (2.0) | 43.6 (2.0) | 42.8 (2.0) |
| `_init_compressed_attn_metadata_kernel` | sparse_attention | - | 39.3 (1.0) | 39.3 (1.0) | 39.4 (1.0) |

### indexer

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `pa_mqa_logits_fp4_rowgroup_kernel_0` | indexer_logits_q | 470.3 (8.0) | 840.1 (8.0) | 889.4 (8.0) | 810.9 (8.0) |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | - | 202.5 (3.0) | 217.7 (3.0) | 202.5 (3.0) |
| `_ZN6sglang16topk_main_kernelILb0ELi2ELNS_8TopKModeE2EEEvNS_15TopKPagedParamsE` | indexer_topk_select | 213.2 (3.0) | - | - | - |
| `_ZN6sglang21topk_short2tab_mode_116topk_main_kernelILb0ELi1ELNS0_8TopKModeE2EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | - | 44.0 (4.0) | 44.4 (4.0) | 45.1 (4.0) |
| `_index_q_rope_pack_kernel` | indexer_logits_q | 40.9 (8.0) | 40.5 (8.0) | 40.8 (8.0) | 40.9 (8.0) |
| `_ZN6sglang11topk_mode_116topk_main_kernelILb0ELi2ELNS0_8TopKModeE0EEEvNS0_15TopKPagedParamsE` | indexer_topk_select | - | 24.8 (1.0) | 26.2 (1.0) | 26.0 (1.0) |
| `_map_compact_selection_kernel` | indexer_topk_select | 25.9 (5.0) | - | - | - |
| `_ZN6sglang26flash_index_k_split_kernelILb0ELl128ELl64ELj64ELj2ELb0ElEEvNS_17IndexKSplitParamsE` | indexer_logits_q | 15.4 (3.0) | 15.9 (3.0) | 15.8 (3.0) | 16.0 (3.0) |
| `_ZN6sglang11topk_mode_116topk_cand_kernelILi1EEEvNS0_15TopKPagedParamsENS0_13CandMapParamsE` | indexer_topk_select | - | 11.1 (1.0) | 11.4 (1.0) | 11.4 (1.0) |
| `_gather_candidate_blocks_kernel` | indexer_topk_select | 11.3 (1.0) | 11.1 (1.0) | 11.3 (1.0) | 11.3 (1.0) |
| (3 more) | | 16.3 | 11.0 | 11.1 | 11.2 |

### gemm

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_batched_gemm_bf16_fp8_grid_kernel` | wo_a_batched | 1846.6 (43.0) | 1844.8 (43.0) | 1843.3 (43.0) | 1838.8 (43.0) |
| `_gemm_afp8wfp8_ragged_ring_kernel` | gemm_fp8_dense | - | 1343.7 (87.5) | 1340.7 (87.5) | 1340.5 (87.5) |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_128_BLOCK_SIZE_N_128_BLOCK_SIZE_K_256_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_S` | gemm_fp8_dense | - | 697.4 (23.8) | 695.0 (23.8) | 693.0 (23.8) |
| `_gemm_afp8wfp8_ring_kernel` | gemm_fp8_dense | - | 643.1 (60.3) | 642.6 (60.3) | 643.8 (60.3) |
| `bmm_a8w8_mxscale_t96x128x128_w1x4_nb4_sk2_b1_s32_32x32_bd2_xcd` | wo_a_batched | 634.4 (23.8) | - | - | - |
| `bmm_a8w8_mxscale_t256x128x128_w4x2_nb3_sk1_b1_s32_32x32_nt` | wo_a_batched | 458.1 (25.5) | - | - | - |
| `bmm_a8w8_mxscale_t96x64x256_w2x2_nb3_sk1_b1_s32_32x32_bd2` | wo_a_batched | 436.2 (23.8) | - | - | - |
| `bmm_a8w8_mxscale_t64x64x256_w4x2_nb4_sk1_b1_s32_32x32_xcd` | wo_a_batched | 404.4 (17.5) | - | - | - |
| `bmm_a8w8_mxscale_t64x64x256_w1x4_nb5_sk1_b1_s32_32x32_bd2_xcd` | wo_a_batched | 391.4 (33.7) | - | - | - |
| `_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_512_GROUP_SIZE_M_1_A_SCALE_K_GROUP_32_B_SCA` | gemm_fp8_dense | - | 380.9 (12.2) | 380.1 (12.2) | 380.8 (12.2) |
| (58 more) | | 2532.0 | 2200.7 | 2198.6 | 2189.4 |

### other

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `radix_topk_one_block_decode_mixed_k512_b1024_w64_v0_s0` | other | 68.8 (5.0) | - | - | - |
| `_boundary_kernel` | other | 40.1 (5.0) | - | - | - |
| `flydsl_mxpsh_32x64x512_F8_F8_B16_w2_x4_sk1_slrr_wb32x32` | other | 30.2 (1.8) | - | - | - |
| `radix_topk_one_block_decode_mixed_k2048_b1024_w64_v0_s0` | other | 30.1 (1.0) | - | - | - |
| `flydsl_mxpsh_96x256x256_F8_F8_B16_w0_x4_sk6_slrr_wb32x32` | other | 19.4 (0.6) | - | - | - |
| `_block_meta_kernel` | other | 14.2 (1.0) | - | - | - |
| `flydsl_mxpsh_128x128x256_F8_F8_B16_w0_x4_sk6_slrr_wb32x32` | other | 6.3 (0.2) | - | - | - |
| `flydsl_mxpsh_skreduce_sk6_B16` | other | 6.0 (1.0) | - | - | - |
| `_ZN12_GLOBAL__N_116swa_store_kernelILb0EEEvNS_6ParamsE` | other | 5.1 (1.0) | - | - | - |
| `_fused_correct_drafts_and_bonus_kernel` | other | 5.1 (1.0) | 5.0 (1.0) | 5.0 (1.0) | 5.0 (1.0) |
| (13 more) | | 16.3 | 21.6 | 21.3 | 21.1 |

### elementwise

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_ZN2at6native34_scatter_gather_elementwise_kernelILi256ELi4EZNS0_36_cuda_scatter_gather_internal_kernelILb1Eil` | elementwise_misc | 1295.1 (40.0) | 1289.9 (40.0) | 1293.4 (40.0) | 1205.3 (40.0) |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_21compare_scalar_kernelIiEEvRNS_18TensorIteratorBaseENS0` | elementwise_misc | 379.7 (80.2) | 385.8 (81.2) | 385.2 (81.2) | 388.4 (81.2) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implINS0_12_GLOBAL__N_114CompareFu` | elementwise_misc | 355.4 (43.0) | 288.6 (43.0) | 280.2 (43.0) | 282.2 (43.0) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23direct_copy_kernel_c` | elementwise_misc | 268.1 (43.1) | 282.4 (48.1) | 283.5 (48.1) | 282.9 (48.1) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23direct_copy_kernel_c` | elementwise_misc | 238.9 (41.9) | 257.5 (46.4) | 252.5 (45.9) | 254.2 (45.9) |
| `apply_rotary_emb_flat_kernel` | elementwise_misc | 234.3 (44.0) | 245.7 (46.0) | 243.3 (46.0) | 243.9 (46.0) |
| `_ZN2at6native32elementwise_kernel_manual_unrollILi128ELi8EZNS0_22gpu_kernel_impl_nocastIZZZNS0_12_GLOBAL__N_11` | elementwise_misc | 239.9 (43.0) | 233.4 (43.0) | 233.5 (43.0) | 234.6 (43.0) |
| `_ZN2at6native29vectorized_elementwise_kernelILi8ENS0_15CUDAFunctor_addIN3c108BFloat16EEESt5arrayIPcLm3EEEEviT0` | elementwise_misc | 229.4 (43.0) | 231.4 (43.0) | 229.4 (43.0) | 231.2 (43.0) |
| `_ZN12_GLOBAL__N_141elementwise_kernel_with_index_grid_strideIiZZZN2at6native15arange_cuda_outERKN3c106ScalarES` | elementwise_misc | 206.7 (43.0) | 205.8 (43.0) | 208.4 (43.0) | 209.5 (43.0) |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_12_GLOBAL__N_118masked_fill_kernelERNS_14TensorIterato` | elementwise_misc | 196.1 (40.0) | 205.2 (42.0) | 206.8 (42.0) | 206.4 (42.0) |
| (53 more) | | 890.8 | 1103.7 | 1099.2 | 1109.0 |

### moe

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x256x256_pm1_fp8q_sort_async_gui_v2out_v33` | moe_experts | 6091.8 (40.0) | 5994.1 (40.0) | 5996.7 (40.0) | 4862.7 (40.0) |
| `gemm2_a4w4_port_hmax8192_imax2304_bm64_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7` | moe_experts | 3168.1 (40.0) | 3109.9 (40.0) | 3113.8 (40.0) | 2577.8 (40.0) |
| `_ZN5aiter22opus_moe_sorting_entryINS_30MoeSortingMultiPhaseKernel_P23INS_19MoeSortingProblemMpIifhLi16ELb1ELb0` | moe_experts | 420.4 (43.0) | 414.5 (43.0) | 415.6 (43.0) | 412.7 (43.0) |
| `_ZN5aiter22opus_moe_sorting_entryINS_32MoeSortingMultiPhaseKernel_P0_v2INS_19MoeSortingProblemMpIifhLi4ELb1ELb` | moe_experts | 216.0 (43.0) | 216.0 (43.0) | 214.7 (43.0) | 216.5 (43.0) |
| `_ZN5aiter21mxfp4_moe_sort_kernelILi256ELi32ELi24ELi32EEEvPhS1_PKiS3_iiiii` | moe_experts | 206.7 (41.8) | 209.4 (41.8) | 209.2 (41.8) | 210.3 (41.8) |
| `mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33` | moe_experts | 172.7 (3.0) | 170.4 (3.0) | 170.0 (3.0) | 151.1 (3.0) |
| `mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3_fp4opt_v1_pm1_abuffer` | moe_experts | 83.4 (3.0) | 81.7 (3.0) | 81.4 (3.0) | 72.4 (3.0) |
| `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi16EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii` | moe_experts | 19.0 (3.0) | 18.3 (3.0) | 18.5 (3.0) | 18.3 (3.0) |
| `_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi32EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii` | moe_experts | 8.8 (1.2) | 8.4 (1.2) | 8.8 (1.2) | 8.5 (1.2) |

### router_topk

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li384ELb1ELi0EEEvPKT_PKT0_PfPimiifii` | moe_router_topk | 296.4 (40.0) | - | - | - |
| `_ZN5aiter28topk_gating_kernel_opt_vwaveI12hip_bfloat16S1_Li384ELi1ELb1ELi0ELb0EEEvPKT_PKT0_PfPimiifiiPKi` | moe_router_topk | - | 200.1 (40.0) | 198.4 (40.0) | 199.6 (40.0) |
| `_ZN5aiter22topk_gating_kernel_optI12hip_bfloat16S1_Li128ELb1ELi0EEEvPKT_PKT0_PfPimiifii` | moe_router_topk | 14.7 (3.0) | 14.8 (3.0) | 14.7 (3.0) | 14.8 (3.0) |

### collective

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_Z23ncclDevKernel_Generic_124ncclDevKernelArgsStorageILm4096EE` | collective | 4491.3 (48.0) | 4417.1 (48.0) | 4423.2 (48.0) | 4582.0 (48.0) |
| `_ZN5aiter13allgather_vecIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii` | collective | 2456.2 (43.0) | 2610.0 (43.0) | 2491.1 (43.0) | 2532.2 (43.0) |

### mhc

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_hc_boundary_partial_kernel_gl_persist2` | mhc_norm | 409.8 (44.0) | 409.3 (44.0) | 406.6 (44.0) | 407.6 (44.0) |
| `_k2_kernel_kw` | mhc_norm | 254.1 (51.5) | 228.7 (44.0) | 228.5 (44.0) | 228.4 (44.0) |
| `_hc_boundary_partial_kernel_gl_persist` | mhc_norm | 238.3 (30.0) | 242.6 (30.0) | 243.1 (30.0) | 244.5 (30.0) |
| `_rmsnorm_fake_quant_fp8_kernel` | mhc_norm | 200.7 (40.0) | 209.2 (40.0) | 207.5 (40.0) | 208.4 (40.0) |
| `_k2_kernel` | mhc_norm | 113.5 (22.5) | 116.3 (22.5) | 115.7 (22.5) | 115.2 (22.5) |
| `_hc_mix_stats_partial_kernel` | mhc_norm | 93.1 (6.0) | 93.1 (6.0) | 92.5 (6.0) | 92.7 (6.0) |
| `_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii` | mhc_norm | 79.2 (12.0) | 69.7 (12.0) | 69.9 (12.0) | 70.1 (12.0) |
| `_rmsnorm_sinkhorn_kernel` | mhc_norm | 49.7 (6.0) | 40.0 (6.0) | 40.0 (6.0) | 39.8 (6.0) |
| `_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS4_S4_S4_dbiiiiiiibb` | mhc_norm | 47.8 (9.0) | 48.2 (9.0) | 48.2 (9.0) | 48.3 (9.0) |
| `_hc_boundary_partial_kernel` | mhc_norm | 10.5 (1.0) | 45.0 (6.0) | 45.0 (6.0) | 45.3 (6.0) |
| (5 more) | | 96.4 | 129.5 | 129.9 | 130.2 |

### sampling

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_markov_sample_partial_kernel` | sampling_accept_draft_head | 120.5 (5.0) | 120.3 (5.0) | 119.9 (5.0) | 120.2 (5.0) |
| `softcap_inplace_logits_kernel` | sampling_accept_draft_head | 27.4 (1.0) | 27.0 (1.0) | 26.8 (1.0) | 26.9 (1.0) |
| `_markov_sample_finish_kernel` | sampling_accept_draft_head | 23.9 (5.0) | 24.4 (5.0) | 24.3 (5.0) | 24.2 (5.0) |
| `_verify_meta_kernel` | sampling_accept_draft_head | 21.2 (1.0) | - | - | - |
| `_medium_argmax_partial_kernel` | sampling_accept_draft_head | 15.7 (1.0) | 15.9 (1.0) | 16.0 (1.0) | 15.8 (1.0) |
| `_build_out_tokens_kernel` | sampling_accept_draft_head | 5.4 (1.0) | 5.3 (1.0) | 5.2 (1.0) | 5.2 (1.0) |
| `_medium_argmax_final_kernel` | sampling_accept_draft_head | 5.4 (1.0) | 5.2 (1.0) | 5.2 (1.0) | 5.2 (1.0) |
| `_finalize_accept_lens_kernel` | sampling_accept_draft_head | 4.9 (1.0) | 4.9 (1.0) | 4.9 (1.0) | 4.9 (1.0) |

### kv_write

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0ELb0ELb1EEE` | kv_write_rope_compress | 247.2 (40.0) | 242.7 (40.0) | 242.3 (40.0) | 243.6 (40.0) |
| `_ZN6sglang26fused_k_norm_rope_flashmlaI14__hip_bfloat16Ll512ELl64ElLi8ELNS_11deepseek_v48KVLayoutE0ELb0ELb0EEE` | kv_write_rope_compress | 15.0 (3.0) | 29.8 (6.0) | 29.7 (6.0) | 29.8 (6.0) |
| `_ZN6sglang22flash_c2_decode_kernelILNS_6C2ModeE1ELl512ELl64ELi7EliLNS_11deepseek_v48KVLayoutE0ELb0EEEvNS_21Com` | kv_write_rope_compress | 15.7 (3.0) | 16.1 (3.0) | 16.0 (3.0) | 16.1 (3.0) |
| `_ZN6sglang22flash_c1_decode_kernelILl512ELl64ELi8EliLNS_11deepseek_v48KVLayoutE0ELb0EEEvNS_21Compress1DecodePa` | kv_write_rope_compress | 5.2 (1.0) | 5.3 (1.0) | 5.3 (1.0) | 5.3 (1.0) |
| `_low_ratio_compression_metadata_kernel` | kv_write_rope_compress | - | 5.1 (1.0) | 5.1 (1.0) | 5.1 (1.0) |

### copy

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `__amd_rocclr_copyBuffer` | copy | 532.4 (106.6) | 547.4 (109.7) | 546.8 (109.6) | 547.7 (109.9) |

### act_silu

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_silu_and_mul_clamp_kernel` | act_silu | 214.8 (43.0) | 223.4 (43.0) | 224.4 (43.0) | 224.8 (43.0) |

### act_quant

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi32ELb0ELi64ELb1ELb0ELi0ELb0ELb0ELb0ELb0ELb0EE` | act_quant | 234.0 (41.8) | 238.4 (41.8) | 236.5 (41.8) | 239.5 (41.8) |
| `_mxfp8_quant_kernel` | act_quant | 99.2 (19.0) | 101.5 (19.0) | 102.1 (19.0) | 103.4 (19.0) |

### engram

| kernel | family | on us (calls) | ovl4 us (calls) | ovl3 us (calls) | ovl2 us (calls) |
|---|---|---|---|---|---|
| `_engram_gather_kernel` | engram | 98.7 (2.0) | 96.8 (2.0) | 94.7 (2.0) | 61.3 (2.0) |
| `_engram_gate_kernel` | engram | 17.1 (2.0) | 17.1 (2.0) | 17.1 (2.0) | 17.2 (2.0) |
| `_engram_hash_kernel` | engram | 7.5 (1.0) | 7.6 (1.0) | 7.6 (1.0) | 7.5 (1.0) |
| `_engram_commit_history_kernel` | engram | 5.0 (1.0) | 5.0 (1.0) | 5.0 (1.0) | 5.0 (1.0) |

