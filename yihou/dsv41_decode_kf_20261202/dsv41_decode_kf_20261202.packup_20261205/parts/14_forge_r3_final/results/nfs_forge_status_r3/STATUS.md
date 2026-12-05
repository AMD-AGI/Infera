# dsv41 decode KF status 2026-12-04T20:01:21Z (node crsuse2-m2m-v3-194)

| op | phase | anchor | forge events | rounds/KEEP | best mean_case_speedup (Forge search score) | forge.log age | last event |
|---|---|---|---|---|---|---|---|
| dsv41_indexer_decode | 2026-12-04T16:08:43Z FORGE fresh (gate 20.0 dB, 10h, model C | PASS-UNANCHORED gate 20.0 note:None | 54 | 8/7 | 1.0808150869808129 | 11 min | 2026-12-04 19:50:08 round_dispatch  |
| dsv41_mhc_boundary_decode | 2026-12-04T19:37:53Z FORGE_EXIT rc=0 (fresh) | PASS gate 28.402 S:0.8184/M:0.8768 | 163 | 30/21 | 1.1508273577963173 | 23 min | 2026-12-04 19:37:37 run_terminated  |
| dsv41_moe_experts_decode | 2026-12-04T16:06:36Z FORGE fresh (gate 30.0 dB, 10h, model C | PASS gate 30.0 S:1.0212/M:1.0465 | 108 | 16/1 | 1.0391001911762727 | 6 min | 2026-12-04 19:55:15 round_dispatch  |
| dsv41_mxfp8_gemm_decode | 2026-12-04T19:19:35Z FORGE_EXIT rc=0 (fresh) | PASS gate 45.0 S:0.8981/M:0.8291 | 214 | 32/6 | 1.0160603449809489 | 42 min | 2026-12-04 19:19:24 run_terminated  |
| dsv41_sparse_mla_decode | 2026-12-04T19:31:05Z FORGE_EXIT rc=0 (fresh) | PASS gate 25.0 S:1.015/M:1.0187 | 104 | 15/7 | 1.0520115270038293 | 30 min | 2026-12-04 19:30:51 run_terminated  |

## Independent re-measures (GPU 3, sealed workset, base/cand/base interleaved)

- dsv41_indexer_decode 3eb77614c0: correctness True, S 1.2872x PACK-ONLY<1.5x (min case 1.0616), M 1.3722x PACK-ONLY<1.5x (min case 1.1146), noise 1.2103
- dsv41_indexer_decode 433fb1e819: correctness True, S 1.2476x PACK-ONLY<1.5x (min case 1.0647), M 1.3256x PACK-ONLY<1.5x (min case 1.1013), noise 1.3602
- dsv41_indexer_decode 7a52496dc6: correctness True, S 1.3376x PACK-ONLY<1.5x (min case 1.1079), M 1.4001x PACK-ONLY<1.5x (min case 1.1776), noise 1.313
- dsv41_indexer_decode 8b97fbcc19: correctness True, S 1.3333x PACK-ONLY<1.5x (min case 1.1322), M 1.404x PACK-ONLY<1.5x (min case 1.1845), noise 1.2208
- dsv41_indexer_decode 9b618069cc: correctness True, S 1.2751x PACK-ONLY<1.5x (min case 1.0874), M 1.3735x PACK-ONLY<1.5x (min case 1.1179), noise 1.5592
- dsv41_indexer_decode 9b6db8729f: correctness True, S 1.2997x PACK-ONLY<1.5x (min case 1.0893), M 1.3818x PACK-ONLY<1.5x (min case 1.1129), noise 1.3555
- dsv41_indexer_decode b7663647aa: correctness True, S 1.2202x PACK-ONLY<1.5x (min case 1.0398), M 1.3161x PACK-ONLY<1.5x (min case 1.0967), noise 1.3311
- dsv41_indexer_decode f555cdfa3c: correctness True, S 1.2981x PACK-ONLY<1.5x (min case 1.0884), M 1.3854x PACK-ONLY<1.5x (min case 1.111), noise 1.2489
- dsv41_mhc_boundary_decode 1314adaeba: correctness True, S 1.8191x E2E-CANDIDATE>=1.5x (min case 1.6469), M 1.7734x E2E-CANDIDATE>=1.5x (min case 1.7253), noise 1.0464
- dsv41_mhc_boundary_decode 145ae4f482: correctness True, S 1.9583x E2E-CANDIDATE>=1.5x (min case 1.7256), M 1.8997x E2E-CANDIDATE>=1.5x (min case 1.8279), noise 1.0822
- dsv41_mhc_boundary_decode 1bbb067680: correctness True, S 2.0467x TARGET>=2x (min case 1.8749), M 2.0373x TARGET>=2x (min case 1.9742), noise 1.0906
- dsv41_mhc_boundary_decode 2870e6445e: correctness True, S 1.9979x E2E-CANDIDATE>=1.5x (min case 1.7738), M 1.9262x E2E-CANDIDATE>=1.5x (min case 1.8517), noise 1.0292
- dsv41_mhc_boundary_decode 30202ceb7e: correctness True, S 1.9773x E2E-CANDIDATE>=1.5x (min case 1.7477), M 1.9204x E2E-CANDIDATE>=1.5x (min case 1.8578), noise 1.0797
- dsv41_mhc_boundary_decode 3391e7dbca: correctness True, S 2.0467x TARGET>=2x (min case 1.8749), M 2.0385x TARGET>=2x (min case 1.9805), noise 1.0045
- dsv41_mhc_boundary_decode 37021f66f8: correctness True, S 1.9996x E2E-CANDIDATE>=1.5x (min case 1.7774), M 1.9747x E2E-CANDIDATE>=1.5x (min case 1.9008), noise 1.0649
- dsv41_mhc_boundary_decode 37b6c96147: correctness True, S 1.8183x E2E-CANDIDATE>=1.5x (min case 1.6472), M 1.8054x E2E-CANDIDATE>=1.5x (min case 1.7497), noise 1.1426
- dsv41_mhc_boundary_decode 39ab04172f: correctness True, S 1.9878x E2E-CANDIDATE>=1.5x (min case 1.7529), M 1.9243x E2E-CANDIDATE>=1.5x (min case 1.853), noise 1.0646
- dsv41_mhc_boundary_decode 4851958c7e: correctness True, S 1.8256x E2E-CANDIDATE>=1.5x (min case 1.6467), M 1.8078x E2E-CANDIDATE>=1.5x (min case 1.7527), noise 1.0929
- dsv41_mhc_boundary_decode 4ee3bbb58a: correctness True, S 1.9821x E2E-CANDIDATE>=1.5x (min case 1.7544), M 1.9216x E2E-CANDIDATE>=1.5x (min case 1.8613), noise 1.1724
- dsv41_mhc_boundary_decode 61b3faad09: correctness True, S 1.9608x E2E-CANDIDATE>=1.5x (min case 1.7251), M 1.9194x E2E-CANDIDATE>=1.5x (min case 1.8474), noise 1.0712
- dsv41_mhc_boundary_decode 70c8d1805e: correctness True, S 1.7938x E2E-CANDIDATE>=1.5x (min case 1.6484), M 1.774x E2E-CANDIDATE>=1.5x (min case 1.7287), noise 1.117
- dsv41_mhc_boundary_decode 799398bfbf: correctness True, S 1.8266x E2E-CANDIDATE>=1.5x (min case 1.6467), M 1.8144x E2E-CANDIDATE>=1.5x (min case 1.7565), noise 1.0775
- dsv41_mhc_boundary_decode 82df22f9b4: correctness True, S 1.7829x E2E-CANDIDATE>=1.5x (min case 1.633), M 1.7723x E2E-CANDIDATE>=1.5x (min case 1.7239), noise 1.1311
- dsv41_mhc_boundary_decode 9046a06685: correctness True, S 1.7822x E2E-CANDIDATE>=1.5x (min case 1.6291), M 1.7485x E2E-CANDIDATE>=1.5x (min case 1.6949), noise 1.0847
- dsv41_mhc_boundary_decode 9961502ae3: correctness True, S 2.0279x TARGET>=2x (min case 1.8649), M 2.0271x TARGET>=2x (min case 1.9651), noise 1.0905
- dsv41_mhc_boundary_decode a05c58e95c: correctness True, S 1.9005x E2E-CANDIDATE>=1.5x (min case 1.7179), M 1.8865x E2E-CANDIDATE>=1.5x (min case 1.8187), noise 1.0835
- dsv41_mhc_boundary_decode a9e353bbb3: correctness True, S 1.9577x E2E-CANDIDATE>=1.5x (min case 1.7286), M 1.9202x E2E-CANDIDATE>=1.5x (min case 1.8605), noise 1.0451
- dsv41_mhc_boundary_decode ba8be71fde: correctness True, S 2.0014x TARGET>=2x (min case 1.7771), M 1.9256x E2E-CANDIDATE>=1.5x (min case 1.8532), noise 1.1406
- dsv41_mhc_boundary_decode c486bbc3fa: correctness True, S 2.0319x TARGET>=2x (min case 1.8609), M 2.0221x TARGET>=2x (min case 1.9617), noise 1.1479
- dsv41_mhc_boundary_decode d16c2b72d7: correctness True, S 2.0212x TARGET>=2x (min case 1.8676), M 2.0257x TARGET>=2x (min case 1.9659), noise 1.1064
- dsv41_moe_experts_decode 43cfc9367e: correctness True, S 1.1626x PACK-ONLY<1.5x (min case 1.1192), M 1.134x PACK-ONLY<1.5x (min case 1.1212), noise 1.1746
- dsv41_moe_experts_decode e6b6156f1b: correctness True, S 1.1597x PACK-ONLY<1.5x (min case 1.1029), M 1.1397x PACK-ONLY<1.5x (min case 1.1036), noise 1.3836
- dsv41_mxfp8_gemm_decode 02f7f9d0ce: correctness True, S 1.1724x PACK-ONLY<1.5x (min case 1.0152), M 1.1781x PACK-ONLY<1.5x (min case 0.9945), noise 1.4484
- dsv41_mxfp8_gemm_decode 1f083f19c9: correctness True, S 1.1718x PACK-ONLY<1.5x (min case 1.0364), M 1.1763x PACK-ONLY<1.5x (min case 0.9947), noise 1.4011
- dsv41_mxfp8_gemm_decode 49c30d3f40: correctness True, S 1.1459x PACK-ONLY<1.5x (min case 1.0052), M 1.1789x PACK-ONLY<1.5x (min case 0.9997), noise 1.1438
- dsv41_mxfp8_gemm_decode c32f2584a5: correctness True, S 1.1722x PACK-ONLY<1.5x (min case 1.0326), M 1.1805x PACK-ONLY<1.5x (min case 1.0014), noise 1.2858
- dsv41_mxfp8_gemm_decode ddd15832ca: correctness True, S 1.1625x PACK-ONLY<1.5x (min case 1.0095), M 1.1786x PACK-ONLY<1.5x (min case 0.9928), noise 1.1835
- dsv41_mxfp8_gemm_decode f01b388dd6: correctness True, S 1.1428x PACK-ONLY<1.5x (min case 1.0013), M 1.1724x PACK-ONLY<1.5x (min case 0.9982), noise 1.2347
- dsv41_mxfp8_gemm_decode fad269a47e: correctness True, S 1.1399x PACK-ONLY<1.5x (min case 1.0066), M 1.1665x PACK-ONLY<1.5x (min case 0.9978), noise 1.201
- dsv41_sparse_mla_decode 0333453d43: correctness True, S 1.476x PACK-ONLY<1.5x (min case 1.2756), M 1.5681x E2E-CANDIDATE>=1.5x (min case 1.5251), noise 1.1697
- dsv41_sparse_mla_decode 05cd51ae1f: correctness True, S 1.4837x PACK-ONLY<1.5x (min case 1.3006), M 1.5707x E2E-CANDIDATE>=1.5x (min case 1.5216), noise 1.0081
- dsv41_sparse_mla_decode 404441a82e: correctness True, S 1.4506x PACK-ONLY<1.5x (min case 1.2472), M 1.5377x E2E-CANDIDATE>=1.5x (min case 1.4806), noise 1.0083
- dsv41_sparse_mla_decode 442c5180a0: correctness True, S 1.4788x PACK-ONLY<1.5x (min case 1.2763), M 1.5696x E2E-CANDIDATE>=1.5x (min case 1.5201), noise 1.1515
- dsv41_sparse_mla_decode 538599273f: correctness True, S 1.5227x E2E-CANDIDATE>=1.5x (min case 1.3266), M 1.6555x E2E-CANDIDATE>=1.5x (min case 1.5987), noise 1.1537
- dsv41_sparse_mla_decode 5929d14b7f: correctness True, S 1.5213x E2E-CANDIDATE>=1.5x (min case 1.3264), M 1.6371x E2E-CANDIDATE>=1.5x (min case 1.6017), noise 1.2088
- dsv41_sparse_mla_decode 6bdd3d4934: correctness True, S 1.4759x PACK-ONLY<1.5x (min case 1.2768), M 1.5591x E2E-CANDIDATE>=1.5x (min case 1.5039), noise 1.1349
- dsv41_sparse_mla_decode c6cbc1be38: correctness True, S 1.4495x PACK-ONLY<1.5x (min case 1.2493), M 1.5389x E2E-CANDIDATE>=1.5x (min case 1.4795), noise 1.0074

## GPUs (rocm-smi, monitor container)

```
2026-12-04T20:01:21Z
GPU[0]		: Current Socket Graphics Package Power (W): 255.0
GPU[1]		: Current Socket Graphics Package Power (W): 257.0
GPU[2]		: Current Socket Graphics Package Power (W): 251.0
GPU[3]		: Current Socket Graphics Package Power (W): 254.0
GPU[4]		: Current Socket Graphics Package Power (W): 256.0
GPU[5]		: Current Socket Graphics Package Power (W): 255.0
GPU[6]		: Current Socket Graphics Package Power (W): 753.0
GPU[7]		: Current Socket Graphics Package Power (W): 1225.0
GPU[0]		: GPU use (%): 0
GPU[1]		: GPU use (%): 0
GPU[2]		: GPU use (%): 0
GPU[3]		: GPU use (%): 0
GPU[4]		: GPU use (%): 0
GPU[5]		: GPU use (%): 0
GPU[6]		: GPU use (%): 100
GPU[7]		: GPU use (%): 100
GPU[0]		: GPU Memory Allocated (VRAM%): 0
GPU[0]		: GPU Memory Read/Write Activity (%): 0
GPU[0]		: Memory Activity: N/A
GPU[0]		: Not supported on the given system
GPU[1]		: GPU Memory Allocated (VRAM%): 0
GPU[1]		: GPU Memory Read/Write Activity (%): 0
GPU[1]		: Memory Activity: N/A
GPU[1]		: Not supported on the given system
GPU[2]		: GPU Memory Allocated (VRAM%): 0
GPU[2]		: GPU Memory Read/Write Activity (%): 0
GPU[2]		: Memory Activity: N/A
GPU[2]		: Not supported on the given system
GPU[3]		: GPU Memory Allocated (VRAM%): 0
GPU[3]		: GPU Memory Read/Write Activity (%): 0
GPU[3]		: Memory Activity: N/A
GPU[3]		: Not supported on the given system
GPU[4]		: GPU Memory Allocated (VRAM%): 0
GPU[4]		: GPU Memory Read/Write Activity (%): 0
GPU[4]		: Memory Activity: N/A
GPU[4]		: Not supported on the given system
GPU[5]		: GPU Memory Allocated (VRAM%): 0
GPU[5]		: GPU Memory Read/Write Activity (%): 0
GPU[5]		: Memory Activity: N/A
GPU[5]		: Not supported on the given system

```

## heartbeats

- monitor: 2026-12-04T20:01:21Z monitor tick (0 min ago)
- remeasure: 2026-12-04T19:53:25Z remeasure idle (8 min ago)
