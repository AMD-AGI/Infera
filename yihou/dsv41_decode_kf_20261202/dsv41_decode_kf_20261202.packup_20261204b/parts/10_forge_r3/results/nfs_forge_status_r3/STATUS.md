# dsv41 decode KF status 2026-12-04T15:46:14Z (node crsuse2-m2m-v3-194)

| op | phase | anchor | forge events | rounds/KEEP | best mean_case_speedup (Forge search score) | forge.log age | last event |
|---|---|---|---|---|---|---|---|
| dsv41_indexer_decode | 2026-12-04T09:36:03Z WAIT_DATA /mnt/m2m_nobackup/yihou/dsv41 | - | 0 | 0/0 | None | - | -   |
| dsv41_mhc_boundary_decode | 2026-12-04T09:41:24Z FORGE fresh (gate 28.402 dB, 10h, model | PASS gate 28.402 S:0.8184/M:0.8768 | 93 | 17/14 | 1.1130762182660183 | 6 min | 2026-12-04 15:40:34 round_dispatch  |
| dsv41_moe_experts_decode | 2026-12-04T09:36:03Z WAIT_DATA /mnt/m2m_nobackup/yihou/dsv41 | - | 0 | 0/0 | None | - | -   |
| dsv41_mxfp8_gemm_decode | 2026-12-04T09:37:07Z FORGE fresh (gate 45.0 dB, 10h, model C | PASS gate 45.0 S:0.8981/M:0.8291 | 127 | 19/3 | 1.010836217408639 | 9 min | 2026-12-04 15:37:37 iteration_started  |
| dsv41_sparse_mla_decode | 2026-12-04T09:39:05Z FORGE fresh (gate 25.0 dB, 10h, model C | PASS gate 25.0 S:1.015/M:1.0187 | 63 | 8/3 | 1.015593986972075 | 0 min | 2026-12-04 15:45:11 round_dispatch  |

## Independent re-measures (GPU 3, sealed workset, base/cand/base interleaved)

- dsv41_mhc_boundary_decode 1314adaeba: correctness True, S 1.8191x E2E-CANDIDATE>=1.5x (min case 1.6469), M 1.7734x E2E-CANDIDATE>=1.5x (min case 1.7253), noise 1.0464
- dsv41_mhc_boundary_decode 145ae4f482: correctness True, S 1.9583x E2E-CANDIDATE>=1.5x (min case 1.7256), M 1.8997x E2E-CANDIDATE>=1.5x (min case 1.8279), noise 1.0822
- dsv41_mhc_boundary_decode 2870e6445e: correctness True, S 1.9979x E2E-CANDIDATE>=1.5x (min case 1.7738), M 1.9262x E2E-CANDIDATE>=1.5x (min case 1.8517), noise 1.0292
- dsv41_mhc_boundary_decode 30202ceb7e: correctness True, S 1.9773x E2E-CANDIDATE>=1.5x (min case 1.7477), M 1.9204x E2E-CANDIDATE>=1.5x (min case 1.8578), noise 1.0797
- dsv41_mhc_boundary_decode 37b6c96147: correctness True, S 1.8183x E2E-CANDIDATE>=1.5x (min case 1.6472), M 1.8054x E2E-CANDIDATE>=1.5x (min case 1.7497), noise 1.1426
- dsv41_mhc_boundary_decode 39ab04172f: correctness True, S 1.9878x E2E-CANDIDATE>=1.5x (min case 1.7529), M 1.9243x E2E-CANDIDATE>=1.5x (min case 1.853), noise 1.0646
- dsv41_mhc_boundary_decode 4851958c7e: correctness True, S 1.8256x E2E-CANDIDATE>=1.5x (min case 1.6467), M 1.8078x E2E-CANDIDATE>=1.5x (min case 1.7527), noise 1.0929
- dsv41_mhc_boundary_decode 4ee3bbb58a: correctness True, S 1.9821x E2E-CANDIDATE>=1.5x (min case 1.7544), M 1.9216x E2E-CANDIDATE>=1.5x (min case 1.8613), noise 1.1724
- dsv41_mhc_boundary_decode 61b3faad09: correctness True, S 1.9608x E2E-CANDIDATE>=1.5x (min case 1.7251), M 1.9194x E2E-CANDIDATE>=1.5x (min case 1.8474), noise 1.0712
- dsv41_mhc_boundary_decode 70c8d1805e: correctness True, S 1.7938x E2E-CANDIDATE>=1.5x (min case 1.6484), M 1.774x E2E-CANDIDATE>=1.5x (min case 1.7287), noise 1.117
- dsv41_mhc_boundary_decode 799398bfbf: correctness True, S 1.8266x E2E-CANDIDATE>=1.5x (min case 1.6467), M 1.8144x E2E-CANDIDATE>=1.5x (min case 1.7565), noise 1.0775
- dsv41_mhc_boundary_decode 82df22f9b4: correctness True, S 1.7829x E2E-CANDIDATE>=1.5x (min case 1.633), M 1.7723x E2E-CANDIDATE>=1.5x (min case 1.7239), noise 1.1311
- dsv41_mhc_boundary_decode 9046a06685: correctness True, S 1.7822x E2E-CANDIDATE>=1.5x (min case 1.6291), M 1.7485x E2E-CANDIDATE>=1.5x (min case 1.6949), noise 1.0847
- dsv41_mhc_boundary_decode a05c58e95c: correctness True, S 1.9005x E2E-CANDIDATE>=1.5x (min case 1.7179), M 1.8865x E2E-CANDIDATE>=1.5x (min case 1.8187), noise 1.0835
- dsv41_mhc_boundary_decode a9e353bbb3: correctness True, S 1.9577x E2E-CANDIDATE>=1.5x (min case 1.7286), M 1.9202x E2E-CANDIDATE>=1.5x (min case 1.8605), noise 1.0451
- dsv41_mxfp8_gemm_decode 49c30d3f40: correctness True, S 1.1459x PACK-ONLY<1.5x (min case 1.0052), M 1.1789x PACK-ONLY<1.5x (min case 0.9997), noise 1.1438
- dsv41_mxfp8_gemm_decode ddd15832ca: correctness True, S 1.1625x PACK-ONLY<1.5x (min case 1.0095), M 1.1786x PACK-ONLY<1.5x (min case 0.9928), noise 1.1835
- dsv41_mxfp8_gemm_decode f01b388dd6: correctness True, S 1.1428x PACK-ONLY<1.5x (min case 1.0013), M 1.1724x PACK-ONLY<1.5x (min case 0.9982), noise 1.2347
- dsv41_mxfp8_gemm_decode fad269a47e: correctness True, S 1.1399x PACK-ONLY<1.5x (min case 1.0066), M 1.1665x PACK-ONLY<1.5x (min case 0.9978), noise 1.201
- dsv41_sparse_mla_decode 404441a82e: correctness True, S 1.4506x PACK-ONLY<1.5x (min case 1.2472), M 1.5377x E2E-CANDIDATE>=1.5x (min case 1.4806), noise 1.0083
- dsv41_sparse_mla_decode 442c5180a0: correctness True, S 1.4788x PACK-ONLY<1.5x (min case 1.2763), M 1.5696x E2E-CANDIDATE>=1.5x (min case 1.5201), noise 1.1515
- dsv41_sparse_mla_decode 6bdd3d4934: correctness True, S 1.4759x PACK-ONLY<1.5x (min case 1.2768), M 1.5591x E2E-CANDIDATE>=1.5x (min case 1.5039), noise 1.1349
- dsv41_sparse_mla_decode c6cbc1be38: correctness True, S 1.4495x PACK-ONLY<1.5x (min case 1.2493), M 1.5389x E2E-CANDIDATE>=1.5x (min case 1.4795), noise 1.0074

## GPUs (rocm-smi, monitor container)

```
2026-12-04T15:46:14Z
GPU[0]		: Current Socket Graphics Package Power (W): 264.0
GPU[1]		: Current Socket Graphics Package Power (W): 265.0
GPU[2]		: Current Socket Graphics Package Power (W): 260.0
GPU[3]		: Current Socket Graphics Package Power (W): 263.0
GPU[4]		: Current Socket Graphics Package Power (W): 264.0
GPU[5]		: Current Socket Graphics Package Power (W): 263.0
GPU[6]		: Current Socket Graphics Package Power (W): 751.0
GPU[7]		: Current Socket Graphics Package Power (W): 1219.0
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

- monitor: 2026-12-04T15:46:14Z monitor tick (0 min ago)
- remeasure: 2026-12-04T15:41:24Z remeasure idle (5 min ago)
