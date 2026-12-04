# dsv41 decode KF status 2026-12-03T23:42:23Z (node crsuse2-m2m-v3-233)

| op | phase | anchor | forge events | rounds/KEEP | best mean_case_speedup (Forge search score) | forge.log age | last event |
|---|---|---|---|---|---|---|---|
| dsv41_indexer_decode | 2026-12-03T17:21:00Z FORGE fresh (gate 20.0 dB, 8h, model Cl | PASS-UNANCHORED gate 20.0 note:None | 56 | 7/3 | 1.0721096118185462 | 31 min | 2026-12-03 22:57:22 round_dispatch  |
| dsv41_indexer_decode.r2a_gitdata_1725 | 2026-12-03T15:48:06Z FORGE fresh (gate 20.0 dB, 8h, model Cl | PASS-UNANCHORED gate 20.0 note:None | 12 | 0/0 | None | 386 min | 2026-12-03 17:05:06 round_dispatch  |
| dsv41_mhc_boundary_decode | 2026-12-03T23:09:53Z FORGE_EXIT rc=0 (fresh) | FAIL gate 28.402 S:0.8172/M:0.8759 | 99 | 17/16 | 1.1432261813344464 | 32 min | 2026-12-03 23:09:53 run_terminated  |
| dsv41_moe_experts_decode | 2026-12-03T15:38:40Z FORGE fresh (gate 30.0 dB, 8h, model Cl | PASS gate 30.0 S:1.0196/M:1.0315 | 115 | 19/8 | 1.0977918718941622 | 33 min | 2026-12-03 22:58:50 round_dispatch  |
| dsv41_mxfp8_gemm_decode | 2026-12-03T22:53:01Z FORGE_EXIT rc=0 (fresh) | FAIL gate 45.0 S:0.9005/M:0.8287 | 128 | 22/14 | 1.0924221328069326 | 49 min | 2026-12-03 22:52:46 run_terminated  |
| dsv41_sparse_mla_decode | 2026-12-03T22:52:47Z FORGE_EXIT rc=0 (fresh) | PASS gate 25.0 S:1.0154/M:1.0199 | 81 | 12/6 | 1.0270028281086037 | 50 min | 2026-12-03 22:52:34 run_terminated  |

## Independent re-measures (GPU 3, sealed workset, base/cand/base interleaved)

- dsv41_indexer_decode 426a60fdc8: correctness True, S 1.147x PACK-ONLY<1.5x (min case 0.9746), M 1.2111x PACK-ONLY<1.5x (min case 0.9906), noise 1.2188
- dsv41_indexer_decode 607d64cd71: correctness True, S 1.2271x PACK-ONLY<1.5x (min case 1.0406), M 1.3221x PACK-ONLY<1.5x (min case 1.1014), noise 1.3387
- dsv41_indexer_decode 6a40c052b7: correctness True, S 1.2018x PACK-ONLY<1.5x (min case 1.0186), M 1.301x PACK-ONLY<1.5x (min case 1.0712), noise 1.3871
- dsv41_indexer_decode 6b6e90881a: correctness True, S 1.1487x PACK-ONLY<1.5x (min case 0.9876), M 1.2088x PACK-ONLY<1.5x (min case 0.9937), noise 1.2577
- dsv41_indexer_decode e07b5bd427: correctness True, S 1.203x PACK-ONLY<1.5x (min case 1.0065), M 1.2948x PACK-ONLY<1.5x (min case 1.0645), noise 1.3888
- dsv41_mhc_boundary_decode 0b7b7ff4cc: correctness True, S 1.7602x E2E-CANDIDATE>=1.5x (min case 1.6363), M 1.7421x E2E-CANDIDATE>=1.5x (min case 1.6875), noise 1.0948
- dsv41_mhc_boundary_decode 2341a200db: correctness True, S 1.6945x E2E-CANDIDATE>=1.5x (min case 1.5262), M 1.6723x E2E-CANDIDATE>=1.5x (min case 1.5921), noise 1.1046
- dsv41_mhc_boundary_decode 2a866e1b69: correctness True, S 1.713x E2E-CANDIDATE>=1.5x (min case 1.5684), M 1.6904x E2E-CANDIDATE>=1.5x (min case 1.5961), noise 1.1142
- dsv41_mhc_boundary_decode 2c9e3955f1: correctness True, S 1.6324x E2E-CANDIDATE>=1.5x (min case 1.4669), M 1.612x E2E-CANDIDATE>=1.5x (min case 1.5638), noise 1.0916
- dsv41_mhc_boundary_decode 309312300e: correctness True, S 1.5828x E2E-CANDIDATE>=1.5x (min case 1.3822), M 1.487x PACK-ONLY<1.5x (min case 1.4191), noise 1.0397
- dsv41_mhc_boundary_decode 84ea1c0940: correctness True, S 1.7036x E2E-CANDIDATE>=1.5x (min case 1.5238), M 1.6694x E2E-CANDIDATE>=1.5x (min case 1.5847), noise 1.0842
- dsv41_mhc_boundary_decode 8ddff47a69: correctness True, S 1.6654x E2E-CANDIDATE>=1.5x (min case 1.4841), M 1.6257x E2E-CANDIDATE>=1.5x (min case 1.5759), noise 1.0429
- dsv41_mhc_boundary_decode bfe88b510b: correctness True, S 1.6006x E2E-CANDIDATE>=1.5x (min case 1.4032), M 1.5099x E2E-CANDIDATE>=1.5x (min case 1.4417), noise 1.0848
- dsv41_mhc_boundary_decode c790892434: correctness True, S 1.7315x E2E-CANDIDATE>=1.5x (min case 1.6088), M 1.7231x E2E-CANDIDATE>=1.5x (min case 1.6062), noise 1.0469
- dsv41_mhc_boundary_decode c921e6307a: correctness True, S 1.7561x E2E-CANDIDATE>=1.5x (min case 1.6313), M 1.7233x E2E-CANDIDATE>=1.5x (min case 1.6048), noise 1.0709
- dsv41_mhc_boundary_decode cb20e9b1b6: correctness True, S 1.6064x E2E-CANDIDATE>=1.5x (min case 1.4089), M 1.5132x E2E-CANDIDATE>=1.5x (min case 1.4462), noise 1.0678
- dsv41_mhc_boundary_decode cc75c34e5e: correctness True, S 1.7562x E2E-CANDIDATE>=1.5x (min case 1.631), M 1.7387x E2E-CANDIDATE>=1.5x (min case 1.6857), noise 1.0661
- dsv41_mhc_boundary_decode d472ea3467: correctness True, S 1.7808x E2E-CANDIDATE>=1.5x (min case 1.6252), M 1.7448x E2E-CANDIDATE>=1.5x (min case 1.6901), noise 1.077
- dsv41_mhc_boundary_decode d66164334e: correctness True, S 1.7207x E2E-CANDIDATE>=1.5x (min case 1.5685), M 1.704x E2E-CANDIDATE>=1.5x (min case 1.605), noise 1.0754
- dsv41_mhc_boundary_decode e1e5921dbe: correctness True, S 1.7645x E2E-CANDIDATE>=1.5x (min case 1.6277), M 1.7491x E2E-CANDIDATE>=1.5x (min case 1.6973), noise 1.0608
- dsv41_mhc_boundary_decode e5763ef5ad: correctness True, S 1.6046x E2E-CANDIDATE>=1.5x (min case 1.4049), M 1.5145x E2E-CANDIDATE>=1.5x (min case 1.4495), noise 1.1056
- dsv41_moe_experts_decode 2c098fac19: correctness True, S 1.0678x PACK-ONLY<1.5x (min case 1.0319), M 1.0773x PACK-ONLY<1.5x (min case 1.0503), noise 1.525
- dsv41_moe_experts_decode 2e9af7b5ab: correctness True, S 1.0903x PACK-ONLY<1.5x (min case 1.0634), M 1.0703x PACK-ONLY<1.5x (min case 1.0345), noise 1.2177
- dsv41_moe_experts_decode 4f8c95ac90: correctness True, S 1.1389x PACK-ONLY<1.5x (min case 1.1047), M 1.1262x PACK-ONLY<1.5x (min case 1.0894), noise 1.2503
- dsv41_moe_experts_decode 7bd1e42e3c: correctness True, S 1.1366x PACK-ONLY<1.5x (min case 1.0924), M 1.1251x PACK-ONLY<1.5x (min case 1.0955), noise 1.298
- dsv41_moe_experts_decode 8854e13d3f: correctness True, S 1.1391x PACK-ONLY<1.5x (min case 1.1022), M 1.1387x PACK-ONLY<1.5x (min case 1.1214), noise 1.1753
- dsv41_moe_experts_decode 8edb015b8c: correctness True, S 1.1436x PACK-ONLY<1.5x (min case 1.1028), M 1.1358x PACK-ONLY<1.5x (min case 1.101), noise 1.2188
- dsv41_moe_experts_decode 97b6aa9d0f: correctness True, S 1.1514x PACK-ONLY<1.5x (min case 1.1045), M 1.142x PACK-ONLY<1.5x (min case 1.1189), noise 1.3981
- dsv41_moe_experts_decode a2191e282f: correctness True, S 1.1266x PACK-ONLY<1.5x (min case 1.0883), M 1.0975x PACK-ONLY<1.5x (min case 1.067), noise 1.2193
- dsv41_moe_experts_decode ab959edf58: correctness True, S 1.0855x PACK-ONLY<1.5x (min case 1.0592), M 1.0752x PACK-ONLY<1.5x (min case 1.0396), noise 1.392
- dsv41_mxfp8_gemm_decode 2893918934: correctness True, S 1.1296x PACK-ONLY<1.5x (min case 0.9978), M 1.1628x PACK-ONLY<1.5x (min case 0.9878), noise 1.4257
- dsv41_mxfp8_gemm_decode 2ccd53e415: correctness True, S 1.1097x PACK-ONLY<1.5x (min case 0.9781), M 1.1517x PACK-ONLY<1.5x (min case 0.9975), noise 1.4252
- dsv41_mxfp8_gemm_decode 4b8bcf3337: correctness True, S 1.1366x PACK-ONLY<1.5x (min case 1.0035), M 1.1578x PACK-ONLY<1.5x (min case 0.9963), noise 1.4988
- dsv41_mxfp8_gemm_decode 5931cbf9b0: correctness True, S 1.1281x PACK-ONLY<1.5x (min case 0.9989), M 1.1501x PACK-ONLY<1.5x (min case 0.998), noise 1.3853
- dsv41_mxfp8_gemm_decode 702fe56bc9: correctness True, S 1.0703x PACK-ONLY<1.5x (min case 0.9944), M 1.104x PACK-ONLY<1.5x (min case 0.9952), noise 1.4138
- dsv41_mxfp8_gemm_decode 80a1c28964: correctness True, S 1.0707x PACK-ONLY<1.5x (min case 0.9882), M 1.1063x PACK-ONLY<1.5x (min case 0.9963), noise 1.482
- dsv41_mxfp8_gemm_decode 812f667ec8: correctness True, S 1.113x PACK-ONLY<1.5x (min case 0.992), M 1.1533x PACK-ONLY<1.5x (min case 0.9975), noise 1.3394
- dsv41_mxfp8_gemm_decode 950c607faf: correctness True, S 1.1426x PACK-ONLY<1.5x (min case 1.001), M 1.1648x PACK-ONLY<1.5x (min case 0.9935), noise 1.5176
- dsv41_mxfp8_gemm_decode a2e19a009e: correctness True, S 1.1353x PACK-ONLY<1.5x (min case 0.9947), M 1.1623x PACK-ONLY<1.5x (min case 0.9968), noise 1.4273
- dsv41_mxfp8_gemm_decode a98d5ccfba: correctness True, S 1.0744x PACK-ONLY<1.5x (min case 0.9512), M 1.1444x PACK-ONLY<1.5x (min case 0.9815), noise 1.3441
- dsv41_mxfp8_gemm_decode beb5d72c42: correctness True, S 1.0604x PACK-ONLY<1.5x (min case 0.9866), M 1.0914x PACK-ONLY<1.5x (min case 0.9938), noise 1.4526
- dsv41_mxfp8_gemm_decode c178189c16: correctness True, S 1.096x PACK-ONLY<1.5x (min case 0.9959), M 1.1449x PACK-ONLY<1.5x (min case 0.9974), noise 1.3983
- dsv41_mxfp8_gemm_decode c211cd87dc: correctness True, S 1.0776x PACK-ONLY<1.5x (min case 0.9724), M 1.1144x PACK-ONLY<1.5x (min case 1.0007), noise 1.4394
- dsv41_mxfp8_gemm_decode dada034dde: correctness True, S 1.114x PACK-ONLY<1.5x (min case 0.9761), M 1.1533x PACK-ONLY<1.5x (min case 0.9975), noise 1.1928
- dsv41_mxfp8_gemm_decode edbc087c32: correctness True, S 1.055x PACK-ONLY<1.5x (min case 0.9661), M 1.093x PACK-ONLY<1.5x (min case 0.9964), noise 1.4044
- dsv41_sparse_mla_decode 192fcc7417: correctness True, S 1.4355x PACK-ONLY<1.5x (min case 1.2494), M 1.4925x PACK-ONLY<1.5x (min case 1.4576), noise 1.1864
- dsv41_sparse_mla_decode 50e98d4045: correctness True, S 1.4466x PACK-ONLY<1.5x (min case 1.2471), M 1.4924x PACK-ONLY<1.5x (min case 1.4601), noise 1.1665
- dsv41_sparse_mla_decode 5f7c73f35c: correctness True, S 1.4331x PACK-ONLY<1.5x (min case 1.2431), M 1.4923x PACK-ONLY<1.5x (min case 1.4587), noise 1.2254
- dsv41_sparse_mla_decode 7b5c3b4349: correctness True, S 1.444x PACK-ONLY<1.5x (min case 1.2492), M 1.5331x E2E-CANDIDATE>=1.5x (min case 1.4831), noise 1.2234
- dsv41_sparse_mla_decode 7c59eef270: correctness True, S 1.4486x PACK-ONLY<1.5x (min case 1.2464), M 1.5361x E2E-CANDIDATE>=1.5x (min case 1.4778), noise 1.1837
- dsv41_sparse_mla_decode a7c002f434: correctness True, S 1.423x PACK-ONLY<1.5x (min case 1.214), M 1.4933x PACK-ONLY<1.5x (min case 1.4592), noise 1.0173
- dsv41_sparse_mla_decode c1ecc27461: correctness True, S 1.4502x PACK-ONLY<1.5x (min case 1.2493), M 1.5322x E2E-CANDIDATE>=1.5x (min case 1.4739), noise 1.1516

## GPUs (rocm-smi, monitor container)

```
2026-12-03T23:42:23Z
GPU[0]		: Current Socket Graphics Package Power (W): 306.0
GPU[1]		: Current Socket Graphics Package Power (W): 307.0
GPU[2]		: Current Socket Graphics Package Power (W): 309.0
GPU[3]		: Current Socket Graphics Package Power (W): 304.0
GPU[4]		: Current Socket Graphics Package Power (W): 263.0
GPU[5]		: Current Socket Graphics Package Power (W): 263.0
GPU[6]		: Current Socket Graphics Package Power (W): 259.0
GPU[7]		: Current Socket Graphics Package Power (W): 261.0
GPU[0]		: GPU use (%): 0
GPU[1]		: GPU use (%): 0
GPU[2]		: GPU use (%): 0
GPU[3]		: GPU use (%): 0
GPU[4]		: GPU use (%): 0
GPU[5]		: GPU use (%): 0
GPU[6]		: GPU use (%): 0
GPU[7]		: GPU use (%): 0
GPU[0]		: GPU Memory Allocated (VRAM%): 85
GPU[0]		: GPU Memory Read/Write Activity (%): 0
GPU[0]		: Memory Activity: N/A
GPU[0]		: Not supported on the given system
GPU[1]		: GPU Memory Allocated (VRAM%): 85
GPU[1]		: GPU Memory Read/Write Activity (%): 0
GPU[1]		: Memory Activity: N/A
GPU[1]		: Not supported on the given system
GPU[2]		: GPU Memory Allocated (VRAM%): 85
GPU[2]		: GPU Memory Read/Write Activity (%): 0
GPU[2]		: Memory Activity: N/A
GPU[2]		: Not supported on the given system
GPU[3]		: GPU Memory Allocated (VRAM%): 85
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

- monitor: 2026-12-03T23:42:23Z monitor tick (0 min ago)
- remeasure: 2026-12-03T23:14:24Z remeasure dsv41_mhc_boundary_decode 9c51a1a83b3cffadfd27d81690638df2540019cd (28 min ago)
