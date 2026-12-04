# dsv41 decode KF status 2026-12-03T13:36:10Z (node crsuse2-m2m-v3-233)

| op | phase | anchor | forge events | rounds/KEEP | best mean_case_speedup (Forge search score) | forge.log age | last event |
|---|---|---|---|---|---|---|---|
| dsv41_indexer_decode | 2026-12-03T08:40:31Z FORGE fresh (gate 20.0 dB, 8h, model Cl | PASS-UNANCHORED gate 20.0 note:None | 59 | 9/9 | 1.2073872206417495 | 2 min | 2026-12-03 13:33:47 round_dispatch  |
| dsv41_indexer_decode.v1_oldguard_0715 | 2026-12-03T06:31:14Z WAIT_DATA /mnt/m2m_nobackup/yihou/dsv41 | - | 0 | 0/0 | None | - | -   |
| dsv41_indexer_decode.v2_fp4equal_0713 | 2026-12-03T07:11:05Z ANCHOR_FAIL (correctness run crashed; l | - | 0 | 0/0 | None | - | -   |
| dsv41_indexer_decode.v3_guardpoison_0755 | 2026-12-03T07:14:35Z ANCHOR_FAIL (perf run 1 crashed; logs/a | - | 0 | 0/0 | None | - | -   |
| dsv41_indexer_decode.v4_unordered_0836 | 2026-12-03T07:56:19Z ANCHOR_FAIL (perf run 1 crashed; logs/a | - | 0 | 0/0 | None | - | -   |
| dsv41_mhc_boundary_decode | 2026-12-03T13:15:32Z FORGE_EXIT rc=0 (fresh) | FAIL gate 28.402 S:0.8181/M:0.8752 | 133 | 24/19 | 1.5587445234458792 | 21 min | 2026-12-03 13:15:17 run_terminated  |
| dsv41_moe_experts_decode | 2026-12-03T07:12:52Z FORGE fresh (gate 30.0 dB, 8h, model Cl | PASS gate 30.0 S:1.0022/M:1.0078 | 109 | 19/11 | 1.0588637329912602 | 6 min | 2026-12-03 13:29:45 round_dispatch  |
| dsv41_moe_experts_decode.v1_prefillleak_0655 | 2026-12-03T06:55:48Z FORGE fresh (gate 30.0 dB, 8h, model Cl | PASS gate 30.0 S:1.0221/M:1.0381 | 0 | 0/0 | None | 397 min | -   |
| dsv41_moe_experts_decode.v2_guard60_0705 | 2026-12-03T07:00:06Z FORGE fresh (gate 30.0 dB, 8h, model Cl | PASS gate 30.0 S:1.0121/M:1.0242 | 0 | 0/0 | None | 393 min | -   |
| dsv41_moe_experts_decode.v3_noattr_0712 | 2026-12-03T07:06:44Z FORGE_EXIT rc=1 (fresh) | PASS gate 30.0 S:1.0258/M:1.0322 | 3 | 0/0 | None | 389 min | 2026-12-03 07:06:44 baseline_measured  |
| dsv41_mxfp8_gemm_decode | 2026-12-03T13:26:56Z FORGE_EXIT rc=0 (fresh) | FAIL gate 45.0 S:0.9013/M:0.832 | 129 | 21/9 | 1.0678076004199877 | 9 min | 2026-12-03 13:26:42 run_terminated  |
| dsv41_sparse_mla_decode | 2026-12-03T13:28:32Z FORGE_EXIT rc=0 (fresh) | PASS gate 25.0 S:1.0168/M:1.0195 | 80 | 13/12 | 1.4682724881437978 | 8 min | 2026-12-03 13:28:20 run_terminated  |

## Independent re-measures (GPU 3, sealed workset, base/cand/base interleaved)

- dsv41_indexer_decode 17c781935d: correctness True, S 1.0663x PACK-ONLY<1.5x (min case 0.9972), M 1.1128x PACK-ONLY<1.5x (min case 0.9937), noise 1.2963
- dsv41_indexer_decode 268ce518a8: correctness True, S 1.0967x PACK-ONLY<1.5x (min case 0.9752), M 1.1579x PACK-ONLY<1.5x (min case 1.0204), noise 1.4259
- dsv41_indexer_decode 84a554fa64: correctness True, S 1.0906x PACK-ONLY<1.5x (min case 0.9936), M 1.145x PACK-ONLY<1.5x (min case 1.0003), noise 1.1423
- dsv41_indexer_decode 894edf99bc: correctness True, S 1.1434x PACK-ONLY<1.5x (min case 0.9888), M 1.1946x PACK-ONLY<1.5x (min case 1.0044), noise 1.183
- dsv41_indexer_decode a7ac1795f8: correctness True, S 1.0506x PACK-ONLY<1.5x (min case 0.9905), M 1.1025x PACK-ONLY<1.5x (min case 0.9937), noise 1.0412
- dsv41_indexer_decode a99f06c4cb: correctness True, S 1.0853x PACK-ONLY<1.5x (min case 0.9988), M 1.1348x PACK-ONLY<1.5x (min case 0.9961), noise 1.2891
- dsv41_indexer_decode b3272fab6a: correctness True, S 1.023x PACK-ONLY<1.5x (min case 0.993), M 1.0133x PACK-ONLY<1.5x (min case 0.9924), noise 1.0412
- dsv41_indexer_decode ba22f52be6: correctness True, S 1.095x PACK-ONLY<1.5x (min case 0.9945), M 1.1409x PACK-ONLY<1.5x (min case 0.9844), noise 1.3215
- dsv41_indexer_decode d27713d34b: correctness True, S 1.1198x PACK-ONLY<1.5x (min case 0.9864), M 1.1557x PACK-ONLY<1.5x (min case 0.9835), noise 1.299
- dsv41_mhc_boundary_decode 093cb8067f: correctness True, S 1.1422x PACK-ONLY<1.5x (min case 1.1253), M 1.2678x PACK-ONLY<1.5x (min case 1.2515), noise 1.0398
- dsv41_mhc_boundary_decode 0a67f944bb: correctness True, S 1.2397x PACK-ONLY<1.5x (min case 1.1583), M 1.291x PACK-ONLY<1.5x (min case 1.2667), noise 1.1071
- dsv41_mhc_boundary_decode 27a3e5fe4c: correctness True, S 1.3594x PACK-ONLY<1.5x (min case 1.2821), M 1.4254x PACK-ONLY<1.5x (min case 1.3606), noise 1.0673
- dsv41_mhc_boundary_decode 42895b373c: correctness True, S 1.319x PACK-ONLY<1.5x (min case 1.1866), M 1.294x PACK-ONLY<1.5x (min case 1.2728), noise 1.1101
- dsv41_mhc_boundary_decode 4d78334950: correctness True, S 1.3787x PACK-ONLY<1.5x (min case 1.3079), M 1.4241x PACK-ONLY<1.5x (min case 1.361), noise 1.0643
- dsv41_mhc_boundary_decode 5400da1757: correctness True, S 1.3794x PACK-ONLY<1.5x (min case 1.3078), M 1.4407x PACK-ONLY<1.5x (min case 1.4051), noise 1.1002
- dsv41_mhc_boundary_decode 57e81e9780: correctness True, S 1.2854x PACK-ONLY<1.5x (min case 1.1826), M 1.2923x PACK-ONLY<1.5x (min case 1.2713), noise 1.1158
- dsv41_mhc_boundary_decode 700cafa704: correctness True, S 1.08x PACK-ONLY<1.5x (min case 1.0608), M 1.1303x PACK-ONLY<1.5x (min case 1.1078), noise 1.1281
- dsv41_mhc_boundary_decode 73635678c2: correctness True, S 1.2622x PACK-ONLY<1.5x (min case 1.1813), M 1.2912x PACK-ONLY<1.5x (min case 1.267), noise 1.0656
- dsv41_mhc_boundary_decode 785616195e: correctness True, S 1.3067x PACK-ONLY<1.5x (min case 1.1864), M 1.2945x PACK-ONLY<1.5x (min case 1.2728), noise 1.1188
- dsv41_mhc_boundary_decode 78c6da9389: correctness True, S 1.4852x PACK-ONLY<1.5x (min case 1.3801), M 1.4876x PACK-ONLY<1.5x (min case 1.4195), noise 1.0391
- dsv41_mhc_boundary_decode 90fea68a4b: correctness True, S 1.3878x PACK-ONLY<1.5x (min case 1.1842), M 1.4613x PACK-ONLY<1.5x (min case 1.4109), noise 1.4025
- dsv41_mhc_boundary_decode aa2ac7e6b9: correctness True, S 1.1468x PACK-ONLY<1.5x (min case 1.11), M 1.1875x PACK-ONLY<1.5x (min case 1.169), noise 1.1099
- dsv41_mhc_boundary_decode bcf6d6246e: correctness True, S 1.2209x PACK-ONLY<1.5x (min case 1.1559), M 1.2925x PACK-ONLY<1.5x (min case 1.2706), noise 1.0813
- dsv41_mhc_boundary_decode bd6b9b875d: correctness True, S 1.58x E2E-CANDIDATE>=1.5x (min case 1.3754), M 1.4867x PACK-ONLY<1.5x (min case 1.4197), noise 1.1045
- dsv41_mhc_boundary_decode c744f22e48: correctness True, S 1.1508x PACK-ONLY<1.5x (min case 1.1005), M 1.169x PACK-ONLY<1.5x (min case 1.153), noise 1.0481
- dsv41_mhc_boundary_decode e2964cf057: correctness True, S 1.4138x PACK-ONLY<1.5x (min case 1.3368), M 1.4595x PACK-ONLY<1.5x (min case 1.4133), noise 1.2814
- dsv41_mhc_boundary_decode e6ac9a1820: correctness True, S 1.3356x PACK-ONLY<1.5x (min case 1.2677), M 1.3751x PACK-ONLY<1.5x (min case 1.3089), noise 1.0847
- dsv41_mhc_boundary_decode ecb95f9ffd: correctness True, S 1.1724x PACK-ONLY<1.5x (min case 1.1352), M 1.2939x PACK-ONLY<1.5x (min case 1.2737), noise 1.1028
- dsv41_moe_experts_decode 0a8cacc22c: correctness True, S 1.0409x PACK-ONLY<1.5x (min case 1.0076), M 1.0505x PACK-ONLY<1.5x (min case 1.0138), noise 1.35
- dsv41_moe_experts_decode 0b9aec06dc: correctness True, S 1.0443x PACK-ONLY<1.5x (min case 0.9958), M 1.0522x PACK-ONLY<1.5x (min case 1.0266), noise 1.2504
- dsv41_moe_experts_decode 1ec608eb26: correctness True, S 1.0553x PACK-ONLY<1.5x (min case 1.0085), M 1.0618x PACK-ONLY<1.5x (min case 1.0149), noise 1.3906
- dsv41_moe_experts_decode 63e9d2a4eb: correctness True, S 1.0247x PACK-ONLY<1.5x (min case 0.9849), M 1.037x PACK-ONLY<1.5x (min case 1.005), noise 1.2624
- dsv41_moe_experts_decode 7a15666553: correctness True, S 1.0413x PACK-ONLY<1.5x (min case 1.008), M 1.0582x PACK-ONLY<1.5x (min case 1.0162), noise 1.2861
- dsv41_moe_experts_decode 7fb29a1c6c: correctness True, S 1.0127x PACK-ONLY<1.5x (min case 0.9534), M 0.9962x PACK-ONLY<1.5x (min case 0.9142), noise 1.2156
- dsv41_moe_experts_decode 8578ed7e4b: correctness True, S 1.0212x PACK-ONLY<1.5x (min case 0.9864), M 1.0078x PACK-ONLY<1.5x (min case 0.9758), noise 1.237
- dsv41_moe_experts_decode 9514fa4f39: correctness True, S 1.0559x PACK-ONLY<1.5x (min case 1.0068), M 1.0599x PACK-ONLY<1.5x (min case 1.0246), noise 1.4319
- dsv41_moe_experts_decode 9b32018c36: correctness True, S 1.0541x PACK-ONLY<1.5x (min case 1.0351), M 1.0704x PACK-ONLY<1.5x (min case 1.0393), noise 1.2664
- dsv41_moe_experts_decode d10ba5daaf: correctness True, S 1.0176x PACK-ONLY<1.5x (min case 0.9521), M 1.0039x PACK-ONLY<1.5x (min case 0.9208), noise 1.2837
- dsv41_moe_experts_decode e21fba9c5c: correctness True, S 1.0438x PACK-ONLY<1.5x (min case 0.9701), M 1.0579x PACK-ONLY<1.5x (min case 1.0179), noise 1.3106
- dsv41_moe_experts_decode e65b0858aa: correctness True, S 1.0067x PACK-ONLY<1.5x (min case 0.9901), M 1.0071x PACK-ONLY<1.5x (min case 1.0016), noise 1.253
- dsv41_mxfp8_gemm_decode 1a856506b5: correctness True, S 1.0462x PACK-ONLY<1.5x (min case 0.9849), M 1.0897x PACK-ONLY<1.5x (min case 1.0006), noise 1.4303
- dsv41_mxfp8_gemm_decode 264bf67df2: correctness True, S 1.0505x PACK-ONLY<1.5x (min case 0.9508), M 1.0935x PACK-ONLY<1.5x (min case 0.9714), noise 1.4028
- dsv41_mxfp8_gemm_decode 26b766be81: correctness True, S 1.0231x PACK-ONLY<1.5x (min case 0.9841), M 1.0309x PACK-ONLY<1.5x (min case 0.9925), noise 1.2378
- dsv41_mxfp8_gemm_decode 38447ec78c: correctness True, S 1.0343x PACK-ONLY<1.5x (min case 0.9858), M 1.033x PACK-ONLY<1.5x (min case 0.9879), noise 1.1859
- dsv41_mxfp8_gemm_decode 611efb3c3a: correctness True, S 1.0464x PACK-ONLY<1.5x (min case 0.9856), M 1.075x PACK-ONLY<1.5x (min case 0.9828), noise 1.4971
- dsv41_mxfp8_gemm_decode 9cebddd3ec: correctness True, S 1.0394x PACK-ONLY<1.5x (min case 0.9435), M 1.0522x PACK-ONLY<1.5x (min case 0.9651), noise 1.5765
- dsv41_mxfp8_gemm_decode b7a162304f: correctness True, S 1.0447x PACK-ONLY<1.5x (min case 0.9396), M 1.0643x PACK-ONLY<1.5x (min case 0.9924), noise 1.5939
- dsv41_mxfp8_gemm_decode e82ad13c79: correctness True, S 1.0458x PACK-ONLY<1.5x (min case 0.9758), M 1.0566x PACK-ONLY<1.5x (min case 0.9963), noise 1.3446
- dsv41_mxfp8_gemm_decode f9d6186905: correctness True, S 1.0287x PACK-ONLY<1.5x (min case 0.9849), M 1.0316x PACK-ONLY<1.5x (min case 0.9861), noise 1.272
- dsv41_sparse_mla_decode 1c6b63a207: correctness True, S 1.383x PACK-ONLY<1.5x (min case 1.2124), M 1.4901x PACK-ONLY<1.5x (min case 1.4577), noise 1.1436
- dsv41_sparse_mla_decode 3c7b36c4a1: correctness True, S 1.3376x PACK-ONLY<1.5x (min case 1.1585), M 1.384x PACK-ONLY<1.5x (min case 1.3308), noise 1.1722
- dsv41_sparse_mla_decode 3f896e5f31: correctness True, S 1.1149x PACK-ONLY<1.5x (min case 1.0375), M 1.2732x PACK-ONLY<1.5x (min case 1.2305), noise 1.1295
- dsv41_sparse_mla_decode 5ad5e7fe77: correctness True, S 1.0874x PACK-ONLY<1.5x (min case 0.9736), M 1.0454x PACK-ONLY<1.5x (min case 0.9942), noise 1.6235
- dsv41_sparse_mla_decode 5bb3133150: correctness True, S 1.1318x PACK-ONLY<1.5x (min case 1.0358), M 1.2772x PACK-ONLY<1.5x (min case 1.2412), noise 1.1197
- dsv41_sparse_mla_decode 84a287a63f: correctness True, S 1.3882x PACK-ONLY<1.5x (min case 1.2142), M 1.4808x PACK-ONLY<1.5x (min case 1.3843), noise 1.1888
- dsv41_sparse_mla_decode 8b15778f96: correctness True, S 1.159x PACK-ONLY<1.5x (min case 1.0359), M 1.2733x PACK-ONLY<1.5x (min case 1.2391), noise 1.1362
- dsv41_sparse_mla_decode 99cb7c5766: correctness True, S 1.1115x PACK-ONLY<1.5x (min case 1.0345), M 1.1232x PACK-ONLY<1.5x (min case 1.0972), noise 1.1452
- dsv41_sparse_mla_decode a9c8ab63f4: correctness True, S 1.179x PACK-ONLY<1.5x (min case 1.0357), M 1.2753x PACK-ONLY<1.5x (min case 1.2539), noise 1.1197
- dsv41_sparse_mla_decode aecdb41a04: correctness True, S 1.2219x PACK-ONLY<1.5x (min case 1.0384), M 1.276x PACK-ONLY<1.5x (min case 1.2389), noise 1.2216
- dsv41_sparse_mla_decode d5cee1ba38: correctness True, S 1.3023x PACK-ONLY<1.5x (min case 1.0871), M 1.2219x PACK-ONLY<1.5x (min case 1.1686), noise 1.245

## GPUs (rocm-smi, monitor container)

```
2026-12-03T13:36:10Z
GPU[0]		: Current Socket Graphics Package Power (W): 266.0
GPU[1]		: Current Socket Graphics Package Power (W): 264.0
GPU[2]		: Current Socket Graphics Package Power (W): 269.0
GPU[3]		: Current Socket Graphics Package Power (W): 263.0
GPU[4]		: Current Socket Graphics Package Power (W): 264.0
GPU[5]		: Current Socket Graphics Package Power (W): 265.0
GPU[6]		: Current Socket Graphics Package Power (W): 1399.0
GPU[7]		: Current Socket Graphics Package Power (W): 1353.0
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

- monitor: 2026-12-03T13:36:10Z monitor tick (0 min ago)
- remeasure: 2026-12-03T13:31:00Z remeasure idle (5 min ago)
