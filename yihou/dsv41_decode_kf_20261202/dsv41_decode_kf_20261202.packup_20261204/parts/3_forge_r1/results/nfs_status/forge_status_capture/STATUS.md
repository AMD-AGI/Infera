# dsv41 decode KF status 2026-12-03T07:05:56Z (node crsuse2-m2m-v3-121)

| op | phase | anchor | forge events | rounds/KEEP | best mean_case_speedup (Forge search score) | forge.log age | last event |
|---|---|---|---|---|---|---|---|
| dsv41_indexer_decode | 2026-12-03T06:33:58Z WAIT_DATA /mnt/m2m_nobackup/yihou/dsv41 | - | 0 | 0/0 | None | - | -   |
| dsv41_mhc_boundary_decode | 2026-12-03T06:34:42Z ANCHOR_FAIL (anchor dsv41_mhc_boundary_ | FAIL gate 28.402 S:0.8193/M:0.8774 | 0 | 0/0 | None | - | -   |
| dsv41_moe_experts_decode | 2026-12-03T06:33:58Z WAIT_DATA /mnt/m2m_nobackup/yihou/dsv41 | - | 0 | 0/0 | None | - | -   |
| dsv41_mxfp8_gemm_decode | 2026-12-03T06:34:49Z ANCHOR_FAIL (anchor dsv41_mxfp8_gemm_de | FAIL gate 45.0 S:0.9026/M:0.8322 | 0 | 0/0 | None | - | -   |
| dsv41_sparse_mla_decode | 2026-12-03T06:34:52Z ABORTED (anchor failed: dsv41_mxfp8_gem | PASS gate 25.0 S:1.0174/M:1.0217 | 0 | 0/0 | None | - | -   |

## Independent re-measures (GPU 3, sealed workset, base/cand/base interleaved)


## GPUs (rocm-smi, monitor container)

```
2026-12-03T07:05:56Z
GPU[0]		: Current Socket Graphics Package Power (W): 258.0
GPU[1]		: Current Socket Graphics Package Power (W): 256.0
GPU[2]		: Current Socket Graphics Package Power (W): 250.0
GPU[3]		: Current Socket Graphics Package Power (W): 259.0
GPU[4]		: Current Socket Graphics Package Power (W): 256.0
GPU[5]		: Current Socket Graphics Package Power (W): 254.0
GPU[6]		: Current Socket Graphics Package Power (W): 1400.0
GPU[7]		: Current Socket Graphics Package Power (W): 1375.0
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

- monitor: 2026-12-03T07:05:56Z monitor tick (0 min ago)
- remeasure: 2026-12-03T06:33:58Z remeasure idle (32 min ago)
