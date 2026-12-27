# Recorded environment

| Item | Historical value |
| --- | --- |
| Serving date | November 16, 2026, two distinct nodes |
| GPU, fabric | 2 × 8 MI355X, 288 GiB VRAM per GPU, 8 × Pensando ionic 400G VFs per node, RoCEv2 GID index 1 |
| Driver, host | amdgpu-dkms 6.16.13, Ubuntu 24.04, approximately 2.75 TiB host RAM per node |
| Allocator probe | One MI355X, ROCm 7.2.0, host verbs provider |
| Engine | SGLang 0.5.22 with Infera overlays, base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`, original image source `fdbafb6065dae6d1c53936c7d2cf1f5022a514d0` |
| Model | GLM-5.2-MXFP4, approximately 438 GB, snapshot digest unavailable |
| Workload | InferenceX `918524ff94045b3f091115f1051c22a8588edf2b`, C208, 10 warm-up requests per lane, 3600 s score |
| Prefill | TP1 × PP8, layers `10,10,10,10,10,10,10,8`, memory fraction 0.88, HiCache 250 GB per rank |
| Decode | TP8 / DP8 attention, memory fraction 0.95 |
| Source snapshot | Infera `9391808a66d98615eb6dfcfdb93a6b9e183a08a1`, historical GEM preload prototype |

The historical Docker image ID, tar digest and trace revision were
unavailable. The image used its own ionic provider. The original
configuration checked eleven image base-file checksums. These observations
come from the archived output and original packaging on December 1, 2026.
