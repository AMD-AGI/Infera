# Environment (placeholder form)

## Measurement (2026-10-19) and dataset generation / validation (2026-10-15, 2026-10-19)

| item | value |
|---|---|
| hardware | AMD MI355X x8 (gfx950) burst nodes on `<cluster>`; decode leg on GPUs 4-7 (one NUMA domain) |
| image | `${IMAGE}` = SGLang v0.5.19-based ROCm image + local patches (loaded image id differed from the deployment's, all 72 RootFS layers identical) |
| sglang | `0.5.19.dev20260917+ga9fb1c3238` |
| aiter | `4ad99832823dde2315b361cbd3b54b1c5c12acd5` |
| torch / triton | `2.9.1+rocm7.2.0` / 3.7.0 |
| model | `${MODEL_DIR}` = GLM-5.2-MXFP4 (408 GiB, 78 layers + 1 MTP layer) |
| layout matched | decode leg: TP4 / attention-DP4 / EP1, `moe_a2a=none`, EAGLE steps 5 / draft 6 / topk 1, `SGLANG_SIMULATE_ACC_LEN=3.61`, fp8_e4m3 KV page 64, `attention_backend=dsa`, `dsa_{prefill,decode}_backend=triton`, `dsa_topk_backend=sgl-kernel`, `index_share_for_mtp_iteration=true`, `speculative_attention_mode=prefill`, `--disable-custom-all-reduce`, aiter AR fusion, fused qk-norm-rope, mem 0.85, `max_running_requests 64`, decode graph bs 1..8,10,12,...,64, `max_total_num_tokens 2,226,368` per rank |
| bench | in-process decode bench fork (tool 3 + phase-2 additions; see items/codes/POINTER.md) |
| fib | flashinfer-bench 15618a67, installed `--no-deps` into a target dir; CUPTI stub for ROCm |
| analysis host | any machine with Python 3 stdlib; analyzer < 150 MB RSS, generator ~117 MB peak |

## Later stacks referenced (not used to build the workset)

| use | stack |
|---|---|
| live batch distribution (kfa1 / kfb2 decode logs) | sglang 0.5.22 overlay image, same-node P4D4 pure DPA, AgentX C56, 3600 s, simulated acceptance 3.61 |
| KF task validation (reference vs production, gates) | upstream sglang ROCm v0.5.21 image: sglang 11bfd868, aiter e7d2453, torch 2.9.1+rocm7.2, triton 3.7.0 |

## Secrets

None needed for the workset itself. Model download and the cluster's container registry need their own credentials
(not recorded here).
