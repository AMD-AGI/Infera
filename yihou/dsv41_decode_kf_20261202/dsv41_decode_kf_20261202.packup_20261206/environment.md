# Environment (packup 20261206)

## Part 16 node (openai cluster)
| item | value | source |
|---|---|---|
| host | `smci355-ccs-aus-n04-29` (Compute-DCPT partition), pool job 37659 | `versions.json`, pool events |
| GPUs | AMD Instinct MI355X, 8 on the node; A/B and LOO r3n used GPUs 0-3 (`ROCR_VISIBLE_DEVICES 0,1,2,3`), 4 visible in the container | `versions.json` device_count 4, `env.json` |
| time | 2026-12-05 12:05Z -> 17:31Z UTC | `r3_t3ab.log`, `r3n.log` |
| image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`, registry digest `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`, local Id `sha256:10e5a766c7030cd810a00ebf32e4b57b45e71097f3a021d47f4021160a66c790` | `r3_t3ab_oai.sh`, `container-inspect.json` |
| sglang | 1.0.0.dev20261201+g5d521f0d2a (git 5d521f0d2a2be2b89e813776b07d1a826e1f5014) | `versions.json` |
| aiter (image) | 581579ab51ca26ddd4a08a6aa6aa983a78aaf276 | `env.json` AITER_COMMIT |
| router top-k | aiter main 826369e9a, built in the container as `/cache/aiter_topk_main/jit/module_moe_topk_kfmain.so` | kfov entries, `build_topk_main.log` |
| torch / HIP / ROCm | 2.11.0+rocm10.0.0 / 7.15.26333 / 10.0.0 (in-container) | `versions.json` |
| Forge heads | mhc 3391e7d, smla 5385992, gemm 02f7f9d, moe 43cfc93, indexer 7a52496 | `parts/16_r3_tool3_openai/overlay_ref/rebuild_report.json`, kfov entries |
| infera repo HEAD recorded by tool3 | 02a3ff5f880bb4be0e228e682e2f9b6a4557637a (overlay and kit files untracked there; hashed in each run's `kit_hashes.sha256`) | `git_head.txt` |
| host driver / kernel / RDMA | NOT captured (single-node in-process tool; no RDMA in use) | gap |

All `versions.json` / `env.json` / `container-inspect.json` paths are under
`parts/16_r3_tool3_openai/results/results_oai/t3loo_r3n/work_r3o_copy/work_r3o/iterations/<run>/`.

## Workstation (packing)
`smc300x-ccs-aus-a16-19`, repo `AMD-AGI/Infera` worktree, branch `dev/yihou/dsv41`, HEAD `cd9439778` at pack time.
