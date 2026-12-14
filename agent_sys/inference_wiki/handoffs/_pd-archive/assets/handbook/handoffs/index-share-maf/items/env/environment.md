# Environment (placeholder form)

## 2026-10-20/21 bisect, diagnosis and fix rounds

| item | value |
|---|---|
| nodes | four 8-GPU nodes, called node-A..node-D here (bisect/debug on node-A and node-B; replicates on node-C, node-D) |
| GPU | AMD Instinct MI355X (gfx950) x 8 per node; GTT `mem_info_gtt_total` 1477 GB/GPU, MemTotal 2.75 TiB on node-A |
| kernel / amdgpu driver / firmware | not captured for these nodes |
| shape | same-node PD 1P1D P4D4: prefill GPU 0-3, decode GPU 4-7; TP4 / DP4 with DP attention on both legs; KV over Mooncake (HIP IPC same node) |
| image | `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches). sglang HEAD `9f5d8712514c2d9dd29c76c6080774db3fd50aa2` (2 commits after upstream `11b1fb21de`) plus an image-local diff (353 lines: DSA backend page-table trim, DSA indexer changes, speculative hook, glm4_moe, prefill, pool_host/mla, serving_responses) |
| runtime overlays (mounted, all rounds) | kv-events publisher non-blocking, MLA forward config, Mooncake connection transfer fix, prefill non-final-chunk event, pool_host GTT HiCache (sglang PR #42553) |
| model | GLM-5.2 MXFP4 (`${MODEL_DIR}`) |
| spec decode | EAGLE 5/1/6 on decode, `SGLANG_SIMULATE_ACC_LEN=3.61` (correctness waived) |
| DSA | triton backends |
| prefill | OffloaderV2 G4 K1 step 1, mem 0.90, GTT HiCache 260 GB/rank, chunk 32768 (65536 in g4n2/g4n2b) |
| decode | mem 0.95, max_running 96, custom all-reduce on (off in g4n4), tokenizer/detokenizer workers 4/4 |
| index_share | `{"index_share_for_mtp_iteration": true}` (false in g4n3/g4n3b) |
| bench | AgentX (InferenceX) C56, 3600 s, warm-up 10/lane; A1 fresh, A2 scored; score = `request_metrics.throughput.per_gpu.total_tput_tps` |
| fix reference | upstream sgl-project/sglang main `93088901fb413e5a81eeb81b675fc21b4adc5b1f` (port target of the patch; compile-checked only); idle path also read at `16eb87c06f` |

## 2026-10-09/10 v0.5.21 bring-up (c44c/c44d/e2d)

Same-node P4D4 on one node, TP4/attn-DP4 both legs, SGLang v0.5.21 image, KV over HIP IPC (XGMI), AgentX C40/C44,
EAGLE 5/1/6, simulated acceptance 3.61.

## 2026-09-18/19 v0.5.19 rounds

| item | value |
|---|---|
| nodes | <prefill-node> -> <decode-node> cross-node, GPUs 2-5 each; a parallel session of ours on P8D8 TP8/DP8 (same image and cluster) |
| OS / driver | Ubuntu 24.04.4, kernel 6.8.0-107, amdgpu driver 6.14.14 |
| sglang | `0.5.19.dev20260917+ga9fb1c3238` |
| shape | 1P1D TP4 / DP4 / EP1 DP attention, `kv_cache_dtype fp8_e4m3`, mem 0.85, chunk 32768; EAGLE 5/1/6 decode only (prefill `speculative_algorithm=None`) |
| DSA | `--dsa-prefill-backend tilelang --dsa-decode-backend tilelang --dsa-topk-backend sgl-kernel`; `SGLANG_OPT_USE_TOPK_V2=false`; `SGLANG_DSA_FUSE_TOPK` unset (True); `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1` |
| model | GLM-5.2 MXFP4: `index_topk=2048`, `index_n_heads=32`, `index_head_dim=128`, 256 routed experts, 64 attention heads, `kv_lora_rank=512` |

## Upstream references

sglang PRs/issues: #45156 (equivalent fix, open 2026-10-27), #45483 (ours, closed as duplicate), #36714 (PD DSA seed
remap for HIP), #38575 (failed candidate fix), #30378 / #30506 (top-k v2 clamp; ROCm forces v2 off), #32209 (PD decode
hang with DP attention + GLM-5.2 MTP, related chain), issues #39517, #37648.
