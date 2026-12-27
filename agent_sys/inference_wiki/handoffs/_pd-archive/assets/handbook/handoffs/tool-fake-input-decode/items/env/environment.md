# Environment (placeholder form)

| Item | Value |
|---|---|
| GPUs | 8x MI355X (gfx950) per node; TP4 rounds used GPUs 0-3 (`HIP_VISIBLE_DEVICES=0,1,2,3`) |
| Nodes | one `<decode-node>` per round (different nodes across 02 / 03 / DPA / AgentX; DPA rounds r20-r24 and r25-r26 on two different nodes) |
| Image | `${IMAGE}` = rocm-llm-bench image on `lmsysorg/sglang:v0.5.18-rocm720-mi35x`, pinned by digest |
| SGLang | `402df1e1e453e1e85ec0f5ac4052d36598cc691a` (a teammate's GLM-5.2 dev fork) + the fake-only patches as read-only bind mounts |
| AITER | `2c71811b32c8ce2e1266aedaec199df7d90f597d` |
| Model | `${MODEL_DIR}` = GLM-5.2-MXFP4 (DSA sparse attention + MLA latent KV, 78 target layers / 21 indexer layers, EAGLE MTP head) |
| KV dtype | fp8_e4m3 |
| Caches | AITER JIT / Triton / TorchInductor / HF caches mounted from `${WORK}` (copied from a previous run of the same image; cold JIT start can exceed 30 min) |
| AgentX client | InferenceX `6d6d296c…`, AIPerf `754356e9…`, isolated Python env inside the workspace |
| Dates | 02: 2026-09-09; 03 and AgentX: 2026-09-10; DPA: 2026-09-15 |

Common server env: `SGLANG_OPT_USE_TOPK_V2=false AITER_USE_FLYDSL_MOE_SORTING=1 SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1
SGLANG_TIMEOUT_KEEP_ALIVE=900`; sim mode adds `SGLANG_SIMULATE_ACC_LEN=3.61 SGLANG_SIMULATE_ACC_METHOD=match-expected
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`.
