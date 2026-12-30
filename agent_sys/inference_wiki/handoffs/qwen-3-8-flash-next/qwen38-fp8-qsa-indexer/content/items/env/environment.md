# Recorded environment

Evidence window (UTC): 2026-12-22 (KV sizing prediction) to 2026-12-23 (boots, gates and the fork PR #75 merge).

## Platform

- Accelerator: AMD Instinct MI455X (CDNA 5, ROCm target gfx1250). Each boot or gate used one GPU of a four-GPU node. Node aliases: node-b ran the boot pair and the candidate-stack gate; node-c ran the later-config gate. The GPU index is recorded in the excerpts.
- Image: `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220@sha256:1bb01d4c8e492104dd9ae0625de16c5fac5722861ebbe029c020da5fa09efaf1`; run metadata records torch 2.12.0+rocm10.1.0, amd-aiter 0.1.31.dev467+ge279372e3 and triton 3.9.0. The SGLang `python/` tree of each arm was mounted over the image's copy.
- Model: `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` at revision bd6e49d9, served from a local mirror of the same files (`$MODEL_DIR`).
- Shape: SGLang, one aggregated TP1 instance per GPU, admission 192.

## Trees (team fork `xiaobochen-amd/sglang`, branch `mi455_qwen38`)

- FP8 indexer patch (three files, inert with the flag off): the CUDA-only guard in the Qwen model override also accepts HIP behind an opt-in environment variable (`<local-knob:hip-fp8-indexer-opt-in>`); fp8 tensors reach the fused indexer-prep JIT kernels as uint8 views on ROCm; the ROCm fp8 store encodes OCP e4m3 with `v_cvt_pk_fp8_f32` (round to nearest even), clamped to +-448, NaN kept. The merged form is fork PR #75 (merge commit 8fcc2229a5, 2026-12-23), which replaces the opt-in variable with a gfx1250 platform check.
- Boot pair and its gates: fork head 318e07c8 with the hyper-connection (HC) mix row-threshold patch and the FP8 indexer patch; four kernel switches of that head (`SGLANG_QWEN38_OPT_SPARSE_DECODE`, `SGLANG_QWEN38_OPT_QSA_INDEXER`, `SGLANG_ROCM_HC_MIX_GLUON`, `SGLANG_ROCM_HC_COMBINE_DEFER`); device Mamba pool 768; HiCache 40. The two arms differ only in `--qsa-indexer-dtype fp8_e4m3` and the opt-in variable (node-b, GPU 3 without the flag, GPU 2 with it).
- Candidate stack: fork head 318e07c8 with the HC threshold patch, the host-only Mamba checkpoint patch (merged later as fork PR #74), three KernelForge decode-kernel ports (GDN, QSA, HC) and the FP8 indexer patch; device Mamba pool 480 with host-only checkpoints and a 110 GB host Mamba share; the four kernel switches; HC decode rows 640:768 (`<local-knob:hc-decode-rows>`). Gated at HiCache 200.
- Later config: the candidate stack with HiCache 450 and prefill-decode interval 10.

## Server settings shared by the boots and gates

Page 64, `--kv-cache-dtype fp8_e4m3`, `--speculative-draft-kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.88`, `--chunked-prefill-size 16384`, `--max-running-requests 192`, MTP NEXTN (3 steps, top-k 1, 4 draft tokens), `--hybrid-cache-checkpoints-level 3` with 2 Mamba states per path, `--schedule-policy shortest-prefill-first`, prefill-decode interval 6 (10 on the later config) with minimum batch 44, `--scheduler-recv-interval 1`, `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`, and the HC threshold served at 256 rows (`<local-knob:hc-mix-prefill-row-threshold>=256`). Knob lines: [boot without the flag](../artifacts/003-boot-bf16-indexer-knobs.txt), [boot with the flag](../artifacts/004-boot-fp8-indexer-knobs.txt), [candidate stack](../artifacts/009-candidate-stack-knobs.txt), [later config](../artifacts/015-later-stack-knobs.txt).

## Gates

All gates use real acceptance: InferenceX lm-eval GSM8K chat 5-shot at concurrency 192 (1,319 questions), and a multi-needle test with 8 planted facts per prompt at 16k, 48k, 96k and 160k tokens (200k added on the later config), 5 depths and 2 seeds at concurrency 4. Trace and harness for the related serving runs: `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc`, InferenceX 125c038b with agentx-harness 1.0.14, AgentX FAST (1,200 s window, one warmup per lane) with simulated MTP acceptance 2.32.

Exact historical site, allocation and credentials omitted. Source evidence and pinned settings identify the examined environment.
