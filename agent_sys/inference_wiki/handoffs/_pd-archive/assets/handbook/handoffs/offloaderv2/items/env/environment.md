# Environment (placeholder form)

## Hardware
- Per node: 8 x AMD Instinct MI355X (gfx950, 287.98 GiB HBM each), 2 x AMD EPYC 9575F, ~2.7 TiB host RAM (2751 GiB),
  8 x RoCE NICs (ionic), Ubuntu 24.04, kernel 6.8.x, amdgpu 6.14.x (one burst node: kernel 6.8.12, amdgpu 6.16.13).
- Same-node rounds (10-14 .. 10-21): one 8-GPU node, prefill GPU0-3, decode GPU4-7; KV over Mooncake HIP/IPC
  (RDMA not on the path). Each ratio ran on a different node (`<node-A>` .. `<node-K>`), see README.
- Cross-node rounds (10-21): `<prefill-node>` GPU0-3 -> `<decode-node>` GPU0-3, Mooncake RDMA rail i <-> rail i.

## Software
- `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches); sglang `0.5.21.dev20261008+g11b1fb21de`.
- OffloaderV2 = upstream sglang PR #8034, already in the image at `srt/utils/offloader.py` (byte-identical to upstream
  main at the time, includes #41818). Only change: sglang PR #45484 (`create_device_tensor` keeps `is_shuffled`),
  bind-mounted over that file on the PREFILL container only.
- Mooncake transfer engine (image build), aiter (image build) as the MoE backend, triton DSA backends.
- Client: InferenceX AgentX, scenario `inferencex-agentx-mvp`, 3600 s, warmup 10; score =
  `request_metrics.throughput.per_gpu.total_tput_tps`.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}` (architecture `GlmMoeDsaForCausalLM`, DeepSeek-V2 family; 78 decoder layers, 75 MoE
  with 257 experts in w13/w2 (that this includes the aiter-fused shared expert is inferred); quark W4A8 MXFP4 MoE; DSA attention; MTP layer).
- Routed-expert w13+w2 per MoE layer per GPU at TP4 = 1.21 GB (1.129 GiB); all 75 layers 84.7 GiB per GPU.

## Serving configuration (pf90 family)
- 1P1D P4D4; both legs `--tp-size 4 --dp-size 4 --enable-dp-attention --ep-size 1`, `--kv-cache-dtype fp8_e4m3`.
- Prefill: `--mem-fraction-static 0.90`, `--chunked-prefill-size 32768` (global; 8192 per DP rank),
  `--max-running-requests 64`, HiCache `--hicache-size 450 --hicache-write-policy write_through --hicache-io-backend kernel
  --hicache-mem-layout page_first` with `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` (10-21 rounds: GTT host pool,
  sglang PR #42553, 260 GB/rank), no two-batch overlap, no MTP on prefill.
- Decode: `--mem-fraction-static 0.95`, `--max-running-requests 96`, EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61`
  (perf rounds only; correctness rounds ran real acceptance), tokenizer/detokenizer workers 1/1 (C48 rows) or 4/4.
- Router: kv-aware, PD DP-rank affinity on.
- Host memory: HiCache 450 GB x 4 prefill ranks = 1.8 TB pinned, plus the offloaded experts pinned per rank.
