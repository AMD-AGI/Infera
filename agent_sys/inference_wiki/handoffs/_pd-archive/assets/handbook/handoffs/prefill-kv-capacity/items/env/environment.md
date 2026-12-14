# Environment (placeholder form)

## Hardware
- Per node: 8 x AMD Instinct MI355X (gfx950, 287.98 GiB HBM each), 8 x RoCE NICs (ionic), 2.7 TiB host DRAM.
- Same-node rounds (2026-10-12 .. 10-14, the KV-vs-score series): one 8-GPU node per round, prefill GPU0-3, decode
  GPU4-7, KV over Mooncake HIP/IPC. Each arm ran on a different node (`<node-A>` .. `<node-D>`); one candidate node was
  rejected for HBM ECC errors.
- Cross-node rounds (10-21 onward): `<prefill-node>` -> `<decode-node>`, Mooncake RDMA rail i <-> rail i.
- Teammate shapes (second-hand): P8D8 cross-node and 3P1D / 2P1D on `<cluster>`.

## Software
- `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches), sglang `0.5.21.dev20261008+g11b1fb21de`, for the
  same-node series; a v0.5.22-based `${IMAGE}` for the final 4+4 stack (llr37 / llr53).
- Mooncake transfer engine (image build), aiter MoE backend, triton DSA backend.
- Client: InferenceX AgentX (aiperf, scenario `inferencex-agentx-mvp`), 3600 s scored window, warmup 10 per lane;
  score = `request_metrics.throughput.per_gpu.total_tput_tps`.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}` (`GlmMoeDsaForCausalLM`, DeepSeek-V2 family): 78 decoder layers (75 MoE), MLA
  latent KV fp8_e4m3, DSA sparse attention with an indexer, MTP layer.
- Prefill device KV 55,226 B per token per DP rank (measured ratio KV size / tokens).

## Serving configuration (same-node q1 / pf90 family)
- 1P1D P4D4; both legs `--tp-size 4 --dp-size 4 --enable-dp-attention`, `--kv-cache-dtype fp8_e4m3`.
- Prefill: `--mem-fraction-static 0.88` (q1) / `0.90` (pf90) / `0.92` (pf92), `--chunked-prefill-size 32768` (global),
  HiCache `--hicache-size 450 --hicache-write-policy write_through --hicache-io-backend kernel
  --hicache-mem-layout page_first`, `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`.
- Decode: `--mem-fraction-static 0.95`, `--max-running-requests 96`, EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61`.
- Router: kv-aware.

## Final 4+4 stack (where the 0.91 step was prepared)
- Prefill `<prefill-node>` GPU4-7 PP4 x TP1, chunk 8192, HiCache write_back; decode `<decode-node>` GPU4-7 TP4/DP4
  DP-attention, mem 0.95; EAGLE 3/1/4 with simulated acceptance 2.99; C104.
