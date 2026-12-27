# Environment (placeholder form)

## Hardware
- Same-node shape: one <tuning-node> with 8x AMD MI355X (gfx950), XGMI full mesh (every GPU pair reports P2P
  True / XGMI, including cross-NUMA GPU0 <-> GPU4), two NUMA sockets (GPU0-3 on NUMA0, GPU4-7 on NUMA1),
  8x ionic 400 Gb/s RDMA NICs (one rail per GPU; libionic 54.0-149.g3304be71 on the perftest hosts).
- Placement: prefill GPU0-3 (TP4, DP4 attention), decode GPU4-7 (TP4, DP4 attention).
- Cross-node control: <prefill-node> GPU0-3 -> <decode-node> GPU0-3, Mooncake RDMA with rail i <-> rail i.
- Several different nodes of the same class were used for same-node rounds (the baseline replicates ran on three
  nodes); node identity was not normalised. One recorded node: kernel 6.8.0-107, amdgpu 6.14.14.

## Software
- ${IMAGE} = SGLang v0.5.21-based ROCm image + local patches (sglang 0.5.21.dev, upstream commit `11b1fb21de`),
  with mounted single-file overlays, including a local sender-side transfer log (per-call bytes / wall / queue
  wait); any equivalent logging works.
- ROCm 7.2.0 HIP/ROCr stack (HIP 7.2.26015, ROCr 1.18), RCCL 2.27.7.
- Mooncake transfer engine `faae8dd4` built with USE_HIP, plus a port of Mooncake PR #4340 (head `e8062249`)
  -> `items/code/M01-*.patch`. Optional: `items/code/M02-*.patch` (copy-stream priority; draft Mooncake PR #5005).
- Earlier same-node phase: SGLang 0.5.19.dev20260917-based image with Mooncake built from a drifted upstream
  (no source shipped; behaviour established from binary strings + runs).
- Later DCP kit: SGLang v0.5.22-based overlay, also with a #4340 Mooncake build.
- Model: GLM-5.2 MXFP4 at ${MODEL_DIR}; KV dtype fp8_e4m3.

## Engine config of the production same-node rounds (v0.5.21, C56)
- Prefill: `--tp-size 4 --dp-size 4` (DP attention), `--mem-fraction-static 0.90`, `--chunked-prefill-size 32768`,
  HiCache `--hicache-io-backend kernel --hicache-mem-layout page_first --hicache-write-policy write_through
  --hicache-size 260 --hicache-ratio 1.5` (GTT host pool, SGLang PR #42553), OffloaderV2
  `--offload-mode cpu --offload-group-size 4 --offload-num-in-group 1 --offload-prefetch-step 1`.
- Decode: TP4/DP4 DP attention, EAGLE MTP 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61` (correctness waived).
- KV transfer env (both legs): `MC_TE_FILTERS=<non-existent device name>`, `MC_DISABLE_HIP` unset,
  `MC_USE_HIP_IPC` default, `MOONCAKE_PROTOCOL` default, `MC_ENABLE_DEST_DEVICE_AFFINITY=1` (only matters on RDMA).
- Sender: upstream SGLang Mooncake sender with `SGLANG_DISAGGREGATION_QUEUE_SIZE=4` queues, upstream sharding
  (`sum(decode session ports) % queues`, i.e. one worker per prefill DP under 1:1 DP affinity).
- Benchmark: AgentX closed-loop agentic workload, A1 (fresh stack) + A2 (warm stack after a cache flush on both
  legs; the scored point) phases of 3600 s each; score = total (input + output) tok/s per chip over 8 GPUs.
- Decode extras of that baseline: mem 0.95, max_running 96, custom all-reduce on, tokenizer/detokenizer workers 4/4.

## Microbench environment
- Same image, 4 GPU pairs g -> g+4 concurrently (or GPU0 -> GPU4 for the stall arms), Mooncake TransferEngine
  with `MC_TE_FILTERS=<non-existent device name>`, `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, docker
  `--device /dev/kfd --device /dev/dri`.
