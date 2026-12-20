# Environment (placeholder form)

## Hardware
- 8-GPU AMD Instinct MI355X servers (gfx950, 288 GB HBM per GPU), one RDMA NIC per GPU.
- Intake measurements came from: same-node 1P1D runs on one `<tuning-node>` (prefill GPU0-3 / decode GPU4-7),
  cross-node 1P1D runs `<prefill-node>` -> `<decode-node>`, and an offline single-node decode bench (no PD) on a
  `<tuning-node>`. Header-only checkpoint accounting needs no GPU (any host that mounts `${MODEL_DIR}`).

## Software (as written in the sources)
| use | `${IMAGE}` base | notes |
|---|---|---|
| NextN fusion finding (2026-09-18), index_share default finding (2026-09-23) | SGLang 0.5.19.dev20260917+ga9fb1c3238 based ROCm image + local patches (DSA patch set; NextN shared-experts-fusion fix baked into a thin layer) | fork fix = commit 4350d37c5 on a personal sglang fork, not in upstream sglang main as of 2026-09-18 |
| decode module shapes and dtype dump (2026-10-08) | same SGLang a9fb1c3238 based image, offline decode bench (forked `profile_decode.py` with a module / kernel shape recorder) | synthetic KV, simulated acceptance 3.61 |
| KV-cell confirmation (2026-10-08 .. 10-13) | v0.5.19 and v0.5.21 based images (`KV Cache is allocated` / `Load weight end` log lines) | per attention-DP rank |
| prefill compute budget (trace of 2026-10-23, note of 2026-10-27, second-hand) | SGLang v0.5.22 based image + local patches | PP4 x TP1 prefill, chunk 8192 |

## Model
- GLM-5.2-MXFP4 at `${MODEL_DIR}`: 78 decoder layers (3 dense + 75 MoE with 256 routed experts top-8 + 1 shared expert),
  MLA (64 heads, q_lora 2048, kv_lora 512, rope 64), DSA sparse-attention indexer (32 heads x 128, top-k 2048, computed
  on 21 layers), 1 NextN MTP layer used as the EAGLE draft, vocab 154,880, hidden 6144.
- Checkpoint: 282 safetensors shards; only the target routed experts are MXFP4 (per-1x32, e8m0 scales).

## Deployment flags of the shape / profile runs (decode leg)
- TP4 / attention-DP4 / EP1 (`moe_a2a` none), EAGLE 5/1/6 (`--speculative-num-steps 5 --speculative-eagle-topk 1
  --speculative-num-draft-tokens 6`), `--kv-cache-dtype fp8_e4m3`, page 64, DSA triton prefill + decode backends,
  top-k backend sgl-kernel, `--json-model-override-args '{"index_share_for_mtp_iteration":true}'`,
  `--disable-custom-all-reduce`, aiter all-reduce fusion on, mem fraction 0.85, `SGLANG_SIMULATE_ACC_LEN` 3.61.
