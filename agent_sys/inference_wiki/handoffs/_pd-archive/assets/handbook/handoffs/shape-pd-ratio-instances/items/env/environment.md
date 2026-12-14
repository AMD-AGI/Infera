# Environment (placeholder form)

## Hardware
- AMD Instinct MI355X, 8 GPUs per node (288 GiB HBM each).
- 8 RDMA NICs per node (one per GPU; ionic), KV transfer pinned rail i <-> rail i between nodes.
- Teammate ratio runs (R1/R2 in README): prefill instances on `<prefill-node>` (GPUs 0-3 and/or 4-7), decode on
  `<decode-node>` (GPUs 4-7 for a 4-GPU decode, 0-7 for an 8-GPU decode). 1P1D points used `<prefill-node>` GPUs 4-7.
- Teammate 3P1D (R3): three prefill instances over two nodes + one 8-GPU decode node (20 GPUs) on `<cluster>`.
- Our stack (R6): `<prefill-node>` GPU subset (one PP4 prefill) -> `<decode-node>` GPU subset (TP4/DPA4 decode).

## Software
- `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches (teammate R1/R2), including a one-line PP patch: on
  non-first pipeline stages `deepseek_v2.py` must read `config.hidden_size` instead of `embed_tokens.embedding_dim`.
- Our stack (R6) also ran a v0.5.22-based image (reported version 0.5.22.dev20261018+g8dee3f6bdb).
- SGLang v0.5.21-based image (teammate R3), v0.5.19 (R4).
- Mooncake RDMA transfer engine; env used by the teammate kit: `MC_MAX_MR_SIZE=1073741824`, `MC_IB_TIMEOUT=18`,
  `MOONCAKE_DISABLE_HIP_DMABUF=0`, destination-local rail + destination device affinity.
- Infera router: kv-aware, prefill / decode overlap weights 20 / 2, `--session-affinity prefill`,
  `--pd-prefill-guard-release completion` (R1), `--decode-input-demand on` (R2); decode request balance
  (`--decode-request-weight`, Infera PR #213) only in the 4+8 balance points.
- Teammate fused config (v0.5.22): prefill mem 0.88, chunk 32768 (TP4/DPA prefill), max running 256, HiCache 250 GB/rank write_back (ratio 1.5, io kernel,
  page_first), `--schedule-policy shortest-prefill-first`; decode mem 0.92, max running 256, 4 tokenizer workers,
  EAGLE 5/1/6; both legs `--disable-custom-all-reduce`, `SGLANG_OPT_USE_TOPK_V2=true`.
- PP4 prefill variant: `--tp-size 1 --pp-size 4 --disable-overlap-schedule`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18`,
  `--chunked-prefill-size 8192 --max-prefill-tokens 8192`, EAGLE flags also on the prefill (prefill MTP).

## Model and workload
- GLM-5.2 MXFP4 at `${MODEL_DIR}` (78 layers + NextN draft layer, hidden size 6144).
- InferenceX AgentX replay client `918524ff`, 3600 s measured window, 10 warm-up requests per lane, fresh deployment
  per point, simulated acceptance length 3.61 on decode (throughput only; not a correctness result).
- Work directories: `${WORK}` (runs), `${KIT_DIR}` (PD kit), `${RUN_DIR}` (one run's logs).
