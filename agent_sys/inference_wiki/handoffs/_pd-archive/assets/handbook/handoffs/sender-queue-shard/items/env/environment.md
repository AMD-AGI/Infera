# Environment (placeholder form)

## Same-node set (g4xb5 / g4xm4 / g4xm3, 2026-10-19; e2e / e2f, 2026-10-10)
| item | value |
|---|---|
| nodes | one 8-GPU node per run: <node-A> (g4xb5, g4xm4), <node-B> (g4xm3); prefill GPU0-3, decode GPU4-7 |
| GPU | 8 x AMD Instinct MI355X (gfx950), full XGMI mesh |
| transport | Mooncake HIP IPC peer copies (same node) |
| image | ${IMAGE} (SGLang v0.5.21-based ROCm image + local patches) |
| sglang | upstream commit 11b1fb21de (0.5.21.dev20261008+g11b1fb21de) + bind-mounted conn.py patch (per-shard log + XFER_SHARD dest/room/mix) |
| Mooncake | faae8dd4 + PR #4340 HIP IPC sub-allocation relocation port |
| model | GLM-5.2-MXFP4 at ${MODEL_DIR} |
| layout | 1P1D P4D4, TP4/DP4 DP-attention on both legs, PD DP-rank affinity on, EAGLE 5/1/6 with SGLANG_SIMULATE_ACC_LEN=3.61 |
| prefill | OffloaderV2 G4, HiCache host pool, chunked_prefill_size 32768 (8192 per DP), max_prefill_tokens 16384 |
| decode | max_running_requests 24 per DP, tokenizer/detokenizer workers 4/4 |
| bench | InferenceX AgentX 918524ff94, 3600 s, warm-up 10 per lane, C56 (e2e/e2f: C40) |

## Cross-node DCP set (dcpx6 / dcpx7 / dcpx7b, 2026-10-22)
| item | value |
|---|---|
| nodes | <prefill-node> GPU0-3 -> <decode-node> GPU0-3 |
| network | per-GPU RDMA NICs on isolated rails (NIC_i reaches only NIC_i); decode registers all four NICs, prefill keeps its per-GPU rail (see dcp-fanout-rails) |
| image | ${IMAGE} (SGLang v0.5.22-based ROCm image + local patches; Mooncake rebuilt with a teammate's dest-local-rail / dest-pinned-HCA / IB-timeout patches) |
| sglang | overlay 93034eba91 on both legs (server-info 0.5.22.dev20261020+geae134d61f) + prefill-only conn.py mount (DCP_SHARD=room) |
| Mooncake | faae8dd4 + PR #4340 port + the patches above |
| prefill | TP4/DP4 DPA, OffloaderV2 G3K1s1, HiCache 260 GB/rank, mem 0.90, chunk 32768 |
| decode | TP4 EP4 DP1 (no DP attention) + --dcp-size 4, mem 0.85, max_running 128, cuda graph max bs 128, EAGLE 5 steps, tok/detok 4/4, router DP-rank affinity off |
| bench | AgentX, 3600 s, C56, A1 only |

Correctness: waived by simulated acceptance (3.61); no accuracy run was done for either shard variant.
