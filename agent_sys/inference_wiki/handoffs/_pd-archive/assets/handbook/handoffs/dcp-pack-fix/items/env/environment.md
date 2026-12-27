# Environment (dcp-pack-fix rounds, 2026-10-22 .. 2026-10-23; upstream microbenchmark 2026-10-27)

| item | value |
|---|---|
| nodes | <prefill-node> GPU0-3 (prefill), <decode-node> GPU0-3 (decode); cross-node over RDMA |
| GPU | 8 x MI355X (gfx950, 288 GB HBM) per node |
| RDMA | 8 ionic NICs + 1 mlx5 per node; rails isolated (NIC i reaches only NIC i); MC_GID_INDEX=1; DCP fan-out uses dest-local rails (both legs register all four NICs, the sender posts on the receiver-pinned HCA) |
| image | `${IMAGE}` (SGLang v0.5.22-dev ROCm image + local patches; Mooncake rebuilt with dest-local-rail / ib-timeout / dest-pinned-HCA changes) |
| sglang | overlay commit 93034eba91 on both legs; decode server-info `0.5.22.dev20261020+geae134d61f` |
| Mooncake | faae8dd4 + port of Mooncake PR #4340 + local rail patches |
| model | GLM-5.2-MXFP4 at `${MODEL_DIR}` (MLA + DSA indexer, 78 layers + 1 NextN draft layer, 576 B latent per token per layer) |
| prefill | TP4/DP4 DP-attention, OffloaderV2 G3K1s1, HiCache 260 GB/rank (`${HICACHE_DIR}`), mem 0.90, chunked prefill 32768, prefill MTP (EAGLE 5/1/6 flags), hashed transfer-queue shard, pack fix mounted, log-only transfer stats |
| decode | TP4 EP4 DP1 (no DP attention), `--dcp-size 4`, mem 0.85, max-running 128, cuda graph max bs 128 (dcpx11: 96 with 13 sizes), EAGLE 5/1/6 with `SGLANG_SIMULATE_ACC_LEN=3.61`, tokenizer/detokenizer workers 4/4 |
| bench | AgentX closed loop, C56, 3600 s, 10 warm-up requests per lane, one A1 run per round |
| kernel test | one idle MI355X, stock vs cached-metadata pack kernel, 1 / 777 / 8192 rows, byte-equal |
| upstream microbench | one MI355X, PyTorch 2.9.1, ROCm 7.2, sglang main 8a455f1 vs PR #46819 head aed9bc6 |

Secrets / access needed (no values): docker on both nodes, read access to the model weights.
