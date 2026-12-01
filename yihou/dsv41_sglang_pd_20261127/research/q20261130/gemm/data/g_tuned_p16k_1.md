# DeepSeek-V41-Flash prefill profile

2026-11-30 07:23 UTC

## Summary

| metric       | value         | note                                                                  |
|--------------|---------------|-----------------------------------------------------------------------|
| TTFT         | 373.4 ms      | 1 chunks, one request per rank                                        |
| roll-up      | 372.3 ms      | sum of the per-op leaf rows below                                     |
| ratio        | 0.997         | roll-up / synthetic TTFT; agreement is not proof of complete coverage |
| computed     | 16,384 tokens | of 16,384; the other 0 came from cache                                |
| prompt rate  | 43,883 tok/s  | the whole prompt over TTFT, per request                               |
| compute rate | 43,883 tok/s  | only the tokens forwarded; the same number at a 0% hit                |

## Config

| item                | value                                                                                                                                                                                                                                                               |
|---------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| model               | `DeepseekV4ForCausalLM`  /models/DeepSeek-V4.1-Flash                                                                                                                                                                                                                |
| layers              | 40 layers -- moe+c0 1 (0), moe+c0+engram 1 (1), moe+c2+kvsrc+indexer 2 (2,8), moe+c2 15 (3-7,9-13,15-19), moe+c2+kvsrc+indexer+engram 1 (14), moe+c1+kvsrc+indexer+late 1 (20), moe+c1+late 15 (21-23,25-27,29-31,33-35,37-39), moe+c1+indexer+late 4 (24,28,32,36) |
| parallel            | TP 2, attn-DP 2, attn-TP 1, MoE-EP 1                                                                                                                                                                                                                                |
| context             | ISL 16,384 per request                                                                                                                                                                                                                                              |
| prefix cache        | 0% hit, rounded down to the 256-token page                                                                                                                                                                                                                          |
| chunk               | --chunked-prefill-size 32,768 / 2 DP ranks = 16,384 new tokens per forward                                                                                                                                                                                          |
| batch               | 1 request per attention rank, 2 in total                                                                                                                                                                                                                            |
| indexer             | top 512 per query (C4 / DSv4.1 index-source layers)                                                                                                                                                                                                                 |
| late-layer SWA tail | layers >= 20 run on the tail rows                                                                                                                                                                                                                                   |
| routing             | seeded balanced (seed 1234) on every MoE layer                                                                                                                                                                                                                      |
| kv dtype            | `fp8_e4m3`                                                                                                                                                                                                                                                          |
| weights             | `auto` load, fp8 block 32x32 quantized, experts fp4, bfloat16 elsewhere                                                                                                                                                                                             |
| measurement         | 10 graph replays per op; the full forward eager, the way the server runs a chunk, min over ranks                                                                                                                                                                    |

## Versions

| component | version                                         |
|-----------|-------------------------------------------------|
| bench     | no git files-sha256 5984ed2c2fee                |
| sglang    | 0.5.23.dev20261111+g6be0d75ae0 6be0d75ae0+dirty |
| aiter     | 285579b62+dirty                                 |
| torch     | 2.11.0+rocm10.0.0                               |
| rocm      | 7.15.26333                                      |
| triton    | 3.8.0                                           |
| flydsl    | 0.4.0                                           |
| tilelang  | 0.1.7.post3+cuda.gita55a8230                    |
| aklr      | absent                                          |

## Memory, per rank

| component                              | buffers | B/tok/buffer | B/tok | GB     |
|----------------------------------------|---------|--------------|-------|--------|
| swa_kv_pool                            | 40      | 13           | 516   | 20.01  |
| kv_pools[1]                            | 1       | 585          | 585   | 22.69  |
| kv_pools[2]                            | 3       | 293          | 878   | 34.03  |
| index_pools[1]                         | 2       | 34           | 68    | 2.64   |
| index_pools[2]                         | 6       | 17           | 102   | 3.96   |
| **kv total**                           |         |              | 2148  | 83.31  |
| weights                                |         |              |       | 150.72 |
| **HBM**                                |         |              |       | 287.98 |
| host-resident params/buffers (not HBM) |         |              |       | 188.83 |

- **capacity 83,274,752 full-KV tokens cluster-wide** = 41,637,376 per rank x 2 DP ranks = 5,082 requests at ISL 16384
- native pools: full KV 41,637,376, SWA 917,760, request slots 128; the B/tok columns divide every buffer by the full-KV token capacity (SWA holds its own, smaller count)
- `--mem-fraction-static 0.85` caps weights + kv at 245 GB of the 288 GB HBM; this run lands at 234 GB
- this run uses 32,768 context tokens, 0.1% of this rank's full-KV pool

## Chunk timeline

| chunk | prefix | new    | tail rows | ms     | roll-up | ratio |
|-------|--------|--------|-----------|--------|---------|-------|
| 1     | 0      | 16,384 | 128       | 373.36 | 372.30  | 0.997 |

`prefix` is the synthetic context already in KV. `tail rows` is how many rows the late layers ran on (DSv4.1 decoder SWA bounded replay); `-` means the tail was off. `ratio` compares graph-timed operators with an eager full forward, whose inter-kernel launch costs remain.

## Hotspots -- one TTFT, all layers

| op                                                                                     | 0      | total  | share |
|----------------------------------------------------------------------------------------|--------|--------|-------|
| `layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 180.15 | 180.15 | 48.4% |
| `mlp.experts`                                                                          | 74.66  | 74.66  | 20.1% |
| `attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`               | 65.77  | 65.77  | 17.7% |
| `attn.wq_b`                                                                            | 15.70  | 15.70  | 4.2%  |
| `attn.wo_b`                                                                            | 14.70  | 14.70  | 3.9%  |
| `mlp.shared_experts`                                                                   | 13.25  | 13.25  | 3.6%  |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                       | 10.88  | 10.88  | 2.9%  |
| `attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)`   | 3.62   | 3.62   | 1.0%  |
| `attn.wqkv_a`                                                                          | 3.00   | 3.00   | 0.8%  |
| `mlp.gate`                                                                             | 2.49   | 2.49   | 0.7%  |
| `mlp.topk`                                                                             | 1.00   | 1.00   | 0.3%  |
| `logits`                                                                               | 0.22   | 0.22   | 0.1%  |
| `engram_hasher`                                                                        | 0.05   | 0.05   | 0.0%  |
| `embed_tokens`                                                                         | 0.05   | 0.05   | 0.0%  |
| `norm`                                                                                 | 0.01   | 0.01   | 0.0%  |
| `hc_head :: final mHC combine`                                                         | 0.01   | 0.01   | 0.0%  |
| `mlp.<rest> :: shared+routed add, post-expert collective`                              | -13.26 | -13.26 | -3.6% |

ms per chunk, columns labelled by the prefix each chunk starts on. Leaf rows only, so a column sums to that chunk's roll-up and `share` adds to 100%. A zero is an op that never ran in that chunk. Rows that climb across the table are reading the context; rows that stay flat only ever see the chunk. Attention is expected among the flat ones past the indexer's top 512: beyond that it scores a fixed budget per query however deep the context goes, leaving the indexer's own scan to grow.

## Per layer kind -- deepest chunk, prefix 0

### moe+c0 -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.587  | 15.587   |
| `  attn`                                                                                 | 3.349   | 3.349    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.784   | 0.784    |
| `    attn.wo_b`                                                                          | 0.703   | 0.703    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.730   | 1.730    |
| `  mlp`                                                                                  | 3.360   | 3.360    |
| `    mlp.gate`                                                                           | 0.112   | 0.112    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.228   | 3.228    |
| `    mlp.shared_experts`                                                                 | 0.633   | 0.633    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.651  | -0.651   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.878   | 8.878    |

### moe+c0+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.408  | 15.408   |
| `  attn`                                                                                 | 3.384   | 3.384    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.762   | 0.762    |
| `    attn.wo_b`                                                                          | 0.711   | 0.711    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.780   | 1.780    |
| `  mlp`                                                                                  | 3.372   | 3.372    |
| `    mlp.gate`                                                                           | 0.112   | 0.112    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.220   | 3.220    |
| `    mlp.shared_experts`                                                                 | 0.623   | 0.623    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.621  | -0.621   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.652   | 8.652    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.433   | 5.433    |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 18.347  | 36.694   |
| `  attn`                                                                                 | 6.186   | 12.371   |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.264    |
| `    attn.wq_b`                                                                          | 0.770   | 1.540    |
| `    attn.wo_b`                                                                          | 0.730   | 1.461    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.090   | 2.181    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.463   | 6.926    |
| `  mlp`                                                                                  | 3.369   | 6.739    |
| `    mlp.gate`                                                                           | 0.107   | 0.214    |
| `    mlp.topk`                                                                           | 0.038   | 0.076    |
| `    mlp.experts`                                                                        | 3.194   | 6.388    |
| `    mlp.shared_experts`                                                                 | 0.625   | 1.250    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.594  | -1.189   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.792   | 17.584   |

### moe+c2 -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 17.153  | 257.302  |
| `  attn`                                                                                 | 4.992   | 74.882   |
| `    attn.wqkv_a`                                                                        | 0.133   | 1.990    |
| `    attn.wq_b`                                                                          | 0.766   | 11.486   |
| `    attn.wo_b`                                                                          | 0.699   | 10.479   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.395   | 50.927   |
| `  mlp`                                                                                  | 3.363   | 50.438   |
| `    mlp.gate`                                                                           | 0.111   | 1.664    |
| `    mlp.topk`                                                                           | 0.038   | 0.568    |
| `    mlp.experts`                                                                        | 3.201   | 48.017   |
| `    mlp.shared_experts`                                                                 | 0.626   | 9.393    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.614  | -9.204   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.799   | 131.983  |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 18.112  | 18.112   |
| `  attn`                                                                                 | 6.215   | 6.215    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.752   | 0.752    |
| `    attn.wo_b`                                                                          | 0.734   | 0.734    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.054   | 1.054    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.543   | 3.543    |
| `  mlp`                                                                                  | 3.332   | 3.332    |
| `    mlp.gate`                                                                           | 0.111   | 0.111    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.179   | 3.179    |
| `    mlp.shared_experts`                                                                 | 0.620   | 0.620    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.616  | -0.616   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.565   | 8.565    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.442   | 5.442    |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.967   | 0.967    |
| `  attn`                                                                                 | 0.185   | 0.185    |
| `    attn.wqkv_a`                                                                        | 0.021   | 0.021    |
| `    attn.wq_b`                                                                          | 0.019   | 0.019    |
| `    attn.wo_b`                                                                          | 0.031   | 0.031    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.139   | 0.139    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | -0.025  | -0.025   |
| `  mlp`                                                                                  | 0.548   | 0.548    |
| `    mlp.gate`                                                                           | 0.014   | 0.014    |
| `    mlp.topk`                                                                           | 0.012   | 0.012    |
| `    mlp.experts`                                                                        | 0.537   | 0.537    |
| `    mlp.shared_experts`                                                                 | 0.037   | 0.037    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.052  | -0.052   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.234   | 0.234    |

### moe+c1+late -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.885   | 13.278   |
| `  attn`                                                                                 | 0.114   | 1.703    |
| `    attn.wqkv_a`                                                                        | 0.017   | 0.261    |
| `    attn.wq_b`                                                                          | 0.019   | 0.279    |
| `    attn.wo_b`                                                                          | 0.031   | 0.462    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.047   | 0.702    |
| `  mlp`                                                                                  | 0.544   | 8.154    |
| `    mlp.gate`                                                                           | 0.014   | 0.211    |
| `    mlp.topk`                                                                           | 0.012   | 0.185    |
| `    mlp.experts`                                                                        | 0.531   | 7.971    |
| `    mlp.shared_experts`                                                                 | 0.037   | 0.549    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.051  | -0.762   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.228   | 3.421    |

### moe+c1+indexer+late -- x4 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.937   | 3.746    |
| `  attn`                                                                                 | 0.176   | 0.705    |
| `    attn.wqkv_a`                                                                        | 0.017   | 0.070    |
| `    attn.wq_b`                                                                          | 0.019   | 0.075    |
| `    attn.wo_b`                                                                          | 0.031   | 0.123    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.062   | 0.247    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.048   | 0.191    |
| `  mlp`                                                                                  | 0.553   | 2.212    |
| `    mlp.gate`                                                                           | 0.014   | 0.057    |
| `    mlp.topk`                                                                           | 0.012   | 0.050    |
| `    mlp.experts`                                                                        | 0.531   | 2.123    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.145    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.041  | -0.162   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.207   | 0.829    |

## Coverage

| layer kind                  | hook not called          | possible containing row                            |
|-----------------------------|--------------------------|----------------------------------------------------|
| moe+c0+engram               | attn.wo_a                | attn.<rest>                                        |
| moe+c0+engram               | input_layernorm          | layer.<rest>                                       |
| moe+c0+engram               | post_attention_layernorm | layer.<rest>                                       |
| moe+c0                      | attn.wo_a                | attn.<rest>                                        |
| moe+c0                      | input_layernorm          | layer.<rest>                                       |
| moe+c0                      | post_attention_layernorm | layer.<rest>                                       |
| moe+c1+indexer+late         | attn.indexer             | attn.sources (timed through the backend call site) |
| moe+c1+indexer+late         | attn.wo_a                | attn.<rest>                                        |
| moe+c1+indexer+late         | input_layernorm          | layer.<rest>                                       |
| moe+c1+indexer+late         | post_attention_layernorm | layer.<rest>                                       |
| moe+c1+kvsrc+indexer+late   | attn.compressor          | attn.sources (timed through the backend call site) |
| moe+c1+kvsrc+indexer+late   | attn.indexer             | attn.sources (timed through the backend call site) |
| moe+c1+kvsrc+indexer+late   | attn.wo_a                | attn.<rest>                                        |
| moe+c1+kvsrc+indexer+late   | input_layernorm          | layer.<rest>                                       |
| moe+c1+kvsrc+indexer+late   | post_attention_layernorm | layer.<rest>                                       |
| moe+c1+late                 | attn.wo_a                | attn.<rest>                                        |
| moe+c1+late                 | input_layernorm          | layer.<rest>                                       |
| moe+c1+late                 | post_attention_layernorm | layer.<rest>                                       |
| moe+c2+kvsrc+indexer+engram | attn.compressor          | attn.sources (timed through the backend call site) |
| moe+c2+kvsrc+indexer+engram | attn.indexer             | attn.sources (timed through the backend call site) |
| moe+c2+kvsrc+indexer+engram | attn.wo_a                | attn.<rest>                                        |
| moe+c2+kvsrc+indexer+engram | input_layernorm          | layer.<rest>                                       |
| moe+c2+kvsrc+indexer+engram | post_attention_layernorm | layer.<rest>                                       |
| moe+c2+kvsrc+indexer        | attn.compressor          | attn.sources (timed through the backend call site) |
| moe+c2+kvsrc+indexer        | attn.indexer             | attn.sources (timed through the backend call site) |
| moe+c2+kvsrc+indexer        | attn.wo_a                | attn.<rest>                                        |
| moe+c2+kvsrc+indexer        | input_layernorm          | layer.<rest>                                       |
| moe+c2+kvsrc+indexer        | post_attention_layernorm | layer.<rest>                                       |
| moe+c2                      | attn.wo_a                | attn.<rest>                                        |
| moe+c2                      | input_layernorm          | layer.<rest>                                       |
| moe+c2                      | post_attention_layernorm | layer.<rest>                                       |

Hooked but never called during the recording forward. A name is missing either because this layer kind does not run that op, or because a fused kernel reads the module's weight directly (DSv4.1 on gfx950: the mHC boundary kernel applies `input_layernorm` / `post_attention_layernorm` itself). A parent residual can contain this work; missing globals are not covered by layer residuals.
