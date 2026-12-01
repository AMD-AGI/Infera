# DeepSeek-V41-Flash prefill profile

2026-11-30 07:26 UTC

## Summary

| metric       | value         | note                                                                  |
|--------------|---------------|-----------------------------------------------------------------------|
| TTFT         | 374.2 ms      | 1 chunks, one request per rank                                        |
| roll-up      | 372.5 ms      | sum of the per-op leaf rows below                                     |
| ratio        | 0.996         | roll-up / synthetic TTFT; agreement is not proof of complete coverage |
| computed     | 16,384 tokens | of 16,384; the other 0 came from cache                                |
| prompt rate  | 43,788 tok/s  | the whole prompt over TTFT, per request                               |
| compute rate | 43,788 tok/s  | only the tokens forwarded; the same number at a 0% hit                |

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
| kv_pools[1]                            | 1       | 585          | 585   | 22.70  |
| kv_pools[2]                            | 3       | 293          | 878   | 34.05  |
| index_pools[1]                         | 2       | 34           | 68    | 2.64   |
| index_pools[2]                         | 6       | 17           | 102   | 3.96   |
| **kv total**                           |         |              | 2148  | 83.35  |
| weights                                |         |              |       | 150.78 |
| **HBM**                                |         |              |       | 287.98 |
| host-resident params/buffers (not HBM) |         |              |       | 188.83 |

- **capacity 83,326,464 full-KV tokens cluster-wide** = 41,663,232 per rank x 2 DP ranks = 5,085 requests at ISL 16384
- native pools: full KV 41,663,232, SWA 917,760, request slots 128; the B/tok columns divide every buffer by the full-KV token capacity (SWA holds its own, smaller count)
- `--mem-fraction-static 0.85` caps weights + kv at 245 GB of the 288 GB HBM; this run lands at 234 GB
- this run uses 32,768 context tokens, 0.1% of this rank's full-KV pool

## Chunk timeline

| chunk | prefix | new    | tail rows | ms     | roll-up | ratio |
|-------|--------|--------|-----------|--------|---------|-------|
| 1     | 0      | 16,384 | 128       | 374.16 | 372.48  | 0.996 |

`prefix` is the synthetic context already in KV. `tail rows` is how many rows the late layers ran on (DSv4.1 decoder SWA bounded replay); `-` means the tail was off. `ratio` compares graph-timed operators with an eager full forward, whose inter-kernel launch costs remain.

## Hotspots -- one TTFT, all layers

| op                                                                                     | 0      | total  | share |
|----------------------------------------------------------------------------------------|--------|--------|-------|
| `layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 179.48 | 179.48 | 48.2% |
| `mlp.experts`                                                                          | 75.23  | 75.23  | 20.2% |
| `attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`               | 65.33  | 65.33  | 17.5% |
| `attn.wq_b`                                                                            | 16.81  | 16.81  | 4.5%  |
| `attn.wo_b`                                                                            | 14.56  | 14.56  | 3.9%  |
| `mlp.shared_experts`                                                                   | 13.31  | 13.31  | 3.6%  |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                       | 10.83  | 10.83  | 2.9%  |
| `attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)`   | 3.63   | 3.63   | 1.0%  |
| `attn.wqkv_a`                                                                          | 3.04   | 3.04   | 0.8%  |
| `mlp.gate`                                                                             | 2.39   | 2.39   | 0.6%  |
| `mlp.topk`                                                                             | 1.00   | 1.00   | 0.3%  |
| `logits`                                                                               | 0.21   | 0.21   | 0.1%  |
| `engram_hasher`                                                                        | 0.05   | 0.05   | 0.0%  |
| `embed_tokens`                                                                         | 0.05   | 0.05   | 0.0%  |
| `norm`                                                                                 | 0.01   | 0.01   | 0.0%  |
| `hc_head :: final mHC combine`                                                         | 0.01   | 0.01   | 0.0%  |
| `mlp.<rest> :: shared+routed add, post-expert collective`                              | -13.47 | -13.47 | -3.6% |

ms per chunk, columns labelled by the prefix each chunk starts on. Leaf rows only, so a column sums to that chunk's roll-up and `share` adds to 100%. A zero is an op that never ran in that chunk. Rows that climb across the table are reading the context; rows that stay flat only ever see the chunk. Attention is expected among the flat ones past the indexer's top 512: beyond that it scores a fixed budget per query however deep the context goes, leaving the indexer's own scan to grow.

## Per layer kind -- deepest chunk, prefix 0

### moe+c0 -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.609  | 15.609   |
| `  attn`                                                                                 | 3.441   | 3.441    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.836   | 0.836    |
| `    attn.wo_b`                                                                          | 0.719   | 0.719    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.753   | 1.753    |
| `  mlp`                                                                                  | 3.374   | 3.374    |
| `    mlp.gate`                                                                           | 0.104   | 0.104    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.192   | 3.192    |
| `    mlp.shared_experts`                                                                 | 0.631   | 0.631    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.592  | -0.592   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.795   | 8.795    |

### moe+c0+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.471  | 15.471   |
| `  attn`                                                                                 | 3.479   | 3.479    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.825   | 0.825    |
| `    attn.wo_b`                                                                          | 0.719   | 0.719    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.804   | 1.804    |
| `  mlp`                                                                                  | 3.382   | 3.382    |
| `    mlp.gate`                                                                           | 0.105   | 0.105    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.219   | 3.219    |
| `    mlp.shared_experts`                                                                 | 0.625   | 0.625    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.606  | -0.606   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.610   | 8.610    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.403   | 5.403    |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 18.385  | 36.770   |
| `  attn`                                                                                 | 6.275   | 12.550   |
| `    attn.wqkv_a`                                                                        | 0.135   | 0.271    |
| `    attn.wq_b`                                                                          | 0.833   | 1.665    |
| `    attn.wo_b`                                                                          | 0.732   | 1.465    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.092   | 2.185    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.482   | 6.965    |
| `  mlp`                                                                                  | 3.381   | 6.763    |
| `    mlp.gate`                                                                           | 0.105   | 0.210    |
| `    mlp.topk`                                                                           | 0.038   | 0.076    |
| `    mlp.experts`                                                                        | 3.224   | 6.447    |
| `    mlp.shared_experts`                                                                 | 0.626   | 1.253    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.611  | -1.223   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.729   | 17.458   |

### moe+c2 -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 17.164  | 257.456  |
| `  attn`                                                                                 | 5.000   | 75.006   |
| `    attn.wqkv_a`                                                                        | 0.134   | 2.016    |
| `    attn.wq_b`                                                                          | 0.816   | 12.236   |
| `    attn.wo_b`                                                                          | 0.688   | 10.325   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.362   | 50.429   |
| `  mlp`                                                                                  | 3.368   | 50.516   |
| `    mlp.gate`                                                                           | 0.105   | 1.580    |
| `    mlp.topk`                                                                           | 0.038   | 0.567    |
| `    mlp.experts`                                                                        | 3.224   | 48.357   |
| `    mlp.shared_experts`                                                                 | 0.629   | 9.437    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.628  | -9.424   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.796   | 131.934  |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 18.242  | 18.242   |
| `  attn`                                                                                 | 6.270   | 6.270    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.834   | 0.834    |
| `    attn.wo_b`                                                                          | 0.722   | 0.722    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.064   | 1.064    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.518   | 3.518    |
| `  mlp`                                                                                  | 3.372   | 3.372    |
| `    mlp.gate`                                                                           | 0.104   | 0.104    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.200   | 3.200    |
| `    mlp.shared_experts`                                                                 | 0.641   | 0.641    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.611  | -0.611   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.601   | 8.601    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.423   | 5.423    |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.948   | 0.948    |
| `  attn`                                                                                 | 0.183   | 0.183    |
| `    attn.wqkv_a`                                                                        | 0.018   | 0.018    |
| `    attn.wq_b`                                                                          | 0.021   | 0.021    |
| `    attn.wo_b`                                                                          | 0.031   | 0.031    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.139   | 0.139    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | -0.025  | -0.025   |
| `  mlp`                                                                                  | 0.546   | 0.546    |
| `    mlp.gate`                                                                           | 0.015   | 0.015    |
| `    mlp.topk`                                                                           | 0.012   | 0.012    |
| `    mlp.experts`                                                                        | 0.538   | 0.538    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.036    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.055  | -0.055   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.219   | 0.219    |

### moe+c1+late -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.870   | 13.052   |
| `  attn`                                                                                 | 0.116   | 1.738    |
| `    attn.wqkv_a`                                                                        | 0.018   | 0.265    |
| `    attn.wq_b`                                                                          | 0.021   | 0.310    |
| `    attn.wo_b`                                                                          | 0.031   | 0.461    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.047   | 0.702    |
| `  mlp`                                                                                  | 0.554   | 8.315    |
| `    mlp.gate`                                                                           | 0.015   | 0.219    |
| `    mlp.topk`                                                                           | 0.012   | 0.185    |
| `    mlp.experts`                                                                        | 0.541   | 8.116    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.543    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.050  | -0.748   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.200   | 2.999    |

### moe+c1+indexer+late -- x4 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.944   | 3.776    |
| `  attn`                                                                                 | 0.177   | 0.708    |
| `    attn.wqkv_a`                                                                        | 0.018   | 0.070    |
| `    attn.wq_b`                                                                          | 0.021   | 0.083    |
| `    attn.wo_b`                                                                          | 0.031   | 0.123    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.061   | 0.245    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.047   | 0.188    |
| `  mlp`                                                                                  | 0.550   | 2.200    |
| `    mlp.gate`                                                                           | 0.014   | 0.057    |
| `    mlp.topk`                                                                           | 0.013   | 0.051    |
| `    mlp.experts`                                                                        | 0.540   | 2.162    |
| `    mlp.shared_experts`                                                                 | 0.037   | 0.146    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.054  | -0.215   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.217   | 0.867    |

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
