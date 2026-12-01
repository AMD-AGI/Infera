# DeepSeek-V41-Flash prefill profile

2026-11-30 06:59 UTC

## Summary

| metric       | value         | note                                                                  |
|--------------|---------------|-----------------------------------------------------------------------|
| TTFT         | 350.1 ms      | 1 chunks, one request per rank                                        |
| roll-up      | 347.3 ms      | sum of the per-op leaf rows below                                     |
| ratio        | 0.992         | roll-up / synthetic TTFT; agreement is not proof of complete coverage |
| computed     | 16,384 tokens | of 16,384; the other 0 came from cache                                |
| prompt rate  | 46,798 tok/s  | the whole prompt over TTFT, per request                               |
| compute rate | 46,798 tok/s  | only the tokens forwarded; the same number at a 0% hit                |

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

- **capacity 83,321,856 full-KV tokens cluster-wide** = 41,660,928 per rank x 2 DP ranks = 5,085 requests at ISL 16384
- native pools: full KV 41,660,928, SWA 917,760, request slots 128; the B/tok columns divide every buffer by the full-KV token capacity (SWA holds its own, smaller count)
- `--mem-fraction-static 0.85` caps weights + kv at 245 GB of the 288 GB HBM; this run lands at 234 GB
- this run uses 32,768 context tokens, 0.1% of this rank's full-KV pool

## Chunk timeline

| chunk | prefix | new    | tail rows | ms     | roll-up | ratio |
|-------|--------|--------|-----------|--------|---------|-------|
| 1     | 0      | 16,384 | 128       | 350.10 | 347.28  | 0.992 |

`prefix` is the synthetic context already in KV. `tail rows` is how many rows the late layers ran on (DSv4.1 decoder SWA bounded replay); `-` means the tail was off. `ratio` compares graph-timed operators with an eager full forward, whose inter-kernel launch costs remain.

## Hotspots -- one TTFT, all layers

| op                                                                                     | 0      | total  | share |
|----------------------------------------------------------------------------------------|--------|--------|-------|
| `layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 179.24 | 179.24 | 51.6% |
| `mlp.experts`                                                                          | 74.31  | 74.31  | 21.4% |
| `attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`               | 41.73  | 41.73  | 12.0% |
| `attn.wq_b`                                                                            | 16.55  | 16.55  | 4.8%  |
| `attn.wo_b`                                                                            | 14.33  | 14.33  | 4.1%  |
| `mlp.shared_experts`                                                                   | 12.95  | 12.95  | 3.7%  |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                       | 10.78  | 10.78  | 3.1%  |
| `attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)`   | 3.60   | 3.60   | 1.0%  |
| `attn.wqkv_a`                                                                          | 2.95   | 2.95   | 0.8%  |
| `mlp.gate`                                                                             | 2.35   | 2.35   | 0.7%  |
| `mlp.topk`                                                                             | 1.01   | 1.01   | 0.3%  |
| `logits`                                                                               | 0.22   | 0.22   | 0.1%  |
| `engram_hasher`                                                                        | 0.05   | 0.05   | 0.0%  |
| `embed_tokens`                                                                         | 0.05   | 0.05   | 0.0%  |
| `hc_head :: final mHC combine`                                                         | 0.01   | 0.01   | 0.0%  |
| `norm`                                                                                 | 0.01   | 0.01   | 0.0%  |
| `mlp.<rest> :: shared+routed add, post-expert collective`                              | -12.84 | -12.84 | -3.7% |

ms per chunk, columns labelled by the prefix each chunk starts on. Leaf rows only, so a column sums to that chunk's roll-up and `share` adds to 100%. A zero is an op that never ran in that chunk. Rows that climb across the table are reading the context; rows that stay flat only ever see the chunk. Attention is expected among the flat ones past the indexer's top 512: beyond that it scores a fixed budget per query however deep the context goes, leaving the indexer's own scan to grow.

## Per layer kind -- deepest chunk, prefix 0

### moe+c0 -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.379  | 15.379   |
| `  attn`                                                                                 | 3.218   | 3.218    |
| `    attn.wqkv_a`                                                                        | 0.129   | 0.129    |
| `    attn.wq_b`                                                                          | 0.813   | 0.813    |
| `    attn.wo_b`                                                                          | 0.694   | 0.694    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.582   | 1.582    |
| `  mlp`                                                                                  | 3.331   | 3.331    |
| `    mlp.gate`                                                                           | 0.102   | 0.102    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.194   | 3.194    |
| `    mlp.shared_experts`                                                                 | 0.617   | 0.617    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.620  | -0.620   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.830   | 8.830    |

### moe+c0+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.156  | 15.156   |
| `  attn`                                                                                 | 3.199   | 3.199    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.811   | 0.811    |
| `    attn.wo_b`                                                                          | 0.700   | 0.700    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.554   | 1.554    |
| `  mlp`                                                                                  | 3.373   | 3.373    |
| `    mlp.gate`                                                                           | 0.100   | 0.100    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.211   | 3.211    |
| `    mlp.shared_experts`                                                                 | 0.618   | 0.618    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.594  | -0.594   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.584   | 8.584    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.395   | 5.395    |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 16.973  | 33.945   |
| `  attn`                                                                                 | 4.912   | 9.823    |
| `    attn.wqkv_a`                                                                        | 0.130   | 0.260    |
| `    attn.wq_b`                                                                          | 0.826   | 1.653    |
| `    attn.wo_b`                                                                          | 0.721   | 1.442    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.084   | 2.168    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 2.150   | 4.301    |
| `  mlp`                                                                                  | 3.358   | 6.716    |
| `    mlp.gate`                                                                           | 0.101   | 0.201    |
| `    mlp.topk`                                                                           | 0.038   | 0.076    |
| `    mlp.experts`                                                                        | 3.158   | 6.315    |
| `    mlp.shared_experts`                                                                 | 0.603   | 1.205    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.541  | -1.081   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.703   | 17.406   |

### moe+c2 -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.801  | 237.015  |
| `  attn`                                                                                 | 3.694   | 55.404   |
| `    attn.wqkv_a`                                                                        | 0.129   | 1.940    |
| `    attn.wq_b`                                                                          | 0.803   | 12.040   |
| `    attn.wo_b`                                                                          | 0.680   | 10.194   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 2.082   | 31.229   |
| `  mlp`                                                                                  | 3.336   | 50.047   |
| `    mlp.gate`                                                                           | 0.104   | 1.565    |
| `    mlp.topk`                                                                           | 0.038   | 0.570    |
| `    mlp.experts`                                                                        | 3.178   | 47.670   |
| `    mlp.shared_experts`                                                                 | 0.613   | 9.196    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.597  | -8.954   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.771   | 131.564  |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 16.866  | 16.866   |
| `  attn`                                                                                 | 4.890   | 4.890    |
| `    attn.wqkv_a`                                                                        | 0.130   | 0.130    |
| `    attn.wq_b`                                                                          | 0.818   | 0.818    |
| `    attn.wo_b`                                                                          | 0.683   | 0.683    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.052   | 1.052    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 2.207   | 2.207    |
| `  mlp`                                                                                  | 3.338   | 3.338    |
| `    mlp.gate`                                                                           | 0.100   | 0.100    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.170   | 3.170    |
| `    mlp.shared_experts`                                                                 | 0.586   | 0.586    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.555  | -0.555   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.637   | 8.637    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.387   | 5.387    |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.957   | 0.957    |
| `  attn`                                                                                 | 0.186   | 0.186    |
| `    attn.wqkv_a`                                                                        | 0.018   | 0.018    |
| `    attn.wq_b`                                                                          | 0.021   | 0.021    |
| `    attn.wo_b`                                                                          | 0.031   | 0.031    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.137   | 0.137    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | -0.021  | -0.021   |
| `  mlp`                                                                                  | 0.551   | 0.551    |
| `    mlp.gate`                                                                           | 0.014   | 0.014    |
| `    mlp.topk`                                                                           | 0.012   | 0.012    |
| `    mlp.experts`                                                                        | 0.542   | 0.542    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.036    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.053  | -0.053   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.220   | 0.220    |

### moe+c1+late -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.872   | 13.075   |
| `  attn`                                                                                 | 0.115   | 1.718    |
| `    attn.wqkv_a`                                                                        | 0.018   | 0.266    |
| `    attn.wq_b`                                                                          | 0.021   | 0.308    |
| `    attn.wo_b`                                                                          | 0.031   | 0.459    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.046   | 0.686    |
| `  mlp`                                                                                  | 0.548   | 8.221    |
| `    mlp.gate`                                                                           | 0.014   | 0.211    |
| `    mlp.topk`                                                                           | 0.012   | 0.184    |
| `    mlp.experts`                                                                        | 0.537   | 8.059    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.545    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.052  | -0.778   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.209   | 3.135    |

### moe+c1+indexer+late -- x4 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.943   | 3.771    |
| `  attn`                                                                                 | 0.178   | 0.711    |
| `    attn.wqkv_a`                                                                        | 0.017   | 0.070    |
| `    attn.wq_b`                                                                          | 0.020   | 0.082    |
| `    attn.wo_b`                                                                          | 0.031   | 0.123    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.061   | 0.244    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.048   | 0.192    |
| `  mlp`                                                                                  | 0.550   | 2.200    |
| `    mlp.gate`                                                                           | 0.014   | 0.056    |
| `    mlp.topk`                                                                           | 0.012   | 0.050    |
| `    mlp.experts`                                                                        | 0.538   | 2.151    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.145    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.050  | -0.202   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.215   | 0.861    |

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
