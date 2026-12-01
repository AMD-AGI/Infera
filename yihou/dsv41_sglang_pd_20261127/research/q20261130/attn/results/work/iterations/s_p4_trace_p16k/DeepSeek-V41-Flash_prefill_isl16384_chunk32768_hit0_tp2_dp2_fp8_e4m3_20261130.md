# DeepSeek-V41-Flash prefill profile

2026-11-30 07:01 UTC

## Summary

| metric       | value         | note                                                                  |
|--------------|---------------|-----------------------------------------------------------------------|
| TTFT         | 350.3 ms      | 1 chunks, one request per rank                                        |
| roll-up      | 348.8 ms      | sum of the per-op leaf rows below                                     |
| ratio        | 0.996         | roll-up / synthetic TTFT; agreement is not proof of complete coverage |
| computed     | 16,384 tokens | of 16,384; the other 0 came from cache                                |
| prompt rate  | 46,768 tok/s  | the whole prompt over TTFT, per request                               |
| compute rate | 46,768 tok/s  | only the tokens forwarded; the same number at a 0% hit                |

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
| measurement         | 3 graph replays per op; the full forward eager, the way the server runs a chunk, min over ranks                                                                                                                                                                     |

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
| 1     | 0      | 16,384 | 128       | 350.32 | 348.77  | 0.996 |

`prefix` is the synthetic context already in KV. `tail rows` is how many rows the late layers ran on (DSv4.1 decoder SWA bounded replay); `-` means the tail was off. `ratio` compares graph-timed operators with an eager full forward, whose inter-kernel launch costs remain.

## Hotspots -- one TTFT, all layers

| op                                                                                     | 0      | total  | share |
|----------------------------------------------------------------------------------------|--------|--------|-------|
| `layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 179.23 | 179.23 | 51.4% |
| `mlp.experts`                                                                          | 75.53  | 75.53  | 21.7% |
| `attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`               | 41.02  | 41.02  | 11.8% |
| `attn.wq_b`                                                                            | 16.94  | 16.94  | 4.9%  |
| `attn.wo_b`                                                                            | 15.16  | 15.16  | 4.3%  |
| `mlp.shared_experts`                                                                   | 13.16  | 13.16  | 3.8%  |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                       | 10.78  | 10.78  | 3.1%  |
| `attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)`   | 3.66   | 3.66   | 1.0%  |
| `attn.wqkv_a`                                                                          | 3.03   | 3.03   | 0.9%  |
| `mlp.gate`                                                                             | 2.43   | 2.43   | 0.7%  |
| `mlp.topk`                                                                             | 1.12   | 1.12   | 0.3%  |
| `logits`                                                                               | 0.22   | 0.22   | 0.1%  |
| `engram_hasher`                                                                        | 0.05   | 0.05   | 0.0%  |
| `embed_tokens`                                                                         | 0.05   | 0.05   | 0.0%  |
| `hc_head :: final mHC combine`                                                         | 0.01   | 0.01   | 0.0%  |
| `norm`                                                                                 | 0.01   | 0.01   | 0.0%  |
| `mlp.<rest> :: shared+routed add, post-expert collective`                              | -13.63 | -13.63 | -3.9% |

ms per chunk, columns labelled by the prefix each chunk starts on. Leaf rows only, so a column sums to that chunk's roll-up and `share` adds to 100%. A zero is an op that never ran in that chunk. Rows that climb across the table are reading the context; rows that stay flat only ever see the chunk. Attention is expected among the flat ones past the indexer's top 512: beyond that it scores a fixed budget per query however deep the context goes, leaving the indexer's own scan to grow.

## Per layer kind -- deepest chunk, prefix 0

### moe+c0 -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.396  | 15.396   |
| `  attn`                                                                                 | 3.259   | 3.259    |
| `    attn.wqkv_a`                                                                        | 0.131   | 0.131    |
| `    attn.wq_b`                                                                          | 0.840   | 0.840    |
| `    attn.wo_b`                                                                          | 0.715   | 0.715    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.573   | 1.573    |
| `  mlp`                                                                                  | 3.398   | 3.398    |
| `    mlp.gate`                                                                           | 0.105   | 0.105    |
| `    mlp.topk`                                                                           | 0.041   | 0.041    |
| `    mlp.experts`                                                                        | 3.233   | 3.233    |
| `    mlp.shared_experts`                                                                 | 0.607   | 0.607    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.587  | -0.587   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.738   | 8.738    |

### moe+c0+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.215  | 15.215   |
| `  attn`                                                                                 | 3.202   | 3.202    |
| `    attn.wqkv_a`                                                                        | 0.131   | 0.131    |
| `    attn.wq_b`                                                                          | 0.816   | 0.816    |
| `    attn.wo_b`                                                                          | 0.723   | 0.723    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.531   | 1.531    |
| `  mlp`                                                                                  | 3.381   | 3.381    |
| `    mlp.gate`                                                                           | 0.104   | 0.104    |
| `    mlp.topk`                                                                           | 0.041   | 0.041    |
| `    mlp.experts`                                                                        | 3.222   | 3.222    |
| `    mlp.shared_experts`                                                                 | 0.657   | 0.657    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.644  | -0.644   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.632   | 8.632    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.364   | 5.364    |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 16.943  | 33.887   |
| `  attn`                                                                                 | 4.917   | 9.834    |
| `    attn.wqkv_a`                                                                        | 0.131   | 0.263    |
| `    attn.wq_b`                                                                          | 0.838   | 1.675    |
| `    attn.wo_b`                                                                          | 0.727   | 1.454    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.087   | 2.173    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 2.135   | 4.269    |
| `  mlp`                                                                                  | 3.405   | 6.809    |
| `    mlp.gate`                                                                           | 0.105   | 0.209    |
| `    mlp.topk`                                                                           | 0.041   | 0.082    |
| `    mlp.experts`                                                                        | 3.228   | 6.455    |
| `    mlp.shared_experts`                                                                 | 0.657   | 1.314    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.626  | -1.252   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.622   | 17.244   |

### moe+c2 -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.879  | 238.186  |
| `  attn`                                                                                 | 3.731   | 55.969   |
| `    attn.wqkv_a`                                                                        | 0.132   | 1.973    |
| `    attn.wq_b`                                                                          | 0.821   | 12.314   |
| `    attn.wo_b`                                                                          | 0.725   | 10.876   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 2.054   | 30.806   |
| `  mlp`                                                                                  | 3.370   | 50.543   |
| `    mlp.gate`                                                                           | 0.105   | 1.575    |
| `    mlp.topk`                                                                           | 0.041   | 0.614    |
| `    mlp.experts`                                                                        | 3.237   | 48.557   |
| `    mlp.shared_experts`                                                                 | 0.612   | 9.185    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.626  | -9.390   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.778   | 131.674  |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 16.827  | 16.827   |
| `  attn`                                                                                 | 4.881   | 4.881    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.838   | 0.838    |
| `    attn.wo_b`                                                                          | 0.728   | 0.728    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.090   | 1.090    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 2.093   | 2.093    |
| `  mlp`                                                                                  | 3.384   | 3.384    |
| `    mlp.gate`                                                                           | 0.105   | 0.105    |
| `    mlp.topk`                                                                           | 0.041   | 0.041    |
| `    mlp.experts`                                                                        | 3.192   | 3.192    |
| `    mlp.shared_experts`                                                                 | 0.616   | 0.616    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.570  | -0.570   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.562   | 8.562    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.418   | 5.418    |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.960   | 0.960    |
| `  attn`                                                                                 | 0.187   | 0.187    |
| `    attn.wqkv_a`                                                                        | 0.020   | 0.020    |
| `    attn.wq_b`                                                                          | 0.023   | 0.023    |
| `    attn.wo_b`                                                                          | 0.033   | 0.033    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.139   | 0.139    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | -0.029  | -0.029   |
| `  mlp`                                                                                  | 0.550   | 0.550    |
| `    mlp.gate`                                                                           | 0.017   | 0.017    |
| `    mlp.topk`                                                                           | 0.015   | 0.015    |
| `    mlp.experts`                                                                        | 0.536   | 0.536    |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.039    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.056  | -0.056   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.223   | 0.223    |

### moe+c1+late -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.892   | 13.384   |
| `  attn`                                                                                 | 0.117   | 1.757    |
| `    attn.wqkv_a`                                                                        | 0.020   | 0.300    |
| `    attn.wq_b`                                                                          | 0.023   | 0.344    |
| `    attn.wo_b`                                                                          | 0.033   | 0.498    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.041   | 0.616    |
| `  mlp`                                                                                  | 0.555   | 8.328    |
| `    mlp.gate`                                                                           | 0.017   | 0.248    |
| `    mlp.topk`                                                                           | 0.015   | 0.224    |
| `    mlp.experts`                                                                        | 0.544   | 8.156    |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.587    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.059  | -0.887   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.220   | 3.299    |

### moe+c1+indexer+late -- x4 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.945   | 3.780    |
| `  attn`                                                                                 | 0.179   | 0.715    |
| `    attn.wqkv_a`                                                                        | 0.020   | 0.080    |
| `    attn.wq_b`                                                                          | 0.023   | 0.091    |
| `    attn.wo_b`                                                                          | 0.033   | 0.133    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.064   | 0.255    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.039   | 0.157    |
| `  mlp`                                                                                  | 0.553   | 2.211    |
| `    mlp.gate`                                                                           | 0.017   | 0.068    |
| `    mlp.topk`                                                                           | 0.015   | 0.061    |
| `    mlp.experts`                                                                        | 0.543   | 2.173    |
| `    mlp.shared_experts`                                                                 | 0.039   | 0.154    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.061  | -0.246   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.213   | 0.854    |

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
