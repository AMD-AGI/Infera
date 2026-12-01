# DeepSeek-V41-Flash prefill profile

2026-11-30 07:21 UTC

## Summary

| metric       | value         | note                                                                  |
|--------------|---------------|-----------------------------------------------------------------------|
| TTFT         | 373.6 ms      | 1 chunks, one request per rank                                        |
| roll-up      | 372.7 ms      | sum of the per-op leaf rows below                                     |
| ratio        | 0.998         | roll-up / synthetic TTFT; agreement is not proof of complete coverage |
| computed     | 16,384 tokens | of 16,384; the other 0 came from cache                                |
| prompt rate  | 43,856 tok/s  | the whole prompt over TTFT, per request                               |
| compute rate | 43,856 tok/s  | only the tokens forwarded; the same number at a 0% hit                |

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
| 1     | 0      | 16,384 | 128       | 373.59 | 372.71  | 0.998 |

`prefix` is the synthetic context already in KV. `tail rows` is how many rows the late layers ran on (DSv4.1 decoder SWA bounded replay); `-` means the tail was off. `ratio` compares graph-timed operators with an eager full forward, whose inter-kernel launch costs remain.

## Hotspots -- one TTFT, all layers

| op                                                                                     | 0      | total  | share |
|----------------------------------------------------------------------------------------|--------|--------|-------|
| `layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 178.61 | 178.61 | 47.9% |
| `mlp.experts`                                                                          | 74.81  | 74.81  | 20.1% |
| `attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`               | 65.97  | 65.97  | 17.7% |
| `attn.wq_b`                                                                            | 16.99  | 16.99  | 4.6%  |
| `attn.wo_b`                                                                            | 14.70  | 14.70  | 3.9%  |
| `mlp.shared_experts`                                                                   | 13.23  | 13.23  | 3.5%  |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                       | 10.86  | 10.86  | 2.9%  |
| `attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)`   | 3.63   | 3.63   | 1.0%  |
| `attn.wqkv_a`                                                                          | 3.01   | 3.01   | 0.8%  |
| `mlp.gate`                                                                             | 2.36   | 2.36   | 0.6%  |
| `mlp.topk`                                                                             | 1.00   | 1.00   | 0.3%  |
| `logits`                                                                               | 0.21   | 0.21   | 0.1%  |
| `engram_hasher`                                                                        | 0.05   | 0.05   | 0.0%  |
| `embed_tokens`                                                                         | 0.05   | 0.05   | 0.0%  |
| `hc_head :: final mHC combine`                                                         | 0.01   | 0.01   | 0.0%  |
| `norm`                                                                                 | 0.01   | 0.01   | 0.0%  |
| `mlp.<rest> :: shared+routed add, post-expert collective`                              | -12.80 | -12.80 | -3.4% |

ms per chunk, columns labelled by the prefix each chunk starts on. Leaf rows only, so a column sums to that chunk's roll-up and `share` adds to 100%. A zero is an op that never ran in that chunk. Rows that climb across the table are reading the context; rows that stay flat only ever see the chunk. Attention is expected among the flat ones past the indexer's top 512: beyond that it scores a fixed budget per query however deep the context goes, leaving the indexer's own scan to grow.

## Per layer kind -- deepest chunk, prefix 0

### moe+c0 -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.601  | 15.601   |
| `  attn`                                                                                 | 3.411   | 3.411    |
| `    attn.wqkv_a`                                                                        | 0.135   | 0.135    |
| `    attn.wq_b`                                                                          | 0.835   | 0.835    |
| `    attn.wo_b`                                                                          | 0.688   | 0.688    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.753   | 1.753    |
| `  mlp`                                                                                  | 3.380   | 3.380    |
| `    mlp.gate`                                                                           | 0.105   | 0.105    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.212   | 3.212    |
| `    mlp.shared_experts`                                                                 | 0.621   | 0.621    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.596  | -0.596   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.810   | 8.810    |

### moe+c0+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.439  | 15.439   |
| `  attn`                                                                                 | 3.428   | 3.428    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.821   | 0.821    |
| `    attn.wo_b`                                                                          | 0.678   | 0.678    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.796   | 1.796    |
| `  mlp`                                                                                  | 3.371   | 3.371    |
| `    mlp.gate`                                                                           | 0.106   | 0.106    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.204   | 3.204    |
| `    mlp.shared_experts`                                                                 | 0.629   | 0.629    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.607  | -0.607   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.640   | 8.640    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.449   | 5.449    |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 18.379  | 36.757   |
| `  attn`                                                                                 | 6.266   | 12.532   |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.264    |
| `    attn.wq_b`                                                                          | 0.844   | 1.687    |
| `    attn.wo_b`                                                                          | 0.721   | 1.443    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.097   | 2.194    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.472   | 6.944    |
| `  mlp`                                                                                  | 3.354   | 6.708    |
| `    mlp.gate`                                                                           | 0.108   | 0.215    |
| `    mlp.topk`                                                                           | 0.038   | 0.076    |
| `    mlp.experts`                                                                        | 3.195   | 6.391    |
| `    mlp.shared_experts`                                                                 | 0.635   | 1.270    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.622  | -1.243   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.758   | 17.516   |

### moe+c2 -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 17.169  | 257.540  |
| `  attn`                                                                                 | 5.071   | 76.062   |
| `    attn.wqkv_a`                                                                        | 0.133   | 2.001    |
| `    attn.wq_b`                                                                          | 0.828   | 12.420   |
| `    attn.wo_b`                                                                          | 0.705   | 10.571   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.405   | 51.070   |
| `  mlp`                                                                                  | 3.377   | 50.662   |
| `    mlp.gate`                                                                           | 0.103   | 1.549    |
| `    mlp.topk`                                                                           | 0.038   | 0.565    |
| `    mlp.experts`                                                                        | 3.205   | 48.071   |
| `    mlp.shared_experts`                                                                 | 0.623   | 9.350    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.592  | -8.873   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.721   | 130.816  |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 18.181  | 18.181   |
| `  attn`                                                                                 | 6.250   | 6.250    |
| `    attn.wqkv_a`                                                                        | 0.135   | 0.135    |
| `    attn.wq_b`                                                                          | 0.814   | 0.814    |
| `    attn.wo_b`                                                                          | 0.706   | 0.706    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.056   | 1.056    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.540   | 3.540    |
| `  mlp`                                                                                  | 3.348   | 3.348    |
| `    mlp.gate`                                                                           | 0.105   | 0.105    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.177   | 3.177    |
| `    mlp.shared_experts`                                                                 | 0.629   | 0.629    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.600  | -0.600   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.583   | 8.583    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.414   | 5.414    |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.952   | 0.952    |
| `  attn`                                                                                 | 0.184   | 0.184    |
| `    attn.wqkv_a`                                                                        | 0.018   | 0.018    |
| `    attn.wq_b`                                                                          | 0.020   | 0.020    |
| `    attn.wo_b`                                                                          | 0.031   | 0.031    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.137   | 0.137    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | -0.022  | -0.022   |
| `  mlp`                                                                                  | 0.556   | 0.556    |
| `    mlp.gate`                                                                           | 0.014   | 0.014    |
| `    mlp.topk`                                                                           | 0.012   | 0.012    |
| `    mlp.experts`                                                                        | 0.531   | 0.531    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.036    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.038  | -0.038   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.213   | 0.213    |

### moe+c1+late -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.885   | 13.271   |
| `  attn`                                                                                 | 0.115   | 1.729    |
| `    attn.wqkv_a`                                                                        | 0.017   | 0.260    |
| `    attn.wq_b`                                                                          | 0.020   | 0.307    |
| `    attn.wo_b`                                                                          | 0.031   | 0.460    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.047   | 0.703    |
| `  mlp`                                                                                  | 0.556   | 8.339    |
| `    mlp.gate`                                                                           | 0.014   | 0.212    |
| `    mlp.topk`                                                                           | 0.012   | 0.186    |
| `    mlp.experts`                                                                        | 0.538   | 8.074    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.545    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.045  | -0.679   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.214   | 3.203    |

### moe+c1+indexer+late -- x4 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.943   | 3.773    |
| `  attn`                                                                                 | 0.177   | 0.707    |
| `    attn.wqkv_a`                                                                        | 0.018   | 0.071    |
| `    attn.wq_b`                                                                          | 0.021   | 0.083    |
| `    attn.wo_b`                                                                          | 0.030   | 0.122    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.061   | 0.246    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.047   | 0.186    |
| `  mlp`                                                                                  | 0.560   | 2.240    |
| `    mlp.gate`                                                                           | 0.014   | 0.057    |
| `    mlp.topk`                                                                           | 0.012   | 0.050    |
| `    mlp.experts`                                                                        | 0.537   | 2.147    |
| `    mlp.shared_experts`                                                                 | 0.037   | 0.146    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.040  | -0.160   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.206   | 0.826    |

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
