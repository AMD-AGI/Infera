# DeepSeek-V41-Flash prefill profile

2026-11-30 07:29 UTC

## Summary

| metric       | value         | note                                                                  |
|--------------|---------------|-----------------------------------------------------------------------|
| TTFT         | 373.0 ms      | 1 chunks, one request per rank                                        |
| roll-up      | 370.8 ms      | sum of the per-op leaf rows below                                     |
| ratio        | 0.994         | roll-up / synthetic TTFT; agreement is not proof of complete coverage |
| computed     | 16,384 tokens | of 16,384; the other 0 came from cache                                |
| prompt rate  | 43,927 tok/s  | the whole prompt over TTFT, per request                               |
| compute rate | 43,927 tok/s  | only the tokens forwarded; the same number at a 0% hit                |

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
| 1     | 0      | 16,384 | 128       | 372.98 | 370.77  | 0.994 |

`prefix` is the synthetic context already in KV. `tail rows` is how many rows the late layers ran on (DSv4.1 decoder SWA bounded replay); `-` means the tail was off. `ratio` compares graph-timed operators with an eager full forward, whose inter-kernel launch costs remain.

## Hotspots -- one TTFT, all layers

| op                                                                                     | 0      | total  | share |
|----------------------------------------------------------------------------------------|--------|--------|-------|
| `layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 179.48 | 179.48 | 48.4% |
| `mlp.experts`                                                                          | 74.96  | 74.96  | 20.2% |
| `attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`               | 65.46  | 65.46  | 17.7% |
| `attn.wq_b`                                                                            | 15.76  | 15.76  | 4.2%  |
| `attn.wo_b`                                                                            | 14.34  | 14.34  | 3.9%  |
| `mlp.shared_experts`                                                                   | 13.04  | 13.04  | 3.5%  |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                       | 10.83  | 10.83  | 2.9%  |
| `attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)`   | 3.61   | 3.61   | 1.0%  |
| `attn.wqkv_a`                                                                          | 3.03   | 3.03   | 0.8%  |
| `mlp.gate`                                                                             | 2.50   | 2.50   | 0.7%  |
| `mlp.topk`                                                                             | 1.00   | 1.00   | 0.3%  |
| `logits`                                                                               | 0.22   | 0.22   | 0.1%  |
| `engram_hasher`                                                                        | 0.05   | 0.05   | 0.0%  |
| `embed_tokens`                                                                         | 0.05   | 0.05   | 0.0%  |
| `hc_head :: final mHC combine`                                                         | 0.01   | 0.01   | 0.0%  |
| `norm`                                                                                 | 0.01   | 0.01   | 0.0%  |
| `mlp.<rest> :: shared+routed add, post-expert collective`                              | -13.57 | -13.57 | -3.7% |

ms per chunk, columns labelled by the prefix each chunk starts on. Leaf rows only, so a column sums to that chunk's roll-up and `share` adds to 100%. A zero is an op that never ran in that chunk. Rows that climb across the table are reading the context; rows that stay flat only ever see the chunk. Attention is expected among the flat ones past the indexer's top 512: beyond that it scores a fixed budget per query however deep the context goes, leaving the indexer's own scan to grow.

## Per layer kind -- deepest chunk, prefix 0

### moe+c0 -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.564  | 15.564   |
| `  attn`                                                                                 | 3.352   | 3.352    |
| `    attn.wqkv_a`                                                                        | 0.132   | 0.132    |
| `    attn.wq_b`                                                                          | 0.777   | 0.777    |
| `    attn.wo_b`                                                                          | 0.701   | 0.701    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.742   | 1.742    |
| `  mlp`                                                                                  | 3.368   | 3.368    |
| `    mlp.gate`                                                                           | 0.111   | 0.111    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.213   | 3.213    |
| `    mlp.shared_experts`                                                                 | 0.621   | 0.621    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.615  | -0.615   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.844   | 8.844    |

### moe+c0+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 15.392  | 15.392   |
| `  attn`                                                                                 | 3.322   | 3.322    |
| `    attn.wqkv_a`                                                                        | 0.136   | 0.136    |
| `    attn.wq_b`                                                                          | 0.827   | 0.827    |
| `    attn.wo_b`                                                                          | 0.694   | 0.694    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 1.665   | 1.665    |
| `  mlp`                                                                                  | 3.368   | 3.368    |
| `    mlp.gate`                                                                           | 0.105   | 0.105    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.211   | 3.211    |
| `    mlp.shared_experts`                                                                 | 0.618   | 0.618    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.604  | -0.604   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.702   | 8.702    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.416   | 5.416    |

### moe+c2+kvsrc+indexer -- x2 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 18.304  | 36.608   |
| `  attn`                                                                                 | 6.197   | 12.393   |
| `    attn.wqkv_a`                                                                        | 0.134   | 0.268    |
| `    attn.wq_b`                                                                          | 0.784   | 1.568    |
| `    attn.wo_b`                                                                          | 0.730   | 1.459    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.086   | 2.171    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.464   | 6.927    |
| `  mlp`                                                                                  | 3.357   | 6.714    |
| `    mlp.gate`                                                                           | 0.107   | 0.215    |
| `    mlp.topk`                                                                           | 0.038   | 0.075    |
| `    mlp.experts`                                                                        | 3.195   | 6.389    |
| `    mlp.shared_experts`                                                                 | 0.613   | 1.225    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.595  | -1.190   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.750   | 17.501   |

### moe+c2 -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 17.081  | 256.216  |
| `  attn`                                                                                 | 4.959   | 74.392   |
| `    attn.wqkv_a`                                                                        | 0.134   | 2.015    |
| `    attn.wq_b`                                                                          | 0.764   | 11.458   |
| `    attn.wo_b`                                                                          | 0.677   | 10.149   |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.385   | 50.770   |
| `  mlp`                                                                                  | 3.344   | 50.154   |
| `    mlp.gate`                                                                           | 0.112   | 1.678    |
| `    mlp.topk`                                                                           | 0.038   | 0.566    |
| `    mlp.experts`                                                                        | 3.209   | 48.137   |
| `    mlp.shared_experts`                                                                 | 0.617   | 9.251    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.632  | -9.478   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.778   | 131.669  |

### moe+c2+kvsrc+indexer+engram -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 18.144  | 18.144   |
| `  attn`                                                                                 | 6.152   | 6.152    |
| `    attn.wqkv_a`                                                                        | 0.134   | 0.134    |
| `    attn.wq_b`                                                                          | 0.754   | 0.754    |
| `    attn.wo_b`                                                                          | 0.724   | 0.724    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 1.056   | 1.056    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 3.484   | 3.484    |
| `  mlp`                                                                                  | 3.327   | 3.327    |
| `    mlp.gate`                                                                           | 0.108   | 0.108    |
| `    mlp.topk`                                                                           | 0.038   | 0.038    |
| `    mlp.experts`                                                                        | 3.209   | 3.209    |
| `    mlp.shared_experts`                                                                 | 0.602   | 0.602    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.629  | -0.629   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 8.664   | 8.664    |
| `engram :: Engram n-gram embedding gate (runs before the layer)`                         | 5.415   | 5.415    |

### moe+c1+kvsrc+indexer+late -- x1 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.950   | 0.950    |
| `  attn`                                                                                 | 0.184   | 0.184    |
| `    attn.wqkv_a`                                                                        | 0.018   | 0.018    |
| `    attn.wq_b`                                                                          | 0.019   | 0.019    |
| `    attn.wo_b`                                                                          | 0.030   | 0.030    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.142   | 0.142    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | -0.025  | -0.025   |
| `  mlp`                                                                                  | 0.555   | 0.555    |
| `    mlp.gate`                                                                           | 0.014   | 0.014    |
| `    mlp.topk`                                                                           | 0.012   | 0.012    |
| `    mlp.experts`                                                                        | 0.539   | 0.539    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.036    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.047  | -0.047   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.211   | 0.211    |

### moe+c1+late -- x15 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.866   | 12.993   |
| `  attn`                                                                                 | 0.113   | 1.699    |
| `    attn.wqkv_a`                                                                        | 0.018   | 0.263    |
| `    attn.wq_b`                                                                          | 0.019   | 0.278    |
| `    attn.wo_b`                                                                          | 0.030   | 0.457    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.047   | 0.701    |
| `  mlp`                                                                                  | 0.551   | 8.272    |
| `    mlp.gate`                                                                           | 0.014   | 0.211    |
| `    mlp.topk`                                                                           | 0.012   | 0.184    |
| `    mlp.experts`                                                                        | 0.541   | 8.114    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.544    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.052  | -0.780   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.201   | 3.021    |

### moe+c1+indexer+late -- x4 layers

| op                                                                                       | ms/call | ms/chunk |
|------------------------------------------------------------------------------------------|---------|----------|
| `layer`                                                                                  | 0.935   | 3.738    |
| `  attn`                                                                                 | 0.176   | 0.706    |
| `    attn.wqkv_a`                                                                        | 0.017   | 0.070    |
| `    attn.wq_b`                                                                          | 0.019   | 0.075    |
| `    attn.wo_b`                                                                          | 0.030   | 0.122    |
| `    attn.sources :: kv-source compressor + indexer (backend forward_low_ratio_sources)` | 0.061   | 0.244    |
| `    attn.<rest> :: q/kv norm+rope+wo_a (fused)+kv write+sparse attn kernel`             | 0.049   | 0.195    |
| `  mlp`                                                                                  | 0.542   | 2.169    |
| `    mlp.gate`                                                                           | 0.014   | 0.056    |
| `    mlp.topk`                                                                           | 0.012   | 0.049    |
| `    mlp.experts`                                                                        | 0.536   | 2.143    |
| `    mlp.shared_experts`                                                                 | 0.036   | 0.146    |
| `    mlp.<rest> :: shared+routed add, post-expert collective`                            | -0.057  | -0.226   |
| `  layer.<rest> :: mHC boundary (hc_post+hc_pre+norms, fused)+row transport+collectives` | 0.216   | 0.864    |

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
