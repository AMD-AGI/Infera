The engine's cache and the router's routing metadata are sized and evicted **independently**. In the old
sgl-model-gateway, `cache_aware` keeps its own approximate text tree per P DP rank, capped by `--max-tree-size`
(default 2^26 = 67,108,864 characters, ~17.7M tokens here) and trimmed by LRU every 60 s, with no link to what the
engine actually holds. The engine keeps far more per rank: ~36M tokens of GPU KV plus ~55M tokens in the HiCache host
tier. Once the router's metadata for a conversation is evicted, the router no longer knows which rank holds its KV,
routes the next turn by load (wrong rank ~3/4 of the time with 4 ranks), and the KV that is still cached is never
used: the request is recomputed elsewhere.

Measured cost of that mismatch on r57 (first-hand, cumulative per P engine incl. warmup): the HiCache host tier was
written in full (write-through backups 190-196M tokens per P engine, host pool 100% used, 0 tokens dropped), but only
71-74 load-backs (11-12M tokens) ever read it back; host-tier hits were 1.0% of prompt tokens. With affinity kept (same
engine, E1/E1b) the same host tier served 8.3-8.6% of prompt tokens, and with the nightly's sticky router 678-791
load-backs per P engine (135-188M tokens). In other words, on the default router the host memory spent on HiCache
(~100 GB per P rank here) bought almost nothing, and GPU-resident prefixes were lost to misrouting too
