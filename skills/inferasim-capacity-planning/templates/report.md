# <Model> on <GPU>: serving shortlist

**Question:** <the sizing question from the brief>

**Answer:** <one sentence: the configuration to confirm first, its GPU count, and whether it meets the latency targets>

| Rank | Configuration | GPUs | TTFT ms | TPOT ms | Tokens/s per GPU | Fits in HBM up to | Source |
|---|---|---|---|---|---|---|---|
| 1 | | | | | | | simulate / anchored / measured |
| 2 | | | | | | | |
| 3 | | | | | | | |

**Source key:** `simulate` ranks candidates only; `anchored` is calibrated by a measured anchor of the same regime; `measured` is a hardware run.

**Assumptions:** <prompt/output tokens or trace, load, prefix-cache hit rate, engine, precision>

**Caveats:** <anything outside InferaSim's boundaries: unanchored GPU, FP4 on gfx942, disaggregation tails, flags it can't rank>

**Next step:** <hardware runs to confirm ranks 1-3, with commands, and anchors to harvest>

Projections are planning estimates, not performance claims.
