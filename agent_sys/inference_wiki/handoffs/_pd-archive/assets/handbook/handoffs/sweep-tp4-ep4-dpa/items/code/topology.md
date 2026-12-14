# topology.py — what made DPA measurable in the in-process decode bench

What: a CPU-only module of the in-process decode bench (copied verbatim, 2026-09-10 version, no paths inside).
Why: the earlier bench only supported DP1 / EP1; DPA needs a real 4-replica topology, DP token metadata and
replica-aware accounting.
How it is used by `bench/profile_decode.py`:

| Function | Role | Trap it avoids |
|---|---|---|
| `DecodeTopology` | global C -> dp_size, local bs, per-rank `ParallelState` kwargs (`attn_tp_size = tp/dp`, `attn_dp_rank`, `moe_ep_rank`) | C not divisible by dp; EP not dividing TP |
| `prepare_dp_metadata` | sets `global_num_tokens = [local_bs]*dp` in BASE requests | the pinned ForwardBatch scales by speculative phase itself; multiplying by draft tokens again is wrong |
| `rank_progress_signature` / `validate_rank_progress` | 7 integers per rank, all-gathered every iteration | divergent completion across DP shards deadlocks collectives; encodes invalid state instead of raising before the collective |
| `aggregate_rank_summaries` | counts rank 0 only without DPA, every rank with DPA; elapsed = max over ranks | 4x double count of TP replicas or missing DP shards |

Not an SGLang/AITER patch; no core change was made for this sweep.
