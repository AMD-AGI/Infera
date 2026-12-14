# Code items — the lever itself

Both patches change only the queue that `MooncakeKVManager.add_transfer_request` (prefill side) picks for a KV chunk.
Env names are shown without the personal prefix that the archived patches carry.

## dcp-hashed-room-shard.patch (applied; DCP rounds dcpx7b and later)
- What: if `DCP_SHARD=room` and any destination session `requires_dcp_relayout`, the queue is
  `((bootstrap_room * 0x9E3779B97F4A7C15) >> 32) % len(transfer_queues)`. Otherwise the stock rule applies:
  `sum(dst ports) % len(queues)`.
- Why: a DP1 (DCP) decode gives every room the same destination set. That makes the port sum constant, so one worker
  per prefill rank sent to all 4 decode ranks serially. `room % 4` is the prefill DP rank, so it would be constant too.
- How: prefill-only bind mount of the patched conn.py over the overlay (base sglang overlay 93034eba91; applies to
  sglang main e4d4a9a7 with an offset), plus env `DCP_SHARD=room` on the prefill.
- Effect: py-spy 1 -> 2-4 active workers per rank; KV transfer p50 21.3 -> 11.3 s; 19,691 -> 21,302 tok/s/chip (n=1).
- Note: the missing `mod 2^64` mask does not change bits 32-33 of the product, so `% 4` gives the same queue as the
  masked form.

## xfer-shard-dest-room-mix.v0521.patch (measured same-node, not adopted)
- What: `XFER_SHARD=dest|room|mix` on v0.5.21 (sglang 11b1fb21de). `mix` = masked golden-ratio hash of the room.
  The archived mount also adds a log-only per-shard statistics block (`XFER_LOG=1`), omitted here. It logs per
  shard per minute: enq/deq, queue-wait mean/max, `batch_transfer_sync` calls/blocks/GiB/wall, and idle time.
- Effect: g4xb5 (dest) vs g4xm4 (mix), same node: transfer_kv avg 9.98 -> 2.16 s, 21,262 -> 22,854 (+7.5 %),
  TPOT 13.3 -> 15.0 ms. The user did not adopt it.

Upstream: sglang PR #42163 (open draft, external author) does room sharding with splitmix64 for all destinations.
Prefer it over these local patches.
