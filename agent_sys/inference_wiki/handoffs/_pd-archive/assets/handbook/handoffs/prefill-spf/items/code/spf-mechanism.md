# What SPF does in SGLang (code read, v0.5.22-based tree) - no patch needed if your SGLang has the policy

What: `--schedule-policy shortest-prefill-first` is a cache-aware policy (needs the radix/prefix cache).
Why it is the lever: under fcfs a continuing long chunk is admitted first every round and can consume the whole
per-rank chunk budget for tens of rounds while short continuation turns wait behind it (head-of-line blocking).
How (excerpt, `srt/managers/schedule_policy.py`):

```python
@staticmethod
def _shortest_prefill_work(r: Req) -> int:
    return max(1, len(r.origin_input_ids) + len(r.output_ids) - r.num_matched_prefix_tokens)

@staticmethod
def _sort_by_shortest_prefill(waiting_queue, temporary_deprioritized):
    waiting_queue.sort(key=lambda r: (
        r.rid in temporary_deprioritized,
        SchedulePolicy._shortest_prefill_work(r),
        r.time_stats.wait_queue_entry_time))

def shortest_prefill_chunk_limit(self, chunked_req, waiting_queue, budget, page_size):
    """Cap the active prefill chunk to reserve tokens for shorter waiting requests."""
    if self.policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST or budget < 2 * page_size:
        return None
    remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
    reserved = 0
    for req in waiting_queue:
        work = self._shortest_prefill_work(req)
        charge = _ceil_div(work, page_size) * page_size
        if work >= remaining or reserved + charge > budget - page_size:
            break
        reserved += charge
    if not reserved:
        return None
    return (budget - reserved) // page_size * page_size
```

Wiring (`srt/managers/scheduler.py`, `_get_new_batch_prefill_raw`): before the continuing chunk is added,
`adder.chunked_req_limit = self.policy.shortest_prefill_chunk_limit(self.chunked_req, self.waiting_queue,
adder.rem_chunk_tokens or 0, self.page_size)`; `PrefillAdder.add_chunked_req` clamps its tokens to that limit.
The disaggregated prefill loop and the PP loop both go through `get_new_batch_prefill`.
Guards: startup `ValueError` if the prefix cache is disabled; under SPF a second request that would need chunking
in the same round returns `AddReqResult.OTHER` ("Only one unfinished chunked request can be tracked").
No aging: ties only by wait-queue entry time. `hrrn` (`_sort_by_hrrn`) is the aging alternative:
ratio = 1 + (processed_tokens - arrival_processed_tokens) / uncached.
To port to another SGLang version: add the enum value, the two functions above, the `chunked_req_limit` clamp in
`PrefillAdder.add_chunked_req`, and the call in the scheduler (about 60 lines). Upstream sglang (default branch, GitHub code search 2026-10-29)
has the policy name in `schedule_policy.py` and `arg_groups/fields/schedule.py`; parity with this excerpt not compared.
