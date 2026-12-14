# Call-site top-k guard (diagnostic pattern, not a fix)

The guard that finally caught the bad call (v2/v3 of a kit-local mount over the `sgl_kernel` top-k Python wrapper).
Shown as a pattern; env/log names are renamed to neutral ones here (`TOPK_GUARD`, `SKGUARD`).

Design rules (each learned from a blind guard version):
1. Sit at the choke point every caller passes through (the Python wrapper of the AOT top-k ops), key counters by call
   site (3 frames).
2. Allocate the device counters before any CUDA-graph capture (the indexer guard v5 armed them in `Indexer.__init__`);
   a lazily allocated counter is absent from graphs captured earlier.
3. Device-side counters (no host sync on the hot path) so graph replays are counted; a daemon thread prints them.
4. Eager calls are rare in serving and the faulting one kills the process before a periodic logger flushes, so check
   eager calls synchronously BEFORE the kernel launch and log a BAD call with shapes, lengths and the Python stack.
5. A `mask` mode clamps lengths into the row and dumps the ForwardBatch + attention metadata found up the stack, so the
   run survives and yields many samples.

Core check (excerpt, condensed from the mounted file):

```python
def _guard(fn_name, score, lengths, row_starts):
    if MODE == "off" or lengths is None:
        return lengths
    capturing = torch.cuda.is_current_stream_capturing()
    width = score.shape[1]
    ln = lengths.to(torch.int64)
    end = ln + row_starts.to(torch.int64) if row_starts is not None else ln
    bad = (end > width) | (ln < 0)
    # ... device counters updated with bad.sum(), max(end - width), max(len) (graph-safe) ...
    if not capturing:
        nb = int(bad.sum())            # synchronous on eager calls only
        if nb:
            log.warning("SKGUARD-EAGER BAD %s score=%s width=%d max_len=%d stack=%s",
                        site, tuple(score.shape), width, int(ln.max()),
                        "".join(traceback.format_stack(limit=14)[:-1]))
    if MODE == "mask":
        if row_starts is not None:
            return torch.minimum(lengths, width - row_starts.to(lengths.dtype)).clamp_min(0)
        return lengths.clamp(0, width)
    return lengths

# in each wrapper, before the op:
lengths = _guard("fast_topk_transform_fused", score, lengths, row_starts)
```

What it recorded on GLM-5.2 (dbge5a): a BAD call from `Indexer._forward_cuda_k_only` with `score=(1, 2048)`,
`max_len=104740`, batch `ForwardMode.IDLE`, `bs 2`, `seq_lens [1, 1]`, attention metadata `cache_seqlens [104740]`.
Unit-tested inside the image on one GPU (eager log, graph-replay counting 5/5, mask clamp).
