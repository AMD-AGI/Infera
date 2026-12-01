"""Independent check of P7: tool2 decode --full-step N (SGLang's own decode CUDA graphs), then ONE more decode step
replayed through the captured graph under torch.profiler, so the trace shows the kernels the graph actually replays.
Non-spec only. Rank 0 writes <VFY_TRACE_OUT> (chrome trace) and prints a kernel table + graph replay count.

yihou, dsv41 SGLang PD, 2026-11-30. Run inside a yihou-inproc-kvfmt-p7* container from tool2's dsv41 dir:
  VFY_TRACE_OUT=/kvfmt_decode/vfy/x.json python3 /kvfmt_decode/vfy/vfy_graph_trace.py <profile_decode.py args>
The patch is applied at module top level so spawned rank processes (which import __main__ as __mp_main__) get it.
"""

import os
import sys

sys.path.insert(0, os.getcwd())
import profile_decode  # noqa: E402

_orig_full_step = profile_decode.full_step


def _full_step_then_graph_trace(args, mr, spec, rank_print):
    import torch
    from torch.profiler import ProfilerActivity, profile

    import model_bench
    import sglang_bench

    _orig_full_step(args, mr, spec, rank_print)
    if spec is not None:
        rank_print("[vfy] spec decode: graph trace skipped")
        return
    box = profile_decode._count_graph_replays(mr)
    b = model_bench.make_decode_batch(args, mr, args.kv_fill)
    fb = sglang_bench.forward_batch_of(b, mr)
    mr.forward(fb)
    torch.cuda.synchronize()
    n0 = box["n"] if box else None
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        mr.forward(fb)
        torch.cuda.synchronize()
    n1 = box["n"] if box else None
    rank_print(f"[vfy] graph replays during the profiled step: {None if n0 is None else n1 - n0}")
    top, rows = sglang_bench.kernel_rows(prof)
    total = sum(ms for ms, _ in rows.values())
    rank_print(f"[vfy] kernels: {len(rows)} distinct, {sum(n for _, n in rows.values())} launches, {total:.3f} ms")
    for name, (ms, n) in sorted(rows.items(), key=lambda kv: -kv[1][0])[:60]:
        rank_print(f"[vfy]   {ms:8.3f} ms  {n:5d} x {ms * 1000 / n:7.2f} us  {name[:110]}")
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    out = os.environ.get("VFY_TRACE_OUT")
    if out:
        prof.export_chrome_trace(out)
        rank_print(f"[vfy] trace -> {out}")


profile_decode.full_step = _full_step_then_graph_trace

if __name__ == "__main__":
    profile_decode.main()
