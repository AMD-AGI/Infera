"""Time the zero-copy baseline's harness-only parts at decode shapes: full run() vs run() minus the Triton tail launch.
usage (in the serving image): python3 tail_share.py <workset items/codes dir> <op> [impl.py]
With impl.py, the candidate file is timed the same way (its tail launches skipped), so candidate-vs-baseline is kernel-only."""
import importlib.util, json, sys, pathlib, torch
ws = pathlib.Path(sys.argv[1]); op = sys.argv[2]
d = json.load(open(ws / f"definitions/mhc/{op}.json"))
src = pathlib.Path(sys.argv[3]).read_text() if len(sys.argv) > 3 else d["baseline"]
import tempfile
# Private 0700 dir from mkdtemp (unpredictable name, owner-only): nothing another user drops in /tmp is imported.
p = pathlib.Path(tempfile.mkdtemp(prefix="kf_tail_share_")) / "base.py"; p.write_text(src)
spec = importlib.util.spec_from_file_location("kf_base", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
calls = {"n": 0}
orig = getattr(m, "_pack_tail_kernel", None)
class _Skip:
    def __getitem__(self, grid):
        return lambda *a, **k: None
def bench(fn, iters=200):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20): fn()
    g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters): g.replay()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / (iters * 20)
w = str(ws / ("data/hc_ffn_L20.pt" if "bf16" in op else "data/hc_attn_L20.pt"))
for T in ((180, 258, 318, 384) if "decode" in op else (1280, 4121, 16384)):
    torch.manual_seed(0)
    H = 5120
    kw = dict(residual=torch.randn(T, 4, H, device="cuda", dtype=torch.bfloat16), weights=w,
              pre_mix=torch.rand(T, 4, device="cuda"), sublayer_out=torch.randn(T, H, device="cuda", dtype=torch.bfloat16),
              post_layer_mix=torch.rand(T, 4, device="cuda"), comb_res_mix=torch.rand(T, 4, 4, device="cuda"),
              rms_eps=1e-20, hc_eps=1e-6, hc_post_mult_value=2.0, sinkhorn_repeat=20, norm_eps=1e-20)
    if orig is not None: m._pack_tail_kernel = orig
    if hasattr(m, "_mxfp8_pack_kernel"): m._mxfp8_pack_kernel_orig = m._mxfp8_pack_kernel
    full = bench(lambda: m.run(**kw))
    if orig is not None: m._pack_tail_kernel = _Skip()
    if hasattr(m, "_mxfp8_pack_kernel_orig"): m._mxfp8_pack_kernel = _Skip()
    notail = bench(lambda: m.run(**kw))
    if hasattr(m, "_mxfp8_pack_kernel_orig"): m._mxfp8_pack_kernel = m._mxfp8_pack_kernel_orig
    print(json.dumps({"op": op, "T": T, "run_ms": round(full, 4), "run_without_tail_ms": round(notail, 4),
                      "tail_share": round(1 - notail / full, 3)}))
