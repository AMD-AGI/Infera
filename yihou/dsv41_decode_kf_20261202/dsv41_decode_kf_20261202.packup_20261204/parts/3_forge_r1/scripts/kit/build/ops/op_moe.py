"""PROTECTED case builder + reference: routed MoE experts of the DSv4.1-Flash D engine at decode (EP4, 96 local of 384).

Production call (SGLang 5d521f0d2a moe_runner/aiter.py -> aiter 581579ab fused_moe; args as exported by tool2 t2x_l4k
`aiter::fused_moe_`): hidden bf16 [R, 5120] (R = 4 x Tp global rows after the dispatch all-gather, Tp = 6 x bucket),
w1 fp4x2 [96, 4608, 2560] (gate/up interleaved, a16w4-shuffled), w2 fp4x2 [96, 5120, 1152], topk_weight f32 [R, 6],
topk_ids i32 [R, 6] (global expert ids), expert_mask i32 [384] (1 for this rank's 96), activation Silu, quant_type
per_1x32, w1_scale e8m0 [96*4608, 160], w2_scale e8m0 [96*5120, 72], moe_sorting_dispatch_policy 2, swiglu_limit 10,
gate_mode "interleave", quant_dtype_a fp8 (A8W4: MXFP8 activations x MXFP4 weights). Kernels: opus_moe_sorting x2,
fused_mx_quant_moe_sort, mfma_moe1_silu_mul_afp8_wfp4 (FlyDSL), mxfp4_moe_sort, gemm2_a4w4_port (FlyDSL).

Weights: synthetic logical bf16 experts, quantized with aiter's per_1x32 fp4 quant and laid out with aiter's
shuffle_weight_a16w4 / shuffle_scale_a16w4 (gate_up=True for w1), as aiter's own op_tests/test_moe_2stage.py builds
the a8w4 path; the GPU correctness run proves the layout (a wrong layout scores ~0 dB). Copies 1..N-1 are byte-rolled
copies of copy 0 (distinct addresses and bytes, same value set) - cold weights as in the model (40 layers).
Routing: data/routing.pt (captured from the model's router, see kit/capture/) gives per bucket the topk ids/weights of
a real decode step: these are the "forge"/"full" cases. The "secondary" set uses tool2's routing (seeded uniform
distinct experts per row over all 384), which is what measure/ws_baseline timed: the anchor uses the secondary set.
Reference (fp32 torch): x = MXFP8(hidden) (ue8m0 = ceil(log2(amax/448)), the rule that reproduces aiter's
fused_mx_quant_moe_sort bytes, prior KF notes); stage 1 = aiter.fused_moe.torch_moe_stage1 on the LOGICAL weights
(silu(min(gate,10)) * clamp(up,+-10)); h = MXFP8(stage1); out = torch_moe_stage2 (weighted sum over this rank's
experts; rows routed only to other ranks are 0).
"""
import pathlib

import torch

import wsk  # noqa: E402  (scripts dir is on sys.path: forge_driver.py / tests)

E_ALL, E_LOC, TOPK, H, I = 384, 96, 6, 5120, 2304
RANK = 0                      # local experts 0..95 (the anchor and the model see the same per-expert cost)
SWIGLU_LIMIT = 10.0
BUCKETS_S = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20]
BUCKETS_M = [22, 24, 26, 28, 30, 32, 40]
GATE_CEILING_DB = 30.0  # template sec. 6 (MoE bf16 out); pristine prior A8W4 workset scored 48.8-49.1 dB
GATE_DB = GATE_CEILING_DB
# graph guard bar = the sealed gate (template sec. 5.3, ops with atomics): stage 2 is atomic, the incumbent's eager vs
# eager is 41-68 dB (Forge prepass measurement); leader approval 2026-12-03 ~09:50Z
GUARD_EQUALS_GATE = True
CALLS = 40
EXPERT_BYTES = 4608 * 2560 + 4608 * 160 + 5120 * 1152 + 5120 * 72
ROUTING = pathlib.Path(__file__).resolve().parent.parent / "data" / "routing.pt"


def _uniform_ids(rows, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(rows, E_ALL, generator=g).argsort(1)[:, :TOPK].to(torch.int32)


def _touched(ids):
    loc = ids[(ids >= RANK * E_LOC) & (ids < (RANK + 1) * E_LOC)]
    return int(torch.unique(loc).numel())


def _load_routing():
    if not ROUTING.is_file():
        return None
    return torch.load(ROUTING, map_location="cpu", weights_only=True)


_RT = _load_routing()
CASES = []
for b in BUCKETS_S + BUCKETS_M:
    rows = 24 * b
    bn = "S" if b <= 20 else "M"
    ids = _uniform_ids(rows, 1000 + b)
    CASES.append({"case_id": f"moe_uni_R{rows}", "B": b, "R": rows, "bin": bn, "weight": CALLS,
                  "routing": "uniform", "touched": _touched(ids), "sets": ["secondary"]})
    if _RT is not None and b in _RT["buckets"]:
        CASES.append({"case_id": f"moe_R{rows}", "B": b, "R": rows, "bin": bn, "weight": CALLS, "routing": "captured",
                      "touched": _touched(_RT["buckets"][b]["topk_ids"]), "sets": ["full", "forge"]})


def cold_bytes(c):
    return max(1, c["touched"]) * EXPERT_BYTES


_W = {}


def _weights():
    """Logical + kernel-layout weights (built once per process on the GPU)."""
    if "k" in _W:
        return _W
    import aiter
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
    g = wsk.gen(wsk.case_seed("moe_weights", 0))
    tq = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    w1 = (torch.randn(E_LOC, 2 * I, H, generator=g, device=wsk.DEV) * 0.05).to(torch.bfloat16)
    w1q, w1s = tq(w1, quant_dtype=dtypes.fp4x2)
    del w1
    w2 = (torch.randn(E_LOC, H, I, generator=g, device=wsk.DEV) * 0.05).to(torch.bfloat16)
    w2q, w2s = tq(w2, quant_dtype=dtypes.fp4x2)
    del w2
    w1q = w1q.view(E_LOC, 2 * I, H // 2)
    w2q = w2q.view(E_LOC, H, I // 2)
    _W.update(l1=w1q, l1s=w1s, l2=w2q, l2s=w2s)
    _W["k"] = (shuffle_weight_a16w4(w1q, 16, True), shuffle_scale_a16w4(w1s, E_LOC, True),
               shuffle_weight_a16w4(w2q, 16, False), shuffle_scale_a16w4(w2s, E_LOC, False))
    return _W


def _rolled(t, k):
    """Copy k of a weight or scale tensor: experts rotated by k along dim 0 (w [96, ...]; scales [96 * rows, ...]), so
    every copy is a set of VALID experts with matching scales at distinct addresses (cold, as 40 layers in the model).
    Python attributes (aiter's `is_shuffled`) are kept. (A byte-roll broke weight/scale pairing and pushed the atomic
    stage-2 eager-vs-replay SNR under the guard on some copies, 09:30Z v3-233.)"""
    if not k:
        return t
    r = torch.roll(t.view(torch.uint8), shifts=k * (t.shape[0] // E_LOC), dims=0).view(t.dtype)
    for name, val in getattr(t, "__dict__", {}).items():
        setattr(r, name, val)
    return r


def build(c, n):
    rows = c["R"]
    if c["routing"] == "captured":
        r = _RT["buckets"][c["B"]]
        ids, wts = r["topk_ids"].to(torch.int32), r["topk_weight"].float()
    else:
        ids = _uniform_ids(rows, 1000 + c["B"])
        gw = torch.Generator().manual_seed(2000 + c["B"])
        wts = torch.softmax(torch.randn(rows, TOPK, generator=gw), -1) * 1.5
    g = wsk.gen(wsk.case_seed(c["case_id"], -1))
    hidden = torch.randn(rows, H, generator=g, device=wsk.DEV).to(torch.bfloat16)
    mask = torch.zeros(E_ALL, dtype=torch.int32, device=wsk.DEV)
    mask[RANK * E_LOC:(RANK + 1) * E_LOC] = 1
    W = _weights()
    k1, k1s, k2, k2s = W["k"]
    copies = []
    for i in range(n):
        copies.append(dict(hidden=hidden, w1=_rolled(k1, i), w2=_rolled(k2, i), topk_weight=wts.to(wsk.DEV).contiguous(),
                           topk_ids=ids.to(wsk.DEV).contiguous(), expert_mask=mask, w1_scale=_rolled(k1s, i),
                           w2_scale=_rolled(k2s, i)))
    return copies


def _mxfp8(x):
    r, k = x.shape
    g = x.float().reshape(r, k // 32, 32)
    e = torch.ceil(torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -126) / 448.0))
    q = (g / torch.exp2(e)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * torch.exp2(e)).reshape(r, k)


def reference(c, inp):
    import aiter
    from aiter.fused_moe import torch_moe_stage1, torch_moe_stage2
    W = _weights()
    ids = inp["topk_ids"].long()
    loc = (ids >= RANK * E_LOC) & (ids < (RANK + 1) * E_LOC)
    lid = torch.where(loc, ids - RANK * E_LOC, torch.full_like(ids, -1))
    wts = torch.where(loc, inp["topk_weight"].float(), torch.zeros_like(inp["topk_weight"].float()))
    x = _mxfp8(inp["hidden"])
    o1 = torch_moe_stage1(x, W["l1"], W["l2"], wts, lid, dtype=torch.float32, activation=aiter.ActivationType.Silu,
                          quant_type=aiter.QuantType.per_1x32, a1_scale=None, w1_scale=W["l1s"],
                          swiglu_limit=SWIGLU_LIMIT)
    rows = o1.shape[0]
    h = _mxfp8(o1.reshape(rows * TOPK, I)).view(rows, TOPK, I)
    o2 = torch_moe_stage2(h, W["l1"], W["l2"], wts, lid, dtype=torch.float32, quant_type=aiter.QuantType.per_1x32,
                          w2_scale=W["l2s"], a2_scale=None, doweight=True)
    return [o2.float()]


def score(c, inp, out, ref):
    o = out[0]
    if o.dtype != torch.bfloat16 or tuple(o.shape) != (c["R"], H):
        return float("-inf")
    return wsk.snr_db(ref[0], o.float())
