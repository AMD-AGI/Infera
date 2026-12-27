#!/usr/bin/env python3
"""CPU-only checks of the decode KF kit (forge2, 2026-12-02). No GPU, no network, writes nothing outside a temp dir.

usage: WSK_DEVICE=cpu python3 -P tests/test_kit_cpu.py [KIT_DIR]
Checks: py_compile of every kit .py; case lists vs graph buckets and bins; invocation_spec/driver/cases agreement;
workset.yaml protected hashes; references against independent re-implementations (GEMM dequant matmul, sparse MLA
trailer-layout decode + sink softmax, mHC boundary kernel semantics incl. the 80-slice partial order and sinkhorn);
score sanity (wrong dtype -> -inf, perturbation lowers SNR); fp8 grid SNR of the incumbent rule vs the mHC gate
ceiling; run_forge.sh --dry-run command shape.
"""
import json
import math
import os
import pathlib
import py_compile
import subprocess
import sys
import tempfile

os.environ.setdefault("WSK_DEVICE", "cpu")
KIT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]).resolve()
STAGE = KIT / "stage"
BUCKETS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 40]
FAILS = []
DATA_OPS = ("dsv41_moe_experts_decode", "dsv41_indexer_decode")


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def load_op(opname, mod):
    sd = STAGE / f"ws_{opname}" / "operators" / opname / "scripts"
    sys.path.insert(0, str(sd))
    import importlib
    for m in ("wsk", mod):
        sys.modules.pop(m, None)
    wsk = importlib.import_module("wsk")
    op = importlib.import_module(mod)
    sys.path.pop(0)
    return wsk, op


def t_compile():
    n = 0
    for p in KIT.rglob("*.py"):
        if "__pycache__" in p.parts or "local_test" in p.parts:
            continue
        with tempfile.TemporaryDirectory() as td:
            py_compile.compile(str(p), cfile=str(pathlib.Path(td) / "x.pyc"), doraise=True)
        n += 1
    check(n > 10, f"py_compile {n} files")
    for p in [x for x in KIT.rglob("*.sh") if "local_test" not in x.parts]:
        r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
        check(r.returncode == 0, f"bash -n {p.relative_to(KIT)} {r.stderr.strip()[:200]}")


def t_cases():
    import yaml
    sys.path.insert(0, str(KIT / "build"))
    import make_ws
    sys.path.pop(0)
    for opname in make_ws.OPS:
        ws = STAGE / f"ws_{opname}"
        od = ws / "operators" / opname
        cases = json.loads((od / "tests/cases.json").read_text())
        spec = json.loads((od / "invocation_spec.json").read_text())
        sel = spec["tests"]["driver_contract"]["case_selectors"]
        check(sel == [c["case_id"] for c in cases if "forge" in c["sets"]], f"{opname}: case_selectors == forge cases")
        if opname in DATA_OPS:
            check(not sel, f"{opname}: no Forge cases before the capture data is staged (refresh adds them)")
            if opname == "dsv41_moe_experts_decode":
                bs = sorted(c["B"] for c in cases if "secondary" in c["sets"])
                check(bs == BUCKETS, f"{opname}: secondary (uniform routing) cases cover all 21 buckets")
            continue
        check(all("full" in c["sets"] and "forge" in c["sets"] for c in cases), f"{opname}: forge set == full set")
        groups = {}
        for c in cases:
            key = c.get("op", opname)
            groups.setdefault(key, []).append(c)
        for key, lst in groups.items():
            bs = sorted(c["B"] for c in lst)
            check(bs == BUCKETS, f"{opname}/{key}: 21 graph buckets {bs == BUCKETS}")
            check(all(c["bin"] == ("S" if c["B"] <= 20 else "M") for c in lst), f"{opname}/{key}: bins S<=20<M")
            rows = [c.get("M", c.get("T")) for c in lst]
            check(rows == [6 * c["B"] for c in lst], f"{opname}/{key}: rows = 6 x B")
        doc = yaml.safe_load((ws / "workset.yaml").read_text())
        for k in ("schema_version", "workset_id", "image", "timing", "gate", "operators", "bins", "kb"):
            check(k in doc, f"{opname}: workset.yaml has {k}")
        r = subprocess.run([sys.executable, str(KIT / "build/make_ws.py"), "verify", str(ws)], capture_output=True,
                           text=True)
        check(r.returncode == 0, f"{opname}: protected hashes verify ({r.stdout.strip()[-60:]})")
        eng = STAGE / f"engine_{opname}"
        es = json.loads((eng / "EDITABLE_SOURCES.json").read_text())
        check((eng / es["entry"]).is_file() and all((eng / s["rel"]).is_file() for s in es["sources"]),
              f"{opname}: engine has entry + editable sources")


def t_gemm():
    import torch
    wsk, op = load_op("dsv41_mxfp8_gemm_decode", "op_gemm")
    c = dict(next(x for x in op.CASES if x["case_id"] == "wqkv_a_M6"))
    inp = op.build(c, 1)[0]
    ref = op.reference(c, inp)[0]
    # independent: per-block loop dequant in float64
    xq, xs, w, ws = inp["xq"].double(), inp["xs"].double(), inp["w"].double(), inp["ws"].double()
    M, K = xq.shape
    N = w.shape[0]
    xd = xq * torch.pow(2.0, xs - 127).repeat_interleave(32, 1)
    wd = torch.empty_like(w)
    for nb in range((N + 31) // 32):
        for kb in range(K // 32):
            wd[nb * 32:(nb + 1) * 32, kb * 32:(kb + 1) * 32] = w[nb * 32:(nb + 1) * 32, kb * 32:(kb + 1) * 32] * \
                2.0 ** (ws[nb, kb].item() - 127)
    ind = xd @ wd.t()
    s = wsk.snr_db(ind, ref)
    check(s > 100, f"gemm reference == independent block dequant ({s:.1f} dB)")
    out = ref.to(torch.bfloat16)
    s_ok = op.score(c, inp, [out], [ref])
    check(s_ok > 45, f"gemm bf16-rounded reference scores {s_ok:.1f} dB > 45")
    check(op.score(c, inp, [ref], [ref]) == float("-inf"), "gemm fp32 output rejected (dtype)")
    bad = (ref * 1.01).to(torch.bfloat16)
    check(op.score(c, inp, [bad], [ref]) < s_ok, "gemm perturbation lowers SNR")
    check(op.cold_bytes(c) == 1792 * 5120 * (1 + 1 / 1024), "gemm cold bytes = N*K*(1+1/1024)")
    nq = wsk.n_copies(op.cold_bytes(dict(N=32768, K=1280)))
    check(nq == math.ceil(2 * 288 * 2**20 / (32768 * 1280 * (1 + 1 / 1024))), f"gemm wq_b copies = {nq} (template rounds to 14)")


def t_smla():
    import torch
    wsk, op = load_op("dsv41_sparse_mla_decode", "op_smla")
    c = dict(next(x for x in op.CASES if x["case_id"] == "smla_T12"))
    inp = op.build(c, 1)[0]
    T = c["T"]
    idx = inp["indices"].view(T, -1).long()
    eidx = inp["extra_indices_in_kvcache"].view(T, -1).long()
    nslot_main = inp["k_cache"].shape[0] * 256
    nslot_ext = inp["extra_k_cache"].shape[0] * 256
    check(idx.min() >= 0 and idx.max() < nslot_main, "smla SWA indices in range")
    check(eidx.min() >= 0 and eidx.max() < nslot_ext, "smla compressed indices in range")
    check(all(len(set(r.tolist())) == 512 for r in eidx), "smla compressed indices distinct per row")
    check(all((idx[r] // 256 == idx[r, 0] // 256).all() for r in range(T)), "smla SWA window inside one page")
    ov = len(set(eidx[0].tolist()) & set(eidx[1].tolist())) / 512
    check(0.4 < ov < 0.9, f"smla rows of one request overlap partially ({ov:.2f})")
    # independent decode of the trailer layout (aiter pa_decode_sparse docstring: page = block x 576 data, then
    # block x 8 scale bytes; 7 ue8m0 per 64 NoPE values) for a few slots
    raw = inp["extra_k_cache"].view(torch.uint8).squeeze(2)
    flat = raw.reshape(raw.shape[0], -1)
    deq = op._deq(raw)
    worst = 0.0
    for slot in eidx[0, :16].tolist():
        pg, row = divmod(slot, 256)
        rec = flat[pg, row * 576:(row + 1) * 576]
        scl = flat[pg, 256 * 576 + row * 8: 256 * 576 + row * 8 + 8]
        nope = rec[:448].view(torch.float8_e4m3fn).double()
        nope = nope * torch.pow(2.0, scl[:7].double() - 127).repeat_interleave(64)
        rope = rec[448:].view(torch.bfloat16).double()
        ind = torch.cat([nope, rope])
        worst = max(worst, (ind - deq[slot].double()).abs().max().item())
    check(worst == 0.0, f"smla trailer decode == independent byte decode (max diff {worst})")
    ref = op.reference(c, inp)[0]
    # independent one-row attention with sink (float64)
    r = 7
    kv = torch.cat([deq[idx[r]].double(), op._deq(raw)[eidx[r]].double()]) if False else \
        torch.cat([op._deq(inp["k_cache"].view(torch.uint8).squeeze(2))[idx[r]].double(), deq[eidx[r]].double()])
    q = inp["q"].view(T, 64, 512)[r].double()
    s = q @ kv.t() * op.SCALE
    sink = inp["attn_sink"].double()
    mx = torch.maximum(s.max(1).values, sink)
    p = torch.exp(s - mx[:, None])
    den = p.sum(1) + torch.exp(sink - mx)
    o = (p / den[:, None]) @ kv
    sn = wsk.snr_db(o, ref.view(T, 64, 512)[r])
    check(sn > 100, f"smla reference row == independent sink softmax ({sn:.1f} dB)")
    check(op.score(c, inp, [ref.to(torch.bfloat16)], [ref]) > 40, "smla bf16-rounded reference passes")
    check(op.score(c, inp, [ref], [ref]) == float("-inf"), "smla fp32 output rejected (dtype)")
    c40 = dict(next(x for x in op.CASES if x["case_id"] == "smla_T240"))
    check(wsk.n_copies(op.cold_bytes(c40)) >= 4, f"smla T240 copies {wsk.n_copies(op.cold_bytes(c40))}")


def _mhc_kernel_semantics(inp, slices=80, blk=64, iters=20, eps=1e-6, rms_eps=1e-20, neps=1e-20):
    """Independent float32 port of _hc_boundary_partial_kernel (HAS_POST, HAS_COMBINE) + the sinkhorn row +
    rmsnorm_fake_quant_row(EMIT_FP8), following the kernel order: per slice partial dot, then a sum over slices."""
    import torch
    x = inp["x"].float()
    res = inp["residual"].float()
    post, comb, pre = inp["post"].float(), inp["comb"].float(), inp["pre_prev"].float()
    M, HC, H = res.shape
    w = inp["hc_fn"].float()
    ro = torch.zeros(M, HC, H)
    y = torch.zeros(M, H)
    pm = torch.zeros(slices, M, 24)
    psq = torch.zeros(slices, M)
    for t in range(slices):
        hs = slice(t * blk, (t + 1) * blk)
        for k in range(HC):
            v = x[:, hs] * post[:, k:k + 1]
            for j in range(HC):
                v = v + res[:, j, hs] * comb[:, j, k:k + 1]
            vb = v.to(torch.bfloat16).float()
            ro[:, k, hs] = vb
            y[:, hs] += pre[:, k:k + 1] * vb
            pm[t] += vb @ w[:, k * H + t * blk: k * H + (t + 1) * blk].t()
            psq[t] += (vb * vb).sum(1)
    a = pm.sum(0)
    sq = psq.sum(0)
    rs = 1.0 / torch.sqrt(sq / (HC * H) + rms_eps)
    s, b = inp["hc_scale"].float(), inp["hc_base"].float()
    pre_o = torch.sigmoid(a[:, :4] * rs[:, None] * s[0] + b[:4]) + eps
    post_o = 2 * torch.sigmoid(a[:, 4:8] * rs[:, None] * s[1] + b[4:8])
    cm = (a[:, 8:] * rs[:, None] * s[2] + b[8:]).view(M, 4, 4)
    cm = torch.exp(cm - cm.max(2, keepdim=True).values)
    cm = cm / cm.sum(2, keepdim=True) + eps
    cm = cm / (cm.sum(1, keepdim=True) + eps)
    for _ in range(iters - 1):
        cm = cm / (cm.sum(2, keepdim=True) + eps)
        cm = cm / (cm.sum(1, keepdim=True) + eps)
    yb = y.to(torch.bfloat16).float()
    rstd = 1.0 / torch.sqrt((yb * yb).sum(1, keepdim=True) / H + neps)
    norm = (yb * rstd * inp["norm_weight"].float()).to(torch.bfloat16)
    g = norm.float().view(M, H // 32, 32)
    amax = g.abs().amax(-1).clamp_min(2.0 ** -126)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127)
    sc = torch.exp2(e)
    q8 = (g / sc[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    xs = (e + 127).to(torch.uint8)
    return [ro.to(torch.bfloat16), y.to(torch.bfloat16), pre_o, post_o, cm, q8.view(M, H), xs, norm]


def t_mhc():
    import torch
    wsk, op = load_op("dsv41_mhc_boundary_decode", "op_mhc")
    c = dict(next(x for x in op.CASES if x["case_id"] == "mhc_M12"))
    inp = op.build(c, 1)[0]
    ref = op.reference(c, inp)
    sem = _mhc_kernel_semantics(inp)
    sc = op.score(c, inp, sem, ref)
    print("     mhc kernel-semantics port vs reference:", sc)
    check(min(v for k, v in sc.items() if k != "x_fp8_dequant") > 40, "mhc reference == kernel-order port (>40 dB, "
          "all non-fp8 outputs)")
    check(28.0 < sc["x_fp8_dequant"] < 35.0, f"mhc fp8 grid dequant SNR {sc['x_fp8_dequant']:.1f} dB in (28, 35): "
          f"sealed gate = min({op.GATE_CEILING_DB}, incumbent - 3) stays reachable")
    bad = list(sem)
    bad[0] = sem[0].float().to(torch.float32)
    check(op.score(c, inp, bad, ref) == {"residual_out": float("-inf")}, "mhc wrong dtype rejected")
    check(len(op.OUT_SPEC) == 8, "mhc 8 outputs")


def t_moe_cpu():
    """CPU-checkable parts of op_moe: activation quant rule, touched-expert count, cold bytes, uniform routing."""
    import torch
    wsk, op = load_op("dsv41_moe_experts_decode", "op_moe")
    ids = op._uniform_ids(24, 1)
    check(ids.shape == (24, 6) and all(len(set(r.tolist())) == 6 for r in ids), "uniform routing: 6 distinct experts per row")
    t = op._touched(ids)
    loc = {int(x) for x in ids.flatten() if x < 96}
    check(t == len(loc), f"touched local experts {t}")
    c = next(x for x in op.CASES if x["case_id"] == "moe_uni_R960")
    check(op.cold_bytes(c) == c["touched"] * op.EXPERT_BYTES and c["touched"] >= 90, f"R960 touches {c['touched']} of 96")
    x = torch.randn(4, 64) * 3
    q = op._mxfp8(x)
    s = wsk.snr_db(x, q)
    check(28 < s < 35, f"MoE MXFP8 activation rule SNR {s:.1f} dB")


def t_dryrun():
    kb = KIT.parent / "src/aklr/harness/skills/kernel-optimization-book"
    if not (kb / "SKILL.md").is_file():
        check(False, f"AKLR KB checkout missing at {kb}")
        return
    for opname, entry in (("dsv41_mxfp8_gemm_decode", "gemm_decode.py"),
                          ("dsv41_sparse_mla_decode", "sparse_mla_decode.py"),
                          ("dsv41_mhc_boundary_decode", "mhc_decode.py"),
                          ("dsv41_moe_experts_decode", "moe_decode.py"),
                          ("dsv41_indexer_decode", "indexer_decode.py")):
        rf = STAGE / f"ws_{opname}" / "operators" / opname / "run_forge.sh"
        eng = STAGE / f"engine_{opname}"
        env = dict(os.environ, AKLR_KB_ROOT=str(kb))
        r = subprocess.run(["sh", str(rf), "--dry-run", "--workspace", str(eng), "--gpu", "0", "--max-hours", "8",
                            "--snr-threshold", "28.5", "--model", "M"], capture_output=True, text=True, env=env)
        out = r.stdout
        ok = (r.returncode == 0 and "kernelforge.cli forge-loop" in out and f"--kernel {entry}" in out
              and ("--kernel-backend flydsl" if opname in DATA_OPS else "--kernel-backend triton") in out
              and out.count("--skill-dir") == 2 and "--program-md-file" in out
              and "--snr-threshold 28.5" in out and "--invocation-spec-file" in out)
        check(ok, f"{opname}: run_forge.sh --dry-run shape ({r.stderr.strip()[:200]})")
        r2 = subprocess.run(["sh", str(rf), "--dry-run", "--resume", "--workspace", str(eng)], capture_output=True,
                            text=True, env=env)
        check(r2.returncode == 0 and "--program-md-file" not in r2.stdout and r2.stdout.count("--skill-dir") == 2,
              f"{opname}: resume dry-run keeps KB dirs, no fresh-only flags")


def main():
    for t in (t_compile, t_cases, t_gemm, t_smla, t_mhc, t_moe_cpu, t_dryrun):
        print(f"== {t.__name__}")
        t()
    print(f"\n{len(FAILS)} failure(s)")
    for f in FAILS:
        print("  -", f)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
