"""Force other aiter FlyDSL a8w4 MoE GEMM1 / GEMM2 kernels (whole tuned row) for the DeepSeek-V4.1 DECODE MoE only.

The decode experts (DP2 x TP2 MoE: 384 experts, top-6, hidden 5120, inter 1152 per rank, MXFP8 activations x MXFP4
weights) get their kernels from aiter.fused_moe.get_2stage_cfgs, which looks the token bucket (get_padded_M) up in the
merged tuned CSV (/tmp/aiter_configs/tuned_fmoe.csv, built from aiter/configs + configs/model_configs/*.csv; the
dsv41_fp8_tuned_fmoe.csv rows) and builds the MOEMetadata (stage1 / stage2 partials, block_m, intermediate format,
epilog). On this a8w4 path _make_mxfp4_metadata is NOT used, so a kernel-name swap in the partials leaves the rest
of the metadata inconsistent (dmv1). Instead this module re-runs aiter's own lookup with
get_2stage_cfgs(..., config_file=<csv>): a copy of the matching merged-CSV row(s) with kernelName1 / kernelName2 /
block_m replaced, so aiter derives everything else from the new row (same route as scripts/d_moe_variant_bench.py).

Only calls with expert == 384, topk == 6, model_dim == 5120, inter_dim == 1152, fp8 activations and a token bucket
listed in the spec are touched: the DSpark draft MoE (128 experts, top-3) and the prefill a4w4 rows (fp4
activations) never match. The metadata is chosen when the call is first made (eager warm-up / CUDA-graph capture);
graph replays run no Python. get_2stage_cfgs is lru-cached by aiter; our result is memoized per call key as well.
On any failure (row not found, aiter rejects the row, names / block_m not what was asked) it logs once and returns
aiter's default metadata unchanged.

VPD_D_MOE_VARIANT: unset/0 -> off. Otherwise ';'-separated per-bucket overrides
  <bucket>:<bm>|<kernelName1>|<kernelName2>     or     <bucket>:=<other bucket>
  (the second form re-runs aiter's lookup with the other bucket's token key: that bucket's whole tuned row, no CSV
  needed; same as the bench's 'trow' variants)
e.g. "4096:bm64|t64x256x256_w3_bnt0_gui_fp8|L:t64x256x128_atomic_nt_sbm64_sp201;2048:-|-|t64x128x128_atomic_bnt2"
  bucket: aiter token bucket (get_padded_M of the gathered rows: 2048 = 1025..2048, 4096 = 2049..4096, ...)
  bm: 'bm64' / '64' / '-' (keep the row's block_m)
  names: full names or suffixes; '-' keeps the row's kernel. GEMM1 suffix -> flydsl_moe1_afp8_wfp4_bf16_<sfx>;
  GEMM2 'L:<sfx>' -> flydsl_moe2_layout_afp8_wfp4_bf16_<sfx>, 'N:<sfx>' -> flydsl_moe2_afp8_wfp4_bf16_<sfx>, bare
  suffix -> layout family if it contains '_sbm' else non-layout (the bench's variant ids use the same L:/N: form).
VPD_D_MOE_VARIANT_CSV: merged tuned CSV to copy the row from (default: $AITER_CONFIG_FMOE's first file if set, else
  /tmp/aiter_configs/tuned_fmoe.csv, else aiter/configs/model_configs/dsv41_fp8_tuned_fmoe.csv).
Loaded through d_moe_variant.pth (only enable on the D leg: D_ENV_X).
"""

import csv
import hashlib
import os
import sys
import threading

_ENV = os.environ.get("VPD_D_MOE_VARIANT", "0").strip()
_ON = _ENV not in ("", "0")
_TARGET = "aiter.fused_moe"
G1P = "flydsl_moe1_afp8_wfp4_bf16_"
G2L = "flydsl_moe2_layout_afp8_wfp4_bf16_"
G2N = "flydsl_moe2_afp8_wfp4_bf16_"
SHAPE = dict(model_dim=5120, inter_dim=1152, expert=384, topk=6)
CFG_DIR = os.environ.get("VPD_D_MOE_VARIANT_DIR", "/tmp/d_moe_variant")
_lock = threading.Lock()


def _log(msg):
    sys.stderr.write(f"[d_moe_variant] pid {os.getpid()}: {msg}\n")
    sys.stderr.flush()


def full1(n):
    return None if n in (None, "", "-") else (n if n.startswith("flydsl_") else G1P + n)


def full2(n):
    if n in (None, "", "-"):
        return None
    if n.startswith("flydsl_"):
        return n
    if n.startswith("L:"):
        return G2L + n[2:]
    if n.startswith("N:"):
        return G2N + n[2:]
    return G2L + n if "_sbm" in n else G2N + n


def parse_spec(spec):
    """'4096:bm64|kn1|kn2;2048:-|-|kn2' -> {4096: (bm|None, kn1|None, kn2|None)}"""
    out = {}
    for part in spec.replace(",", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        tok, rest = part.split(":", 1)
        if rest.strip().startswith("="):   # '4096:=2048': use bucket 2048's whole tuned row (token-key remap)
            out[int(tok)] = ("remap", int(rest.strip()[1:]))
            continue
        bm, k1, k2 = rest.split("|")
        bm = bm.strip().lower().removeprefix("bm")
        out[int(tok)] = (int(bm) if bm not in ("", "-") else None, full1(k1.strip()), full2(k2.strip()))
    return out


def kname(st):
    kw = getattr(st, "keywords", None) or {}
    return kw.get("kernelName", kw.get("kernelName1", kw.get("kernelName2")))


def merged_csv_path():
    p = os.environ.get("VPD_D_MOE_VARIANT_CSV")
    if p:
        return p
    env = os.environ.get("AITER_CONFIG_FMOE", "")
    if env and os.path.exists(env.split(":")[0]):
        return env.split(":")[0]
    if os.path.exists("/tmp/aiter_configs/tuned_fmoe.csv"):
        return "/tmp/aiter_configs/tuned_fmoe.csv"
    try:
        import aiter
        return os.path.join(os.path.dirname(aiter.__file__), "configs", "model_configs", "dsv41_fp8_tuned_fmoe.csv")
    except Exception:  # noqa: BLE001
        return "/tmp/aiter_configs/tuned_fmoe.csv"


def _eq(a, b):
    try:
        return int(float(a)) == int(float(b))
    except (TypeError, ValueError):
        return str(a).strip() == str(b).strip()


def make_cfg_file(bound, def_kn1, def_kn2, def_bm, kn1, kn2, bm, src=None):
    """One-file aiter config for config_file=: every row of the merged tuned CSV that matches this call's
    (token, model_dim, inter_dim, expert, topk) and the DEFAULT kernels/block_m, with kernelName1/2 and block_m
    replaced. bound: get_2stage_cfgs arguments by name. Returns the path (content-addressed, written atomically)."""
    src = src or merged_csv_path()
    with open(src, newline="", errors="replace") as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames or [])
        rows = []
        for r in rd:
            if not all(_eq(r.get(k), bound.get(k)) for k in ("token", "model_dim", "inter_dim", "expert", "topk")):
                continue
            if (r.get("kernelName1") or "").strip() != def_kn1 or (r.get("kernelName2") or "").strip() != def_kn2:
                continue
            if def_bm is not None and r.get("block_m") not in (None, "") and not _eq(r.get("block_m"), def_bm):
                continue
            rows.append(r)
    if not rows:
        raise LookupError(f"no row in {src} for token {bound.get('token')} with kernels {def_kn1} / {def_kn2} "
                          f"block_m {def_bm}")
    out = []
    for r in rows:
        r = dict(r)
        r["kernelName1"], r["kernelName2"] = kn1, kn2
        if bm is not None:
            r["block_m"] = str(bm)
        out.append(r)
    h = hashlib.sha1(("|".join(fields) + "\n" + "\n".join("|".join(str(r.get(k, "")) for k in fields) for r in out))
                     .encode()).hexdigest()[:16]
    os.makedirs(CFG_DIR, exist_ok=True)
    path = os.path.join(CFG_DIR, f"{h}.csv")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(out)
        os.replace(tmp, path)
    return path


def is_target(bound):
    if not all(_eq(bound.get(k), v) for k, v in SHAPE.items()):
        return False
    return "float8" in str(bound.get("q_dtype_a"))


def _patch(m):
    import inspect

    orig = m.get_2stage_cfgs
    if getattr(orig, "_d_moe_variant", False):
        return
    sig = inspect.signature(getattr(orig, "__wrapped__", orig))
    if "config_file" not in sig.parameters:
        _log(f"aiter.fused_moe.get_2stage_cfgs{sig} has no config_file parameter: NOT patching")
        return
    spec = parse_spec(_ENV)
    memo, logged = {}, set()

    def get_2stage_cfgs(*a, **k):
        try:
            key = (a, tuple(sorted(k.items())))
            hash(key)
        except TypeError:
            return orig(*a, **k)
        md = memo.get(key)
        if md is not None:
            return md
        md = orig(*a, **k)
        try:
            b = sig.bind(*a, **k)
            b.apply_defaults()
            A = b.arguments
            tok = int(A.get("token"))
            if A.get("config_file") is None and tok in spec and is_target(A):
                d1, d2, dbm = kname(md.stage1), kname(md.stage2), getattr(md, "block_m", None)
                if spec[tok][0] == "remap":
                    A["token"] = spec[tok][1]
                    new = orig(*b.args, **b.kwargs)
                    got = (kname(new.stage1), kname(new.stage2), getattr(new, "block_m", None))
                    tag = (tok, A.get("expert"), A.get("topk"))
                    if tag not in logged:
                        logged.add(tag)
                        _log(f"bucket {tok} (E{A.get('expert')} top{A.get('topk')} {A.get('model_dim')}x"
                             f"{A.get('inter_dim')} {A.get('q_dtype_a')}): row of bucket {spec[tok][1]}: stage1 {d1} -> "
                             f"{got[0]}, stage2 {d2} -> {got[1]}, block_m {dbm} -> {got[2]}")
                    md = new
                    memo[key] = md
                    return md
                bm, kn1, kn2 = spec[tok]
                want = (kn1 or d1, kn2 or d2, bm if bm is not None else dbm)
                if want != (d1, d2, dbm):
                    with _lock:
                        A["config_file"] = make_cfg_file(A, d1, d2, dbm, *want)
                    new = orig(*b.args, **b.kwargs)
                    got = (kname(new.stage1), kname(new.stage2), getattr(new, "block_m", None))
                    tag = (tok, A.get("expert"), A.get("topk"))
                    if got[:2] != want[:2] or (got[2] is not None and want[2] is not None and int(got[2]) != int(want[2])):
                        if tag not in logged:
                            logged.add(tag)
                            _log(f"bucket {tok}: aiter built {got} for requested {want}: keeping default {(d1, d2, dbm)}")
                    else:
                        if tag not in logged:
                            logged.add(tag)
                            _log(f"bucket {tok} (E{A.get('expert')} top{A.get('topk')} {A.get('model_dim')}x"
                                 f"{A.get('inter_dim')} {A.get('q_dtype_a')}): stage1 {d1} -> {got[0]}, stage2 {d2} -> "
                                 f"{got[1]}, block_m {dbm} -> {got[2]} (row file {A['config_file']})")
                        md = new
        except Exception as e:  # noqa: BLE001
            tag = ("err", repr(a[:5]))
            if tag not in logged:
                logged.add(tag)
                _log(f"override failed for {a[:5]}: {type(e).__name__}: {str(e)[:300]}; keeping aiter default")
        memo[key] = md
        return md

    get_2stage_cfgs._d_moe_variant = True
    get_2stage_cfgs.__wrapped__ = orig
    get_2stage_cfgs.cache_clear = getattr(orig, "cache_clear", lambda: None)
    m.get_2stage_cfgs = get_2stage_cfgs
    cc = getattr(orig, "cache_clear", None)
    if cc is not None:
        cc()
    _log(f"patched {_TARGET}.get_2stage_cfgs for E{SHAPE['expert']} top{SHAPE['topk']} {SHAPE['model_dim']}x"
         f"{SHAPE['inter_dim']} fp8-act decode MoE: " + "; ".join(
             f"{t}: row of bucket {v[1]}" if v[0] == "remap" else f"{t}: bm {v[0] or '-'} | {v[1] or '-'} | {v[2] or '-'}"
             for t, v in sorted(spec.items())))


if _ON:
    try:
        parse_spec(_ENV)
    except Exception as e:  # noqa: BLE001
        _log(f"bad VPD_D_MOE_VARIANT={_ENV!r} ({e!r}): disabled")
        _ON = False

if _ON:
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        import importlib.abc

        class _Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname != _TARGET:
                    return None
                for finder in sys.meta_path:
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
                else:
                    return None
                loader = spec.loader
                orig_exec_module = loader.exec_module

                def exec_module(module):
                    orig_exec_module(module)
                    try:
                        _patch(module)
                    except Exception as e:  # noqa: BLE001
                        _log(f"patch of {fullname} failed: {e!r}")

                loader.exec_module = exec_module
                return spec

        sys.meta_path.insert(0, _Finder())
