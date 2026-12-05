"""ab_overlay6 (12-04, round 3) = ab_overlay5q made parametric: KFOV_ROOT default <this dir>/root; the expected HEAD per op
is read from <root>/rebuild_report.json (tools/rebuild_src.py; or KFOV_EXPECT_JSON) and the per-op editable module
sets from <root>/src/<run>/EDITABLE_SOURCES.json at activation (the hard-coded round-2 tables are the fallback only).
ab_overlay5q = ab_overlay5p + namespace-sglang activation fix (12-04: with cwd /sgl-workspace and sys.path[0] = cwd, as
`python3 -m sglang.launch_server` in the image, find_spec("sglang") returns the repo-root namespace /sgl-workspace/sglang with
loader None, so the top-level hook never fired; now the first sglang.* submodule activates the overlay before it executes).
ab_overlay5p = ab_overlay5 + a periodic state dump thread (KFOV_DUMP_S, default 60 s; e2e activation debug).
KF best-commit overlay, v5: the five Forge round-2 HEAD commits + aiter main's MoE router top-k kernel, for the offline
tool3 A/B (dsv41 decode, image v1.0.0-20261201, sglang 5d521f0d2a, aiter 581579ab). Structure and guarantees as
ab_overlay4/sitecustomize.py; the per-op routing lives in the _ov_<op>.py shims next to this file.

KFOV_OPS (comma list; empty or unset = no-op, the A side): gemm, smla, mhc, moe, indexer (alias idx), topk.
An unknown name fails the run at activation (overlay4 ignored it silently).
  op       Forge run (HEAD)                      shim        call site patched
  mhc      dsv41_mhc_boundary_decode (9c51a1a)   _ov_mhc     sglang.kernels.ops.layernorm.mhc_boundary_hip
                                                             .hc_boundary_fused_deferred / .rmsnorm_with_sinkhorn
  indexer  dsv41_indexer_decode (607d64c)        _ov_indexer sglang.srt.layers.attention.dsv4.low_ratio_backend_hip
                                                             .low_ratio_index_topk_hip_{decode,extend} (+ radix rebind)
  smla     dsv41_sparse_mla_decode (7c59eef)     _ov_smla    sglang.srt.layers.attention.hip_flash_mla.aiter_sparse_decode_fwd
  gemm     dsv41_mxfp8_gemm_decode (950c607)     _ov_gemm    sglang.kernels.ops.gemm.mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear
  moe      dsv41_moe_experts_decode (97b6aa9)    _ov_moe     aiter.fused_moe.fused_moe (image module; checkout kept beside it)
  topk     aiter main 826369e9a module_moe_topk  _ov_topk    aiter.topk_gating (built .so, $KFOV_TOPK_SO)
Entries load from $KFOV_ROOT/src/<run>/<entry>.py (default KFOV_ROOT = <this dir>/root_r2, rebuilt by
tools/rebuild_src.py with a blob-chain check). Each entry's COMMIT file must name the HEAD above (KFOV_EXPECT_COMMIT=0
skips that check, e.g. for an older-commit ablation).

Activation is lazy (right after the top-level `sglang` package executes, as overlay4). Entry-load order is FIXED:
    mhc (patched at once) -> indexer -> smla -> gemm -> moe -> topk
Why (static module-level import closure over the image aiter / sglang sources, tools/import_closure.py; conditional
imports included, dynamic ones not):
  - the smla and indexer entries' imports reach the image's sglang.kernels.ops.layernorm.mhc_boundary_hip and
    rmsnorm_fake_quant_amd_gfx95 (via sglang.srt.layers.quantization -> ... -> layers.layer_boundary.residual.mhc),
    i.e. mhc's two editable modules: loaded after them, the mhc entry would raise. mhc goes first and is patched
    before any other entry loads, so nothing can from-import its unpatched functions.
  - the mhc, smla and indexer entries' imports reach the image's aiter.fused_moe (via sglang.srt.layers.moe.topk):
    the moe op therefore uses _ov_moe.load_entry (keeps the image module as the process default, the checkout beside
    it, tolerates an earlier image import), never the generic loader.
  - gemm's and indexer's editable modules are reached by no other entry; topk has no Python checkout.
The five ops' editable module sets are disjoint (listed in EDITABLE below). Isolation is ENFORCED after loading, not
assumed: (1) every module in sys.modules whose file lies under an op's checkout must be one of that op's editable
modules or its entry; (2) each enabled generic op's editable modules resolve to its own checkout, moe's to the image;
(3) every checkout meta-path finder left in sys.meta_path answers only for its own op's modules (probed for all
names). Any violation raises: the run fails rather than measuring a mixed or the A side.
Each entry still refuses to load if one of its editable modules was imported before it (the Forge entry check).

Every hit is counted (keys defined by the shims). KFOV_REPORT=<dir> writes kfov_<pid>.json at activation, whenever a
new hit key appears, and at exit. Deletes nothing. No try/except around activation or patching.
"""
import atexit
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ALIAS = {"idx": "indexer"}
_RAW_OPS = [o for o in os.environ.get("KFOV_OPS", "").replace(" ", "").split(",") if o]
_OPS = [_ALIAS.get(o, o) for o in _RAW_OPS]
_ROOT = os.environ.get("KFOV_ROOT", os.path.join(_HERE, "root"))
_ORDER = ("mhc", "indexer", "smla", "gemm", "moe", "topk")
_RUN = {"mhc": ("dsv41_mhc_boundary_decode", "mhc_decode.py"),
        "indexer": ("dsv41_indexer_decode", "indexer_decode.py"),
        "smla": ("dsv41_sparse_mla_decode", "sparse_mla_decode.py"),
        "gemm": ("dsv41_mxfp8_gemm_decode", "gemm_decode.py"),
        "moe": ("dsv41_moe_experts_decode", "moe_decode.py")}
_EXPECT = {"mhc": "9c51a1a", "indexer": "607d64c", "smla": "7c59eef", "gemm": "950c607", "moe": "97b6aa9"}
EDITABLE = {   # the entries' _install_checkout_modules lists at the HEADs above (read from root_r2/src)
    "mhc": ("sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95", "sglang.kernels.ops.layernorm.mhc_boundary_hip"),
    "indexer": ("aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4",
                "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup",
                "sglang.kernels.ops.attention.dsv4.fp4_indexer_hip",
                "sglang.kernels.ops.attention.dsv4.candidate_blocks_hip"),
    "smla": ("aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla", "aiter.ops.triton.attention.pa_decode_sparse",
             "sglang.kernels.ops.attention.sparse_decode_reduce_hip"),
    "gemm": ("aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8", "aiter.ops.triton.gemm.basic.gemm_afp8wfp8"),
    "moe": ("aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage_common", "aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage",
            "aiter.ops.flydsl.kernels.mxfp4_gemm2", "aiter.fused_moe"),
}
_MHC_BINDERS = {   # modules that from-import the mhc functions at module level (image sglang 5d521f0d2a)
    "sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc": ("hc_boundary_fused_deferred",),
    "sglang.srt.models.deepseek_common.amd.deepseek_v4_gfx95_dense": ("rmsnorm_with_sinkhorn",),
}
_HITS = {}
_ENTRY = {}
_SHIM = {}
_INFO = {"root": _ROOT, "order": [], "entries": {}, "isolation": None}
_DONE = []
_READY = []   # set once every entry is loaded; a site imported earlier is patched then
_PATCHED = set()


def _report():
    rep = os.environ.get("KFOV_REPORT")
    if not rep:
        return
    os.makedirs(rep, exist_ok=True)
    d = {"pid": os.getpid(), "ops": _OPS, "hits": _HITS, **_INFO}
    for op in ("moe", "topk"):
        if op in _SHIM:
            d[f"{op}_info"] = _SHIM[op].INFO
    path = os.path.join(rep, f"kfov_{os.getpid()}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(d, f, default=str, indent=0)
    os.replace(path + ".tmp", path)


def _hit(key):
    n = _HITS.get(key, 0)
    _HITS[key] = n + 1
    if n == 0 and _READY:
        _report()


def _shim(op):
    """Import _ov_<op>.py from this directory under the name _ov_<op> (the tests / smoke import it by that name)."""
    if op in _SHIM:
        return _SHIM[op]
    name = f"_ov_{op}"
    mod = sys.modules.get(name)
    if mod is None or os.path.dirname(os.path.abspath(mod.__file__)) != _HERE:
        spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    _SHIM[op] = mod
    return mod


def _entry_path(op):
    run, f = _RUN[op]
    return os.path.join(_ROOT, "src", run, f)


def _load_meta():
    """ab_overlay6: expected HEADs from <root>/rebuild_report.json (or KFOV_EXPECT_JSON='{"mhc": "sha", ...}') and EDITABLE
    module sets from each checkout's EDITABLE_SOURCES.json (sources[].rel *.py -> dotted name). Called once in _activate."""
    rr = os.path.join(_ROOT, "rebuild_report.json")
    runs = {run: op for op, (run, _f) in _RUN.items()}
    if os.environ.get("KFOV_EXPECT_JSON"):
        _EXPECT.update(json.loads(os.environ["KFOV_EXPECT_JSON"]))
        _INFO["expect_from"] = "KFOV_EXPECT_JSON"
    elif os.path.isfile(rr):
        with open(rr) as fh:
            rep = json.load(fh)
        for run, d in rep.items():
            if run in runs and isinstance(d, dict) and d.get("head"):
                _EXPECT[runs[run]] = d["head"]
        _INFO["expect_from"] = rr
    else:
        _INFO["expect_from"] = "builtin round-2 table"
    _INFO["expect"] = dict(_EXPECT)
    src = {}
    for op, (run, _f) in _RUN.items():
        es = os.path.join(_ROOT, "src", run, "EDITABLE_SOURCES.json")
        if os.path.isfile(es):
            with open(es) as fh:
                rels = [s["rel"] for s in json.load(fh).get("sources", []) if s.get("rel", "").endswith(".py")]
            EDITABLE[op] = tuple(r[:-3].replace("/", ".") for r in rels)
            src[op] = es
    _INFO["editable_from"] = src
    _INFO["editable"] = {op: list(v) for op, v in EDITABLE.items()}
    seen = {}
    for op, names in EDITABLE.items():
        for n in names:
            if n in seen:
                raise RuntimeError(f"kfov overlay6: module {n} is editable in both {seen[n]} and {op}")
            seen[n] = op


def _check_commit(op):
    d = os.path.dirname(_entry_path(op))
    line = None
    cf = os.path.join(d, "COMMIT")
    if os.path.isfile(cf):
        with open(cf) as fh:
            line = fh.read().strip()
    _INFO["entries"][op] = {"file": _entry_path(op), "commit": (line or "")[:200]}
    if os.environ.get("KFOV_EXPECT_COMMIT", "1") == "0":
        return
    if line is None or not re.search(r"\b" + _EXPECT[op], line):
        raise RuntimeError(f"kfov overlay6: {cf} does not name the expected HEAD {_EXPECT[op]} for op {op} "
                           f"(got {line!r}); stage the round-2 checkout or set KFOV_EXPECT_COMMIT=0")


def _load_entry(op):
    """Generic loader (overlay4): exec the Forge entry; its finder resolves the op's editable modules from the checkout."""
    path = _entry_path(op)
    spec = importlib.util.spec_from_file_location(f"_kfov_{op}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _under(path, root):
    return isinstance(path, str) and os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)


def _mfile(mod):
    """__file__ without triggering a lazy module's __getattr__ (review D2)."""
    try:
        return vars(mod).get("__file__") if isinstance(mod, type(sys)) else None
    except TypeError:
        return None


def _verify_isolation():
    roots = {op: os.path.dirname(_entry_path(op)) for op in _RUN if op in _OPS}
    bad = []
    # (1) nothing from an op's checkout is loaded under a name that op does not own
    for name, mod in list(sys.modules.items()):
        f = _mfile(mod)
        for op, root in roots.items():
            if _under(f, root) and name not in EDITABLE[op] and name != f"_kfov_{op}":   # moe entry: _kfov_moe too
                bad.append(f"{name} loaded from {op}'s checkout ({f})")
    # (2) each op's editable modules: own checkout (generic ops), image (moe; checkout kept in _ov_moe)
    for op, root in roots.items():
        for name in EDITABLE[op]:
            mod = sys.modules.get(name)
            f = _mfile(mod)
            if op == "moe":
                if mod is None or _under(f, root):
                    bad.append(f"moe: sys.modules[{name}] is {f}, expected the image module")
                ck = _SHIM["moe"]._STATE["ck"][name]
                if not _under(ck.__file__, root):
                    bad.append(f"moe: checkout {name} is {ck.__file__}, not under {root}")
            elif not _under(f, root):
                bad.append(f"{op}: {name} resolves to {f}, not {root}")
            for other, oroot in roots.items():
                if other != op and _under(f, oroot):
                    bad.append(f"{op}: {name} resolves into {other}'s checkout {f}")
    # (3) checkout finders answer only for their own op
    probed = 0
    for fnd in sys.meta_path:
        if type(fnd).__name__ != "_CheckoutModules":
            continue
        owner = type(fnd).__module__.replace("_kfov_", "", 1)
        for op, names in EDITABLE.items():
            for name in names:
                probed += 1
                spec = fnd.find_spec(name, None)
                if spec is not None and op != owner:
                    bad.append(f"finder of {type(fnd).__module__} answers for {op}'s {name} ({spec.origin})")
    _INFO["isolation"] = {"ok": not bad, "finders_probed": probed, "problems": bad}
    if bad:
        raise RuntimeError("kfov overlay6: checkout isolation violated:\n  " + "\n  ".join(bad))


# ---------------------------------------------------------------- post-import site hooks
def _site_gemm(m):
    _SHIM["gemm"].patch(m, _ENTRY["gemm"], _hit)


def _site_smla(m):
    _SHIM["smla"].install(m, _ENTRY["smla"], _hit)


def _site_moe(m):
    _SHIM["moe"].patch(m, _ENTRY["moe"], _hit)


def _site_idx(m):
    _SHIM["indexer"].install(m, _ENTRY["indexer"], _hit)


def _site_idx_radix(m):
    _SHIM["indexer"].install_radix(m, _ENTRY["indexer"], _hit)


def _site_topk(m):
    _SHIM["topk"].patch(m, _ENTRY["topk"], _hit)


def _site_mhc_binder(m):
    hb = sys.modules["sglang.kernels.ops.layernorm.mhc_boundary_hip"]
    for n in _MHC_BINDERS[m.__name__]:
        if hasattr(m, n) and getattr(m, n) is not getattr(hb, n):
            hit_key = f"mhc_rebind_{m.__name__.rsplit('.', 1)[-1]}_{n}"
            _hit(hit_key)
            setattr(m, n, getattr(hb, n))


# insertion order = patch order when several are already imported at activation (low_ratio before radix)
_SITES = {"sglang.kernels.ops.gemm.mxfp8_aiter_gfx95": ("gemm", _site_gemm),
          "sglang.srt.layers.attention.hip_flash_mla": ("smla", _site_smla),
          "aiter.fused_moe": ("moe", _site_moe),
          "sglang.srt.layers.attention.dsv4.low_ratio_backend_hip": ("indexer", _site_idx),
          "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix": ("indexer", _site_idx_radix),
          "aiter": ("topk", _site_topk)}
for _n in _MHC_BINDERS:
    _SITES[_n] = ("mhc", _site_mhc_binder)


def _apply_site(name, fn, module):
    if name in _PATCHED:
        return
    _PATCHED.add(name)
    fn(module)


def _activate():
    """Runs once, right after the top-level sglang package executes (lazy: a python that never imports sglang,
    e.g. aiter's hipconfig subprocess, never loads the entries)."""
    if _DONE:
        return
    _DONE.append(1)
    _load_meta()
    # ab_overlay6 compat (12-05): older images (AKLR v0.5.23: sglang 297e54fd / aiter 285579b6) get the few missing
    # names the checkouts import; ops that cannot run there fail the run here (see _compat_0523.py)
    # Opt-in by KFOV_COMPAT=0523 (the arm's env); unset = the 1.0 image behaviour, nothing added.
    if os.environ.get("KFOV_COMPAT") == "0523":
        spec = importlib.util.spec_from_file_location("_kfov_compat_0523", os.path.join(_HERE, "_compat_0523.py"))
        cm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cm)
        bad = cm.unportable(_OPS)
        if bad:
            raise RuntimeError(f"kfov overlay6: ops not portable to this image: {bad}")
        _INFO["compat"] = cm.apply(_OPS)
    unknown = [o for o in _OPS if o not in _ORDER]
    if unknown:
        raise RuntimeError(f"kfov overlay6: unknown KFOV_OPS {unknown}; valid {list(_ORDER)} (+ alias idx)")
    for op in _ORDER:   # fixed order (module docstring); each Forge entry refuses if its modules were imported first
        if op not in _OPS:
            continue
        _INFO["order"].append(op)
        sh = _shim(op)
        if op == "topk":
            _ENTRY["topk"] = sh.load_entry()
            _INFO["entries"]["topk"] = {"file": sh.INFO["so"], "commit": f"aiter main {sh.MAIN_SHA}"}
            continue
        _check_commit(op)
        if op == "moe":
            if set(sh.EDITABLE) != set(EDITABLE["moe"]):   # _ov_moe keeps its own ordered list (entry install order)
                raise RuntimeError(f"kfov overlay6: _ov_moe.EDITABLE {sorted(sh.EDITABLE)} != checkout EDITABLE_SOURCES "
                                   f"{sorted(EDITABLE['moe'])}; update _ov_moe.EDITABLE in install order")
            _ENTRY["moe"] = sh.load_entry(_entry_path("moe"))
        else:
            _ENTRY[op] = _load_entry(op)
        if op == "mhc":
            hb = sys.modules[sh.MODULE]
            if not _under(hb.__file__, os.path.dirname(_entry_path("mhc"))):
                raise RuntimeError(f"kfov overlay6: {sh.MODULE} is {hb.__file__}, not the mhc checkout")
            sh.patch(hb, _ENTRY["mhc"], _hit)
    _verify_isolation()
    _READY.append(1)
    for name, (op, fn) in _SITES.items():
        if op in _OPS and name in sys.modules:
            _apply_site(name, fn, sys.modules[name])
    if os.environ.get("KFOV_REPORT"):
        _report()

        def _dump():
            try:
                _report()
            except Exception as e:   # report only; the measurement itself is not affected
                print(f"kfov overlay6: report at exit failed: {e!r}", file=sys.stderr)
        atexit.register(_dump)


def _activate_hook(_module):
    _activate()


def _setup():
    class Loader(importlib.abc.Loader):
        def __init__(self, inner, name, fn, pre=False):
            self.inner, self.name, self.fn, self.pre = inner, name, fn, pre

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def __getattr__(self, attr):   # runpy (-m sglang.launch_server) calls get_code() etc. on the module loader
            if attr in ("inner", "name", "fn", "pre"):
                raise AttributeError(attr)
            return getattr(self.inner, attr)

        def exec_module(self, module):
            if self.pre and not _DONE:   # sglang is a namespace package: activate before the first sglang.* submodule runs
                _INFO["trigger"] = self.name
                _activate()
            self.inner.exec_module(module)
            if self.fn is _activate_hook:
                _INFO.setdefault("trigger", self.name)
                _activate()
            elif self.fn is not None and _READY:
                _apply_site(self.name, self.fn, module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            pre = (not _DONE and name.startswith("sglang.") and "sglang" in sys.modules
                   and getattr(sys.modules["sglang"], "__file__", None) is None)
            if name == "sglang" and not _DONE:
                fn = _activate_hook
            else:
                site = _SITES.get(name)
                if site is None or site[0] not in _OPS or name in _PATCHED:
                    if not pre:
                        return None
                    fn = None
                else:
                    fn = site[1]
            spec = None
            for f in sys.meta_path:   # the image installs sglang editable (its own meta-path finder), not on sys.path
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None:
                    break
            if spec is not None and spec.loader is not None:
                spec.loader = Loader(spec.loader, name, fn, pre)
            return spec

    sys.meta_path.insert(0, Finder())
    if "sglang" in sys.modules:
        _activate()


def _state_dump_loop():
    """ab_overlay5p (12-04 e2e debug): every KFOV_DUMP_S seconds write kfov_state_<pid>.json (activation state, patched sites,
    which site modules are imported, hits, argv, sys.flags, KFOV_* env) so a serving rank's state is visible live, without a
    clean exit. Report-only; never raises into the process."""
    import threading
    import time
    rep = os.environ.get("KFOV_REPORT")
    every = float(os.environ.get("KFOV_DUMP_S", "60"))
    if not rep or every <= 0:
        return

    def loop():
        while True:
            try:
                os.makedirs(rep, exist_ok=True)
                d = {"pid": os.getpid(), "ppid": os.getppid(), "time": time.time(), "argv": sys.argv[:6],
                     "flags": {k: getattr(sys.flags, k) for k in ("isolated", "no_site", "ignore_environment", "no_user_site", "safe_path")},
                     "sitecustomize": __file__, "ops": _OPS, "done": list(_DONE), "ready": list(_READY),
                     "patched": sorted(_PATCHED), "entries": sorted(_ENTRY), "hits": dict(_HITS),
                     "site_modules_imported": sorted(n for n in _SITES if n in sys.modules),
                     "sglang_imported": "sglang" in sys.modules,
                     "env": {k: v for k, v in os.environ.items() if k.startswith("KFOV") or k.startswith("FLYDSL")}}
                path = os.path.join(rep, f"kfov_state_{os.getpid()}.json")
                with open(path + ".tmp", "w") as f:
                    json.dump(d, f, default=str, indent=0)
                os.replace(path + ".tmp", path)
            except Exception:
                pass
            time.sleep(every)
    threading.Thread(target=loop, name="kfov_state_dump", daemon=True).start()


if _OPS:
    # review D1/F1: commit and image FlyDSL kernels (moe, indexer) share names; FlyDSL's disk cache keys on the kernel
    # name + manager key, not on helper-module edits. Give overlay runs their own FlyDSL cache so arm A never loads
    # commit binaries and arm X never loads image binaries. Set before flydsl is imported (sitecustomize runs first).
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = os.environ.get("KFOV_FLYDSL_CACHE_DIR", "/cache/flydsl_kfov5")
    _setup()   # no try/except: a broken overlay must fail the run, not silently measure the A side
    _state_dump_loop()
