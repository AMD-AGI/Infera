"""dsv4_sparse_decode@1.0 MX_QK check (forge2 12-09; research/q20261208/smla_aklr_gap.md M1-M3 + per-op timing).

The PR #512 (061ebd0e3) schema kernel at rows 180/192/240 with the round-3 scaled-e4m3 Q.K (MX_QK) on and off (off =
kernel.py's _MX_QK_ROWS emptied, i.e. the F1 change), on AKLR's own draws of the schema workload:

  case     inputs (row-major, then encoded by AKLR to the schema's padded_pages layout)
  base     ContractWorkload.draw(f"trial {t}")                      M1: does MX on miss the bound, MX off pass?
  q_no384  base with q dims 0-383 zeroed (the MX contraction gets 0) M3: with no fp8 Q.K, does MX on agree?
  q_c0     base with q dims 128-383 zeroed (only MX chunk 0, dims 0-127)                 M3
  q_c1     base with q dims 0-127 and 256-383 zeroed (only chunk 1, dims 128-255)       M3
  q_c2     base with q dims 0-255 zeroed (only the q8b chunk, dims 256-383)              M3
  kexp127  base with every K exponent byte of both pools = 127 (all K scales 1)          M2 (pools mutated last)

Per case and mode (mx_on, mx_off): output vs the contract Reference (fp32) as AKLR checks it (the contract's error bound,
SQNR >= 25 dB) plus SQNR / max abs error, and mx_on vs mx_off SQNR. Timing (base case): AKLR's clock bench_cudagraph
(CUDA graph, L2 flushed before every call, median) of mx_on and mx_off, 3 trials, seeded random order.
Output: one JSON line per (schema, row, trial) in --out; a header line first.
usage (GPU):  python3 mxqk_check.py --aklr-src /w/aklr_pr --out X.jsonl [--rows 180,192,240] [--trials 3] [--schemas inv_rope,plain]
       CPU:   python3 mxqk_check.py --aklr-src <AKLR 061ebd0e3 tree> --dry-run   (small any_size pools, no kernel launch)
Deletes nothing (writes the kernel sources to a new dir under $TMPDIR).
"""
import argparse
import importlib
import json
import math
import os
import pathlib
import random
import sys
import time

OP_DIR = "aklr/plugins/sglang/layers/sparse_mla/impls/triton"
SCHEMA_DIRS = {
    "inv_rope": "dsv4_sparse_decode_inv_rope_pos_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512",
    "plain": "dsv4_sparse_decode_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512",
}
CASES = ("base", "q_no384", "q_c0", "q_c1", "q_c2", "kexp127")
Q_ZERO = {"q_no384": ((0, 384),), "q_c0": ((128, 384),), "q_c1": ((0, 128), (256, 384)), "q_c2": ((0, 256),)}
MODES = ("mx_on", "mx_off")


def schema_file(aklr_src, key):
    files = sorted((pathlib.Path(aklr_src) / OP_DIR / SCHEMA_DIRS[key]).glob("*.json"))
    if len(files) != 1:
        raise RuntimeError(f"{key}: expected one schema file, found {files}")
    return files[0]


def load_schema(path):
    from aklr.core.contract.registry import ContractRegistry

    parsed = json.loads(path.read_text())
    contract = ContractRegistry.default().for_schema_json(parsed)
    point = contract.point_from_json(parsed, parsed["workloads"][0]["axes"])
    schema = contract.narrow(point, workloads=parsed["workloads"], kernel=parsed["kernel"])
    if schema.name != parsed["name"]:
        raise RuntimeError(f"schema name {schema.name} != {parsed['name']}")
    return contract, schema, parsed


# compressed pool pages of the small-pool variant: 2048 x 128 x 584 B = 0.15 GB (< 2 GiB with the SWA pool)
SMALL_EXTRA_PAGES = 2048


def schema_at_extra_page(contract, parsed, eps):
    """The schema's point with extra_page_size = eps (and n_extra_pages scaled to keep the slot count), same kernel and
    workloads: AKLR then draws the compressed pool with eps-slot pages. eps == the schema's own -> the schema itself."""
    import copy

    raw = copy.deepcopy(parsed)
    own = raw["axes"]["extra_page_size"]["value"]
    if eps == own:
        return None
    raw["axes"]["extra_page_size"]["value"] = eps
    for w in raw["workloads"]:
        w["axes"]["n_extra_pages"] = w["axes"]["n_extra_pages"] * own // eps
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]), raw


def load_kernel(parsed, tag, override=None):
    """The schema's kernel.py + sparse_mla.py as a fresh package (kernel.py imports .sparse_mla); with override (a dir),
    its kernel.py / sparse_mla.py replace the schema's (the fix loop's candidates)."""
    root = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / f"mxqk_{os.getpid()}_{tag}"
    pkg = root / f"smla_{tag}"
    pkg.mkdir(parents=True, exist_ok=False)
    (pkg / "__init__.py").write_text("")
    for s in parsed["kernel"]["sources"]:
        src = pathlib.Path(override) / s["path"] if override else None
        (pkg / s["path"]).write_text(src.read_text() if src is not None and src.exists() else s["content"])
    sys.path.insert(0, str(root))
    return importlib.import_module(f"smla_{tag}.kernel")


def set_mx(kmod, on, rows_on):
    kmod._MX_QK_ROWS = frozenset(rows_on) if on else frozenset()
    kmod._launch_config.cache_clear()


def metrics(out, ref):
    o, r = out.float(), ref.float()
    err = o - r
    sig, noise = float((r * r).sum()), float((err * err).sum())
    snr = math.inf if noise == 0 else (10 * math.log10(sig / noise) if sig > 0 else -math.inf)
    return {"finite": bool(o.isfinite().all()), "snr_db": round(snr, 2) if math.isfinite(snr) else str(snr),
            "max_abs_err": float(err.abs().max())}


def set_k_exponents(pool, value):
    """Every slot's ue8m0 exponent bytes of a row-major V4 pool (pages, page_size, 1, 584) := value, in place."""
    from aklr.core.contract.semantics import _distributions as D

    pages, page_size = D._kv_cache_pages(pool.shape)
    raw = pool.view(pages, -1)
    slots = raw[:, page_size * D._PAYLOAD_BYTES:].view(pages, page_size, D._SCALE_BYTES)
    slots[..., : D._EXPONENTS] = value
    return pool


def case_args(base, case):
    args = dict(base)
    if case in Q_ZERO:
        q = base["q"].clone()
        for lo, hi in Q_ZERO[case]:
            q[..., lo:hi] = 0
        args["q"] = q
    elif case == "kexp127":   # mutates the drawn pools in place: run last
        set_k_exponents(args["kv_cache"], 127)
        set_k_exponents(args["extra_kv_cache"], 127)
    return args


def ensure_output(call):
    """assemble_call leaves an optional output (api default None) unallocated: the kernel writes a bf16 [T, H, 512]."""
    import torch

    if call.get("output") is None:
        q = call["q"]
        call["output"] = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    return call


def run_kernel(kmod, call):
    import inspect

    names = inspect.signature(kmod.run).parameters
    kmod.run(**{k: v for k, v in call.items() if k in names})
    return call["output"]


def clock(fn):
    from aklr.core.contract.baseline import GRAPH_BUDGET_MILLISECONDS
    from aklr.core.utils.testing import bench_cudagraph

    fault = None
    for _ in range(2):
        try:
            ms = bench_cudagraph(fn, rep=GRAPH_BUDGET_MILLISECONDS)
        except Exception as e:  # noqa: BLE001
            fault = e
            continue
        if math.isfinite(ms) and ms > 0:
            return ms
        fault = RuntimeError(f"clock read {ms} ms")
    raise fault


def gpu(args):
    import aklr.core.utils.testing  # noqa: F401  (its rocprofiler hook must load before the process's first kernel)
    import torch

    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    rows = [int(r) for r in args.rows.split(",")]
    out = pathlib.Path(args.out)
    with out.open("a") as f:
        f.write(json.dumps({"kind": "header", "override_src": args.override_src, "rows": rows, "trials": args.trials, "schemas": args.schemas,
                            "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                            "hip": torch.version.hip, "host": os.environ.get("MXQK_HOST", "?"),
                            "image": os.environ.get("MXQK_IMAGE", "?")}) + "\n")
    for key in args.schemas.split(","):
        path = schema_file(args.aklr_src, key)
        contract, schema, parsed = load_schema(path)
        kmod = load_kernel(parsed, key, args.override_src)
        mx_rows = sorted(kmod._MX_QK_ROWS)
        variants = []
        for eps in [int(x) for x in args.extra_page_sizes.split(",")]:
            alt = schema_at_extra_page(contract, parsed, eps)
            variants.append((eps, schema, parsed, False) if alt is None else (eps, alt[0], alt[1], False))
        if args.small_pool:   # the schema's page sizes with both pools < 2 GiB: the kernel's buffer-load path
            variants.append((variants[0][0], variants[0][1], variants[0][2], True))
        for (eps, sch, raw, small), m in [(v, m) for v in variants for m in rows]:
            axes = next(w["axes"] for w in raw["workloads"] if w["axes"]["n_tokens"] == m)
            cw = ContractWorkload.of(sch, axes, {**axes, "n_extra_pages": SMALL_EXTRA_PAGES} if small else None)
            for t in range(args.trials):
                t0 = time.time()
                rec = {"kind": "row", "schema": key, "schema_file": path.name, "extra_page_size": eps, "small_pool": small, "n_tokens": m, "trial": t,
                       "mx_rows_shipped": mx_rows, "cases": {}, "ms": {}, "errors": {}}
                base = cw.draw(f"trial {t}", dev)
                for case in CASES:
                    if case not in args.cases.split(",") or ((eps != variants[0][0] or small) and case != "base"):
                        continue
                    try:
                        a = case_args(base, case)
                        ref = contract.reference.reference(**cw.reference_call(a, dev))
                        call = ensure_output(cw.assemble_call(a, dev))
                        if case == "base":   # which gather path the kernel takes (64-bit loads above 2 GiB)
                            rec["buffer_ok"] = [kmod._addressable_bytes(call[n].view(torch.uint8).squeeze(2)) < kmod._MAX_BYTES
                                                for n in ("kv_cache", "extra_kv_cache")]
                        res, outs = {}, {}
                        for mode in MODES:
                            set_mx(kmod, mode == "mx_on", mx_rows)
                            call["output"].zero_()
                            y = run_kernel(kmod, call)
                            torch.cuda.synchronize()
                            fails = contract.reference.check({"output": y}, ref, sch)
                            res[mode] = {"passed": not fails, "detail": "; ".join(f"{k}: {v}" for k, v in fails.items())[:300],
                                         **metrics(y, ref["output"])}
                            outs[mode] = y.clone()
                        res["on_vs_off"] = metrics(outs["mx_on"], outs["mx_off"])
                        rec["cases"][case] = res
                        if case == "base" and args.time and eps == variants[0][0] and not small:
                            fns = {}
                            for mode in MODES:
                                def fn(mode=mode):
                                    set_mx(kmod, mode == "mx_on", mx_rows)   # host-side only; captured launch is fixed
                                    return run_kernel(kmod, call)
                                fns[mode] = fn
                            order = list(MODES)
                            random.Random(f"mxqk {key} {eps} {m} {t}").shuffle(order)
                            rec["order"] = order
                            for mode in order:
                                rec["ms"][mode] = clock(fns[mode])
                        del call, ref, outs
                        torch.cuda.empty_cache()
                    except Exception as e:  # noqa: BLE001
                        rec["errors"][case] = f"{type(e).__name__}: {e}"[:600]
                rec["secs"] = round(time.time() - t0, 1)
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                b = rec["cases"].get("base", {})
                print(f"[mxqk {key} eps{eps}{' small' if small else ''} n{m} t{t}] base on {b.get('mx_on', {}).get('snr_db')} dB "
                      f"off {b.get('mx_off', {}).get('snr_db')} dB ms {rec['ms']} errors {list(rec['errors'])} "
                      f"{rec['secs']}s", flush=True)
                del base
                torch.cuda.empty_cache()
    with out.open("a") as f:
        f.write(json.dumps({"kind": "end"}) + "\n")


def dry_run(args):
    """CPU: schema parse, small draws (any_size pools shrunk), every case's input transform, the reference and its
    error-bound check, the K-exponent mutation, and the kernel module's MX toggle on _launch_config. No kernel launch."""
    import torch

    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    rows = [int(r) for r in args.rows.split(",")]
    for key in args.schemas.split(","):
        path = schema_file(args.aklr_src, key)
        contract, schema, parsed = load_schema(path)
        kmod = load_kernel(parsed, f"dry_{key}", args.override_src)
        mx_rows = sorted(kmod._MX_QK_ROWS)
        kmod._device = lambda index: (256, 8)
        kmod._device.cache_clear = lambda: None
        variants = []
        for eps in [int(x) for x in args.extra_page_sizes.split(",")]:
            alt = schema_at_extra_page(contract, parsed, eps)
            variants.append((eps, schema, parsed, False) if alt is None else (eps, alt[0], alt[1], False))
        if args.small_pool:   # the schema's page sizes with both pools < 2 GiB: the kernel's buffer-load path
            variants.append((variants[0][0], variants[0][1], variants[0][2], True))
        for (eps, sch, raw, small), m in [(v, m) for v in variants for m in rows]:
            axes = next(w["axes"] for w in raw["workloads"] if w["axes"]["n_tokens"] == m)
            sizes = {**axes, "n_pages": 4, "n_extra_pages": 40, **({"n_positions": 512} if "n_positions" in axes else {})}
            cw = ContractWorkload.of(sch, axes, sizes)
            base = cw.draw("trial 0", "cpu")
            ref0 = contract.reference.reference(**cw.reference_call(base, "cpu"))["output"]
            assert not contract.reference.check({"output": ref0}, {"output": ref0}, sch)
            noisy = (ref0.float() + 0.5 * ref0.float().std() * torch.randn_like(ref0.float())).to(torch.bfloat16)
            assert contract.reference.check({"output": noisy}, {"output": ref0}, sch), "bound must reject noise"
            seen = {}
            for case in CASES:
                a = case_args(base, case)
                ref = contract.reference.reference(**cw.reference_call(a, "cpu"))["output"]
                seen[case] = metrics(ref, ref0)["snr_db"]
                if case in Q_ZERO:
                    keep = torch.ones(512, dtype=torch.bool)
                    for lo, hi in Q_ZERO[case]:
                        keep[lo:hi] = False
                    assert bool((a["q"][..., ~keep] == 0).all()) and torch.equal(a["q"][..., keep], base["q"][..., keep])
                if case == "kexp127":
                    from aklr.core.contract.semantics import _distributions as D
                    for pool in ("kv_cache", "extra_kv_cache"):
                        pg, ps = D._kv_cache_pages(a[pool].shape)
                        e = a[pool].view(pg, -1)[:, ps * D._PAYLOAD_BYTES:].view(pg, ps, D._SCALE_BYTES)[..., :D._EXPONENTS]
                        assert bool((e == 127).all())
            call = ensure_output(cw.assemble_call(base, "cpu"))
            assert call["output"].shape == base["q"].shape and call["output"].dtype == torch.bfloat16
            cache = call["kv_cache"].view(torch.uint8).squeeze(2)
            assert all(kmod._addressable_bytes(call[n].view(torch.uint8).squeeze(2)) < kmod._MAX_BYTES
                       for n in ("kv_cache", "extra_kv_cache")), "dry-run pools are small"
            extra = call["extra_kv_cache"].view(torch.uint8).squeeze(2)
            toggles = {}
            for mode in MODES:
                set_mx(kmod, mode == "mx_on", mx_rows)
                cfg = kmod._launch_config(m, 64, 128, 512, cache.shape[1], extra.shape[1], int(cache.stride(0)),
                                          int(extra.stride(0)), (True, True), True, torch.device("cuda", 0))
                toggles[mode] = cfg[4].get("MX_QK")
            assert toggles == {"mx_on": m in mx_rows, "mx_off": False}, toggles
            names = set(__import__("inspect").signature(kmod.run).parameters)
            missing = names - set(call)
            assert not missing, f"run() args missing from the assembled call: {missing}"
            assert extra.shape[1] == eps, (extra.shape, eps)
            print(f"{key} eps {eps} small {small} n_tokens {m}: draw {tuple(base['q'].shape)} pools {tuple(base['kv_cache'].shape)} "
                  f"{tuple(base['extra_kv_cache'].shape)}; ref-vs-case SNR {seen}; MX_QK on/off {toggles}; run() args OK")
    print("dry run OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aklr-src", required=True)
    ap.add_argument("--out")
    ap.add_argument("--rows", default="180,192,240")
    ap.add_argument("--schemas", default="inv_rope,plain")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--extra-page-sizes", default="128,256,64",
                    help="compressed-pool page sizes to test (the schema's own 128 first; timing only at the first)")
    ap.add_argument("--no-time", dest="time", action="store_false")
    ap.add_argument("--no-small-pool", dest="small_pool", action="store_false",
                    help="skip the small-pool variant (pools < 2 GiB: buffer loads instead of 64-bit loads)")
    ap.add_argument("--override-src", help="dir with candidate kernel.py / sparse_mla.py replacing the schema's")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(args.aklr_src).resolve()))
    if args.dry_run:
        return dry_run(args)
    if not args.out:
        ap.error("--out is required unless --dry-run")
    gpu(args)


if __name__ == "__main__":
    main()
