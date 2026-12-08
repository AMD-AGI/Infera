"""GEMM preshuffle bench (research/q20261205/gemm_to_aklr.md option (c)): per (N, K) of the 5 AKLR mxfp8_linear schemas
and every M in inputs/rows.json (the 118 schema rows + every M the D engine traced), time

  forge        Forge dsv41_mxfp8_gemm_decode 02f7f9d entry(xq, xs, w, ws) on the plain [N, K] weight
  aiter_ps     aiter gemm_a8w8_blockscale(x, shuffle_weight(w, (16, 16)), xs, ws, isBpreshuffled=True)
               (the image's mxscale bpreshuffle tuned csv; what SGLang 0.5.23 runs with AKLR #515's preshuffle knob)
  aiter_plain  aiter gemm_a8w8_blockscale(x, w, xs, ws, isBpreshuffled=False) (= AKLR Mxfp8LinearBaseline)
  aklr_port    (opt-in, --arms) the AKLR PR #511 schema kernel.py::run (split-1 port of 02f7f9d); rows without a
               config there record an error
  forge_ps     (opt-in, --arms) option a: the b_shuffled variant of the aklr_port kernel (forge_src/aklr_bshuf/kernel.py,
               _B_SHUF = True; only the weight addressing differs) on shuffle_weight(w, (16, 16)), the weight aiter_ps
               reads; same configs as aklr_port, so rows without a config there record an error

with AKLR's bench protocol (aklr/core/validation/validators/bench, AKLR head 600448ee5):
  * inputs: ContractWorkload.draw(f"trial {t}", device) of the schema (same seeds as `aklr validate bench` for schema
    rows; the extended schema keeps the schema name, so traced-only rows get their own deterministic draws);
  * per trial: every arm's output checked against the contract Reference (fp32 dequantized torch matmul, bf16 once) with
    the contract's error bound (GEMM_BF16_SNR, 45 dB) plus SNR / max abs error; then each arm timed in a seeded random
    order with aiter-free AKLR clock `bench_cudagraph(fn, rep=20)` (CUDA graph, L2+MALL flushed before every call, the
    flush kernels taken out, median over calls) = OpBaseline.profile;
  * ratio per pair = exp(mean over trials of log(opponent_ms / candidate_ms)) (AKLR Comparison.speedup); > 1 means the
    candidate is faster. Pairs: forge/aiter_ps, forge/aiter_plain, aiter_plain/aiter_ps (+ aklr_port/aiter_ps,
    forge_ps/aiter_ps, forge_ps/aklr_port = the cost of reading the shuffled layout).

Import isolation: aiter's plain group32 path calls aiter.ops.triton.gemm.basic.gemm_afp8wfp8, the very module the Forge
entry replaces with its checkout copy. The image modules are imported first (aiter_plain binds them), then removed from
sys.modules, then the Forge entry loads its checkout copies; the header records the file each arm's function comes from.

Output: one JSON line per row in --out (header line first); rows already present are skipped (restartable).
usage (in the container):  python3 bench_gemmps.py --kit /kit --aklr-src /w/aklr_src --n 1792 --k 5120 --out X.jsonl
       CPU dry run:        python3 bench_gemmps.py --kit <kit> --aklr-src <AKLR checkout> --dry-run
Deletes nothing.
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import pathlib
import random
import statistics
import sys
import time
import traceback

ARMS_DEFAULT = ("forge", "aiter_ps", "aiter_plain")
PAIRS = (("forge", "aiter_ps"), ("forge", "aiter_plain"), ("aiter_plain", "aiter_ps"), ("aklr_port", "aiter_ps"),
         ("forge_ps", "aiter_ps"), ("forge_ps", "aklr_port"))
FORGE_NAMES = ("aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8", "aiter.ops.triton.gemm.basic.gemm_afp8wfp8")


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def check_sources(kit):
    """Every file listed in inputs/SOURCES.sha256 must match (the kit is the one this README describes)."""
    bad = []
    for line in (kit / "inputs" / "SOURCES.sha256").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        if sha256(kit / rel) != digest:
            bad.append(rel)
    if bad:
        raise SystemExit(f"kit files differ from inputs/SOURCES.sha256: {bad}")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- schemas and rows
def shapes_from_rows(kit):
    return json.loads((kit / "inputs" / "rows.json").read_text())["shapes"]


def extended_schema(kit, shape, ms):
    """The shape's AKLR schema narrowed with workloads = ms (schema rows keep their workload JSON)."""
    from aklr.core.contract.registry import ContractRegistry

    parsed = json.loads((kit / "inputs" / "schemas" / shape["schema_file"]).read_text())
    contract = ContractRegistry.default().for_schema_json(parsed)
    by_m = {w["axes"]["m"]: w for w in parsed["workloads"]}
    workloads = [by_m.get(m, {"axes": {"m": m}}) for m in ms]
    point = contract.point_from_json(parsed, parsed["workloads"][0]["axes"])
    schema = contract.narrow(point, workloads=workloads, kernel=parsed["kernel"])
    if schema.name != parsed["name"]:
        raise RuntimeError(f"extended schema name {schema.name} != {parsed['name']}")
    return contract, schema, parsed


def select_rows(shape, max_m, only):
    rows = [r for r in shape["rows"] if (max_m <= 0 or r["m"] <= max_m)]
    if only == "schema":
        rows = [r for r in rows if r["in_schema"]]
    elif only == "served":
        rows = [r for r in rows if "served" in r["trace"]]
    return rows


# ---------------------------------------------------------------- numerics
def metrics(out, ref):
    import torch

    o, r = out.float(), ref.float()
    err = o - r
    finite = bool(torch.isfinite(o).all())
    sig = float((r * r).sum())
    noise = float((err * err).sum())
    snr = math.inf if noise == 0 else (10 * math.log10(sig / noise) if sig > 0 else -math.inf)
    return {"finite": finite, "snr_db": round(snr, 2) if math.isfinite(snr) else str(snr),
            "max_abs_err": float(err.abs().max()) if err.numel() else 0.0}


def shuffle_16x16_torch(w):
    """aiter 285579b6 aiter/ops/shuffle.py shuffle_weight(w, (16, 16)) for a 1-byte dtype, pure torch (dry run only)."""
    n, k = w.shape
    return w.view(-1, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous().view(n, k)


def unshuffle_16x16_torch(s):
    n, k = s.shape
    return s.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).contiguous().view(n, k)


def ratio(cand, opp):
    """AKLR Comparison: speedup = exp(mean log(opp/cand)); clamped = same with |log| <= log 2 (its ratio)."""
    if not cand or len(cand) != len(opp):
        return None
    logs = [math.log(o / c) for c, o in zip(cand, opp)]
    b = math.log(2)
    return {"speedup": round(math.exp(statistics.fmean(logs)), 4),
            "ratio_clamped": round(math.exp(statistics.fmean(min(max(x, -b), b) for x in logs)), 4)}


# ---------------------------------------------------------------- GPU side
class Arms:
    def __init__(self, kit, arms, shape_file):
        import torch

        self.torch = torch
        self.arms = arms
        self.info = {}
        # 1. image modules first: aiter_plain's group32 wrapper binds the image's gemm_afp8wfp8 at import
        import aiter
        from aiter import gemm_a8w8_blockscale
        from aiter.ops import gemm_op_a8w8 as gop
        from aiter.ops.shuffle import shuffle_weight
        import aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale_group32 as g32

        self.gemm = gemm_a8w8_blockscale
        self.gop = gop
        self.shuffle_weight = shuffle_weight
        self.info["aiter_file"] = aiter.__file__
        try:
            from importlib.metadata import version
            self.info["amd_aiter_version"] = version("amd-aiter")
        except Exception as e:  # noqa: BLE001
            self.info["amd_aiter_version"] = f"unknown: {e!r}"
        self.info["aiter_plain_gemm_afp8wfp8_file"] = g32.gemm_afp8wfp8.__code__.co_filename
        try:
            cfg = gop.AITER_CONFIGS
            self.info["bpreshuffle_csv"] = str(cfg.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE)
            self.info["group32_csv"] = str(cfg.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32_FILE)
        except Exception as e:  # noqa: BLE001
            self.info["csv_error"] = repr(e)
        # 2. Forge 02f7f9d entry on its checkout copies of the two editable modules
        self.E = None
        if "forge" in arms:
            compat = load_module("_gemmps_compat_0523", kit / "forge_src" / "_compat_0523.py")
            self.info["compat_added"] = compat.apply({"gemm"})
            for name in FORGE_NAMES:
                sys.modules.pop(name, None)
            self.E = load_module("_gemmps_forge_entry", kit / "forge_src" / "dsv41_mxfp8_gemm_decode" / "gemm_decode.py")
            forge_root = str((kit / "forge_src").resolve())
            f_file = sys.modules[FORGE_NAMES[1]].__file__
            self.info["forge_gemm_afp8wfp8_file"] = f_file
            if not str(pathlib.Path(f_file).resolve()).startswith(forge_root):
                raise RuntimeError(f"Forge module resolved to {f_file}")
            if str(pathlib.Path(self.info["aiter_plain_gemm_afp8wfp8_file"]).resolve()).startswith(forge_root):
                raise RuntimeError("aiter_plain would run the Forge checkout module")
            self.info["forge_commit"] = (kit / "forge_src" / "dsv41_mxfp8_gemm_decode" / "COMMIT").read_text().split()[0]
        # 3. AKLR port (opt-in)
        self.port = None
        if "aklr_port" in arms:
            src = json.loads(shape_file.read_text())["kernel"]["sources"][0]["content"]
            p = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / f"gemmps_aklr_port_{os.getpid()}.py"
            p.write_text(src)
            self.port = load_module("_gemmps_aklr_port", p)
        # 4. option a: the b_shuffled kernel (opt-in)
        self.ps = None
        if "forge_ps" in arms:
            self.ps = load_module("_gemmps_forge_ps", kit / "forge_src" / "aklr_bshuf" / "kernel.py")
            if self.ps._B_SHUF is not True:
                raise RuntimeError("forge_src/aklr_bshuf/kernel.py is not the b_shuffled source")
        # aiter log capture (untuned / config lines)
        self.log_lines = []
        h = logging.Handler()
        h.emit = lambda rec: self.log_lines.append(rec.getMessage())
        logging.getLogger("aiter").addHandler(h)

    def forge_path(self, m, n, k):
        E = self.E
        if E is None:
            return None
        if E._ragged_cfg(m, n, k) is not None:
            return "ragged"
        if E._ring_cfg(m, n, k) is not None:
            return "ring"
        if E._ROWS.get((n, k), {}).get(m) is not None:
            return "row"
        return "json"

    def aiter_rows(self, m, n, k, ws_shape):
        out = {}
        try:
            blk = self.gop.mxscale_w_scale_block(tuple(ws_shape), n, k)
            row = self.gop.get_mxscale_bpreshuffle_config(m, n, k, blk)
            out["aiter_ps_row"] = None if row is None else {c: str(row.get(c)) for c in ("kernelId", "kernelName", "libtype", "us") if c in row}
            out["aiter_ps_w_scale_block"] = blk
        except Exception as e:  # noqa: BLE001
            out["aiter_ps_row_error"] = repr(e)
        try:
            row = self.gop.get_CKGEMM_config(m, n, k, self.gop.AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32_FILE)
            out["aiter_plain_row"] = None if row is None else {c: str(row.get(c)) for c in ("libtype", "kernelName") if c in row}
        except Exception as e:  # noqa: BLE001
            out["aiter_plain_row_error"] = repr(e)
        return out

    def bind(self, arm, inp, w_shuf):
        torch = self.torch
        x, xs, w, ws = inp["x"], inp["x_scale"].view(torch.uint8), inp["w"], inp["w_scale"].view(torch.uint8)
        if arm == "forge":
            return lambda: self.E.entry(x, xs, w, ws)
        if arm == "aiter_ps":
            return lambda: self.gemm(x, w_shuf, xs, ws, dtype=torch.bfloat16, isBpreshuffled=True)
        if arm == "aiter_plain":
            return lambda: self.gemm(x, w, xs, ws, dtype=torch.bfloat16, isBpreshuffled=False)
        if arm == "aklr_port":
            out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)

            def f():
                self.port.run(x=x, x_scale=xs, w=w, w_scale=ws, out=out)
                return out
            return f
        if arm == "forge_ps":
            out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)

            def g():
                self.ps.run(x=x, x_scale=xs, w=w_shuf, w_scale=ws, out=out)
                return out
            return g
        raise ValueError(arm)


def clock(fn):
    """AKLR OpBaseline.profile, with _op_bench.time's one retry on a non-finite reading."""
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


def run_lane(args, kit):
    import torch
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    shape = next(s for s in shapes_from_rows(kit) if s["n"] == args.n and s["k"] == args.k)
    rows = select_rows(shape, args.max_m, args.only)
    arms = tuple(a for a in args.arms.split(",") if a)
    contract, schema, _ = extended_schema(kit, shape, [r["m"] for r in shape["rows"]])
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    out = pathlib.Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line)
            if d.get("kind") == "row" and d.get("complete"):
                done.add(d["m"])
    A = Arms(kit, arms, kit / "inputs" / "schemas" / shape["schema_file"])
    header = {"kind": "header", "n": args.n, "k": args.k, "arms": arms, "trials": args.trials, "rows": len(rows),
              "skipped_done": sorted(done), "schema": shape["schema_name"], "device": torch.cuda.get_device_name(0),
              "gcn_arch": torch.cuda.get_device_properties(0).gcnArchName, "torch": torch.__version__,
              "hip": torch.version.hip, "image": os.environ.get("GEMMPS_IMAGE", "unset"),
              "image_id": os.environ.get("GEMMPS_IMAGE_ID", "unset"), "host": os.environ.get("GEMMPS_HOST", "unset"),
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **A.info}
    with out.open("a") as f:
        f.write(json.dumps(header) + "\n")
    t_lane = time.time()
    for r in rows:
        m = r["m"]
        if m in done:
            continue
        if args.deadline_min and (time.time() - t_lane) / 60 > args.deadline_min:
            with out.open("a") as f:
                f.write(json.dumps({"kind": "stop", "reason": f"deadline {args.deadline_min} min", "at_m": m}) + "\n")
            break
        t0 = time.time()
        rec = {"kind": "row", "n": args.n, "k": args.k, "m": m, "in_schema": r["in_schema"], "trace": r["trace"],
               "forge_path": A.forge_path(m, args.n, args.k), "trials": [], "errors": {}, "aiter_log": []}
        cw = ContractWorkload.of(schema, {"m": m})
        for t in range(args.trials):
            inp = cw.draw(f"trial {t}", device)
            ref = contract.reference.reference(**cw.reference_call(inp, device))
            w_shuf = A.shuffle_weight(inp["w"], (16, 16)) if {"aiter_ps", "forge_ps"} & set(arms) else None
            if t == 0:
                n_log0 = len(A.log_lines)  # aiter_rows' own lookup may emit the one "untuned" warning per shape
                rec.update(A.aiter_rows(m, args.n, args.k, inp["w_scale"].shape))
            trial = {"trial": t, "ms": {}, "check": {}}
            live = []
            for arm in arms:
                if arm in rec["errors"]:
                    continue
                try:
                    fn = A.bind(arm, inp, w_shuf)
                    y = fn()
                    torch.cuda.synchronize()
                    if arm == "aiter_ps" and t == 0:
                        rec["aiter_log"] = A.log_lines[n_log0:][:20]
                    fails = contract.reference.check({"out": y}, ref, schema)
                    trial["check"][arm] = {"passed": not fails, "detail": "; ".join(f"{k}: {v}" for k, v in fails.items()),
                                           **metrics(y, ref["out"])}
                    live.append((arm, fn))
                except Exception as e:  # noqa: BLE001
                    rec["errors"][arm] = f"{type(e).__name__}: {e}"[:600]
                    if args.verbose:
                        traceback.print_exc()
            order = [a for a, _ in live]
            random.Random(f"gemmps {args.n} {args.k} {m} timing {t}").shuffle(order)
            fns = dict(live)
            trial["order"] = order
            for arm in order:
                try:
                    trial["ms"][arm] = clock(fns[arm])
                except Exception as e:  # noqa: BLE001
                    rec["errors"][arm] = f"timing: {type(e).__name__}: {e}"[:600]
            rec["trials"].append(trial)
            del inp, ref, w_shuf, live, fns
        ms = {a: [tr["ms"][a] for tr in rec["trials"] if a in tr["ms"]] for a in arms}
        rec["median_us"] = {a: round(1000 * statistics.median(v), 3) for a, v in ms.items() if v}
        rec["all_passed"] = {a: all(tr["check"].get(a, {}).get("passed", False) for tr in rec["trials"]) for a in arms}
        rec["ratios"] = {}
        for c, o in PAIRS:
            if c in arms and o in arms and len(ms[c]) == args.trials and len(ms[o]) == args.trials:
                rec["ratios"][f"{c}/{o}"] = ratio(ms[c], ms[o])
        rec["secs"] = round(time.time() - t0, 1)
        rec["complete"] = not rec["errors"]
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        su = rec["ratios"].get("forge/aiter_ps")
        print(f"[gemmps N{args.n} K{args.k}] m={m} us={rec['median_us']} forge/ps={su and su['speedup']} "
              f"errors={list(rec['errors'])} {rec['secs']}s", flush=True)
    with out.open("a") as f:
        f.write(json.dumps({"kind": "end", "secs": round(time.time() - t_lane, 1)}) + "\n")


# ---------------------------------------------------------------- CPU dry run
def dry_run(args, kit):
    import torch

    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    check_sources(kit)
    print("sources: OK (inputs/SOURCES.sha256)")
    total = 0
    for shape in shapes_from_rows(kit):
        rows = select_rows(shape, args.max_m, args.only)
        total += len(rows)
        contract, schema, parsed = extended_schema(kit, shape, [r["m"] for r in shape["rows"]])
        assert len(schema.workloads) == shape["n_rows"]
        assert sum(r["in_schema"] for r in shape["rows"]) == len(parsed["workloads"]) == shape["n_schema_rows"]
        m = rows[0]["m"]
        cw = ContractWorkload.of(schema, {"m": m})
        inp = cw.draw("trial 0", "cpu")
        shapes = {k: (tuple(v.shape), str(v.dtype)) for k, v in inp.items() if torch.is_tensor(v)}
        ref = contract.reference.reference(**cw.reference_call(inp, "cpu"))
        ok = contract.reference.check(ref, ref, schema)
        bad = contract.reference.check({"out": (ref["out"].float() * 1.01 + 0.5).to(torch.bfloat16)}, ref, schema)
        w = inp["w"]
        s = shuffle_16x16_torch(w.view(torch.uint8))
        rt = torch.equal(unshuffle_16x16_torch(s), w.view(torch.uint8))
        # offset formula of research/q20261205/gemm_to_aklr.md E4 at a few (n, k)
        K = w.shape[1]
        flat = s.reshape(-1)
        wb = w.view(torch.uint8)
        probes = [(0, 0), (1, 17), (15, 31), (16, 32), (w.shape[0] - 1, K - 1), (37, 1000 % K)]
        off_ok = all(int(flat[(n // 16) * 16 * K + (k // 32) * 512 + ((k % 32) // 16) * 256 + (n % 16) * 16 + (k % 16)])
                     == int(wb[n, k]) for n, k in probes)
        print(f"N{shape['n']} K{shape['k']}: rows selected {len(rows)} of {shape['n_rows']} (schema {shape['n_schema_rows']}); "
              f"draw m={m} {shapes}; ref {tuple(ref['out'].shape)} {ref['out'].dtype}; check(ref,ref) passes={not ok}; "
              f"check(perturbed) fails={bool(bad)}; shuffle roundtrip={rt}; E4 offsets={off_ok}; "
              f"metrics(ref,ref)={metrics(ref['out'], ref['out'])}")
        assert not ok and bad and rt and off_ok
    print(f"dry run OK: {total} rows over 5 shapes, arms {args.arms}, trials {args.trials}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--aklr-src", required=True, help="AKLR checkout at 600448ee5 (its aklr/ package)")
    ap.add_argument("--n", type=int)
    ap.add_argument("--k", type=int)
    ap.add_argument("--out")
    ap.add_argument("--arms", default=",".join(ARMS_DEFAULT))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-m", type=int, default=0, help="0 = all rows")
    ap.add_argument("--only", choices=("all", "schema", "served"), default="all")
    ap.add_argument("--deadline-min", type=float, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    kit = pathlib.Path(args.kit).resolve()
    sys.path.insert(0, str(pathlib.Path(args.aklr_src).resolve()))
    if args.dry_run:
        return dry_run(args, kit)
    if None in (args.n, args.k, args.out):
        ap.error("--n --k --out are required unless --dry-run")
    check_sources(kit)
    # g1 (2026-12-08): every timed arm failed with "cannot attribute the replays of a graph with queues rocprofiler-sdk
    # does not intercept (import aklr.core.utils.testing before the process's first kernel)". Import it before torch
    # creates any queue, as AKLR's own validators do.
    import aklr.core.utils.testing  # noqa: F401
    run_lane(args, kit)


if __name__ == "__main__":
    main()
