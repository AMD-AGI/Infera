#!/usr/bin/env python3
"""Build a modified aiter fused-MoE tuned-config file for the DECODE leg only (AITER_CONFIG_FMOE=<file>, no Python patch).

How aiter picks the decode MoE row (see analysis/d-moe-variants.zh-CN.md): fused_moe -> get_2stage_cfgs(token =
get_padded_M(M), model_dim, inter_dim, expert, topk, dtypes, ...) -> exact-key lookup of the token bucket (next power of
two below 32768) in the merged tuned table. The merged table is built at first use from aiter/configs/tuned_fmoe.csv +
configs/model_configs/*tuned_fmoe*.csv into /tmp/aiter_configs/tuned_fmoe.csv; AITER_CONFIG_FMOE overrides the file list
(a single file is used as the whole table, a ':' list is merged). This script, run INSIDE the engine image:
  1. triggers aiter's own merge (one get_2stage_cfgs call) and reads the merged table it produced;
  2. replaces, for the decode routed-MoE shape only (model_dim 5120, inter_dim 1152, expert 384, topk 6, fp8
     activations), the rows of the target buckets by the FULL row of a source bucket (every column except 'token':
     block_m, kernelName1/2, ksplit, pads, gate_mode, ... so aiter derives consistent metadata); the DSpark draft MoE
     (expert 128, topk 3) and every other shape stay byte-identical;
  3. writes <out>/tuned_fmoe.csv (the whole merged table, so the D leg needs no merge and no /tmp writes for it) and
     <out>/aiter_config_fmoe.env (the AITER_CONFIG_FMOE value);
  4. verifies in fresh subprocesses, with and without AITER_CONFIG_FMOE, which kernels get_2stage_cfgs picks for every
     bucket of the target shape and of the draft shape: only the target buckets may change, and they must equal the
     source bucket's row. Prints 'RESULT PASS' / 'RESULT FAIL'.

  python3 make_dmoe_csv.py --map 4096=2048,8192=2048 [--out /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/tune/dmoe/<tag>]
  python3 make_dmoe_csv.py --row "4096:64|<kernelName1>|<kernelName2>"   (explicit names; other columns from the 4096 row)
  python3 make_dmoe_csv.py --act fp4 --map 4096=2048   (the a4w4 rows: fp4x2 activations, gate SEPARATED, i.e. decode
      with VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 + instr/d_a4w4_dispatch; --row then needs full kernel names)
Wrapper (one GPU, engine image, $W/tune writable): see the docstring end / analysis note.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys

H, INTER, E, TOPK = 5120, 1152, 384, 6
DRAFT = (5120, 1152, 128, 3)
G1P = "flydsl_moe1_afp8_wfp4_bf16_"
G2L = "flydsl_moe2_layout_afp8_wfp4_bf16_"
G2N = "flydsl_moe2_afp8_wfp4_bf16_"

ap = argparse.ArgumentParser()
ap.add_argument("--map", default="", help="target=source bucket pairs, e.g. 4096=2048,8192=2048")
ap.add_argument("--row", default="", help="explicit rows: '<bucket>:<bm>|<kn1>|<kn2>[;...]' ('-' keeps the value)")
ap.add_argument("--out", default="/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/tune/dmoe/default")
ap.add_argument("--act", default=os.environ.get("DMOE_ACT", "fp8"), choices=("fp8", "fp4"),
                help="activation dtype of the rows to replace: fp8 (a8w4, default) or fp4 (a4w4 dsv4)")
ap.add_argument("--verify-only", default="", help="only run the verification against this existing file")
ap.add_argument("--_probe", default="", help=argparse.SUPPRESS)
args = ap.parse_args()


def probe():
    """(subprocess) kernels get_2stage_cfgs picks for each bucket of the target and the draft shape -> json on stdout."""
    import torch
    import aiter
    import aiter.fused_moe as fm
    from aiter import ActivationType, QuantType
    from aiter.ops.flydsl.moe_common import GateMode

    qa = torch.float4_e2m1fn_x2 if args.act == "fp4" else torch.float8_e4m3fn
    gm = GateMode.SEPARATED if args.act == "fp4" else GateMode.INTERLEAVE

    def names(md):  # as scripts/d_a4w4_dispatch_test.py: the mx a4w4 stages carry kernelName1 / kernelName2
        kn = []
        for st in (md.stage1, md.stage2):
            kw = getattr(st, "keywords", None) or {}
            fn = getattr(st, "func", st)
            kn.append(kw.get("kernelName", kw.get("kernelName1", kw.get("kernelName2", getattr(fn, "__name__", None)))))
        bm = getattr(md, "block_m", None)
        return [int(bm) if bm is not None else None] + kn

    if args.act == "fp4":
        # Record the exact get_2stage_cfgs call the decode a4w4 experts make (vLLM rocm_aiter_fused_experts with the
        # use_mxfp4_w4a4_dsv4 kwargs, SEPARATED-shuffled weights): once with prequantized fp4x2 + e8m0 input (what
        # instr/d_a4w4_dispatch hands over, > 512 tokens) and once with bf16 input (stock path, <= 512 tokens). The
        # call is stopped at the lookup (no GEMM runs); the buckets are then looked up with only token (and expert /
        # topk for the draft shape) replaced, like the test's forcing route.
        import inspect
        import types

        from aiter.ops.shuffle import shuffle_scale, shuffle_weight
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram

        dev = torch.device("cuda", 0)
        orig = fm.get_2stage_cfgs
        sig = inspect.signature(getattr(orig, "__wrapped__", orig))
        pnames = list(sig.parameters)
        rec = {}

        class _Stop(Exception):
            pass

        with set_current_vllm_config(VllmConfig()):
            rocm_aiter_ops.register_ops_once()
            e8m0 = torch.float8_e8m0fnu
            w13 = shuffle_weight(torch.zeros(E, 2 * INTER, H // 2, dtype=torch.uint8, device=dev).view(qa),
                                 is_guinterleave=False, gate_up=True).view(qa)
            w2 = shuffle_weight(torch.zeros(E, H, INTER // 2, dtype=torch.uint8, device=dev).view(qa),
                                is_guinterleave=False, gate_up=False).view(qa)
            w13.is_shuffled = True
            w2.is_shuffled = True
            s13 = shuffle_scale(torch.full((E * 2 * INTER, H // 32), 127, dtype=torch.uint8, device=dev).view(e8m0),
                                E, False, True)
            s2 = shuffle_scale(torch.full((E * H, INTER // 32), 127, dtype=torch.uint8, device=dev).view(e8m0),
                               E, False, False)
            mc = types.SimpleNamespace(
                hidden_dim_unpadded=H, intermediate_size_per_partition=INTER,
                intermediate_size_per_partition_unpadded=INTER, intermediate_pad=None, tp_size=1, swiglu_limit=10.0,
                activation_situ_beta=None, activation_situ_linear_beta=None, use_mxfp4_w4a4_dsv4=True,
                activation=MoEActivation.SILU, use_mori_epv1_kernels=False,
                moe_parallel_config=types.SimpleNamespace(dp_size=2, use_ep=False, use_passthrough_all2all=False))
            qc = types.SimpleNamespace(use_mxfp4_w4a4=False, use_mxfp4_w4a16=True, w1_scale=s13, w2_scale=s2,
                                       a1_scale=None, a2_scale=None, w1_bias=None, w2_bias=None, quant_dtype=None,
                                       is_scale_swizzled=False, a1_gscale=None, use_nvfp4_w4a4=False)
            extra = ram.mxfp4_w4a16_extra_kwargs(qc, mc)
            pol = rocm_aiter_ops.get_moe_dispatch_policy()
            m = 1024
            tw = torch.full((m, TOPK), 1.0 / TOPK, dtype=torch.float32, device=dev)
            tid = (torch.arange(m * TOPK, device=dev, dtype=torch.int32) % E).view(m, TOPK)
            inputs = {"fp4": (torch.zeros(m, H // 2, dtype=torch.uint8, device=dev).view(qa),
                              torch.full((m, H // 32), 127, dtype=torch.uint8, device=dev).view(e8m0)),
                      "bf16": (torch.zeros(m, H, dtype=torch.bfloat16, device=dev), None)}
            for kind, (x, sc) in inputs.items():
                def stop(*a, _kind=kind, **k):
                    rec[_kind] = (a, k)
                    raise _Stop()
                fm.get_2stage_cfgs = stop
                try:
                    ram.rocm_aiter_fused_experts(
                        hidden_states=x, w1=w13, w2=w2, topk_weights=tw, topk_ids=tid, moe_config=mc,
                        quant_type=ram.AiterQuantType.BLOCK_1X32, activation=MoEActivation.SILU, quant_config=qc,
                        a1q_scale=sc, output_dtype=torch.bfloat16, moe_sorting_dispatch_policy=pol, **extra)
                except Exception as exc:  # noqa: BLE001  (_Stop, possibly wrapped by the custom op)
                    if kind not in rec:
                        raise RuntimeError(f"decode a4w4 call ({kind} input) failed before the row lookup: {exc!r}")
                finally:
                    fm.get_2stage_cfgs = orig
        print("PROBE_ARGS " + json.dumps({kd: [repr(v) for v in a] + [f"{kk}={vv!r}" for kk, vv in k.items()]
                                          for kd, (a, k) in rec.items()}, default=str), file=sys.stderr, flush=True)

        def pick(tok, e, k):
            a, kw = rec["fp4" if tok > 512 else "bf16"]
            b = sig.bind(*a, **kw)
            b.arguments[pnames[0]] = tok
            if (e, k) != (E, TOPK):
                b.arguments[pnames[3]], b.arguments[pnames[4]] = e, k
            return names(orig(*b.args, **b.kwargs))
    else:
        pick = None

    def pick_fp8(tok, e, k):
        md = fm.get_2stage_cfgs(
            tok, H, INTER, e, k, torch.bfloat16, qa, torch.float4_e2m1fn_x2, QuantType.per_1x32, True,
            ActivationType.Silu, False, 0, 0, True, gm, is_ep=False, has_stage1_bias=False,
            has_stage2_bias=False, situ_beta=1.0, situ_linear_beta=1.0, swiglu_limit=10.0, opus_weights_shuffled=True,
            gate_up_interleave=None, config_file=None, input_dtype=qa,
            _has_input_activation_scales=True)
        kn = []
        for st in (md.stage1, md.stage2):
            kw = getattr(st, "keywords", None) or {}
            kn.append(kw.get("kernelName"))
        return [getattr(md, "block_m", None)] + kn

    pick = pick or pick_fp8

    out = {"env": os.environ.get("AITER_CONFIG_FMOE"), "aiter": os.path.dirname(aiter.__file__)}
    for e, k in ((E, TOPK), (DRAFT[2], DRAFT[3])):
        for tok in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384):
            try:
                out[f"{e}/{k}/{tok}"] = pick(tok, e, k)
            except Exception as exc:  # noqa: BLE001
                out[f"{e}/{k}/{tok}"] = f"ERR {type(exc).__name__}: {str(exc)[:200]}"
    print("PROBE " + json.dumps(out, default=str), flush=True)


if args._probe:
    probe()
    sys.exit(0)


def run_probe(env_val):
    env = dict(os.environ)
    env.pop("AITER_CONFIG_FMOE", None)
    if env_val:
        env["AITER_CONFIG_FMOE"] = env_val
    p = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--_probe", "1", "--act", args.act], env=env,
                       capture_output=True, text=True, timeout=900, cwd="/tmp")
    for ln in p.stdout.splitlines():
        if ln.startswith("PROBE "):
            return json.loads(ln[6:]), p.stderr
    raise RuntimeError(f"probe failed rc {p.returncode}: {p.stderr[-2000:]}")


def is_shape(r, shape):
    def eq(a, b):
        try:
            return int(float(a)) == int(b)
        except (TypeError, ValueError):
            return False
    return all(eq(r.get(c), v) for c, v in zip(("model_dim", "inter_dim", "expert", "topk"), shape)) and \
        ("float4" if args.act == "fp4" else "float8") in (r.get("q_dtype_a") or "")


def verify(path, expect):
    base, err0 = run_probe(None)
    mod, err1 = run_probe(path)
    ok = True
    print(f"verify ({args.act} activation rows): default table vs AITER_CONFIG_FMOE={path}")
    for key in sorted(base, key=lambda s: (s.count("/"), s)):
        if key in ("env", "aiter"):
            continue
        a, b = base[key], mod.get(key)
        e, k, tok = key.split("/")
        tgt = (int(e), int(k)) == (E, TOPK) and int(tok) in expect
        if tgt:
            ex = expect[int(tok)]
            if isinstance(ex, int):  # --map source bucket: the default table's pick for it
                ex = expect[int(tok)] = base.get(f"{E}/{TOPK}/{ex}")
            good = b == ex
        else:
            good = a == b
        ok &= good
        print(f"  {'OK ' if good else 'BAD'} E{e} top{k} bucket {tok:>5}: {'CHANGED' if a != b else 'same   '} "
              f"default {a} -> {b}" + (f" (expected {expect[int(tok)]})" if tgt else ""))
    pa = [ln for ln in err1.splitlines() if ln.startswith("PROBE_ARGS ")]
    if pa:
        print("  probe lookup args (decode a4w4 call):", pa[-1][11:2500])
    if "Traceback" in err1 or "rror" in err1.split("\n")[-1]:
        print("  stderr tail (modified):", err1[-1500:])
    print("RESULT", "PASS" if ok else "FAIL")
    return ok


if args.verify_only:
    _exp = {int(t): int(s_) for t, s_ in (p.split("=") for p in args.map.split(",") if p)}
    sys.exit(0 if verify(args.verify_only, _exp) else 1)

# 1. let aiter build its merged table
base, _ = run_probe(None)
merged = sorted(glob.glob("/tmp/aiter_configs/*tuned_fmoe*.csv"), key=os.path.getmtime)
if not merged:
    sys.exit("aiter's merged table /tmp/aiter_configs/*tuned_fmoe*.csv not found after a lookup (merge path changed?)")
src = [p for p in merged if os.path.basename(p) == "tuned_fmoe.csv"] or merged
src = src[-1]
with open(src, newline="") as f:
    rd = csv.DictReader(f)
    fields = list(rd.fieldnames)
    rows = list(rd)
print(f"merged table {src}: {len(rows)} rows, columns {fields}")

shape_rows = {}
for i, r in enumerate(rows):
    if is_shape(r, (H, INTER, E, TOPK)):
        shape_rows.setdefault(int(float(r["token"])), []).append(i)
print("decode shape buckets in the merged table: " + ", ".join(
    f"{t}: bm {rows[ix[0]].get('block_m')} {rows[ix[0]].get('kernelName1')} {rows[ix[0]].get('kernelName2')}"
    + (f" (x{len(ix)} rows)" if len(ix) > 1 else "") for t, ix in sorted(shape_rows.items())))

# 2. replacements
plan = {}  # target bucket -> dict of new column values (all but token)
for pair in [p for p in args.map.split(",") if p]:
    t, s = (int(x) for x in pair.split("="))
    if s not in shape_rows or t not in shape_rows:
        sys.exit(f"--map {pair}: bucket missing in the merged table for this shape")
    srow = rows[shape_rows[s][0]]
    plan[t] = {c: v for c, v in srow.items() if c != "token"}
for spec in [p for p in args.row.replace(",", ";").split(";") if p.strip()]:
    t, rest = spec.split(":", 1)
    t = int(t)
    bm, k1, k2 = rest.split("|")
    if t not in shape_rows:
        sys.exit(f"--row {spec}: bucket {t} missing in the merged table for this shape")
    new = dict(plan.get(t) or {c: v for c, v in rows[shape_rows[t][0]].items() if c != "token"})
    if bm.strip() not in ("", "-"):
        new["block_m"] = bm.strip().lower().removeprefix("bm")
    if k1.strip() not in ("", "-"):
        if args.act == "fp4" and not (k1.startswith("flydsl_") and (k2.strip() in ("", "-") or k2.strip().startswith("flydsl_"))):
            sys.exit("--act fp4 --row needs full kernel names (flydsl_...)")
        new["kernelName1"] = k1 if k1.startswith("flydsl_") else G1P + k1
    if k2.strip() not in ("", "-"):
        k2 = k2.strip()
        new["kernelName2"] = k2 if k2.startswith("flydsl_") else (
            G2L + k2[2:] if k2.startswith("L:") else G2N + k2[2:] if k2.startswith("N:") else
            (G2L + k2 if "_sbm" in k2 else G2N + k2))
    plan[t] = new
if not plan:
    sys.exit("nothing to do: give --map and/or --row")

for t, new in plan.items():
    for i in shape_rows[t]:
        old = rows[i]
        rows[i] = dict(old, **new)
        print(f"bucket {t}: bm {old.get('block_m')} {old.get('kernelName1')} {old.get('kernelName2')} -> "
              f"bm {rows[i].get('block_m')} {rows[i].get('kernelName1')} {rows[i].get('kernelName2')}")

# 3. write
os.makedirs(args.out, exist_ok=True)
path = os.path.join(args.out, "tuned_fmoe.csv")
with open(path + ".tmp", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
os.replace(path + ".tmp", path)
with open(os.path.join(args.out, "aiter_config_fmoe.env"), "w") as f:
    f.write(path + "\n")
with open(os.path.join(args.out, "README"), "w") as f:
    f.write(f"made by scripts/make_dmoe_csv.py --act {args.act} --map '{args.map}' --row '{args.row}' from {src} (aiter {base.get('aiter')})\n"
            f"decode leg: AITER_CONFIG_FMOE={path}\n")
print(f"wrote {path} and {args.out}/aiter_config_fmoe.env")

# 4. verify
expect = {t: [int(float(new["block_m"])) if new.get("block_m") not in (None, "") else None,
              new.get("kernelName1"), new.get("kernelName2")] for t, new in plan.items()}
sys.exit(0 if verify(path, expect) else 1)
