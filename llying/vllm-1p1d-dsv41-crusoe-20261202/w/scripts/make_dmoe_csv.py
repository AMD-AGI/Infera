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

  python3 make_dmoe_csv.py --map 4096=2048,8192=2048 [--out /shared_nfs/liyingli/vllm-pd-dpsk/w/tune/dmoe/<tag>]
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
ap.add_argument("--out", default="/shared_nfs/liyingli/vllm-pd-dpsk/w/tune/dmoe/default")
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

    def pick(tok, e, k):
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
            good = b == expect[int(tok)]
        else:
            good = a == b
        ok &= good
        print(f"  {'OK ' if good else 'BAD'} E{e} top{k} bucket {tok:>5}: {'CHANGED' if a != b else 'same   '} "
              f"default {a} -> {b}" + (f" (expected {expect[int(tok)]})" if tgt else ""))
    if "Traceback" in err1 or "rror" in err1.split("\n")[-1]:
        print("  stderr tail (modified):", err1[-1500:])
    print("RESULT", "PASS" if ok else "FAIL")
    return ok


if args.verify_only:
    sys.exit(0 if verify(args.verify_only, {}) else 1)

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
