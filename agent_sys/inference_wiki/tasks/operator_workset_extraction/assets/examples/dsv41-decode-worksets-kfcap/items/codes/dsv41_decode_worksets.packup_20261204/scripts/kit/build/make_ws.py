#!/usr/bin/env python3
"""Assemble / seal the three decode-op worksets + Forge engine sources (forge2, 2026-12-02; from forge's draft).

usage:
  make_ws.py build OUT_DIR [--img-src DIR]
      OUT_DIR/ws_<op>/      protected workset (driver core, case builder/reference, baseline entry, Forge adapter)
      OUT_DIR/engine_<op>/  editable entry + the image's kernel sources (aiter 581579ab / sglang 5d521f0d2a copies)
  make_ws.py seal WS_DIR --gate DB [--anchor JSON]
      writes operators/<op>/scripts/gate.json (the correctness gate the driver uses) and refreshes the protected-file
      sha256 list in workset.yaml. Run once per workset after the anchor run, before the engine checkout is built.
  make_ws.py refresh WS_DIR
      re-derives tests/cases.json + Forge case selectors after data was staged (MoE: data/routing.pt).
  make_ws.py verify WS_DIR
      recomputes the protected-file hashes; exit 1 on any difference (N17: Forge's prepass may rewrite the driver).
The engine checkout (git) is built on the node by node/prep_engine.sh: engine_<op> + .infera_forge_workset = ws_<op>.
"""
import argparse
import hashlib
import importlib
import json
import os
import pathlib
import shlex
import shutil
import sys

B = pathlib.Path(__file__).resolve().parent
SKILL = pathlib.Path(os.environ.get("FORGE_SKILL_ASSETS", ""))
IMAGE = "lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 (sglang 5d521f0d2a, aiter 581579ab)"
KB_NAME = "kernel-optimization-book"
AITER_FULL = B.parents[2] / "prep/aiter_src"   # aiter 581579ab checkout (prep/), for files img_src lacks
SGL_FULL = B.parents[2] / "research/sgl5d5/python"   # sglang 5d521f0d2a checkout (research/)

OPS = {
    "dsv41_mxfp8_gemm_decode": dict(
        mod="op_gemm.py", base="baseline_gemm.py", entry="gemm_decode.py", backend="triton",
        src=[("aiter", "aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py"),
             ("aiter", "aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py")],
        desc="Dense MXFP8 GEMMs of the DSv4.1-Flash D-engine decode verify step (wqkv_a, wq_b, wo_b, shared gate_up, "
             "shared down), aiter Triton gemm_afp8wfp8, M = 6 x graph bucket (all 21 buckets)."),
    "dsv41_sparse_mla_decode": dict(
        mod="op_smla.py", base="baseline_smla.py", entry="sparse_mla_decode.py", backend="triton",
        src=[("aiter", "aiter/ops/triton/attention/pa_decode_sparse.py"),
             ("aiter", "aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py"),
             ("sglang", "sglang/kernels/ops/attention/sparse_decode_reduce_hip.py")],
        desc="Sparse MLA decode attention (SWA 128 + compressed top-512, fp8 DSv4 V4 584-B trailer KV, 64 heads x 512), "
             "aiter gluon _sparse_mla + sglang split reduce, T = 6 x graph bucket (all 21 buckets)."),
    "dsv41_mhc_boundary_decode": dict(
        mod="op_mhc.py", base="baseline_mhc.py", entry="mhc_decode.py", backend="triton",
        src=[("sglang", "sglang/kernels/ops/layernorm/mhc_boundary_hip.py"),
             ("sglang", "sglang/kernels/ops/layernorm/rmsnorm_fake_quant_amd_gfx95.py")],
        desc="mHC full sublayer boundary at decode rows: hc_post + collapse + mixing stats (_hc_boundary_partial) and "
             "reduce + sinkhorn + RMSNorm + MXFP8 quant (_rmsnorm_sinkhorn), M = 6 x graph bucket; target one launch."),
    "dsv41_moe_experts_decode": dict(
        mod="op_moe.py", base="baseline_moe.py", entry="moe_decode.py", backend="flydsl",
        src=[("aiter", "aiter/fused_moe.py"),
             ("aiter", "aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py"),
             ("aiter", "aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py"),
             ("aiter", "aiter/ops/flydsl/kernels/mxfp4_gemm2.py")],
        needs_data="data/routing.pt (kit/capture/route_convert.py output; `make_ws.py refresh` after staging it)",
        desc="Routed MoE experts at decode (EP4: 96 local of 384, top-6, A8W4 MXFP8 x MXFP4, swiglu 10): aiter fused_moe "
             "(sorting + quant + FlyDSL moe1 SiLU-mul GEMM + FlyDSL gemm2), R = 24 x graph bucket global rows, "
             "captured routing per bucket; target: close to the weight-bandwidth floor."),
    "dsv41_indexer_decode": dict(
        mod="op_idx.py", base="baseline_idx.py", entry="indexer_decode.py", backend="flydsl",
        src=[("aiter", "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py"),
             ("aiter", "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py"),
             ("sglang", "sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py"),
             ("sglang", "sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py")],
        needs_data="data/idx/idx.<kind>.*.pt chains (kit/capture/sitecustomize.py; `make_ws.py refresh` after staging)",
        desc="DSA indexer decode chains (FP4 paged MQA logits 32x128 -> top-512 paged indices; candidate-source and "
             "reindex variants, page8 fused), capture replay at the captured B x L; logits + top-k fusion allowed."),
}

DRIVER = '''#!/usr/bin/env python3
"""PROTECTED forge-loop driver for {op} (dsv41 decode workset). Logic: wsk.py (protected) + {mod} (protected)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import wsk  # noqa: E402
import {modname} as op  # noqa: E402

if __name__ == "__main__":
    sys.exit(wsk.main(op, {kernel!r}, {op!r}))
'''

RUNSH = '''#!/bin/sh
# PROTECTED independent instrument: {kind} of {op} on the FULL case set (every graph bucket of both bins).
# usage: ./run_{kind}.sh [--impl PATH] [--json OUT] [--shape CASE_ID=<id>]   (default impl = production baseline)
HERE=$(cd "$(dirname "$0")" && pwd)
exec python3 -P "$HERE/operators/{op}/scripts/forge_driver.py" --set full {flag} "$@"
'''


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def protected_hashes(ws: pathlib.Path):
    return {str(p.relative_to(ws)): sha(p) for p in sorted(ws.rglob("*"))
            if p.is_file() and p.name != "workset.yaml" and "__pycache__" not in p.parts}


def op_of(ws: pathlib.Path):
    ops = [p.name for p in (ws / "operators").iterdir() if p.is_dir()]
    assert len(ops) == 1, ops
    return ops[0]


def build(out: pathlib.Path, img: pathlib.Path):
    import yaml
    out.mkdir(parents=True, exist_ok=True)
    tmpl = (SKILL / "workset_launcher.sh.in").read_text()
    prog_tmpl = (SKILL / "workset_program.md").read_text()
    sys.path.insert(0, str(B / "ops"))
    sys.path.insert(0, str(B / "common"))
    for op, cfg in OPS.items():
        ws = out / f"ws_{op}"
        if ws.exists():
            raise SystemExit(f"{ws} exists; build into a new OUT_DIR")
        od = ws / "operators" / op
        sd = od / "scripts"
        (od / "tests").mkdir(parents=True, exist_ok=True)
        sd.mkdir(parents=True, exist_ok=True)
        shutil.copy2(B / "common/wsk.py", sd / "wsk.py")
        shutil.copy2(B / "ops" / cfg["mod"], sd / cfg["mod"])
        shutil.copy2(B / "entries" / cfg["base"], sd / "baseline_entry.py")
        modname = cfg["mod"][:-3]
        (sd / "forge_driver.py").write_text(DRIVER.format(op=op, mod=cfg["mod"], modname=modname, kernel=cfg["entry"]))
        for kind, flag in (("correctness", ""), ("performance", "--bench-mode")):
            p = ws / f"run_{kind}.sh"
            p.write_text(RUNSH.format(kind=kind, op=op, flag=flag))
            p.chmod(0o755)
        m = importlib.import_module(modname)
        cases = m.CASES
        (od / "tests/cases.json").write_text(json.dumps(cases, indent=1))
        forge_ids = [c["case_id"] for c in cases if "forge" in c["sets"]]
        launcher = tmpl.format(operator_id=op, kernel_arg=shlex.quote(cfg["entry"]), backend_arg=cfg["backend"])
        (od / "run_forge.sh").write_text(launcher)
        (od / "run_forge.sh").chmod(0o755)
        editable = [cfg["entry"]] + [p for _, p in cfg["src"]]
        spec = {
            "schema_version": 2, "status": "complete", "missing_fields": [], "logical_operator": op,
            "kernel_id": None, "device_symbol": None, "description": cfg["desc"],
            "environment": {"gpu_target": "gfx950", "framework": "sglang"},
            "implementation": {"source_owner": "aiter+sglang", "image_repo_path": "", "sources": editable,
                               "editable_sources": editable, "target_kernel_functions": ["entry"],
                               "source_resolution_method": None, "kernel_backend": cfg["backend"]},
            "tests": {"cases_file": "tests/cases.json",
                      "driver_contract": {"driver": "scripts/forge_driver.py", "protected": True,
                                          "case_selectors": forge_ids, "selector_flag": "--shape CASE_ID=<id>",
                                          "correctness_invocation": "python scripts/forge_driver.py",
                                          "bench_invocation": "python scripts/forge_driver.py --bench-mode",
                                          "stdout_keys": ["SNR", "allclose", "case_snr", "case_allclose", "case_ms",
                                                          "mean_ms"]}},
            "targets": {"snr_db": "scripts/gate.json (sealed after the anchor run)",
                        "correctness_gate": "the worst-case SNR over every case (and every output) must be at or "
                                            "above the sealed gate",
                        "speedup_baseline": "production baseline_entry.py, same driver, rotated cold copies"},
        }
        (od / "invocation_spec.json").write_text(json.dumps(spec, indent=2))
        brief = (B / "briefs" / f"{op}.md").read_text()
        prog = prog_tmpl.format(operator_id=op, kernel_rel=cfg["entry"], backend=cfg["backend"])
        (od / "forge_program.md").write_text(prog + "\n" + brief)
        doc = {
            "schema_version": 1, "workset_id": f"{op}.gfx950", "image": IMAGE,
            "produced_by": "maintainer/dsv41_decode_kf_20261202/forge/kit/build/make_ws.py",
            "timing": "one CUDA graph of N calls on N rotated copies of every cold tensor; N = clamp(2 x 288 MiB / "
                      "cold bytes, 4, 512); 5 groups x >= 10 replays; ms per call = median group",
            "gate": {"ceiling_db": m.GATE_CEILING_DB, "rule": "min(ceiling, incumbent worst SNR - 3 dB)",
                     "sealed": None},
            "cases_full": len(cases), "cases_forge": len(forge_ids),
            "bins": {"S": "B 1-20 (graph buckets 1-8, 10..20)", "M": "B 21-40 (22..32, 40)"},
            "weights": "calls per decode step per case; per-bin speedup = sum w t_base / sum w t_cand, equal weight per "
                       "graph bucket (no occupancy weighting yet)",
            "kb": KB_NAME,
            "data": cfg.get("needs_data"),
            "operators": [{"operator_id": op, "entry": cfg["entry"], "editable": editable,
                           "protected_files": protected_hashes(ws)}],
        }
        (ws / "workset.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, width=120))
        eng = out / f"engine_{op}"
        eng.mkdir()
        shutil.copy2(B / "entries" / cfg["entry"], eng / cfg["entry"])
        for owner, rel in cfg["src"]:
            base = img / "aiter" if owner == "aiter" else img / "sglang/python"
            if not (base / rel).is_file():
                # same commits (aiter 581579ab, sglang 5d521f0d2a); node srccheck compares with the installed file
                base = AITER_FULL if owner == "aiter" else SGL_FULL
            dst = eng / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(base / rel, dst)
        (eng / "EDITABLE_SOURCES.json").write_text(json.dumps(
            {"entry": cfg["entry"], "sources": [{"owner": o, "rel": r, "sha256": sha(eng / r)} for o, r in cfg["src"]]},
            indent=1))
        print(op, len(cases), "cases,", len(forge_ids), "forge cases")


def refresh(ws: pathlib.Path):
    """Re-derive tests/cases.json and the Forge case selectors after data (e.g. routing.pt) was staged."""
    op = op_of(ws)
    sd = ws / "operators" / op / "scripts"
    sys.path.insert(0, str(sd))
    m = importlib.import_module(OPS[op]["mod"][:-3])
    cases = m.CASES
    (ws / "operators" / op / "tests/cases.json").write_text(json.dumps(cases, indent=1))
    sp = ws / "operators" / op / "invocation_spec.json"
    spec = json.loads(sp.read_text())
    spec["tests"]["driver_contract"]["case_selectors"] = [c["case_id"] for c in cases if "forge" in c["sets"]]
    sp.write_text(json.dumps(spec, indent=2))
    n = len(spec["tests"]["driver_contract"]["case_selectors"])
    print(f"refreshed {op}: {len(cases)} cases, {n} forge cases")
    return 0 if n else 1


def seal(ws: pathlib.Path, gate: float, anchor: str):
    import yaml
    op = op_of(ws)
    (ws / "operators" / op / "scripts" / "gate.json").write_text(json.dumps(
        {"gate_db": round(gate, 3), "anchor": anchor}, indent=1))
    doc = yaml.safe_load((ws / "workset.yaml").read_text())
    doc["gate"]["sealed"] = round(gate, 3)
    doc["operators"][0]["protected_files"] = protected_hashes(ws)
    (ws / "workset.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, width=120))
    print(f"sealed {op} gate {gate:.3f} dB")


def verify(ws: pathlib.Path) -> int:
    import yaml
    doc = yaml.safe_load((ws / "workset.yaml").read_text())
    want = doc["operators"][0]["protected_files"]
    have = protected_hashes(ws)
    bad = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    for k in bad:
        print(f"PROTECTED-CHANGED {k}")
    print("protected files OK" if not bad else f"{len(bad)} protected file(s) differ")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out")
    b.add_argument("--img-src", default=str(B.parents[1] / "img_src"))
    s = sub.add_parser("seal")
    s.add_argument("ws")
    s.add_argument("--gate", type=float, required=True)
    s.add_argument("--anchor", default="")
    v = sub.add_parser("verify")
    v.add_argument("ws")
    r = sub.add_parser("refresh")
    r.add_argument("ws")
    a = ap.parse_args()
    if a.cmd == "build":
        build(pathlib.Path(a.out).resolve(), pathlib.Path(a.img_src).resolve())
    elif a.cmd == "seal":
        seal(pathlib.Path(a.ws).resolve(), a.gate, a.anchor)
    elif a.cmd == "refresh":
        sys.exit(refresh(pathlib.Path(a.ws).resolve()))
    else:
        sys.exit(verify(pathlib.Path(a.ws).resolve()))


if __name__ == "__main__":
    main()
