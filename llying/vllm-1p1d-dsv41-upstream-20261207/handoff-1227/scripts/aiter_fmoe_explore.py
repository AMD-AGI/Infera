"""Explore aiter's fused-MoE a4w4 (FlyDSL) configuration for DSV4.1 prefill (b4 profile: gemm2_a4w4 is 10% of P time).

Prints: aiter location / version; tuned-config CSVs that mention the DSV4.1 prefill MoE shape (model_dim 5120, inter 1152
per rank, 384 experts, topk 6) and their rows for large token counts; tuning scripts shipped with aiter; env knobs read
by aiter/fused_moe.py that mention FLYDSL / A4W4 / stage2.
"""
import glob
import os
import re

import aiter

root = os.path.dirname(aiter.__file__)
print("aiter at", root, "version", getattr(aiter, "__version__", "?"))
csvs = [p for p in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)]
print(len(csvs), "csv files")
for p in csvs:
    try:
        lines = open(p, errors="replace").read().splitlines()
    except OSError:
        continue
    hits = [ln for ln in lines if "5120" in ln and "1152" in ln and "384" in ln]
    if hits:
        print("==", os.path.relpath(p, root), "header:", lines[0][:400])
        big = [ln for ln in hits if re.search(r"(^|,)(8192|16384|32768|65536)(,|$)", ln)]
        for ln in (big or hits)[:40]:
            print("   ", ln[:400])
print("== tuning scripts")
for p in glob.glob(os.path.join(root, "**", "*tune*.py"), recursive=True)[:40]:
    print("   ", os.path.relpath(p, root))
fm = os.path.join(root, "fused_moe.py")
if os.path.exists(fm):
    src = open(fm).read()
    envs = sorted(set(re.findall(r"AITER_[A-Z0-9_]+", src)))
    print("== AITER_* env names in fused_moe.py:", " ".join(envs))
    for m in re.finditer(r"def (get_2stage_cfgs|flydsl[a-z_]*|_get_flydsl[a-z_]*)\(", src):
        print("   def", m.group(1))
for p in glob.glob(os.path.join(root, "ops", "flydsl", "*.py"))[:60]:
    print("   flydsl:", os.path.basename(p))
