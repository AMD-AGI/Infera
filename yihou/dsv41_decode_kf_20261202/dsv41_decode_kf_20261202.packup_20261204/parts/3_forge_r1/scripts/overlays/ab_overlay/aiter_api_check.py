"""Arm C API check: every `from aiter... import X` / `import aiter...` in the image's sglang (5d521f0d2a) resolved against
the aiter on sys.path (run with PYTHONPATH=<aiter main>:<flydsl 0.5.5>). Prints the aiter in use, then one line per
broken import (module missing / name missing / import error). Usage: python3 aiter_api_check.py [sglang_root]"""
import ast
import importlib
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang/python/sglang"
import aiter  # noqa: E402
print("aiter", os.path.dirname(aiter.__file__), getattr(aiter, "__version__", "?"))
try:
    import flydsl
    print("flydsl", getattr(flydsl, "__version__", "?"), os.path.dirname(flydsl.__file__))
except Exception as e:  # noqa: BLE001
    print("flydsl import failed", e)
need = {}
for dp, _, fs in os.walk(root):
    for f in fs:
        if not f.endswith(".py"):
            continue
        p = os.path.join(dp, f)
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except Exception:  # noqa: BLE001
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 and n.module.split(".")[0] == "aiter":
                for a in n.names:
                    need.setdefault((n.module, a.name), set()).add(os.path.relpath(p, root))
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[0] == "aiter":
                        need.setdefault((a.name, None), set()).add(os.path.relpath(p, root))
bad = 0
mods = {}
for (m, name), where in sorted(need.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
    if m not in mods:
        try:
            mods[m] = importlib.import_module(m)
        except Exception as e:  # noqa: BLE001
            mods[m] = e
    mod = mods[m]
    if isinstance(mod, Exception):
        msg = f"MODULE {m}: {type(mod).__name__}: {str(mod)[:160]}"
    elif name is not None and name != "*" and not hasattr(mod, name):
        try:
            importlib.import_module(f"{m}.{name}")
            continue
        except Exception:  # noqa: BLE001
            msg = f"NAME {m}.{name} missing"
    else:
        continue
    bad += 1
    print(f"BROKEN {msg}  <- {', '.join(sorted(where)[:4])}{' ...' if len(where) > 4 else ''}")
print(f"checked {len(need)} imports, broken {bad}")
