"""Static import check of the overlay checkouts (root/src/<run>/{sglang,aiter}/...) against a target source tree read
from git (sglang) : every `from sglang.X import a, b` / `import sglang.X` in a checkout file must resolve in the target
(module file exists, names are top-level defs/assigns/imports there), unless the module itself is a checkout file.
usage: python3 check_imports.py <root/src> <sglang git dir> <sglang commit> [aiter git dir] [aiter commit] (read-only)"""
import ast, os, subprocess, sys
root, sgit, scommit = sys.argv[1:4]
agit, acommit = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else (None, None)
_cache = {}
def show(pkg, mod):
    if pkg == "sglang":
        git, c, base = sgit, scommit, "python/"
    else:
        if not agit: return None
        git, c, base = agit, acommit, ""
    rel = mod.replace(".", "/")
    for p in (base + rel + ".py", base + rel + "/__init__.py"):
        k = (git, c, p)
        if k not in _cache:
            r = subprocess.run(["git", "-C", git, "show", f"{c}:{p}"], capture_output=True, text=True)
            _cache[k] = r.stdout if r.returncode == 0 else None
        if _cache[k] is not None:
            return _cache[k]
    return None
def top_names(src):
    t = ast.parse(src); out = set()
    for n in t.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): out.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for tg in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                for x in ast.walk(tg):
                    if isinstance(x, ast.Name): out.add(x.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names: out.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, (ast.If, ast.Try)):
            for x in ast.walk(n):
                if isinstance(x, (ast.FunctionDef, ast.ClassDef)): out.add(x.name)
                elif isinstance(x, ast.Assign):
                    for tg in x.targets:
                        if isinstance(tg, ast.Name): out.add(tg.id)
                elif isinstance(x, (ast.Import, ast.ImportFrom)):
                    for a in x.names: out.add((a.asname or a.name).split(".")[0])
    return out
bad = 0
for run in sorted(os.listdir(root)):
    rd = os.path.join(root, run)
    ck = set()
    for dp, _, fs in os.walk(rd):
        for f in fs:
            if f.endswith(".py"):
                rel = os.path.relpath(os.path.join(dp, f), rd)[:-3].replace("/", ".")
                ck.add(rel[:-9] if rel.endswith(".__init__") else rel)
    for dp, _, fs in os.walk(rd):
        for f in fs:
            if not f.endswith(".py"): continue
            p = os.path.join(dp, f); rel = os.path.relpath(p, rd)
            try: t = ast.parse(open(p).read())
            except SyntaxError as e: print("SYNTAX", run, rel, e); continue
            for n in ast.walk(t):
                mods = []
                if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                    mods = [(n.module, [a.name for a in n.names])]
                elif isinstance(n, ast.ImportFrom) and n.level > 0:   # relative: resolve against this file's package
                    pkg_parts = rel[:-3].split("/")[:-1]
                    if f == "__init__.py": pkg_parts = rel[:-3].split("/")[:-1]
                    base = pkg_parts[:len(pkg_parts) - (n.level - 1)] if n.level > 1 else pkg_parts
                    full = ".".join(base + ([n.module] if n.module else []))
                    mods = [(full, [a.name for a in n.names])]
                elif isinstance(n, ast.Import):
                    mods = [(a.name, []) for a in n.names]
                for m, names in mods:
                    pkg = m.split(".")[0]
                    if pkg not in ("sglang", "aiter") or m in ck: continue
                    if pkg == "aiter" and not agit: continue
                    if pkg == "sglang" and sgit == "none": continue
                    src = show(pkg, m)
                    if src is None:
                        # maybe `from pkg.a import submodule`
                        print(f"MISSING-MODULE {run} {rel}:{n.lineno} {m}"); bad += 1; continue
                    tn = top_names(src)
                    for nm in names:
                        if nm == "*" or nm in tn or show(pkg, m + "." + nm) is not None or (m + "." + nm) in ck: continue
                        print(f"MISSING-NAME {run} {rel}:{n.lineno} {m}.{nm}"); bad += 1
print("bad", bad)
