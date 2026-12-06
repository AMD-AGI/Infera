"""check_refs.py <kit root>: cold-read helper. For README/REPRODUCE/notes/environment/LARGE_FILES/INTEGRATION/E2E/STATUS .md
files of the kit, list backticked relative paths that resolve neither from the md's dir, nor its part dir, nor the kit root.
Globs (*, <..>, {..}) are expanded loosely. Prints candidates only; a human judges each. stdlib only, read-only."""
import os, re, sys, glob
root = os.path.abspath(sys.argv[1])
names = ("README.md", "REPRODUCE.md", "notes.md", "environment.md", "LARGE_FILES.md", "INTEGRATION.md", "E2E.md", "STATUS.md", "KERNELS.md", "secrets.md")
tok = re.compile(r"`([^`\s]+)`")
def exists(base, p):
    p = re.sub(r"<[^>]*>", "*", p); p = p.rstrip(".,;:)")
    p = re.sub(r"\{([^}]*)\}", lambda m: m.group(1).split(",")[0], p)
    p = p.split(":")[0] if re.search(r":\d", p) else p
    return bool(glob.glob(os.path.join(base, p)) or glob.glob(os.path.join(base, p) + "*"))
for dp, dns, fns in os.walk(root):
    if "flydsl042" in dp or "/_it/" in dp + "/" or "nfs_overlays" in dp or "local_sources" in dp:
        continue
    for fn in fns:
        if fn not in names: continue
        f = os.path.join(dp, fn); rel = os.path.relpath(f, root)
        m = re.match(r"(parts/[^/]+)", rel); part = os.path.join(root, m.group(1)) if m else root
        for i, line in enumerate(open(f, errors="replace"), 1):
            for t in tok.findall(line):
                if "/" not in t or t.startswith(("/", "$", "~", "http", "-", "crusoe:", "openai:", "lmsysorg", "refs/")) or "=" in t:
                    continue
                if re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", t) and not os.path.splitext(t)[1] and t.count("/") == 1 and not t.endswith("/"):
                    pass
                bases = [dp, part, root, os.path.join(part, "results"), os.path.join(part, "scripts")]
                if not any(exists(b, t) for b in bases):
                    print(f"{rel}:{i}: {t}")
