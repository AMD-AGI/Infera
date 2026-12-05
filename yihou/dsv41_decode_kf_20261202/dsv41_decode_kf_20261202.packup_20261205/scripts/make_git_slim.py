"""make_git_slim.py <kit root>: write GIT_SLIM_FILES.txt (and print stats) for packup_20261205.

Rule = packup_20261204/GIT_SLIM.md (also used by 04b), plus two exclusions asked for in this packup's brief:
  include: every file outside parts/*/results/ that is < 1 MiB and not .tgz;
           files under parts/*/results/ that are < 200 KiB with extension .md/.csv/.json/.txt;
  minus:   per-rank duplicates *_rank_{1,2,3}*.json / .jsonl (rank 0 kept);
  minus:   binaries (any NUL byte in the first 8 KiB) and anything > 4 MB;
  minus:   the accidental duplicate parts/12_*/integration/nfs_overlays/overlay6_0523_idxoff/flydsl042/ (part 12 LARGE_FILES).
stdlib only. Read-only except GIT_SLIM_FILES.txt."""
import os, re, sys
root = os.path.abspath(sys.argv[1])
MiB = 1 << 20
rank_dup = re.compile(r"_rank_[123].*\.jsonl?$")
inc, ex = [], {"binary": [], "big_nonresults": [], "results_rule": [], "rank_dup": [], "tgz": [], "accidental_flydsl042": []}
for dp, dns, fns in os.walk(root):
    dns.sort()
    for fn in sorted(fns):
        p = os.path.join(dp, fn); rel = os.path.relpath(p, root)
        if os.path.islink(p) or not os.path.isfile(p):
            continue
        sz = os.path.getsize(p)
        if re.match(r"parts/12_[^/]+/integration/nfs_overlays/overlay6_0523_idxoff/flydsl042/", rel):
            ex["accidental_flydsl042"].append((rel, sz)); continue
        in_res = re.match(r"parts/[^/]+/results/", rel) is not None
        if rank_dup.search(fn):
            ex["rank_dup"].append((rel, sz)); continue
        if in_res:
            if not (sz < 200 * 1024 and fn.lower().endswith((".md", ".csv", ".json", ".txt"))):
                ex["results_rule"].append((rel, sz)); continue
        else:
            if fn.endswith(".tgz"):
                ex["tgz"].append((rel, sz)); continue
            if sz >= MiB:
                ex["big_nonresults"].append((rel, sz)); continue
        with open(p, "rb") as f:
            if b"\0" in f.read(8192):
                ex["binary"].append((rel, sz)); continue
        if sz > 4_000_000:
            ex["big_nonresults"].append((rel, sz)); continue
        inc.append((rel, sz))
with open(os.path.join(root, "GIT_SLIM_FILES.txt"), "w") as f:
    for rel, _ in inc:
        f.write(rel + "\n")
tot = sum(s for _, s in inc)
print(f"slim files {len(inc)} bytes {tot} ({tot/MiB:.2f} MiB)")
for k, v in ex.items():
    print(f"excluded {k}: {len(v)} files, {sum(s for _, s in v)/MiB:.2f} MiB")
for rel, s in sorted(ex["big_nonresults"], key=lambda x: -x[1])[:40]:
    print(f"  big_nonresults {s} {rel}")
