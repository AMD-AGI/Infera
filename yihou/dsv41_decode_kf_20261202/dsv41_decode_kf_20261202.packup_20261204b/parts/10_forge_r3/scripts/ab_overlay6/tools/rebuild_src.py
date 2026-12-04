"""Rebuild the five Forge round-2 HEAD checkouts (the files an overlay entry loads) from the base engine files
(kit/stage/engine_<run>) plus the round-2 format-patch series, with a git blob-chain check:
  - for every file the series touches, the base file's `git hash-object` must equal the pre-image blob of the FIRST
    patch touching it, each later patch's pre-image must equal the previous post-image, and the rebuilt file's blob
    must equal the LAST post-image (abbreviated ids compared as prefixes);
  - untouched base files are copied as is.
Writes <out>/src/<run>/ (+ COMMIT) into a NEW directory (refuses an existing <out>/src/<run>), git apply runs in
<out>/_work/<run> (a scratch git dir). Deletes nothing. Exit 1 on any mismatch.
usage: python3 rebuild_src.py <kit_stage_dir> <patches_dir> <out_dir> [round label, default "round-2"]
ab_overlay6 (round 3): the HEAD of each run is the top of <patches_dir>/<run>/LOG.txt (any round); HEADS below is only
used to name the runs, and as an extra check when REBUILD_EXPECT_ROUND2=1."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HEADS = {"dsv41_mhc_boundary_decode": "9c51a1a", "dsv41_sparse_mla_decode": "7c59eef",
         "dsv41_mxfp8_gemm_decode": "950c607", "dsv41_moe_experts_decode": "97b6aa9",
         "dsv41_indexer_decode": "607d64c"}


def blob(path):
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def chain(patch_files):
    """{file: [(patch, pre, post), ...]} in series order."""
    out = {}
    for p in patch_files:
        cur = None
        for line in open(p, encoding="utf-8", errors="replace"):
            m = re.match(r"^diff --git a/(\S+) b/(\S+)", line)
            if m:
                cur = m.group(2)
                continue
            m = re.match(r"^index ([0-9a-f]+)\.\.([0-9a-f]+)", line)
            if m and cur:
                out.setdefault(cur, []).append((os.path.basename(p), m.group(1), m.group(2)))
                cur = None
    return out


def main():
    stage, pdir, out = sys.argv[1:4]
    label = sys.argv[4] if len(sys.argv) > 4 else "round-2"
    bad = 0
    report = {}
    for run, head0 in HEADS.items():
        base = os.path.join(stage, f"engine_{run}")
        pats = sorted(os.path.join(pdir, run, f) for f in os.listdir(os.path.join(pdir, run)) if f.endswith(".patch"))
        log = open(os.path.join(pdir, run, "LOG.txt")).readline().split()[0]
        head = log[:7]
        if os.environ.get("REBUILD_EXPECT_ROUND2") == "1" and log[:7] != head0:
            print(f"{run}: LOG.txt top {log} != expected HEAD {head}"); bad += 1
        work = os.path.join(out, "_work", run)
        dst = os.path.join(out, "src", run)
        if os.path.exists(dst) or os.path.exists(work):
            print(f"{run}: {dst} or {work} exists; refusing to overwrite"); bad += 1
            continue
        shutil.copytree(base, work)
        ch = chain(pats)
        for f, seq in ch.items():
            fp = os.path.join(work, f)
            if not os.path.isfile(fp):
                print(f"{run}: {f} touched by the series but missing in the base"); bad += 1
                continue
            b0 = blob(fp)
            if not b0.startswith(seq[0][1]):
                print(f"{run}: base {f} blob {b0[:10]} != first pre-image {seq[0][1]} ({seq[0][0]})"); bad += 1
            for (p1, _, post), (p2, pre, _) in zip(seq, seq[1:]):
                if post != pre[:len(post)] and pre != post[:len(pre)]:
                    print(f"{run}: {f} chain break {p1} post {post} vs {p2} pre {pre}"); bad += 1
        subprocess.run(["git", "init", "-q", work], check=True)
        for p in pats:
            r = subprocess.run(["git", "-C", work, "apply", "--whitespace=nowarn", os.path.abspath(p)],
                               capture_output=True, text=True)
            if r.returncode:
                print(f"{run}: git apply {os.path.basename(p)} failed: {r.stderr.strip()[:400]}"); bad += 1
                break
        files = {}
        for f, seq in ch.items():
            b1 = blob(os.path.join(work, f))
            ok = b1.startswith(seq[-1][2])
            files[f] = {"blob": b1[:12], "expect": seq[-1][2], "ok": ok, "patches": len(seq)}
            if not ok:
                print(f"{run}: rebuilt {f} blob {b1[:10]} != last post-image {seq[-1][2]}"); bad += 1
        shutil.copytree(work, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        with open(os.path.join(dst, "COMMIT"), "w") as fh:
            fh.write(f"{head} {run} {label} HEAD, rebuilt by ab_overlay6/tools/rebuild_src.py from {base} + "
                     f"{len(pats)} patches in {os.path.join(pdir, run)}; blob chain "
                     f"{'OK' if all(v['ok'] for v in files.values()) else 'MISMATCH'}\n")
        report[run] = {"head": head, "patches": len(pats), "files": files}
        print(f"{run}: {head} {len(pats)} patches, files {', '.join(f'{k.rsplit(chr(47), 1)[-1]}={v[chr(98)+chr(108)+chr(111)+chr(98)][:7]}{chr(32) if v[chr(111)+chr(107)] else chr(33)}' for k, v in files.items())}")
    with open(os.path.join(out, "rebuild_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print("REBUILD", "OK" if not bad else f"FAILED ({bad})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
