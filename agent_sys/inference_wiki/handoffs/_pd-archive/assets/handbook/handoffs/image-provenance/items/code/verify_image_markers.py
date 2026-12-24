#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""GPU-free patch-marker verifier for an engine image (run INSIDE the image, CPU-only container).

Adapted (desensitized, generalized) from the v0.5.21 kit's image verify script, section 3
"patch markers: source + fresh bytecode + image __pycache__ freshness".

Why: a source grep can pass while a stale __pycache__/*.pyc is what Python actually loads
(pyc validity is keyed on source mtime + size), and importing the model module on ROCm SGLang
needs a GPU (torch.cuda.get_device_properties(0) at import time), so it cannot run in
`docker build`. This script compiles each patched installed file to FRESH bytecode outside the
tree, looks for the marker in the compiled code (optionally inside a named function/class
scope), and checks that any pyc the image carries for that file is fresh (or absent).

checks.json format: {"<path relative to --root>": [["src", "needle"], ["pyc", "needle"],
                                                   ["scope", "needle", "code_object_name"]]}
  src   = substring of the source text
  pyc   = string constant / name present in the compiled module (and in the source)
  scope = every code object named code_object_name contains needle in names/consts
Exit 0 when every check passes, 1 otherwise.

marshal is used only on bytecode this script just compiled from the image's source and on the
image's own __pycache__ entries for the same file (the files being audited); run it only inside
the image under audit.
"""

import argparse
import json
import marshal
import os
import py_compile
import struct
import sys
import tempfile
import types


def walk(co):
    yield co
    for c in co.co_consts:
        if isinstance(c, types.CodeType):
            yield from walk(c)


def strs(co):
    out = set(co.co_names) | set(co.co_varnames)
    out |= {c for c in co.co_consts if isinstance(c, str)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="installed package dir, e.g. <site>/sglang/srt")
    ap.add_argument("--checks", required=True, help="checks.json")
    a = ap.parse_args()
    checks = json.load(open(a.checks))
    bad = 0
    tmp = tempfile.mkdtemp()
    for rel, items in checks.items():
        p = os.path.join(a.root, rel)
        src = open(p).read()
        cfile = py_compile.compile(
            p, cfile=os.path.join(tmp, rel.replace("/", "_") + "c"), doraise=True
        )
        code = marshal.loads(open(cfile, "rb").read()[16:])
        allstr = set().union(*(strs(c) for c in walk(code)))
        for chk in items:
            kind, needle = chk[0], chk[1]
            if kind == "src":
                ok = needle in src
            elif kind == "pyc":
                ok = needle in src and any(needle in s for s in allstr)
            else:
                scopes = [c for c in walk(code) if c.co_name == chk[2]]
                ok = bool(scopes) and all(needle in strs(c) for c in scopes)
            where = f" in {chk[2]}" if kind == "scope" else ""
            print(f"  {'OK  ' if ok else 'FAIL'} {rel} :: {kind} {needle!r}{where}")
            bad |= not ok
        # The image's own bytecode cache: a pyc whose header matches the source mtime/size is executed
        # instead of the source, so it must be fresh (same code) or absent.
        d, b = os.path.split(p)
        pc = os.path.join(d, "__pycache__")
        st = os.stat(p)
        for f in sorted(os.listdir(pc)) if os.path.isdir(pc) else []:
            if not f.startswith(b[:-3] + "."):
                continue
            raw = open(os.path.join(pc, f), "rb").read()
            flags, mt, sz = struct.unpack("<III", raw[4:16])
            fresh = (
                flags == 0 and mt == int(st.st_mtime) & 0xFFFFFFFF and sz == st.st_size & 0xFFFFFFFF
            )
            if fresh:
                fresh = marshal.loads(raw[16:]) == code
            print(
                f"  {'OK  ' if fresh else 'FAIL'} {rel} :: image __pycache__/{f} {'matches source' if fresh else 'STALE'}"
            )
            bad |= not fresh
    print(f"== RESULT fail={int(bool(bad))}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
