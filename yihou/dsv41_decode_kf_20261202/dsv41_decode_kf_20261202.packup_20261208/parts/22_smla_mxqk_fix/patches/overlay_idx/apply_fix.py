"""topk2tab race fix (forge2 12-08) for overlay6_0523_idx2: every generated-JIT-source write goes through
_kfov_kf10.write_once (private temp per pid + random, os.replace, an existing target with the same bytes = success).
Exact-text edits with counts checked. usage: python3 apply_fix.py <overlay ab_overlay6 dir>"""
import pathlib
import sys

ab = pathlib.Path(sys.argv[1])
OLD = ("    if not out.exists():\n"
       "        tmp = out.with_suffix(f\".{digest}.tmp\")\n"
       "        tmp.write_text(text)\n"
       "        tmp.replace(out)\n")
NEW = "    _kfov_kf10.write_once(out, text)   # race-safe when the DP ranks share /tmp (alk13)\n"
NEW_SELF = "    write_once(out, text)   # race-safe when the DP ranks share /tmp (alk13)\n"
sites = {
    ab / "_kfov_kf10.py": (1, NEW_SELF),
    ab / "root/src/dsv41_indexer_decode/sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py": (3, NEW),
    ab / "root/src/dsv41_indexer_decode/indexer_decode.py": (2, NEW),
}
HELPER = '''

def write_once(out, text):
    """Publish a generated source at its digest-named path `out` when several processes (the D engine's DP ranks) share
    the directory (alk13 12-08: a shared fixed temp name let one rank's rename take another rank's temp ->
    FileNotFoundError). An existing target holding exactly these bytes is success; otherwise write a private temp
    (pid + random, same dir) and os.replace it over the target. Same-digest writers carry the same bytes, so the last
    replace wins with identical content and a reader never sees a partial file. Returns `out`."""
    out = pathlib.Path(out)
    data = text.encode()
    try:
        if out.read_bytes() == data:
            return out
    except FileNotFoundError:
        pass
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.{os.getpid()}.", suffix=".tmp", dir=out.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, out)
    except BaseException:
        try:
            os.unlink(tmp)   # this process's own mkstemp file only
        except FileNotFoundError:
            pass
        raise
    return out
'''
for path, (count, new) in sites.items():
    s = path.read_text()
    k = s.count(OLD)
    if k != count:
        raise SystemExit(f"{path}: old block found {k}x, expected {count}")
    s = s.replace(OLD, new)
    if path.name == "_kfov_kf10.py":
        anchor = "\n\ndef write_source(text, stem):"
        if s.count(anchor) != 1:
            raise SystemExit("write_source anchor")
        s = s.replace(anchor, HELPER + anchor)
    path.write_text(s)
    print(f"{path.relative_to(ab)}: {count} site(s)")
