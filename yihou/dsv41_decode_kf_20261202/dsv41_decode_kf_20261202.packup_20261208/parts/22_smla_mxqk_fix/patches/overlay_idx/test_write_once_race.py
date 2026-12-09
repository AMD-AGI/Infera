"""4-process concurrency test of the generated-JIT-source write (topk2tab race, alk13 12-08). CPU only, stdlib only.

Each round, 4 processes (as the 4 DP ranks of D sharing /tmp) wait on a barrier and then publish the same text at the
same digest path in a fresh dir.
  old: the pre-fix block copied verbatim (fixed temp name `.<digest>.tmp`, exists() check, Path.replace); expected to
       hit FileNotFoundError in some round (the control: shows the harness reproduces the alk13 failure).
  new: _kfov_kf10.write_once loaded from the overlay under test; expected: no exception in any round, target bytes equal
       the text, no temp files left behind.
Also checks statically that the 6 write sites in the overlay call write_once and the old block is gone, and that the
edited files compile.
usage: python3 test_write_once_race.py <overlay ab_overlay6 dir> <scratch dir (a yihou dir)> [rounds]"""
import hashlib
import importlib.util
import multiprocessing as mp
import pathlib
import py_compile
import sys
import traceback

AB = pathlib.Path(sys.argv[1]).resolve()
SCRATCH = pathlib.Path(sys.argv[2]).resolve()
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 200
NPROC = 4
SITES = {"_kfov_kf10.py": 1,
         "root/src/dsv41_indexer_decode/sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py": 3,
         "root/src/dsv41_indexer_decode/indexer_decode.py": 2}


def load_helper():
    spec = importlib.util.spec_from_file_location("_kfov_kf10_under_test", AB / "_kfov_kf10.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.write_once


def old_write(out, text, digest):
    if not out.exists():
        tmp = out.with_suffix(f".{digest}.tmp")
        tmp.write_text(text)
        tmp.replace(out)


def worker(mode, rank, barrier, q):
    write_once = load_helper() if mode == "new" else None
    errors = []
    for r in range(ROUNDS):
        text = f"// round {r}\n" + "x" * (64 * 1024 + 13 * r)   # 64 KiB+: the write is not instantaneous
        digest = hashlib.sha1(text.encode()).hexdigest()[:16]
        out = SCRATCH / mode / f"r{r:04d}" / f"topk2tab_{digest}.cuh"
        out.parent.mkdir(parents=True, exist_ok=True)
        barrier.wait()
        try:
            if mode == "new":
                write_once(out, text)
            else:
                old_write(out, text, digest)
        except Exception as e:  # noqa: BLE001
            errors.append((r, f"{type(e).__name__}: {e}"))
        barrier.wait()
        if rank == 0 and mode == "new":
            got = out.read_bytes() if out.exists() else None
            left = sorted(p.name for p in out.parent.iterdir() if p.name != out.name)
            if got != text.encode() or left:
                errors.append((r, f"content ok={got == text.encode()} leftovers={left}"))
    q.put((rank, errors))


def run(mode):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(NPROC)
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(mode, i, barrier, q)) for i in range(NPROC)]
    for p in ps:
        p.start()
    res = [q.get() for _ in ps]
    for p in ps:
        p.join()
    errs = [(rank, r, e) for rank, el in res for r, e in el]
    codes = [p.exitcode for p in ps]
    return errs, codes


def static_checks():
    ok = True
    old = 'tmp = out.with_suffix(f".{digest}.tmp")'
    for rel, n in SITES.items():
        s = (AB / rel).read_text()
        calls = s.count("write_once(out, text)   # race-safe")
        if calls != n or old in s:
            print(f"STATIC FAIL {rel}: write_once calls {calls} (want {n}), old block present {old in s}")
            ok = False
        py_compile.compile(str(AB / rel), cfile=str(SCRATCH / "pyc" / (rel.replace("/", "_") + "c")), doraise=True)
    print(f"static: {'OK' if ok else 'FAIL'} (6 sites call write_once, old block gone, files compile)")
    return ok


if __name__ == "__main__":
    if "yihou" not in str(SCRATCH):
        raise SystemExit("scratch dir must be a yihou dir")
    SCRATCH.mkdir(parents=True, exist_ok=False)   # fresh dir per run, never reused
    ok = static_checks()
    old_errs, old_codes = run("old")
    print(f"old (control): {len(old_errs)} failures in {ROUNDS} rounds x {NPROC} procs, exit codes {old_codes}; "
          f"first: {old_errs[:2]}")
    new_errs, new_codes = run("new")
    print(f"new (write_once): {len(new_errs)} failures in {ROUNDS} rounds x {NPROC} procs, exit codes {new_codes}; "
          f"first: {new_errs[:3]}")
    passed = ok and not new_errs and new_codes == [0] * NPROC and len(old_errs) > 0
    print("PASS" if passed else "FAIL", "(control must reproduce the race; write_once must not fail)")
    sys.exit(0 if passed else 1)
