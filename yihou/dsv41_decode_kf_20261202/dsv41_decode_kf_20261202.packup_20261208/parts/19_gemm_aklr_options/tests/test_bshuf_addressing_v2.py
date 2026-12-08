"""(v2: all panels and steps vectorized, plus a full-coverage check of the row-major reads)
CPU test of the b_shuffled kernel's weight addressing (forge2 12-08, GEMM -> AKLR option a).

For every (N, K) and every ring / ragged config of the kernel source, every weight panel, every K step and every lane
granule: the byte the b_shuffled kernel reads from shuffle_weight(w, (16, 16)) equals the byte the row-major kernel
reads from w. The b_shuffled offset expression is taken from the kernel source itself (the B_SHUF branch, evaluated on
torch tensors), so the test checks the code that ships, not a copy. shuffle_weight is aiter's own function, exec'd from
the image sources (aiter 285579b6 = the AKLR v0.5.23 image, and forge/img_src), and AKLR core's Preshuffle(tile=(16, 16))
encode is checked against it.
usage: python3 test_bshuf_addressing_v2.py <kernel_bshuf.py> [aiter shuffle.py ...]   (needs torch; CPU only)"""
import ast
import re
import subprocess
import sys

import torch
import torch.nn.functional as F

kernel_path, shuffle_srcs = sys.argv[1], sys.argv[2:]
ksrc = open(kernel_path).read()

# the B_SHUF offset expression and step advance from the source (both kernels must carry the same text)
m = re.findall(r"if B_SHUF:\n(?: *#[^\n]*\n)* *b_off = \(([^#]*?)\)\n *KB: gl\.constexpr = ([^\n]*?)  #", ksrc)
assert len(m) == 2 and m[0] == m[1], f"expected the same B_SHUF branch in both kernels, got {len(m)}"
expr_text = " ".join(m[0][0].split())
kb_text = m[0][1]
print("b_off (B_SHUF) =", expr_text, "| KB =", kb_text)

# the configs from the source: exec the module-level tables only (no gluon import needed)
tree = ast.parse(ksrc)
tables = {}
body = [n for n in tree.body if isinstance(n, (ast.Assign, ast.FunctionDef)) and (
    (isinstance(n, ast.FunctionDef) and n.name == "_rows") or
    (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("_RING", "_RAGGED", "_B_SHUF")
                                        for t in n.targets)))]
exec(compile(ast.Module(body=body, type_ignores=[]), kernel_path, "exec"), tables)
assert tables["_B_SHUF"] is True


def load_shuffle(path_or_ref):
    """aiter's shuffle_weight function, exec'd from a source file or 'git:<repo>:<rev>:<path>'."""
    if path_or_ref.startswith("git:"):
        _, repo, rev, path = path_or_ref.split(":", 3)
        text = subprocess.run(["git", "-c", "gc.auto=0", "-C", repo, "show", f"{rev}:{path}"], check=True,
                              capture_output=True, text=True).stdout
    else:
        text = open(path_or_ref).read()
    fn = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "shuffle_weight")
    ns = {"torch": torch, "F": F}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path_or_ref, "exec"), ns)
    return ns["shuffle_weight"]


# eval below: the expression text comes from our own kernel source under test (trusted, local), on purpose
def plain_and_shuf_offsets(n_rows, k, bn, bk, swz, pid_n=None, step=None):
    """Offsets of every weight row (all panels at once: lane row = n % BN) x every K step x every column of a step.
    Shapes [n_rows, k // bk, bk]; pid_n / step select one panel / step (as the per-panel form did)."""
    nrow = torch.arange(n_rows) if pid_n is None else pid_n * bn + torch.arange(bn)
    lr_b = nrow % bn
    cols = torch.arange(bk)
    b_col = cols[None, :] ^ ((lr_b[:, None] % 8) * 16) if swz else cols[None, :] + 0 * lr_b[:, None]
    steps = torch.arange(k // bk) if step is None else torch.tensor([step])
    plain = (nrow[:, None] * k + b_col)[:, None, :] + steps[None, :, None] * bk
    shuf = (eval(expr_text, {"nrow": nrow, "b_col": b_col, "K": k})[:, None, :]
            + steps[None, :, None] * eval(kb_text, {"BK": bk}))
    return plain, shuf


fails = 0
checked = 0
shuffles = [(s, load_shuffle(s)) for s in shuffle_srcs]
for (n, k) in sorted(set(tables["_RING"]) | set(tables["_RAGGED"])):
    w = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    flat = w.reshape(-1)
    encs = []
    for name, sw in shuffles:
        encs.append((name, sw(w.clone(), (16, 16)).reshape(-1)))
    try:  # AKLR core's encoding of the b_shuffled variant
        from aklr.core.contract.semantics._layouts import Preshuffle
        encs.append(("aklr Preshuffle(16,16)", Preshuffle(tile=(16, 16)).encode(w.clone()).reshape(-1)))
    except ImportError as e:
        print("aklr not importable, Preshuffle check skipped:", e)
    for i in range(1, len(encs)):
        if not torch.equal(encs[0][1], encs[i][1]):
            print(f"FAIL ({n},{k}): {encs[0][0]} != {encs[i][0]}")
            fails += 1
    cfgs = set()
    for c in tables["_RING"].get((n, k), {}).values():
        cfgs.add((c[1], c[2], bool(c[7])))            # BN, BK, SWZ
    for c in tables["_RAGGED"].get((n, k), {}).values():
        cfgs.add((c[2], c[3], True))                  # BN, BK; ragged always XOR-swizzles
    for bn, bk, swz in sorted(cfgs):
        plain, shuf = plain_and_shuf_offsets(n, k, bn, bk, swz)
        assert int(plain.min()) == 0 and int(plain.max()) == n * k - 1 and torch.unique(plain).numel() == n * k
        for name, enc in encs:
            bad = enc[shuf] != flat[plain]
            if bool(bad.any()):
                print(f"FAIL ({n},{k}) BN {bn} BK {bk} SWZ {swz}: {int(bad.sum())} bytes vs {name}")
                fails += 1
        checked += plain.numel()
        del plain, shuf
        # granule contiguity (the [1, 16] copy layout's max_contiguous / multiple_of hints)
        plain, shuf = plain_and_shuf_offsets(n, k, bn, bk, swz, 0, 0)
        g = shuf.reshape(bn, bk // 16, 16)
        assert bool(((g[..., 1:] - g[..., :-1]) == 1).all()) and bool((g[..., 0] % 16 == 0).all()), "granule"
    print(f"({n},{k}): configs {sorted(cfgs)} ok so far" if not fails else f"({n},{k}): fails {fails}")
print(f"checked {checked} byte reads against {len(encs)} encodings; failures: {fails}")
sys.exit(1 if fails else 0)
