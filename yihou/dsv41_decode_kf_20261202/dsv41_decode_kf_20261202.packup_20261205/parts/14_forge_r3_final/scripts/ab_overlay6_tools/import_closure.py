"""Static module-level import closure over the image aiter / sglang sources (overlay5 entry-order check).
Collects import statements executed at module exec time (anything not inside a def / lambda), including package
__init__ chains and relative imports, and reports, for each op's entry, which OTHER ops' editable modules its import
closure reaches. Approximate: dynamic imports (importlib.import_module with a computed name), imports inside functions
called at module level, and conditional imports taken on the node are not modelled (conditional ones are included).
usage: python3 import_closure.py <aiter_src_root> <sglang_python_root> [entry dir ...]"""
import ast
import json
import os
import sys

EDITABLE = {
    "smla": ["aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla", "aiter.ops.triton.attention.pa_decode_sparse",
             "sglang.kernels.ops.attention.sparse_decode_reduce_hip"],
    "gemm": ["aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8", "aiter.ops.triton.gemm.basic.gemm_afp8wfp8"],
    "moe": ["aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage_common", "aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage",
            "aiter.ops.flydsl.kernels.mxfp4_gemm2", "aiter.fused_moe"],
    "idx": ["aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4",
            "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup",
            "sglang.kernels.ops.attention.dsv4.fp4_indexer_hip", "sglang.kernels.ops.attention.dsv4.candidate_blocks_hip"],
    "mhc": ["sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95", "sglang.kernels.ops.layernorm.mhc_boundary_hip"],
}


class Src:
    def __init__(self, roots):
        self.roots = roots

    def path(self, mod):
        top = mod.split(".")[0]
        root = self.roots.get(top)
        if root is None:
            return None
        base = os.path.join(root, *mod.split("."))
        if os.path.isfile(base + ".py"):
            return base + ".py"
        if os.path.isfile(os.path.join(base, "__init__.py")):
            return os.path.join(base, "__init__.py")
        return None

    def is_pkg(self, mod):
        p = self.path(mod)
        return p is not None and p.endswith("__init__.py")


def module_level_imports(src, mod, path):
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    pkg = mod if path.endswith("__init__.py") else mod.rpartition(".")[0]
    out = []

    def visit(node):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(ch, ast.Import):
                out.extend(a.name for a in ch.names)
            elif isinstance(ch, ast.ImportFrom):
                if ch.level:
                    parts = pkg.split(".")
                    base = ".".join(parts[:len(parts) - ch.level + 1]) if ch.level > 1 else pkg
                    tgt = base + ("." + ch.module if ch.module else "")
                else:
                    tgt = ch.module
                out.append(tgt)
                for a in ch.names:   # from pkg import submodule
                    if src.path(tgt + "." + a.name) is not None:
                        out.append(tgt + "." + a.name)
            visit(ch)
    visit(tree)
    return out


def closure(src, starts):
    seen, parent = set(), {}
    stack = list(starts)
    while stack:
        m = stack.pop()
        chain = m.split(".")
        names = [".".join(chain[:i]) for i in range(1, len(chain) + 1)]   # package __init__ chain
        for n in names:
            if n in seen:
                continue
            p = src.path(n)
            if p is None:
                continue
            seen.add(n)
            for t in module_level_imports(src, n, p):
                if t not in seen:
                    parent.setdefault(t, n)
                    stack.append(t)
    return seen, parent


def why(parent, m):
    path = [m]
    while path[-1] in parent and len(path) < 40:
        path.append(parent[path[-1]])
    return " <- ".join(path)


def main():
    aiter_root, sgl_root = sys.argv[1], sys.argv[2]
    src = Src({"aiter": aiter_root, "sglang": sgl_root})
    res = {}
    for op, mods in EDITABLE.items():
        # entry exec imports: its own editable modules (+ for moe the top-level aiter)
        starts = list(mods) + (["aiter"] if op == "moe" else []) + (["torch"])
        seen, parent = closure(src, starts)
        hits = {}
        for other, omods in EDITABLE.items():
            if other == op:
                continue
            h = [m for m in omods if m in seen]
            if h:
                hits[other] = {m: why(parent, m) for m in h}
        res[op] = hits
    # what the top-level `sglang` package pulls in (overlay activates right after it executes)
    seen, parent = closure(src, ["sglang"])
    res["_sglang_pkg"] = {op: [m for m in mods if m in seen] for op, mods in EDITABLE.items()}
    seen, parent = closure(src, ["aiter"])
    res["_aiter_pkg"] = {op: {m: why(parent, m) for m in mods if m in seen} for op, mods in EDITABLE.items()}
    json.dump(res, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
