import sys
p = sys.argv[1]
s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
rep("""  aklr_port    (opt-in, --arms) the AKLR PR #511 schema kernel.py::run (split-1 port of 02f7f9d); rows without a
               config there record an error
""", """  aklr_port    (opt-in, --arms) the AKLR PR #511 schema kernel.py::run (split-1 port of 02f7f9d); rows without a
               config there record an error
  forge_ps     (opt-in, --arms) option a: the b_shuffled variant of the aklr_port kernel (forge_src/aklr_bshuf/kernel.py,
               _B_SHUF = True; only the weight addressing differs) on shuffle_weight(w, (16, 16)), the weight aiter_ps
               reads; same configs as aklr_port, so rows without a config there record an error
""")
rep("candidate is faster. Pairs: forge/aiter_ps, forge/aiter_plain, aiter_plain/aiter_ps (+ aklr_port/aiter_ps).",
    "candidate is faster. Pairs: forge/aiter_ps, forge/aiter_plain, aiter_plain/aiter_ps (+ aklr_port/aiter_ps,\n"
    "    forge_ps/aiter_ps, forge_ps/aklr_port = the cost of reading the shuffled layout).")
rep('PAIRS = (("forge", "aiter_ps"), ("forge", "aiter_plain"), ("aiter_plain", "aiter_ps"), ("aklr_port", "aiter_ps"))',
    'PAIRS = (("forge", "aiter_ps"), ("forge", "aiter_plain"), ("aiter_plain", "aiter_ps"), ("aklr_port", "aiter_ps"),\n'
    '         ("forge_ps", "aiter_ps"), ("forge_ps", "aklr_port"))')
rep("""            self.port = load_module("_gemmps_aklr_port", p)
""", """            self.port = load_module("_gemmps_aklr_port", p)
        # 4. option a: the b_shuffled kernel (opt-in)
        self.ps = None
        if "forge_ps" in arms:
            self.ps = load_module("_gemmps_forge_ps", kit / "forge_src" / "aklr_bshuf" / "kernel.py")
            if self.ps._B_SHUF is not True:
                raise RuntimeError("forge_src/aklr_bshuf/kernel.py is not the b_shuffled source")
""")
rep("""                self.port.run(x=x, x_scale=xs, w=w, w_scale=ws, out=out)
                return out
            return f
""", """                self.port.run(x=x, x_scale=xs, w=w, w_scale=ws, out=out)
                return out
            return f
        if arm == "forge_ps":
            out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)

            def g():
                self.ps.run(x=x, x_scale=xs, w=w_shuf, w_scale=ws, out=out)
                return out
            return g
""")
rep("""w_shuf = A.shuffle_weight(inp["w"], (16, 16)) if "aiter_ps" in arms else None""",
    """w_shuf = A.shuffle_weight(inp["w"], (16, 16)) if {"aiter_ps", "forge_ps"} & set(arms) else None""")
open(p, "w").write(s)
print("ok")
