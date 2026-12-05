"""Port the round-3 indexer checkout (7a52496) to the AKLR v0.5.23 image (forge2 12-05): rewires its JIT top-k builds
to the private 1.0 stack (_kfov_kf10 / kf10_topk in the overlay dir). Every edit is an exact-text replacement with an
expected count; any mismatch aborts. usage: port_idx_checkout.py <checkout dir to edit in place (a NEW copy)>"""
import sys, os
ck = sys.argv[1]
CB = os.path.join(ck, "sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py")
ID = os.path.join(ck, "indexer_decode.py")
def edit(p, pairs):
    s = open(p).read()
    for o, n, c in pairs:
        k = s.count(o)
        if k != c: raise SystemExit(f"{p}: {o[:70]!r} found {k}x, expected {c}")
        s = s.replace(o, n)
    open(p, "w").write(s)
JITROOT_ID = ('    jit = pathlib.Path(sys.modules["sglang.kernels.jit.utils"].__file__).resolve().parent\n'
              '    if not (jit / "csrc").is_dir():\n        jit = jit.parent\n')
common = [
    ("    from sglang.kernels.arch import current_arch\n", "    from _kfov_kf10 import current_arch\n    import _kfov_kf10\n", None),
    ('(jit / "include" / "sgl_kernel" / "deepseek_v4" / "topk_impl.cuh")', '(jit / "include_orig" / "sgl_kernel" / "deepseek_v4" / "topk_impl.cuh")', None),
    ("    digest = hashlib.sha1(text.encode()).hexdigest()[:16]\n",
     "    text = _kfov_kf10.rename(text)   # ab_overlay6 0.5.23 port: private 1.0 headers only\n    digest = hashlib.sha1(text.encode()).hexdigest()[:16]\n", None),
    ("        cuda_files=[str(out)],\n", "        cuda_files=[str(out)],\n        extra_include_paths=_kfov_kf10.INCLUDES,\n", None),
]
def with_counts(pairs, n):
    return [(o, nn, n if c is None else c) for o, nn, c in pairs]
edit(ID, with_counts(common, 2) + [(JITROOT_ID, "    jit = _kfov_kf10.VENDOR\n", 2)])
cb_common = [(o, nn, 2 if "topk_impl.cuh" in o else None) for o, nn, _ in common]
edit(CB, with_counts(cb_common, 3) + [
    ("from sglang.kernels.ops.attention.dsv4 import plan_topk_v2, topk_transform_paged_v2\n",
     "from kf10_topk import plan_topk_v2, topk_transform_paged_v2   # ab_overlay6 0.5.23 port: private 1.0 top-k stack\n", 1),
    ('    src_path = pathlib.Path(_topk_mod.__file__).resolve().parents[3] / "jit" / "csrc" / "deepseek_v4" / "topk_v2.cuh"\n',
     '    src_path = _kfov_kf10.VENDOR / "csrc" / "deepseek_v4" / "topk_v2.cuh"\n', 1),
    ('    jit = pathlib.Path(_topk_mod.__file__).resolve().parents[3] / "jit"\n', "    jit = _kfov_kf10.VENDOR\n", 2),
])
print("ported", ck)

# --- part 2 (12-05): the checkout's pa_mqa_logits_fp4.py (aiter 581579ab base) imports _validate_packed_scale_config and
# default_varctx_parallel_unit_num from .pa_mqa_logits_fp4_common, which aiter 285579b6 lacks. 581579ab's common module is
# vendored under a PRIVATE name (..._common_kf) so the image's own users of the 285579b6 common keep theirs.
import hashlib, json, shutil
MQ = os.path.join(ck, "aiter/ops/flydsl/kernels/mqa_logits")
COMMON_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pa_mqa_logits_fp4_common.581579ab.py")
dst = os.path.join(MQ, "pa_mqa_logits_fp4_common_kf.py")
if os.path.exists(dst): raise SystemExit(f"{dst} exists")
shutil.copyfile(COMMON_SRC, dst)
edit(os.path.join(MQ, "pa_mqa_logits_fp4.py"), [("from .pa_mqa_logits_fp4_common import (", "from .pa_mqa_logits_fp4_common_kf import (", 1)])
edit(os.path.join(MQ, "pa_mqa_logits_fp4_rowgroup.py"), [("from .pa_mqa_logits_fp4_common import _load_vec4_i32", "from .pa_mqa_logits_fp4_common_kf import _load_vec4_i32", 1)])
edit(ID, [('_install_checkout_modules((\n    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4",\n',
           '_install_checkout_modules((\n    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_common_kf",   # 0.5.23 port\n    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4",\n', 1)])
es = os.path.join(ck, "EDITABLE_SOURCES.json"); d = json.load(open(es))
d["sources"].insert(0, {"owner": "aiter", "rel": "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_common_kf.py",
                        "sha256": hashlib.sha256(open(dst, "rb").read()).hexdigest(), "note": "0.5.23 port: aiter 581579ab common, private name"})
json.dump(d, open(es, "w"), indent=1)
print("part 2 done")
