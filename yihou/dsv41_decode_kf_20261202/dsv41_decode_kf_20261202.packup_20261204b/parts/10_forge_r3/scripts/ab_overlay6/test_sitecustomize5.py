"""CPU integration test of ab_overlay5/sitecustomize.py with the REAL _ov_* shims, fake image packages (aiter, sglang,
triton) and fake checkouts whose entries use the REAL Forge entry loader code (_install_checkout_modules, copied
verbatim from root_r2/src/*/<entry>.py). The fake image reproduces the cross-op import edges found by
tools/import_closure.py: sglang.srt.layers.quantization imports mhc_boundary_hip and aiter.fused_moe; the smla and
indexer checkouts import sglang.srt.layers.quantization; the mhc checkout imports aiter.fused_moe.
Scenarios (each in a fresh python subprocess, PYTHONPATH=<ab_overlay5>:<fake image>):
  all      KFOV_OPS=moe,idx,smla,mhc,gemm,topk; `import aiter` BEFORE sglang (topk site patched at activation), then the
           model-side modules; checks order, every site patched, isolation ok, report file, binders, moe dual mode.
  subsets  each op alone and a few pairs.
  A        KFOV_OPS unset: nothing patched, no finder installed.
  bogus    KFOV_OPS=gemm,smal -> activation raises.
  commit   a checkout whose COMMIT names another sha -> raises; KFOV_EXPECT_COMMIT=0 -> loads.
  reorder  _ORDER with smla before mhc -> the mhc entry raises (the edge that fixes the order).
  leak     a gemm checkout whose finder also answers for an smla module -> isolation check raises.
Writes only under ab_overlay5/_it/<new dir>; deletes nothing. Exit 1 on any failure."""
import json
import os
import re
import subprocess
import sys
import textwrap
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "root", "src")
SHA = {"mhc": "9c51a1a", "indexer": "607d64c", "smla": "7c59eef", "gemm": "950c607", "moe": "97b6aa9"}
RUN = {"mhc": ("dsv41_mhc_boundary_decode", "mhc_decode.py"), "indexer": ("dsv41_indexer_decode", "indexer_decode.py"),
       "smla": ("dsv41_sparse_mla_decode", "sparse_mla_decode.py"), "gemm": ("dsv41_mxfp8_gemm_decode", "gemm_decode.py"),
       "moe": ("dsv41_moe_experts_decode", "moe_decode.py")}


def w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(textwrap.dedent(text).lstrip("\n"))


def loader_block(run, entry):
    """The real entry's code from `import importlib` through the _install_checkout_modules((...)) call."""
    src = open(os.path.join(REAL, run, entry)).read()
    m = re.search(r"^import importlib\n.*?^_install_checkout_modules\(\(\n.*?^\)\)\n", src, re.S | re.M)
    assert m, f"no loader block in {run}/{entry}"
    return m.group(0)


GUARD = """
        def _guard(func):
            def wrapper_custom(*a, **k):
                return func(*a, **k)
            return wrapper_custom
"""

IMAGE = {
    "triton/__init__.py": "def cdiv(a, b):\n    return -(-a // b)\ndef next_power_of_2(n):\n    return 1 << (n - 1).bit_length()\n",
    "aiter/__init__.py": """
        import enum
        class ActivationType(enum.Enum):
            Silu = 0
        class QuantType(enum.Enum):
            per_1x32 = 0
        class dtypes:
            fp4x2 = "fp4x2"
            fp8 = "fp8"
        def topk_gating(*a, **k):
            return "image_topk"
        IMAGE_AITER = True
        """,
    "aiter/ops/__init__.py": "",
    "aiter/ops/flydsl/__init__.py": "",
    "aiter/ops/flydsl/moe_common.py": "import enum\nclass GateMode(enum.Enum):\n    INTERLEAVE = 'interleave'\n",
    "aiter/ops/flydsl/kernels/__init__.py": "",
    "aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py": "SIDE = 'image'\n",
    "aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py": "SIDE = 'image'\n",
    "aiter/ops/flydsl/kernels/mxfp4_gemm2.py": "SIDE = 'image'\n",
    "aiter/ops/flydsl/kernels/mqa_logits/__init__.py": "",
    "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py": "SIDE = 'image'\n",
    "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py": "SIDE = 'image'\n",
    "aiter/fused_moe.py": GUARD + """
        SIDE = 'image'
        def fused_moe_(*a, **k):
            return 'image_body'
        fused_moe_ = _guard(fused_moe_)
        def fused_moe(*a, **k):
            return 'image_fused_moe'
        """,
    "aiter/ops/triton/__init__.py": "",
    "aiter/ops/triton/attention/__init__.py": "",
    "aiter/ops/triton/attention/pa_decode_sparse.py": "SIDE = 'image'\ndef pa_decode_sparse(*a, **k):\n    return 'image'\n",
    "aiter/ops/triton/_gluon_kernels/__init__.py": "",
    "aiter/ops/triton/_gluon_kernels/gfx950/__init__.py": "",
    "aiter/ops/triton/_gluon_kernels/gfx950/attention/__init__.py": "",
    "aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py": "SIDE = 'image'\n",
    "aiter/ops/triton/gemm/__init__.py": "",
    "aiter/ops/triton/gemm/basic/__init__.py": "",
    "aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py": "SIDE = 'image'\n",
    "aiter/ops/triton/_triton_kernels/__init__.py": "",
    "aiter/ops/triton/_triton_kernels/gemm/__init__.py": "",
    "aiter/ops/triton/_triton_kernels/gemm/basic/__init__.py": "",
    "aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py": "SIDE = 'image'\n",
    "sglang/__init__.py": "",
    "sglang/kernels/__init__.py": "",
    "sglang/kernels/ops/__init__.py": "",
    "sglang/kernels/ops/layernorm/__init__.py": "",
    "sglang/kernels/ops/layernorm/mhc_boundary_hip.py":
        "SIDE = 'image'\ndef hc_boundary_fused_deferred(*a):\n    return 'image'\n"
        "def rmsnorm_with_sinkhorn(*a, **k):\n    return 'image'\n",
    "sglang/kernels/ops/layernorm/rmsnorm_fake_quant_amd_gfx95.py": "SIDE = 'image'\n",
    "sglang/kernels/ops/attention/__init__.py": "",
    "sglang/kernels/ops/attention/sparse_decode_reduce_hip.py": "SIDE = 'image'\n",
    "sglang/kernels/ops/attention/dsv4/__init__.py": "",
    "sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py":
        "SIDE = 'image'\n_ROWS_PER_REQUEST = 6\ndef aiter_fp4_paged_mqa_logits(*a, **k):\n    return 'image'\n",
    "sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py": "SIDE = 'image'\n_ROWS_PER_REQUEST = 6\n" + "".join(
        f"def {n}(*a, **k):\n    return 'image'\n" for n in ("select_candidate_blocks_hip", "topk_transform_paged_hip",
                                                            "topk_within_candidate_blocks_hip",
                                                            "topk_within_candidate_blocks_page8")),
    "sglang/kernels/ops/gemm/__init__.py": "",
    "sglang/kernels/ops/gemm/mxfp8_aiter_gfx95.py": "def aiter_mxfp8_blockscaled_linear(*a, **k):\n    return 'image'\n",
    "sglang/srt/__init__.py": "",
    "sglang/srt/layers/__init__.py": "",
    # the cross-op edge of the real closure: quantization -> ... -> mhc_boundary_hip, and -> aiter.fused_moe
    "sglang/srt/layers/quantization.py": "import sglang.kernels.ops.layernorm.mhc_boundary_hip\nimport aiter.fused_moe\n",
    "sglang/srt/layers/attention/__init__.py": "",
    "sglang/srt/layers/attention/hip_flash_mla.py": """
        import enum
        class _L:
            def __init__(self, b):
                self.bytes_per_token = b
        class KVLayout:
            V41 = _L(1)
            V41_FP4 = _L(2)
        _AITER_SPARSE_SINGLE_SPLIT_MIN_TOKENS = 1024
        def hip_attn_kv_splits():
            return 0
        def aiter_sparse_decode_fwd(*a, **k):
            return 'image'
        """,
    "sglang/srt/layers/attention/dsv4/__init__.py": "",
    "sglang/srt/layers/attention/dsv4/low_ratio_backend_hip.py": """
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import aiter_fp4_paged_mqa_logits
        from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (select_candidate_blocks_hip,
            topk_transform_paged_hip, topk_within_candidate_blocks_hip, topk_within_candidate_blocks_page8)
        def low_ratio_index_topk_hip_decode(*a, **k):
            return 'image'
        def low_ratio_index_topk_hip_extend(*a, **k):
            return 'image'
        """,
    "sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py": """
        from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (low_ratio_index_topk_hip_decode,
            low_ratio_index_topk_hip_extend)
        """,
    "sglang/srt/models/__init__.py": "",
    "sglang/srt/models/deepseek_common/__init__.py": "",
    "sglang/srt/models/deepseek_common/amd/__init__.py": "",
    "sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py":
        "from sglang.kernels.ops.layernorm.mhc_boundary_hip import hc_boundary_fused_deferred\n",
    "sglang/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py":
        "from sglang.kernels.ops.layernorm.mhc_boundary_hip import rmsnorm_with_sinkhorn\n",
}

CHECKOUT = {
    "mhc": {
        "sglang/kernels/ops/layernorm/rmsnorm_fake_quant_amd_gfx95.py": "SIDE = 'checkout'\n",
        "sglang/kernels/ops/layernorm/mhc_boundary_hip.py": """
            import aiter.fused_moe   # real edge: mhc_boundary_hip -> sglang.srt.utils.device -> ... -> aiter.fused_moe
            SIDE = 'checkout'
            class HcCoefficients:
                pass
            class Mxfp8Activation:
                pass
            def hc_boundary_fused_deferred(*a):
                return 'commit_orig'
            def rmsnorm_with_sinkhorn(*a, **k):
                return 'commit_orig'
            """,
        "_tail": "from sglang.kernels.ops.layernorm import mhc_boundary_hip as _hb\n_NUM_SLICES = 80\n",
    },
    "indexer": {
        "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py": "SIDE = 'checkout'\n",
        "aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py": "SIDE = 'checkout'\n",
        "sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py": """
            import sglang.srt.layers.quantization   # real edge
            SIDE = 'checkout'
            _ROWS_PER_REQUEST = 6
            def aiter_fp4_paged_mqa_logits(*a, **k):
                return 'checkout'
            """,
        "sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py": """
            SIDE = 'checkout'
            _ROWS_PER_REQUEST = 6
            def select_candidate_blocks_hip(*a, **k): return 'checkout'
            def topk_transform_paged_hip(*a, **k): return 'checkout'
            def topk_within_candidate_blocks_hip(*a, **k): return 'checkout'
            def topk_within_candidate_blocks_page8(*a, **k): return 'checkout'
            """,
        "_tail": """
            from sglang.kernels.ops.attention.dsv4 import candidate_blocks_hip as _cb
            from sglang.kernels.ops.attention.dsv4 import fp4_indexer_hip as _fp4
            _FN = {"aiter_fp4_paged_mqa_logits": _fp4.aiter_fp4_paged_mqa_logits}
            for _n in ("topk_transform_paged_hip", "select_candidate_blocks_hip", "topk_within_candidate_blocks_hip",
                       "topk_within_candidate_blocks_page8"):
                _FN[_n] = getattr(_cb, _n)
            def entry(chain):
                return []
            """,
    },
    "smla": {
        "aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py": "SIDE = 'checkout'\n",
        "aiter/ops/triton/attention/pa_decode_sparse.py": "SIDE = 'checkout'\ndef pa_decode_sparse(*a, **k):\n    return 'checkout'\n",
        "sglang/kernels/ops/attention/sparse_decode_reduce_hip.py": """
            import sglang.srt.layers.quantization   # real edge
            SIDE = 'checkout'
            def gfx_sparse_split_reduce(*a, **k):
                return 'checkout'
            """,
        "_tail": """
            from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse
            from sglang.kernels.ops.attention.sparse_decode_reduce_hip import gfx_sparse_split_reduce
            _SPLIT_PLAN = {48: (2, 'aiter', 64, False, False, 0)}
            _ROW_CROSS = {}
            _UNIFORM_ROWS = ()
            """,
    },
    "gemm": {
        "aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py": "SIDE = 'checkout'\n",
        "aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py": "SIDE = 'checkout'\n",
        "_tail": "def entry(xq, xs, w, ws):\n    return 'checkout'\n",
    },
    "moe": {
        "aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py": "SIDE = 'checkout'\n",
        "aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py": "SIDE = 'checkout'\n",
        "aiter/ops/flydsl/kernels/mxfp4_gemm2.py": "SIDE = 'checkout'\n",
        "aiter/fused_moe.py": GUARD + """
        SIDE = 'checkout'
        def fused_moe_(*a, **k):
            return 'checkout_body'
        fused_moe_ = _guard(fused_moe_)
        def fused_moe(*a, **k):
            return 'checkout_fused_moe'
        """,
        "_tail": "import aiter\nfrom aiter.fused_moe import fused_moe\n",
    },
}


def build(base, leak=False, bad_commit=None):
    img = os.path.join(base, "img")
    for rel, text in IMAGE.items():
        w(os.path.join(img, rel), text)
    root = os.path.join(base, "root")
    for op, files in CHECKOUT.items():
        run, entry = RUN[op]
        d = os.path.join(root, "src", run)
        for rel, text in files.items():
            if rel != "_tail":
                w(os.path.join(d, rel), text)
        block = loader_block(run, entry)
        if leak and op == "gemm":   # a gemm finder that also claims an smla module
            block = block.replace('"aiter.ops.triton.gemm.basic.gemm_afp8wfp8",',
                                  '"aiter.ops.triton.gemm.basic.gemm_afp8wfp8",\n    '
                                  '"aiter.ops.triton.attention.pa_decode_sparse",')
            w(os.path.join(d, "aiter/ops/triton/attention/pa_decode_sparse.py"), "SIDE = 'gemm_leak'\n")
        w(os.path.join(d, entry), '"""fake entry for the overlay5 integration test"""\n' + block + "\n"
          + textwrap.dedent(files["_tail"]).lstrip("\n"))
        sha = bad_commit if (bad_commit and op == "smla") else SHA[op]
        w(os.path.join(d, "COMMIT"), f"{sha} {run} fake checkout for test_sitecustomize5\n")
    so = os.path.join(base, "fake_topk.so")
    w(so, "not a real shared object\n")
    return img, root, so


DRIVER = r'''
import json, os, sys
mode = sys.argv[1]
import sitecustomize as S
if mode == "reorder":
    S._ORDER = ("smla", "mhc", "indexer", "gemm", "moe", "topk")
import aiter                      # before sglang: the topk site must be patched at activation
import sglang                     # activation
import sglang.srt.layers.attention.hip_flash_mla as hm
import sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 as g
import sglang.srt.layers.attention.deepseek_v4_backend_hip_radix as rx
import sglang.srt.layers.attention.dsv4.low_ratio_backend_hip as lr
import sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc as fm
import sglang.srt.models.deepseek_common.amd.deepseek_v4_gfx95_dense as dn
hb = sys.modules["sglang.kernels.ops.layernorm.mhc_boundary_hip"]
import aiter.fused_moe
fmo = sys.modules["aiter.fused_moe"]
out = {
  "ops": S._OPS, "order": S._INFO["order"], "iso": S._INFO["isolation"], "hits": dict(S._HITS),
  "gemm": hasattr(g, "_kfov_orig_gemm"), "smla": hasattr(hm, "_kfov_smla_orig"),
  "mhc": hasattr(hb, "_kfov_orig") and fm.hc_boundary_fused_deferred is hb.hc_boundary_fused_deferred
         and dn.rmsnorm_with_sinkhorn is hb.rmsnorm_with_sinkhorn,
  "mhc_side": hb.SIDE,
  "moe": getattr(fmo, "_kfov_moe_patched", False), "moe_img_default": fmo.SIDE,
  "moe_ck": (sys.modules["_ov_moe"]._STATE["ck"]["aiter.fused_moe"].SIDE if "_ov_moe" in sys.modules
             and "ck" in sys.modules["_ov_moe"]._STATE else None),
  "idx": hasattr(lr, "_kfov_idx_orig") and rx.low_ratio_index_topk_hip_decode is lr.low_ratio_index_topk_hip_decode,
  "topk": getattr(aiter.topk_gating, "_kfov_main", False),
  "fp4_side": sys.modules["sglang.kernels.ops.attention.dsv4.fp4_indexer_hip"].SIDE,
  "pds_side": getattr(sys.modules.get("aiter.ops.triton.attention.pa_decode_sparse"), "SIDE", None),
  "gemm_side": sys.modules["aiter.ops.triton.gemm.basic.gemm_afp8wfp8"].SIDE
               if "aiter.ops.triton.gemm.basic.gemm_afp8wfp8" in sys.modules else None,
  "finders": sum(type(f).__name__ == "_CheckoutModules" for f in sys.meta_path),
  "overlay_finder": any(type(f).__module__ == "sitecustomize" for f in sys.meta_path),
}
print("RESULT " + json.dumps(out, default=str))
'''


def run(base, img, root, so, ops, mode="all", extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KFOV_")}
    env.update(PYTHONPATH=f"{HERE}:{img}", KFOV_ROOT=root, KFOV_TOPK_SO=so, KFOV_REPORT=os.path.join(base, "rep", mode),
               PYTHONDONTWRITEBYTECODE="1")
    if ops is not None:
        env["KFOV_OPS"] = ops
    env.update(extra or {})
    drv = os.path.join(base, "driver.py")
    if not os.path.exists(drv):
        w(drv, DRIVER)
    p = subprocess.run([sys.executable, drv, mode], env=env, capture_output=True, text=True, cwd=base)
    res = None
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
    return p.returncode, res, p.stderr


def main():
    base = os.path.join(HERE, "_it", time.strftime("%Y%m%dT%H%M%S") + f"_{os.getpid()}")
    os.makedirs(base)
    img, root, so = build(base)
    fails = []

    def check(name, cond, info=""):
        print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  {info}"))
        if not cond:
            fails.append(name)

    rc, r, err = run(base, img, root, so, "moe,idx,smla,mhc,gemm,topk")
    check("all: rc 0", rc == 0 and r is not None, err[-2000:])
    if r:
        check("all: order", r["order"] == ["mhc", "indexer", "smla", "gemm", "moe", "topk"], r["order"])
        check("all: isolation ok", r["iso"] and r["iso"]["ok"] and r["iso"]["finders_probed"] > 0, r["iso"])
        for op in ("gemm", "smla", "mhc", "moe", "idx", "topk"):
            check(f"all: {op} site patched", r[op], r)
        check("all: mhc module is the checkout", r["mhc_side"] == "checkout")
        check("all: moe image is the process default", r["moe_img_default"] == "image" and r["moe_ck"] == "checkout",
              (r["moe_img_default"], r["moe_ck"]))
        check("all: idx/smla/gemm modules from their checkouts",
              (r["fp4_side"], r["pds_side"], r["gemm_side"]) == ("checkout", "checkout", "checkout"))
        check("all: smla_orig_is_commit hit", r["hits"].get("smla_orig_is_commit") == 1, r["hits"])
        check("all: 4 checkout finders left (moe's removed)", r["finders"] == 4, r["finders"])
        rep = os.path.join(base, "rep", "all")
        files = [f for f in os.listdir(rep) if f.startswith("kfov_") and not f.startswith("kfov_state_") and f.endswith(".json")] if os.path.isdir(rep) else []
        ok = len(files) == 1
        if ok:
            d = json.load(open(os.path.join(rep, files[0])))
            ok = d["isolation"]["ok"] and set(d["entries"]) == {"mhc", "indexer", "smla", "gemm", "moe", "topk"} \
                and "moe_info" in d and "topk_info" in d and d["hits"].get("smla_orig_is_commit") == 1
            ok = ok and "expect_from" in d and "editable" in d   # fake root here: builtin fallback path
        check("all: KFOV_REPORT json written with entries/isolation/infos", ok, files)

    for ops in ("gemm", "smla", "mhc", "moe", "indexer", "idx", "topk", "smla,indexer", "moe,mhc", "gemm,topk"):
        rc, r, err = run(base, img, root, so, ops, mode="sub_" + ops.replace(",", "-"))
        want = {"indexer": "idx"}.get(ops, ops)
        ok = rc == 0 and r is not None and r["iso"]["ok"] and all(r[o if o != "indexer" else "idx"]
                                                                for o in want.split(","))
        others = {"gemm", "smla", "mhc", "moe", "idx", "topk"} - {o if o != "indexer" else "idx"
                                                                    for o in want.split(",")}
        ok = ok and not any(r[o] for o in others) if r else False
        check(f"subset {ops}: only those sites patched", ok, (rc, r and {o: r[o] for o in others}, err[-1500:]))

    rc, r, err = run(base, img, root, so, None, mode="A")
    check("A side: nothing patched, no overlay finder", rc == 0 and r and not any(
        r[o] for o in ("gemm", "smla", "mhc", "moe", "idx", "topk")) and not r["overlay_finder"] and r["finders"] == 0,
        (rc, r, err[-800:]))

    rc, r, err = run(base, img, root, so, "gemm,smal", mode="bogus")
    check("bogus op name fails the run", rc != 0 and "unknown KFOV_OPS" in err, err[-500:])

    rc, r, err = run(base, img, root, so, "smla,mhc", mode="reorder")
    check("smla before mhc: the mhc entry refuses (order edge)", rc != 0 and "imported before the entry" in err,
          err[-800:])

    base2 = base + "_badcommit"
    os.makedirs(base2)
    img2, root2, so2 = build(base2, bad_commit="e1e5921")
    rc, r, err = run(base2, img2, root2, so2, "smla", mode="commit")
    check("wrong COMMIT fails the run", rc != 0 and "expected HEAD 7c59eef" in err, err[-500:])
    rc, r, err = run(base2, img2, root2, so2, "smla", mode="commit_off", extra={"KFOV_EXPECT_COMMIT": "0"})
    check("KFOV_EXPECT_COMMIT=0 loads it", rc == 0 and r and r["smla"], err[-500:])

    base3 = base + "_leak"
    os.makedirs(base3)
    img3, root3, so3 = build(base3, leak=True)
    rc, r, err = run(base3, img3, root3, so3, "gemm", mode="leak_gemm_only")
    check("leaky gemm finder alone: isolation raises", rc != 0 and "isolation violated" in err, err[-800:])
    rc, r, err = run(base3, img3, root3, so3, "smla,gemm", mode="leak")
    check("leaky gemm finder with smla: the run fails", rc != 0 and ("isolation violated" in err
                                                                     or "imported before the entry" in err), err[-800:])

    print(f"{len(fails)} failure(s)", fails if fails else "")
    print("work dir:", base)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
