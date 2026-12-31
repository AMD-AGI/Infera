#!/usr/bin/env python3
"""Rebuild the pristine task kernel of the GLM-5.2 fused-indexer KF campaign byte for byte.

fused_indexer_kernel.pristine.py (2,168 lines, 85,472 B, SHA-256 2641730c...) is the production gfx950 fused decode
indexer in one file: Python glue (lines 1-37 and 2070-2168, held here verbatim as HEAD and TAIL) around four HIP
sources held as raw string constants (lines 38-2069). The four constants are verbatim copies of public SGLang v0.5.22
(sgl-project/sglang commit baa9befa381511cd4d56f83980951e5a45fffc6d, python/sglang/kernels/jit/csrc/dsa_gfx950/*.cuh,
Apache-2.0), so this script reads them from SGLang instead of shipping them. The glue is derived from Infera
7b1c28bf8, an unmerged kernel-catalog commit.

Usage: python3 build_fused_indexer_pristine.py SGLANG_DIR [TASK_DIR]
SGLANG_DIR is an SGLang checkout at v0.5.22 (a directory with sglang/kernels/jit/csrc/dsa_gfx950 directly below it
also works). The script checks each source's Git blob id and the assembled file's SHA-256, then writes TASK_DIR
(default: the current directory)/fused_indexer_kernel.pristine.py and the campaign's KERNEL_FILE
fused_indexer_kernel.py, identical at the start. It refuses to replace a different existing file. Iteration 4, the
integrated kernel, is this file plus fused_indexer.kf-iter4-1748c11c.forge.patch (GNU patch -p1; result SHA-256
dc298ecf...).

Safety: the kernel (verbatim, so not changed here) stages its HIP sources under
${TMPDIR:-/tmp}/kf_fused_indexer_<content hash> and reuses files that already exist there before JIT-building them.
Run it only where that directory is private: inside a container with its own /tmp, or with TMPDIR set to a
directory only you can write (items/command exports one made by mktemp -d).
"""
import hashlib
import sys
from pathlib import Path

CUH_DIR = "sglang/kernels/jit/csrc/dsa_gfx950"
SOURCES = (  # (constant, file, Git blob id at baa9befa)
    ("SRC_DUAL_GEMV_BF16", "dual_gemv_bf16.cuh", "05877a2a3aff95dca5011b26adf6e7969b4a7ef4"),
    ("SRC_QK_ROPE_HADAMARD_QUANT", "qk_rope_hadamard_quant.cuh", "30e76a508f8b7312c2d564a3defc42a6f6b31a00"),
    ("SRC_PAGED_MQA_LOGITS", "paged_mqa_logits.cuh", "82bc3cc30575af310d4da28b9c4b901f3e3c3f65"),
    ("SRC_TOPK_TRANSFORM", "topk_transform.cuh", "50c2416951d08a7bfb728aef25d7abbae6625670"),
)
PRISTINE_SHA256 = "2641730c3d3392da2bc36dca470cd8d7d81f6e34ade2269c8692bb7e8c5bf0e6"
NAMES = ("fused_indexer_kernel.pristine.py", "fused_indexer_kernel.py")

# Lines 1-37 of the pristine file, up to the first HIP source constant.
HEAD = r'''"""GLM-5.2 gfx950 FUSED decode DSA indexer (rows <= 48), as sglang 0.5.21 / 0.5.22 runs it on MI355X.

ONE public entry point: ``fused_decode_indexer`` = Gfx950FusedIndexer.run (sglang 93034eba91
srt/layers/attention/dsa/gfx950_fused_indexer.py:210; identical kernels in v0.5.21). Indexer.forward_cuda serves
every DECODE / TARGET_VERIFY call with 1 <= rows <= 48 (MAX_ROWS = bs 8 x 6 draft tokens) through these four kernels
instead of the standard indexer, i.e. it is THE indexer for per-rank decode batches of 1..8 requests:
  node 1 dual_gemv_bf16      q_proj = q_lora @ wq_b.T [rows, 4096]   and   kw = x @ [wk ; weights_proj].T [rows, 160]
  node 2 qk_rope_hadamard_quant_and_cache: k LayerNorm | rope | Hadamard(q, k) | fp8 act-quant(q) | index-K quant +
         write of this step's K into the paged cache | head gate
  node 3 logits_hist         paged fp8 MQA logits over the row's context + per-row 12-bit histogram
  node 4 topk_transform      top-2048 + page_size 64 -> slot transform (histogram-guided), int32 slots, -1 padded
The HIP sources below are verbatim copies of sglang kernels/jit/csrc/dsa_gfx950/*.cuh (identical in v0.5.21 and
93034eba91); they are JIT-built with sglang's load_jit from a content-addressed temp dir, with the production flags.
Edit them (or replace any node) freely; keep the entry point's contract.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from functools import cache

import torch

HEAD_DIM = 128
ROPE_DIM = 64
N_HEADS = 32
INDEX_TOPK = 2048
PAGE_SIZE = 64
CACHE_TOK_STRIDE = 132
Q_LORA_RANK = 2048
HIDDEN_SIZE = 6144
MAX_ROWS = 48
LOGITS_HIST_BITS = 12
LOGITS_BLOCKS_PER_ROW = 48
TOPK_G = 64

'''

# The rest of the pristine file after the last HIP source constant (lines 2070-2168).
TAIL = r'''


def _src_dir() -> str:
    blob = "\0".join([SRC_DUAL_GEMV_BF16, SRC_QK_ROPE_HADAMARD_QUANT, SRC_PAGED_MQA_LOGITS, SRC_TOPK_TRANSFORM])
    h = hashlib.sha1(blob.encode()).hexdigest()[:16]
    d = os.path.join(os.environ.get("TMPDIR", tempfile.gettempdir()), f"kf_fused_indexer_{h}")
    os.makedirs(d, exist_ok=True)
    for name, s in (("dual_gemv_bf16", SRC_DUAL_GEMV_BF16), ("qk_rope_hadamard_quant", SRC_QK_ROPE_HADAMARD_QUANT),
                    ("paged_mqa_logits", SRC_PAGED_MQA_LOGITS), ("topk_transform", SRC_TOPK_TRANSFORM)):
        p = os.path.join(d, f"{name}.cuh")
        if not os.path.exists(p):
            tmp = f"{p}.{os.getpid()}"
            with open(tmp, "w") as f:
                f.write(s)
            os.replace(tmp, p)
    return d, h


@cache
def modules():
    """(gemv, qk, logits, topk), built like sglang kernels/ops/attention/dsa/hip_gfx950/loader.py."""
    from sglang.kernels.jit.utils import load_jit

    d, h = _src_dir()
    gemv = load_jit("kf_fi_dual_gemv", h, cuda_files=[f"{d}/dual_gemv_bf16.cuh"],
                    cuda_wrappers=[("dual_gemv_bf16", "DualGemvBf16Kernel::run")], extra_cuda_cflags=["-O3"])
    qk = load_jit("kf_fi_qk", h, cuda_files=[f"{d}/qk_rope_hadamard_quant.cuh"],
                  cuda_wrappers=[("indexer_qk_rope_hadamard_quant_and_cache", "QkRopeHadamardQuantKernel::run")],
                  extra_cuda_cflags=["-O3", "-Wno-unused-result"], extra_dependencies=["aiter"])
    logits = load_jit("kf_fi_logits", h, cuda_files=[f"{d}/paged_mqa_logits.cuh"],
                      cuda_wrappers=[("logits_hist", "PagedMqaLogitsKernel::run")],
                      extra_cuda_cflags=["-O3", "-fno-honor-nans", "-mllvm", "-amdgpu-mfma-vgpr-form", "-mllvm",
                                         "-amdgpu-early-inline-all=true", "-mllvm", "-amdgpu-function-calls=false",
                                         "-Wno-unused-result"])
    topk = load_jit("kf_fi_topk", h, f"hist_bits{LOGITS_HIST_BITS}", cuda_files=[f"{d}/topk_transform.cuh"],
                    cuda_wrappers=[("topk_transform", "TopKTransformKernel::run"), ("hist_stride", "TopKHistStride::run")],
                    extra_cuda_cflags=["-O3", f"-DDSA_TOPK_HIST_BITS={LOGITS_HIST_BITS}"])
    return gemv, qk, logits, topk


class Workspace:
    """Persistent scratch (gfx950_fused_indexer._Workspace): allocated once, outside graph capture."""

    def __init__(self, *, device, max_cols: int, fp8_dtype=torch.float8_e4m3fn):
        rows = MAX_ROWS
        cap = max(INDEX_TOPK, max_cols)
        gh_stride = modules()[3].hist_stride()
        self.max_cols = max_cols
        self.logits = torch.empty((rows, max_cols), dtype=torch.float32, device=device)
        self.q_fp8 = torch.empty((rows, N_HEADS, HEAD_DIM), dtype=fp8_dtype, device=device)
        self.head_gate = torch.empty((rows, N_HEADS), dtype=torch.float32, device=device)
        self.q_proj = torch.empty((rows, N_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=device)
        self.kw = torch.empty((rows, HEAD_DIM + N_HEADS), dtype=torch.bfloat16, device=device)
        self.ghist = torch.zeros((rows, gh_stride), dtype=torch.int32, device=device)
        self.cursor = torch.zeros((rows, 32), dtype=torch.int32, device=device)
        self.cand_idx = torch.empty((rows, cap), dtype=torch.int32, device=device)
        self.cand_val = torch.empty((rows, cap), dtype=torch.float32, device=device)


def fused_decode_indexer(
    *,
    ws: Workspace,
    q_lora: torch.Tensor,          # [rows, 2048] bf16
    x_bf16: torch.Tensor,          # [rows, 6144] bf16 hidden states
    w_q_b: torch.Tensor,           # [4096, 2048] bf16 (indexer wq_b)
    w_kw: torch.Tensor,            # [160, 6144] bf16 ([wk ; weights_proj])
    norm_w: torch.Tensor,          # [128] fp32 k LayerNorm weight
    norm_b: torch.Tensor,          # [128] fp32 k LayerNorm bias
    cos2d: torch.Tensor,           # [max_pos, 32] bf16
    sin2d: torch.Tensor,           # [max_pos, 32] bf16
    positions: torch.Tensor,       # [rows] int64
    out_cache_loc: torch.Tensor,   # [rows] int64 slots this step's K is written to
    kv_cache: torch.Tensor,        # [num_pages, 64, 132] fp8 view of the index-K cache (written)
    kv_cache_read: torch.Tensor,   # same cache, read view [num_pages, 64 * 132] fp8
    seqlens: torch.Tensor,         # [rows] int32 (logits length = top-k row end)
    page_table_64: torch.Tensor,   # [rows, W] int32 page ids (row-expanded)
    eps: float,
    weights_scale: float,
) -> torch.Tensor:
    """[rows, 2048] int32 physical slots of the top-2048 index scores (-1 padded). Also writes this step's K."""
    gemv, qk, logits_mod, topk_mod = modules()
    rows = q_lora.shape[0]
    cols = page_table_64.shape[1] * PAGE_SIZE
    q_fp8 = ws.q_fp8[:rows]
    head_gate = ws.head_gate[:rows]
    logits = ws.logits[:rows, :cols]
    q_proj = ws.q_proj[:rows]
    kw = ws.kw[:rows]
    gemv.dual_gemv_bf16(q_lora, w_q_b, q_proj, x_bf16, w_kw, kw)
    k, weights = kw[:, :HEAD_DIM], kw[:, HEAD_DIM:]
    qk.indexer_qk_rope_hadamard_quant_and_cache(
        q_proj.view(rows, N_HEADS, HEAD_DIM), q_fp8, weights, head_gate, k, kv_cache, out_cache_loc,
        norm_w, norm_b, positions, cos2d, sin2d, float(eps), float(weights_scale))
    out = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=logits.device)
    logits_mod.logits_hist(q_fp8, kv_cache_read, head_gate, seqlens, page_table_64, logits, ws.ghist[:rows],
                           LOGITS_BLOCKS_PER_ROW)
    topk_mod.topk_transform(logits, seqlens, page_table_64, out, ws.ghist[:rows], ws.cursor[:rows],
                            ws.cand_idx[:rows], ws.cand_val[:rows], TOPK_G, PAGE_SIZE)
    return out
'''


def assemble(root: Path) -> bytes:
    found = [d for d in (root / "python" / CUH_DIR, root / CUH_DIR) if d.is_dir()]
    if not found:
        sys.exit(f"{root}: no python/{CUH_DIR} or {CUH_DIR} below it")
    parts = [HEAD]
    for index, (name, file, blob) in enumerate(SOURCES):
        data = (found[0] / file).read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != blob:
            sys.exit(f"{found[0] / file}: not the SGLang v0.5.22 file (Git blob {blob})")
        parts.append(f'{name} = r"""' + data.decode("utf-8") + '"""' + ("\n\n" if index < len(SOURCES) - 1 else ""))
    parts.append(TAIL)
    text = "".join(parts).encode("utf-8")
    if hashlib.sha256(text).hexdigest() != PRISTINE_SHA256:
        sys.exit("the assembled file does not match the recorded pristine SHA-256")
    return text


def main() -> int:
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    text = assemble(Path(sys.argv[1]))
    out = Path(sys.argv[2] if len(sys.argv) == 3 else ".")
    targets = [out / name for name in NAMES]
    for target in targets:
        if target.exists() and target.read_bytes() != text:
            sys.exit(f"{target} exists and differs from the pristine kernel; move it away first")
    out.mkdir(parents=True, exist_ok=True)
    for target in targets:
        target.write_bytes(text)
    print(f"wrote {targets[0]} and {targets[1]} (sha256 {PRISTINE_SHA256})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
