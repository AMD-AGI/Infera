"""Candidate blocks of the DeepSeek V4.1 two-level indexer on ROCm: level-one block scores and
top blocks, the top-k within them, and the sorted paged top-k (the HIP side of candidate_blocks)."""

from __future__ import annotations

import functools
from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from kf10_topk import plan_topk_v2, topk_transform_paged_v2   # ab_overlay6 0.5.23 port: private 1.0 top-k stack

# the k the block top-k kernel path is taken for; any other k takes torch.topk
_BLOCK_TOPK_K = 2048


def topk_transform_paged_hip(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: Optional[torch.Tensor],
    page_indices: torch.Tensor,
    page_size: int,
    raw_indices: Optional[torch.Tensor],
) -> None:
    """topk_transform_paged (rows unordered) on the top-k v2 kernel; rows wider than 16384 at
    k = 512 take the sampled-threshold long-row select (_topk_long_hip)."""
    assert scores.stride(0) % 4 == 0, "top-k v2 needs 16-byte aligned score rows"
    if _topk_long_ok(scores, seq_lens, page_table, page_indices, page_size, raw_indices):
        return _topk_long_hip(scores, seq_lens, page_table, page_indices, page_size, raw_indices)
    topk_transform_paged_v2(
        scores,
        seq_lens,
        page_table,
        page_indices,
        page_size,
        plan_topk_v2(seq_lens),
        raw_indices,
    )


# topk_v2's mode for topk_transform_paged_v2 without `deterministic` (the image's
# SGLANG_TOPK_V2_MODE default); the two-table build below takes the same tie policy.
_TOPK_V2_MODE = 1

# Textual patches over the image's topk_v2.cuh: the DUAL_OUTPUT raw output goes through a
# second per-row table (id_table[c >> page_bits] << page_bits | c & mask) when one is given.
_TOPK2TAB_PATCHES = (
    (
        "  uint32_t out_cols = 0;\n\n  SGL_DEVICE int32_t page_to_indices(uint32_t i) const {",
        "  uint32_t out_cols = 0;\n  const int32_t* __restrict__ id_table = nullptr;\n\n"
        "  SGL_DEVICE int32_t id_to_raw(int32_t i) const {\n"
        "    if (id_table == nullptr || i < 0) return i;\n"
        "    const uint32_t mask = (1u << page_bits) - 1u;\n"
        "    return (id_table[static_cast<uint32_t>(i) >> page_bits] << page_bits) | (i & static_cast<int32_t>(mask));\n"
        "  }\n"
        "  SGL_DEVICE int32_t page_to_indices(uint32_t i) const {",
        1,
    ),
    (
        "  uint32_t pool_bits;\n  uint32_t out_cols;\n\n  SGL_DEVICE const GlobalMetadata& global() const {",
        "  uint32_t pool_bits;\n  uint32_t out_cols;\n  const int32_t* __restrict__ id_table = nullptr;\n"
        "  int64_t id_table_stride = 0;\n\n  SGL_DEVICE const GlobalMetadata& global() const {",
        1,
    ),
    (
        "        raw_indices == nullptr ? nullptr : raw_indices + batch_id * static_cast<int64_t>(topk)};\n",
        "        raw_indices == nullptr ? nullptr : raw_indices + batch_id * static_cast<int64_t>(topk)};\n"
        "    transform.id_table = id_table == nullptr ? nullptr : id_table + batch_id * id_table_stride;\n",
        1,
    ),
    (
        "transform.raw_out[tx] = tx < problem.seq_len ? static_cast<int32_t>(tx) : -1;",
        "transform.raw_out[tx] = tx < problem.seq_len ? transform.id_to_raw(static_cast<int32_t>(tx)) : -1;",
        1,
    ),
    (
        "if constexpr (kMode == TopKMode::DUAL_OUTPUT) transform.raw_out[tx] = indices[i];",
        "if constexpr (kMode == TopKMode::DUAL_OUTPUT) transform.raw_out[tx] = transform.id_to_raw(indices[i]);",
        2,
    ),
)

_TOPK2TAB_HOST = r"""
namespace sglang {
inline namespace SGL_TOPK_MODE_NAMESPACE {
template <bool kUsePDL>
struct TopKTwoTable {
  // topk_transform_paged (DUAL_OUTPUT) whose raw output maps through id_table like the slots
  // through slot_table: one launch, no plan (nothing on ROCm reads it below the cluster path).
  static void transform(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView slot_table,
      const tvm::ffi::TensorView page_indices,
      const uint32_t page_size,
      const tvm::ffi::TensorView raw_indices,
      const tvm::ffi::TensorView id_table) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<score_t>().with_device(device_).verify(scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(slot_table);
    TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(id_table);
    TensorMatcher({B, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device_).verify(page_indices);
    TensorMatcher({B, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device_).verify(raw_indices);
    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    const auto max_seq_len = static_cast<uint32_t>(L.unwrap());
    RuntimeCheck(max_seq_len <= kReg4MaxSeqLen, "two-table top-k: rows of at most 16384 scores");
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto params = TopKPagedParams{
        .scores = static_cast<const score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(slot_table.data_ptr()),
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .raw_indices = static_cast<int32_t*>(raw_indices.data_ptr()),
        .metadata = nullptr,
        .score_stride = S.unwrap(),
        .page_table_stride = slot_table.stride(0),
        .topk = topk,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
        .static_cluster_floor = UINT32_MAX,
        .batch_size = batch_size,
        .out_stride = static_cast<int64_t>(topk),
        .token_seq_lens = nullptr,
        .out_offsets = nullptr,
        .pool_bits = 0,
        .out_cols = topk,
        .id_table = static_cast<const int32_t*>(id_table.data_ptr()),
        .id_table_stride = id_table.stride(0),
    };
    const auto device = device_.unwrap();
    if (max_seq_len <= kReg2MaxSeqLen) {
      LaunchKernel(batch_size, kBlockSize, device)
          .config({.use_pdl = kUsePDL})
          .launch(topk_main_kernel<kUsePDL, /*kLevel=*/0, TopKMode::DUAL_OUTPUT>, params);
    } else {
      LaunchKernel(batch_size, kBlockSize, device)
          .config({.use_pdl = kUsePDL})
          .launch(topk_main_kernel<kUsePDL, /*kLevel=*/1, TopKMode::DUAL_OUTPUT>, params);
    }
  }
};

// Compact candidate row -> pool slots, in the top-k's epilogue: compact position c is real
// position ids[c >> block_bits] << block_bits | c & block_mask; it is kept when its block is
// published (>= 0) and it lies below seq_len, mapped to page_table[min(real >> page_bits,
// n_pages - 1)] << page_bits | real & page_mask; kept entries packed first in staged order
// (a fixed-order block prefix count), -1 after.
struct CandMapParams {
  const int32_t* __restrict__ ids;
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ page_table;
  int32_t* __restrict__ raw_indices;  // nullptr: slots only
  int64_t ids_stride;
  int64_t page_table_stride;
  uint32_t n_pages;
  uint32_t block_bits;
  uint32_t page_bits;
};

inline constexpr uint32_t kCandWaves = kBlockSize / kWavefrontSize;
inline constexpr uint32_t kCandItems = kMaxTopK / kBlockSize;

template <int kLevel>
TOPK_KERNEL void topk_cand_kernel(const __grid_constant__ TopKPagedParams params, const __grid_constant__ CandMapParams cp) {
  device::enable_smem_spilling();
  __shared__ impl::MaxSmem<Register2::Smem, Register4::Smem, Streaming::Smem> smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  __shared__ uint32_t s_count[kCandItems * kCandWaves];
  const auto bx = blockIdx.x;
  auto problem = params.problem(bx);
  int32_t* const out = params.get_output_ptr(bx);
  const uint32_t topk = problem.topk;
  if (problem.seq_len <= topk) {
    for_each_item(topk, [&](uint32_t tx, uint32_t) {
      s_topk_indices[tx] = tx < problem.seq_len ? static_cast<int32_t>(tx) : -1;
    });
  } else {
    problem.out = s_topk_indices;
    if constexpr (kLevel == 0) {
      __builtin_assume(problem.seq_len <= kReg2MaxSeqLen);
      Register2::forward<false>(problem, &smem);
    } else {
      __builtin_assume(problem.seq_len <= kReg4MaxSeqLen);
      Register4::forward<false>(problem, &smem);
    }
  }
  __syncthreads();
  const int32_t* const ids = cp.ids + bx * cp.ids_stride;
  const int32_t* const ptab = cp.page_table + bx * cp.page_table_stride;
  const int32_t seq_len = cp.seq_lens[bx];
  const int32_t bmask = (1 << cp.block_bits) - 1;
  const int32_t pmask = (1 << cp.page_bits) - 1;
  const uint32_t lane = threadIdx.x % kWavefrontSize;
  const uint32_t wave = threadIdx.x / kWavefrontSize;
  int32_t slot[kCandItems], real[kCandItems];
  uint32_t rank[kCandItems];
  bool valid[kCandItems];
#pragma unroll
  for (uint32_t i = 0; i < kCandItems; ++i) {
    const uint32_t tx = i * kBlockSize + threadIdx.x;
    const int32_t c = tx < topk ? s_topk_indices[tx] : -1;
    valid[i] = false;
    slot[i] = -1;
    real[i] = -1;
    if (c >= 0) {
      const int32_t blk = ids[c >> cp.block_bits];
      const int32_t r = blk * (1 << cp.block_bits) + (c & bmask);
      if (blk >= 0 && r < seq_len) {
        valid[i] = true;
        real[i] = r;
        const uint32_t pg = min(static_cast<uint32_t>(r) >> cp.page_bits, cp.n_pages - 1u);
        slot[i] = ptab[pg] * (1 << cp.page_bits) + (r & pmask);
      }
    }
    const uint64_t ballot = __ballot(valid[i]);
    rank[i] = __popcll(ballot & ((uint64_t{1} << lane) - 1u));
    if (lane == 0) s_count[i * kCandWaves + wave] = __popcll(ballot);
  }
  __syncthreads();
  uint32_t total = 0;
  uint32_t base[kCandItems];
#pragma unroll
  for (uint32_t j = 0; j < kCandItems * kCandWaves; ++j) {
    const uint32_t n = s_count[j];
#pragma unroll
    for (uint32_t i = 0; i < kCandItems; ++i) {
      if (j == i * kCandWaves + wave) base[i] = total;
    }
    total += n;
  }
#pragma unroll
  for (uint32_t i = 0; i < kCandItems; ++i) {
    const uint32_t tx = i * kBlockSize + threadIdx.x;
    if (tx >= topk) continue;
    if (valid[i]) {
      out[base[i] + rank[i]] = slot[i];
      if (cp.raw_indices != nullptr) cp.raw_indices[bx * params.out_stride + base[i] + rank[i]] = real[i];
    }
    if (tx >= total) {
      out[tx] = -1;
      if (cp.raw_indices != nullptr) cp.raw_indices[bx * params.out_stride + tx] = -1;
    }
  }
}

template <bool kUsePDL>
struct TopKCandMap {
  static void transform(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView compact_lens,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView page_indices,
      const uint32_t page_size,
      const uint32_t block_size,
      const tvm::ffi::Optional<tvm::ffi::TensorView> raw_indices) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<score_t>().with_device(device_).verify(scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(compact_lens);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(ids);
    TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({B, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device_).verify(page_indices);
    int32_t* raw_ptr = nullptr;
    if (raw_indices.has_value()) {
      TensorMatcher({B, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device_).verify(raw_indices.value());
      raw_ptr = static_cast<int32_t*>(raw_indices.value().data_ptr());
    }
    RuntimeCheck(std::has_single_bit(page_size) && std::has_single_bit(block_size), "power-of-two sizes");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    const auto max_seq_len = static_cast<uint32_t>(L.unwrap());
    RuntimeCheck(max_seq_len <= kReg4MaxSeqLen, "candidate top-k: rows of at most 16384 scores");
    RuntimeCheck(page_table.size(1) > 0, "empty page table");
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto params = TopKPagedParams{
        .scores = static_cast<const score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(compact_lens.data_ptr()),
        .page_table = nullptr,
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .raw_indices = nullptr,
        .metadata = nullptr,
        .score_stride = S.unwrap(),
        .page_table_stride = 0,
        .topk = topk,
        .page_bits = 0,
        .static_cluster_floor = UINT32_MAX,
        .batch_size = batch_size,
        .out_stride = static_cast<int64_t>(topk),
        .token_seq_lens = nullptr,
        .out_offsets = nullptr,
        .pool_bits = 0,
        .out_cols = topk,
    };
    const auto cp = CandMapParams{
        .ids = static_cast<const int32_t*>(ids.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .raw_indices = raw_ptr,
        .ids_stride = ids.stride(0),
        .page_table_stride = page_table.stride(0),
        .n_pages = static_cast<uint32_t>(page_table.size(1)),
        .block_bits = static_cast<uint32_t>(std::countr_zero(block_size)),
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
    };
    const auto device = device_.unwrap();
    if (max_seq_len <= kReg2MaxSeqLen) {
      LaunchKernel(batch_size, kBlockSize, device).config({.use_pdl = false}).launch(topk_cand_kernel<0>, params, cp);
    } else {
      LaunchKernel(batch_size, kBlockSize, device).config({.use_pdl = false}).launch(topk_cand_kernel<1>, params, cp);
    }
  }
};
}  // namespace SGL_TOPK_MODE_NAMESPACE
}  // namespace sglang
"""


@functools.cache
def _topk2tab_module():
    """The image's top-k v2 with the two-table DUAL_OUTPUT epilogue, built once (first eager call)."""
    import hashlib
    import pathlib
    import tempfile

    from _kfov_kf10 import current_arch
    import _kfov_kf10
    from sglang.kernels.jit.utils import load_jit, make_cpp_args
    from sglang.kernels.ops.attention.dsv4 import topk as _topk_mod
    from sglang.kernels.ops.attention.dsv4.utils import make_name

    src_path = _kfov_kf10.VENDOR / "csrc" / "deepseek_v4" / "topk_v2.cuh"
    text = src_path.read_text()
    for old, new, count in _TOPK2TAB_PATCHES:
        if text.count(old) != count:
            raise RuntimeError(f"topk_v2.cuh patch site changed: {old[:60]!r}")
        text = text.replace(old, new)
    text += _TOPK2TAB_HOST
    text = _kfov_kf10.rename(text)   # ab_overlay6 0.5.23 port: private 1.0 headers only
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    out_dir = pathlib.Path(tempfile.gettempdir()) / "sglang_topk2tab"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"topk2tab_{digest}.cuh"
    if not out.exists():
        tmp = out.with_suffix(f".{digest}.tmp")
        tmp.write_text(text)
        tmp.replace(out)
    arch = current_arch()
    args = make_cpp_args(arch.cuda is not None and arch.supports_pdl)
    return load_jit(
        make_name("topk2tab"),
        *args,
        f"mode{_TOPK_V2_MODE}_{digest}",
        extra_cuda_cflags=[f"-DSGL_TOPK_MODE={_TOPK_V2_MODE}"],
        cuda_files=[str(out)],
        extra_include_paths=_kfov_kf10.INCLUDES,
        cuda_wrappers=[
            ("topk_transform_two_table", f"TopKTwoTable<{args}>::transform"),
            ("topk_transform_cand_map", f"TopKCandMap<{args}>::transform"),
        ],
    )


# Block top-k (INDICES, page size 1) whose rows just above Register4's 16384 stay register
# resident: a five-vector Register select covers 20480 scores in one read, where the image's
# level-2 kernel streams the row twice. Shorter rows take Register2/4, longer ones Streaming.
_TOPK_WIDE_HOST = r"""
namespace sglang {
inline namespace SGL_TOPK_MODE_NAMESPACE {
using RegisterWide = impl::TopKRegister<5>;
inline constexpr uint32_t kRegWideMaxSeqLen = RegisterWide::kMaxSeqLen;  // 20480

TOPK_KERNEL void topk_block_wide_kernel(const __grid_constant__ TopKPagedParams params) {
  device::enable_smem_spilling();
  __shared__ impl::MaxSmem<Register2::Smem, Register4::Smem, RegisterWide::Smem, Streaming::Smem> smem;
  const auto bx = blockIdx.x;
  auto problem = params.problem(bx);
  if (problem.seq_len <= problem.topk) {
    return trivial_transform<false, TopKMode::INDICES>(problem, params.get_transform<TopKMode::INDICES>(bx));
  }
  if (problem.seq_len <= kReg2MaxSeqLen) {
    Register2::forward<false>(problem, &smem);
  } else if (problem.seq_len <= kReg4MaxSeqLen) {
    Register4::forward<false>(problem, &smem);
  } else if (problem.seq_len <= kRegWideMaxSeqLen) {
    RegisterWide::forward<false>(problem, &smem);
  } else {
    Streaming::forward<false>(problem, &smem);
  }
}

template <bool kUsePDL>
struct TopKBlockWide {
  static void transform(
      const tvm::ffi::TensorView scores, const tvm::ffi::TensorView seq_lens, const tvm::ffi::TensorView indices) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<score_t>().with_device(device_).verify(scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    TensorMatcher({B, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device_).verify(indices);
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto params = TopKPagedParams{
        .scores = static_cast<const score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .page_table = nullptr,
        .page_indices = static_cast<int32_t*>(indices.data_ptr()),
        .raw_indices = nullptr,
        .metadata = nullptr,
        .score_stride = S.unwrap(),
        .page_table_stride = 0,
        .topk = topk,
        .page_bits = 0,
        .static_cluster_floor = UINT32_MAX,
        .batch_size = batch_size,
        .out_stride = static_cast<int64_t>(topk),
        .token_seq_lens = nullptr,
        .out_offsets = nullptr,
        .pool_bits = 0,
        .out_cols = topk,
    };
    LaunchKernel(batch_size, kBlockSize, device_.unwrap()).config({.use_pdl = false}).launch(topk_block_wide_kernel, params);
  }
};
}  // namespace SGL_TOPK_MODE_NAMESPACE
}  // namespace sglang
"""

# The wide block top-k's own copy of the relative-key tie round over topk_impl.cuh (the short
# module's patches, in a namespace of their own): the Register paths' threshold-bin ties take one
# radix round on the key relative to the bin's lower edge before the warp ranks.
_WIDE_IMPL_PATCHES = (
    ("#pragma once\n", "", 1),
    ("SGL_TOPK_CONCAT(topk_mode_, SGL_TOPK_MODE)", "SGL_TOPK_CONCAT(topk_wide_rel_mode_, SGL_TOPK_MODE)", 2),
    (
        "      TieHandleSmem* smem) {\n    constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {",
        "      TieHandleSmem* smem,\n      const uint32_t key_lo = 0,\n      const uint32_t key_bits = 0) {\n"
        "    constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {",
        1,
    ),
    (
        "    } else if (num_ties <= kWarpSize * 2) {\n      // 64 x 64 topk implementation",
        "    } else if (key_bits != 0 && num_ties > kWarpSize * 4) {\n"
        "      if (num_ties <= kBlockSize)\n"
        "        return rel_tie_select<1>(tie_buffer, problem, base, num_ties, topk, smem, key_lo, key_bits);\n"
        "      return rel_tie_select<2>(tie_buffer, problem, base, num_ties, topk, smem, key_lo, key_bits);\n"
        "    } else if (num_ties <= kWarpSize * 2) {\n      // 64 x 64 topk implementation",
        1,
    ),
    (
        "    } else if (num_ties <= kBlockSize) {\n      // Common case: one candidate per thread.",
        "    } else if (key_bits != 0 && num_ties <= kBlockSize) {\n"
        "      return rel_tie_select<1>(tie_buffer, problem, base, num_ties, topk, smem, key_lo, key_bits);\n"
        "    } else if (key_bits != 0) {\n"
        "      return rel_tie_select<2>(tie_buffer, problem, base, num_ties, topk, smem, key_lo, key_bits);\n"
        "    } else if (num_ties <= kBlockSize) {\n      // Common case: one candidate per thread.",
        1,
    ),
    (
        "  /// Threshold-digit search over the kRefineSize-bin refinement histogram in",
        r"""  /// One 8-bit radix round on the top digit of the key relative to the bin's lower edge
  /// (every tie lies in [key_lo, key_lo + 2^key_bits)): emits the ties above the matched
  /// digit, stages its members (all threads have read the buffer before the first barrier)
  /// and hands them to handle_tie's warp ranks (or its absolute radix rounds if > 128).
  template <uint32_t kItems>
  __device__ __noinline__ static void rel_tie_select(  //
      const TieValue* tie_buffer,
      const TopKProblem problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem,
      const uint32_t key_lo,
      const uint32_t key_bits) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    const uint32_t shift = key_bits > 8 ? key_bits - 8 : 0;
    TieValue tie[kItems];
    uint32_t dig[kItems];
    bool active[kItems];
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      const auto t = tx + i * kBlockSize;
      active[i] = t < num_ties;
      tie[i] = active[i] ? tie_buffer[t] : TieValue::invalid();
      dig[i] = active[i] ? min((extract_tie_key(tie[i].value) - key_lo) >> shift, kRadixSize - 1) : 0u;
    }
    if (tx < kRadixSize) smem->histogram[0][tx] = 0;
    if (tx == kRadixSize) smem->counter = smem->counter_final = 0;
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (active[i]) atomicAdd(&smem->histogram[0][dig[i]], 1);
    }
    __syncthreads();
    uint32_t hist_val = 0;
    uint32_t warp_inc = 0;
    if (tx < kRadixSize) {
      hist_val = smem->histogram[0][tx];
      warp_inc = warp::inclusive_sum(hist_val, lane_id);
      if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;
    }
    __syncthreads();
    if (tx < kRadixSize) {
      const auto inter = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
      const auto above = num_ties - (inter + warp_inc);
      if (above < topk && above + hist_val >= topk) smem->match = {tx, above, hist_val};
    }
    __syncthreads();
    const auto [thr, above_count, equal_count] = smem->match;
    const auto stage = const_cast<TieValue*>(tie_buffer);
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (!active[i]) continue;
      if (dig[i] > thr) {
        problem.emit(base + atomicAdd(&smem->counter, 1), tie[i].idx);
      } else if (dig[i] == thr) {
        stage[atomicAdd(&smem->counter_final, 1)] = tie[i];
      }
    }
    __syncthreads();
    handle_tie(stage, problem, base + above_count, equal_count, topk - above_count, smem);
  }

  /// Threshold-digit search over the kRefineSize-bin refinement histogram in""",
        1,
    ),
    (
        "    handle_staged_ties(problem, smem);\n  }\n};\n\n"
        "// ---------------------------------------------------------------------------\n// Streaming path",
        "    {\n"
        "      const auto count_gt = smem->count_gt;\n"
        "      const auto remain_topk = count_gt < topk ? topk - count_gt : 0;\n"
        "      const auto tie_count = min(smem->count_eq, kMaxNumTie);\n"
        "      const auto [key_lo, key_bits] = refine_key_range(v_lo, v_hi);\n"
        "      handle_tie(smem->tie_values, problem, count_gt, tie_count, remain_topk, &smem->tie_handle, key_lo,\n"
        "                 key_bits);\n"
        "    }\n  }\n};\n\n"
        "// ---------------------------------------------------------------------------\n// Streaming path",
        1,
    ),
)

# rows of block scores the wide block top-k is routed for (Register4's limit, RegisterWide's)
_WIDE_MIN_BLOCKS = 16384
_WIDE_MAX_BLOCKS = 20480


@functools.cache
def _topk_wide_module():
    """The image's top-k v2 plus the register-resident wide block top-k, built once (first eager call)."""
    import hashlib
    import pathlib
    import tempfile

    from _kfov_kf10 import current_arch
    import _kfov_kf10
    from sglang.kernels.jit.utils import load_jit, make_cpp_args
    from sglang.kernels.ops.attention.dsv4 import topk as _topk_mod
    from sglang.kernels.ops.attention.dsv4.utils import make_name

    jit = _kfov_kf10.VENDOR
    v2 = (jit / "csrc" / "deepseek_v4" / "topk_v2.cuh").read_text()
    impl = (jit / "include_orig" / "sgl_kernel" / "deepseek_v4" / "topk_impl.cuh").read_text()
    for old, new, count in _WIDE_IMPL_PATCHES:
        if impl.count(old) != count:
            raise RuntimeError(f"topk_impl.cuh patch site changed: {old[:60]!r}")
        impl = impl.replace(old, new)
    inc = "#include <sgl_kernel/deepseek_v4/topk_impl.cuh>\n"
    if v2.count(inc) != 1:
        raise RuntimeError("topk_v2.cuh include site changed")
    text = v2.replace(inc, impl + "\n") + _TOPK_WIDE_HOST
    text = _kfov_kf10.rename(text)   # ab_overlay6 0.5.23 port: private 1.0 headers only
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    out_dir = pathlib.Path(tempfile.gettempdir()) / "sglang_topk_wide"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"topk_wide_{digest}.cuh"
    if not out.exists():
        tmp = out.with_suffix(f".{digest}.tmp")
        tmp.write_text(text)
        tmp.replace(out)
    arch = current_arch()
    args = make_cpp_args(arch.cuda is not None and arch.supports_pdl)
    return load_jit(
        make_name("topk_wide"),
        *args,
        f"mode{_TOPK_V2_MODE}_{digest}",
        extra_cuda_cflags=[f"-DSGL_TOPK_MODE={_TOPK_V2_MODE}"],
        cuda_files=[str(out)],
        extra_include_paths=_kfov_kf10.INCLUDES,
        cuda_wrappers=[("topk_block_wide", f"TopKBlockWide<{args}>::transform")],
    )


def _topk_two_table_hip(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    slot_table: torch.Tensor,
    page_indices: torch.Tensor,
    page_size: int,
    raw_indices: torch.Tensor,
    id_table: torch.Tensor,
) -> None:
    """topk_transform_paged_hip with raw_indices mapped through id_table the way
    page_indices maps through slot_table (both per row, page_size entries per table entry)."""
    assert scores.stride(0) % 4 == 0, "top-k v2 needs 16-byte aligned score rows"
    _topk2tab_module().topk_transform_two_table(
        scores, seq_lens, slot_table, page_indices, page_size, raw_indices, id_table
    )


# Long-row paged top-k (rows wider than Register4's 16384): every row gets a threshold t0 from a
# fixed strided sample (the coarse bin holding the sample's ~kLongOver*k*n_s/seq_len-th largest),
# collect scans the row once over rows x split workgroups and compacts the scores >= t0 into one
# segment per wave (ballot order, no atomics), select prefix-sums the per-wave counts in wave order,
# densifies them and runs the exact register select on at most 16384 candidates. A row whose
# candidate count leaves [k, 16384] runs the exact streaming select on the whole row.
_TOPK_LONG_HOST = r"""
namespace sglang {
inline namespace SGL_TOPK_MODE_NAMESPACE {

struct LongParams {
  float* __restrict__ seg_val;     // [rows][waves * cap]
  int32_t* __restrict__ seg_idx;   // [rows][waves * cap]
  uint32_t* __restrict__ counts;   // [rows][waves]
  float* __restrict__ dense_val;   // [rows][kReg4MaxSeqLen]
  int32_t* __restrict__ dense_idx; // [rows][kReg4MaxSeqLen]
  uint32_t split;
  uint32_t cap;                    // per wave
};

inline constexpr uint32_t kLongWaves = kBlockSize / kWavefrontSize;
inline constexpr uint32_t kLongSampleVecs = 512;  // 2048 sampled scores
inline constexpr uint32_t kLongOver = 2;          // aim at ~2k candidates (>= k on every row seen)
inline constexpr uint32_t kLongTileVecs = kWavefrontSize;  // 256 scores per wave tile
inline constexpr uint32_t kLongUnroll = 4;

struct TopKLong : impl::TopKRadixBase<12> {
  using Base = impl::TopKRadixBase<12>;
  struct Smem : Base::Smem {
    float t0;
  };

  SGL_DEVICE static float sample_threshold(const score_t* in, uint32_t seq_len, uint32_t topk, Smem* smem) {
    const auto tx = threadIdx.x;
    init_histogram(smem->histogram, tx);
    if (tx == 0) smem->t0 = -impl::infinity_value();
    __syncthreads();
    const uint32_t nvec = seq_len / kVecSize;
    if (tx < kLongSampleVecs) {
      const uint32_t vj = static_cast<uint32_t>((static_cast<uint64_t>(tx) * nvec) / kLongSampleVecs);
      vec_t v;
      load_scores(v, in, vj);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) atomicAdd(&smem->histogram[impl::extract_coarse_bin<kHistBits>(v[j])], 1u);
    }
    __syncthreads();
    constexpr uint32_t kNs = kLongSampleVecs * kVecSize;
    uint32_t r = static_cast<uint32_t>((static_cast<uint64_t>(kLongOver) * topk * kNs + seq_len - 1) / seq_len);
    r = r < 1u ? 1u : (r > kNs ? kNs : r);
    find_threshold(r, kNs, smem, [&](uint32_t bin) { smem->t0 = impl::coarse_bin_bounds<kHistBits>(bin).x; });
    return smem->t0;
  }
};

TOPK_KERNEL void topk_long_collect(const __grid_constant__ TopKPagedParams params, const __grid_constant__ LongParams lp) {
  const auto row = blockIdx.x;
  const auto rank = blockIdx.y;
  const uint32_t seq_len = static_cast<uint32_t>(params.seq_lens[row]);
  if (seq_len <= kReg4MaxSeqLen) return;  // select takes it whole, counts unread
  __shared__ TopKLong::Smem smem;
  const score_t* in = params.scores + row * params.score_stride;
  const uint32_t lane = threadIdx.x % kWavefrontSize;
  const uint32_t wave = threadIdx.x / kWavefrontSize;
  const uint32_t W = lp.split * kLongWaves;
  const uint32_t gw = rank * kLongWaves + wave;
  const size_t seg = (static_cast<size_t>(row) * W + gw) * lp.cap;
  float* const sv = lp.seg_val + seg;
  int32_t* const si = lp.seg_idx + seg;
  const uint32_t nvec = (seq_len + 3) / 4;
  const uint32_t ntiles = (nvec + kLongTileVecs - 1) / kLongTileVecs;
  const uint64_t lt = (uint64_t{1} << lane) - 1u;
  uint32_t cnt = 0;
  const auto gin = reinterpret_cast<const float4*>(in);
  float4 v[kLongUnroll];
  const auto load_batch = [&](uint32_t t) {
#pragma unroll
    for (uint32_t u = 0; u < kLongUnroll; ++u) {
      const uint32_t vi = (t + u * W) * kLongTileVecs + lane;
      if (vi < nvec) v[u] = gin[vi];
      else v[u] = make_float4(-impl::infinity_value(), -impl::infinity_value(), -impl::infinity_value(), -impl::infinity_value());
    }
  };
  uint32_t t = gw;
  load_batch(t);  // in flight while the sample threshold is found
  const float t0 = TopKLong::sample_threshold(in, seq_len, params.topk, &smem);
#pragma unroll 1
  while (t < ntiles) {
#pragma unroll
    for (uint32_t u = 0; u < kLongUnroll; ++u) {
      const uint32_t base = ((t + u * W) * kLongTileVecs + lane) * 4;
      const float e[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const bool p = (base + j < seq_len) && (e[j] >= t0);
        const uint64_t b = __ballot(p);
        if (p) {
          const uint32_t pos = cnt + __popcll(b & lt);
          sv[pos] = e[j];
          si[pos] = static_cast<int32_t>(base + j);
        }
        cnt += __popcll(b);
      }
    }
    t += kLongUnroll * W;
    if (t < ntiles) load_batch(t);
  }
  if (lane == 0) lp.counts[static_cast<size_t>(row) * W + gw] = cnt;
}

template <TopKMode kMode>
TOPK_KERNEL void topk_long_select(const __grid_constant__ TopKPagedParams params, const __grid_constant__ LongParams lp) {
  device::enable_smem_spilling();
  __shared__ impl::MaxSmem<Register2::Smem, Register4::Smem, Streaming::Smem> smem;
  __shared__ int32_t s_topk_indices[kMaxTopK];
  __shared__ uint32_t s_scan[2][kBlockSize];
  const auto row = blockIdx.x;
  const auto tx = threadIdx.x;
  auto problem = params.problem(row);
  if (problem.seq_len <= problem.topk) {
    return trivial_transform<false, kMode>(problem, params.get_transform<kMode>(row));
  }
  int32_t* const out = params.get_output_ptr(row);
  problem.out = s_topk_indices;
  if (problem.seq_len <= kReg2MaxSeqLen) {
    Register2::forward<false>(problem, &smem);
  } else if (problem.seq_len <= kReg4MaxSeqLen) {
    Register4::forward<false>(problem, &smem);
  } else {
    const uint32_t W = lp.split * kLongWaves;  // <= kBlockSize
    const uint32_t c = tx < W ? lp.counts[static_cast<size_t>(row) * W + tx] : 0u;
    s_scan[0][tx] = c;
    __syncthreads();
    uint32_t src = 0;
#pragma unroll 1
    for (uint32_t off = 1; off < W; off <<= 1) {
      const uint32_t x = s_scan[src][tx] + (tx >= off ? s_scan[src][tx - off] : 0u);
      s_scan[src ^ 1][tx] = x;
      src ^= 1;
      __syncthreads();
    }
    const uint32_t total = s_scan[src][W - 1];
    if (total < problem.topk || total > kReg4MaxSeqLen) [[unlikely]] {
      __syncthreads();
      Streaming::forward<false>(problem, &smem);
    } else {
      float* const dv = lp.dense_val + static_cast<size_t>(row) * kReg4MaxSeqLen;
      int32_t* const di = lp.dense_idx + static_cast<size_t>(row) * kReg4MaxSeqLen;
      // dense position p lives in the wave segment w with incl[w-1] <= p < incl[w]
      const uint32_t* const incl = s_scan[src];
      constexpr uint32_t kDenseItems = kReg4MaxSeqLen / kBlockSize;
      constexpr uint32_t kDenseBatch = 4;
#pragma unroll 1
      for (uint32_t i0 = 0; i0 * kBlockSize < total; i0 += kDenseBatch) {
        float val[kDenseBatch];
        int32_t idx[kDenseBatch];
#pragma unroll
        for (uint32_t b = 0; b < kDenseBatch; ++b) {
          const uint32_t p = (i0 + b) * kBlockSize + tx;
          if (i0 + b < kDenseItems && p < total) {
            uint32_t lo = 0, hi = W - 1;  // first w with incl[w] > p
            while (lo < hi) {
              const uint32_t mid = (lo + hi) / 2;
              if (incl[mid] > p) hi = mid; else lo = mid + 1;
            }
            const uint32_t o = lo > 0 ? incl[lo - 1] : 0u;
            const size_t src_off = (static_cast<size_t>(row) * W + lo) * lp.cap + (p - o);
            val[b] = lp.seg_val[src_off];
            idx[b] = lp.seg_idx[src_off];
          }
        }
#pragma unroll
        for (uint32_t b = 0; b < kDenseBatch; ++b) {
          const uint32_t p = (i0 + b) * kBlockSize + tx;
          if (i0 + b < kDenseItems && p < total) {
            dv[p] = val[b];
            di[p] = idx[b];
          }
        }
      }
      // read back by this workgroup only, from lines it has not read before
      __threadfence_block();
      __syncthreads();
      TopKProblem sub = problem;
      sub.in = dv;
      sub.seq_len = total;
      if (total <= kReg2MaxSeqLen) {
        Register2::forward<false>(sub, &smem);
      } else {
        Register4::forward<false>(sub, &smem);
      }
      __syncthreads();
      for_each_item(problem.topk, [&](uint32_t t, uint32_t) {
        const int32_t i = s_topk_indices[t];
        s_topk_indices[t] = i >= 0 ? di[i] : -1;
      });
    }
  }
  __syncthreads();
  paged_transform<kMode>(problem, out, params.get_transform<kMode>(row));
}

template <bool kUsePDL>
struct TopKLongPaged {
  static void transform(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView page_indices,
      const uint32_t page_size,
      const tvm::ffi::Optional<tvm::ffi::TensorView> raw_indices,
      const tvm::ffi::TensorView seg_val,
      const tvm::ffi::TensorView seg_idx,
      const tvm::ffi::TensorView counts,
      const tvm::ffi::TensorView dense_val,
      const tvm::ffi::TensorView dense_idx,
      const uint32_t split,
      const uint32_t cap) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<score_t>().with_device(device_).verify(scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({B, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device_).verify(page_indices);
    TensorMatcher({B, -1}).with_dtype<float>().with_device(device_).verify(seg_val);
    TensorMatcher({B, -1}).with_dtype<int32_t>().with_device(device_).verify(seg_idx);
    TensorMatcher({B, -1}).with_dtype<int32_t>().with_device(device_).verify(counts);
    TensorMatcher({B, -1}).with_dtype<float>().with_device(device_).verify(dense_val);
    TensorMatcher({B, -1}).with_dtype<int32_t>().with_device(device_).verify(dense_idx);
    int32_t* raw_ptr = nullptr;
    if (raw_indices.has_value()) {
      TensorMatcher({B, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device_).verify(raw_indices.value());
      raw_ptr = static_cast<int32_t*>(raw_indices.value().data_ptr());
    }
    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    RuntimeCheck(split >= 1 && split * kLongWaves <= kBlockSize, "split out of range");
    const auto max_seq_len = static_cast<uint32_t>(L.unwrap());
    const uint32_t W = split * kLongWaves;
    const uint32_t ntiles = (((max_seq_len + 3) / 4) + kLongTileVecs - 1) / kLongTileVecs;
    RuntimeCheck(static_cast<uint64_t>((ntiles + W - 1) / W) * kLongTileVecs * 4 <= cap, "segment cap too small");
    RuntimeCheck(seg_val.size(1) >= static_cast<int64_t>(W) * cap && seg_idx.size(1) >= static_cast<int64_t>(W) * cap, "segments");
    RuntimeCheck(counts.size(1) >= static_cast<int64_t>(W), "counts");
    RuntimeCheck(dense_val.size(1) >= kReg4MaxSeqLen && dense_idx.size(1) >= kReg4MaxSeqLen, "dense");
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto params = TopKPagedParams{
        .scores = static_cast<const score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .raw_indices = raw_ptr,
        .metadata = nullptr,
        .score_stride = S.unwrap(),
        .page_table_stride = page_table.stride(0),
        .topk = topk,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
        .static_cluster_floor = UINT32_MAX,
        .batch_size = batch_size,
        .out_stride = static_cast<int64_t>(topk),
        .token_seq_lens = nullptr,
        .out_offsets = nullptr,
        .pool_bits = 0,
        .out_cols = topk,
    };
    const auto lp = LongParams{
        .seg_val = static_cast<float*>(seg_val.data_ptr()),
        .seg_idx = static_cast<int32_t*>(seg_idx.data_ptr()),
        .counts = static_cast<uint32_t*>(counts.data_ptr()),
        .dense_val = static_cast<float*>(dense_val.data_ptr()),
        .dense_idx = static_cast<int32_t*>(dense_idx.data_ptr()),
        .split = split,
        .cap = cap,
    };
    const auto device = device_.unwrap();
    LaunchKernel(dim3{batch_size, split}, kBlockSize, device).config({.use_pdl = false}).launch(topk_long_collect, params, lp);
    if (raw_ptr != nullptr) {
      LaunchKernel(batch_size, kBlockSize, device).config({.use_pdl = false})
          .launch(topk_long_select<TopKMode::DUAL_OUTPUT>, params, lp);
    } else {
      LaunchKernel(batch_size, kBlockSize, device).config({.use_pdl = false})
          .launch(topk_long_select<TopKMode::PAGE_TABLE>, params, lp);
    }
  }
};
}  // namespace SGL_TOPK_MODE_NAMESPACE
}  // namespace sglang
"""


# The long module's build of topk_impl.cuh: a frozen copy of the short-row tie patches (a threshold bin
# with more than 128 ties takes one radix round on the key relative to the bin's lower edge, then the
# warp ranks), in a namespace of its own.
_LONG_IMPL_PATCHES = (
    ("#pragma once\n", "", 1),
    ("SGL_TOPK_CONCAT(topk_mode_, SGL_TOPK_MODE)", "SGL_TOPK_CONCAT(topk_long_mode_, SGL_TOPK_MODE)", 2),
    (
        "      TieHandleSmem* smem) {\n    constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {",
        "      TieHandleSmem* smem,\n      const uint32_t key_lo = 0,\n      const uint32_t key_bits = 0) {\n"
        "    constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {",
        1,
    ),
    (
        "    } else if (num_ties <= kWarpSize * 2) {\n      // 64 x 64 topk implementation",
        "    } else if (key_bits != 0 && num_ties > kWarpSize * 4) {\n"
        "      if (num_ties <= kBlockSize)\n"
        "        return rel_tie_select<1>(tie_buffer, problem, base, num_ties, topk, smem, key_lo, key_bits);\n"
        "      return rel_tie_select<2>(tie_buffer, problem, base, num_ties, topk, smem, key_lo, key_bits);\n"
        "    } else if (num_ties <= kWarpSize * 2) {\n      // 64 x 64 topk implementation",
        1,
    ),
    (
        "    } else if (num_ties <= kBlockSize) {\n      // Common case: one candidate per thread.",
        "    } else if (key_bits != 0 && num_ties <= kBlockSize) {\n"
        "      return rel_tie_select<1>(tie_buffer, problem, base, num_ties, topk, smem, key_lo, key_bits);\n"
        "    } else if (key_bits != 0) {\n"
        "      return rel_tie_select<2>(tie_buffer, problem, base, num_ties, topk, smem, key_lo, key_bits);\n"
        "    } else if (num_ties <= kBlockSize) {\n      // Common case: one candidate per thread.",
        1,
    ),
    (
        "  /// Threshold-digit search over the kRefineSize-bin refinement histogram in",
        r"""  /// One 8-bit radix round on the top digit of the key relative to the bin's lower edge
  /// (every tie lies in [key_lo, key_lo + 2^key_bits)): emits the ties above the matched
  /// digit, stages its members (all threads have read the buffer before the first barrier)
  /// and hands them to handle_tie's warp ranks (or its absolute radix rounds if > 128).
  template <uint32_t kItems>
  __device__ __noinline__ static void rel_tie_select(  //
      const TieValue* tie_buffer,
      const TopKProblem problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem,
      const uint32_t key_lo,
      const uint32_t key_bits) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    const uint32_t shift = key_bits > 8 ? key_bits - 8 : 0;
    TieValue tie[kItems];
    uint32_t dig[kItems];
    bool active[kItems];
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      const auto t = tx + i * kBlockSize;
      active[i] = t < num_ties;
      tie[i] = active[i] ? tie_buffer[t] : TieValue::invalid();
      dig[i] = active[i] ? min((extract_tie_key(tie[i].value) - key_lo) >> shift, kRadixSize - 1) : 0u;
    }
    if (tx < kRadixSize) smem->histogram[0][tx] = 0;
    if (tx == kRadixSize) smem->counter = smem->counter_final = 0;
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (active[i]) atomicAdd(&smem->histogram[0][dig[i]], 1);
    }
    __syncthreads();
    uint32_t hist_val = 0;
    uint32_t warp_inc = 0;
    if (tx < kRadixSize) {
      hist_val = smem->histogram[0][tx];
      warp_inc = warp::inclusive_sum(hist_val, lane_id);
      if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;
    }
    __syncthreads();
    if (tx < kRadixSize) {
      const auto inter = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
      const auto above = num_ties - (inter + warp_inc);
      if (above < topk && above + hist_val >= topk) smem->match = {tx, above, hist_val};
    }
    __syncthreads();
    const auto [thr, above_count, equal_count] = smem->match;
    const auto stage = const_cast<TieValue*>(tie_buffer);
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (!active[i]) continue;
      if (dig[i] > thr) {
        problem.emit(base + atomicAdd(&smem->counter, 1), tie[i].idx);
      } else if (dig[i] == thr) {
        stage[atomicAdd(&smem->counter_final, 1)] = tie[i];
      }
    }
    __syncthreads();
    handle_tie(stage, problem, base + above_count, equal_count, topk - above_count, smem);
  }

  /// Threshold-digit search over the kRefineSize-bin refinement histogram in""",
        1,
    ),
    (
        "    handle_staged_ties(problem, smem);\n  }\n};\n\n"
        "// ---------------------------------------------------------------------------\n// Streaming path",
        "    {\n"
        "      const auto count_gt = smem->count_gt;\n"
        "      const auto remain_topk = count_gt < topk ? topk - count_gt : 0;\n"
        "      const auto tie_count = min(smem->count_eq, kMaxNumTie);\n"
        "      const auto [key_lo, key_bits] = refine_key_range(v_lo, v_hi);\n"
        "      handle_tie(smem->tie_values, problem, count_gt, tie_count, remain_topk, &smem->tie_handle, key_lo,\n"
        "                 key_bits);\n"
        "    }\n  }\n};\n\n"
        "// ---------------------------------------------------------------------------\n// Streaming path",
        1,
    ),
)


@functools.cache
def _topk_long_module():
    """The image's top-k v2 (tie-patched impl inlined) plus the long-row collect/select kernels, built once."""
    import hashlib
    import pathlib
    import tempfile

    from _kfov_kf10 import current_arch
    import _kfov_kf10
    from sglang.kernels.jit.utils import load_jit, make_cpp_args
    from sglang.kernels.ops.attention.dsv4 import topk as _topk_mod
    from sglang.kernels.ops.attention.dsv4.utils import make_name

    jit = _kfov_kf10.VENDOR
    v2 = (jit / "csrc" / "deepseek_v4" / "topk_v2.cuh").read_text()
    impl = (jit / "include_orig" / "sgl_kernel" / "deepseek_v4" / "topk_impl.cuh").read_text()
    for old, new, count in _LONG_IMPL_PATCHES:
        if impl.count(old) != count:
            raise RuntimeError(f"topk_impl.cuh patch site changed: {old[:60]!r}")
        impl = impl.replace(old, new)
    inc = "#include <sgl_kernel/deepseek_v4/topk_impl.cuh>\n"
    if v2.count(inc) != 1:
        raise RuntimeError("topk_v2.cuh include site changed")
    text = v2.replace(inc, impl + "\n") + _TOPK_LONG_HOST
    text = _kfov_kf10.rename(text)   # ab_overlay6 0.5.23 port: private 1.0 headers only
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    out_dir = pathlib.Path(tempfile.gettempdir()) / "sglang_topklong"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"topklong_{digest}.cuh"
    if not out.exists():
        tmp = out.with_suffix(f".{digest}.tmp")
        tmp.write_text(text)
        tmp.replace(out)
    arch = current_arch()
    args = make_cpp_args(arch.cuda is not None and arch.supports_pdl)
    return load_jit(
        make_name("topklong"),
        *args,
        f"mode{_TOPK_V2_MODE}_{digest}",
        extra_cuda_cflags=[f"-DSGL_TOPK_MODE={_TOPK_V2_MODE}"],
        cuda_files=[str(out)],
        extra_include_paths=_kfov_kf10.INCLUDES,
        cuda_wrappers=[("topk_long_paged", f"TopKLongPaged<{args}>::transform")],
    )


_LONG_TILE = 256  # scores per wave tile
_LONG_WAVES = 16  # waves per 1024-thread workgroup


# Measured (graph replay, real planes, tie-patched select, ~1-2k candidates a row): the long path
# beats the image's split and streaming paths from 6 to 144 rows with the widest split that keeps
# rows x split within one 256-CU round (16 above 128K scores, else 8).
_LONG_MIN_ROWS = 6
_LONG_MAX_ROWS = 144
_LONG_MAX_SPLIT_WIDE = 16  # rows wider than 131072 scores
_LONG_MAX_SPLIT = 8
_LONG_ROUND = 256  # workgroups in one dispatch round


def _long_split(rows: int, width: int) -> int:
    split = _LONG_MAX_SPLIT_WIDE if width > 131072 else _LONG_MAX_SPLIT
    while split > 1 and rows * split > _LONG_ROUND:
        split //= 2
    return split


def _topk_long_ok(scores, seq_lens, page_table, page_indices, page_size, raw_indices) -> bool:
    return (
        page_table is not None
        and scores.dim() == 2
        and scores.dtype == torch.float32
        and scores.stride(1) == 1
        and scores.shape[1] > 16384
        and _LONG_MIN_ROWS <= scores.shape[0] <= _LONG_MAX_ROWS
        and page_indices.dim() == 2
        and page_indices.shape[1] == 512
        and page_indices.dtype == torch.int32
        and page_indices.is_contiguous()
        and (raw_indices is None or (raw_indices.dtype == torch.int32 and raw_indices.is_contiguous()))
        and page_size > 0
        and (page_size & (page_size - 1)) == 0
    )


def _topk_long_hip(scores, seq_lens, page_table, page_indices, page_size, raw_indices) -> None:
    rows, width = scores.shape
    split = _long_split(rows, width)
    waves = split * _LONG_WAVES
    ntiles = -(-(-(-width // 4)) // (_LONG_TILE // 4))
    cap = -(-ntiles // waves) * _LONG_TILE
    dev = scores.device
    seg_val = torch.empty((rows, waves * cap), dtype=torch.float32, device=dev)
    seg_idx = torch.empty((rows, waves * cap), dtype=torch.int32, device=dev)
    counts = torch.empty((rows, waves), dtype=torch.int32, device=dev)
    dense_val = torch.empty((rows, 16384), dtype=torch.float32, device=dev)
    dense_idx = torch.empty((rows, 16384), dtype=torch.int32, device=dev)
    _topk_long_module().topk_long_paged(
        scores, seq_lens, page_table, page_indices, page_size, raw_indices,
        seg_val, seg_idx, counts, dense_val, dense_idx, split, cap,
    )


def topk_transform_paged_sorted(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_indices: torch.Tensor,
    page_size: int,
    raw_indices: Optional[torch.Tensor],
) -> None:
    """topk_transform_paged with every row sorted ascending by position in the AOT
    kernel's epilogue, -1 padding last."""
    torch.ops.sgl_kernel.deepseek_v4_topk_transform_512(
        scores, seq_lens, page_table, page_indices, page_size, raw_indices, True
    )


# Candidate blocks one Triton program reduces; times block_size positions of logits.
_LEVEL_ONE_BLOCKS_PER_PROGRAM = 256
# Kept blocks one gather program copies (a divisor of the 2048-block candidate cap).
_GATHER_BLOCKS_PER_PROGRAM = 128


@triton.jit
def _candidate_block_scores_kernel(
    logits_ptr,
    seq_lens_ptr,
    out_ptr,
    logits_stride,
    width,
    num_blocks,
    out_stride,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    FILL_TAIL: tl.constexpr,
    block_lens_ptr=None,
    compact_lens_ptr=None,
    compact_pt_ptr=None,
    topk_blocks=0,
    WRITE_LENS: tl.constexpr = False,
    WHOLE_BLOCKS: tl.constexpr = False,
    LENS_ONLY: tl.constexpr = False,
):
    """out[row, blk] = max(logits[row, blk * BLOCK_SIZE : (blk + 1) * BLOCK_SIZE])
    over the positions < seq_lens[row]; +inf for the block holding the newest
    position, -inf for blocks past the reach (written only with FILL_TAIL). A
    program whose blocks all lie past the reach reads no logits. With WRITE_LENS,
    program (row, 0) also writes the row's block_lens, compact_lens and zero
    compact page table (see _candidate_lengths_kernel). LENS_ONLY: out already holds
    the block maxima below the newest block (from the logits kernel): only the
    lengths and the newest block's +inf, one program a row, no logits read."""
    row = tl.program_id(0)
    block0 = tl.program_id(1) * BLOCKS_PER_PROGRAM
    length = tl.load(seq_lens_ptr + row)
    if WRITE_LENS:
        if tl.program_id(1) == 0:
            nb = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
            tl.store(block_lens_ptr + row, nb)
            tl.store(compact_lens_ptr + row, tl.minimum(nb, topk_blocks) * BLOCK_SIZE)
            tl.store(compact_pt_ptr + row, 0)
    if LENS_ONLY:
        if length > 0:
            tl.store(out_ptr + row * out_stride + (length - 1) // BLOCK_SIZE, float("inf"))
        return
    blocks = block0 + tl.arange(0, BLOCKS_PER_PROGRAM)
    in_table = blocks < num_blocks
    if block0 * BLOCK_SIZE >= length:
        if FILL_TAIL:
            tl.store(out_ptr + row * out_stride + blocks, float("-inf"), mask=in_table)
        return
    cols = blocks[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    if WHOLE_BLOCKS:
        # width is a whole number of blocks: a mask uniform within each block keeps the
        # block one vector load; the newest block's unreachable tail is dropped after it
        nb_live = tl.minimum(num_blocks, (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE)
        vals = tl.load(
            logits_ptr + row * logits_stride + cols,
            mask=(blocks < nb_live)[:, None],
            other=float("-inf"),
        )
        vals = tl.where(cols < length, vals, float("-inf"))
    else:
        vals = tl.load(
            logits_ptr + row * logits_stride + cols,
            mask=(cols < length) & (cols < width),
            other=float("-inf"),
        )
    scores = tl.max(vals, axis=1)
    last = (length - 1) // BLOCK_SIZE
    scores = tl.where(blocks == last, float("inf"), scores)
    tl.store(out_ptr + row * out_stride + blocks, scores, mask=in_table)


@triton.jit
def _gather_candidate_blocks_kernel(
    logits_ptr,
    seq_lens_ptr,
    ids_ptr,
    out_ptr,
    logits_stride,
    width,
    ids_stride,
    out_stride,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    WHOLE_BLOCKS: tl.constexpr = False,
):
    """out[row, j * BLOCK_SIZE + t] = logits[row, ids[row, j] * BLOCK_SIZE + t] for
    the reachable positions of the kept blocks, -inf elsewhere (an id of -1, or a
    position past the reach in the newest block)."""
    row = tl.program_id(0)
    j0 = tl.program_id(1) * BLOCKS_PER_PROGRAM
    length = tl.load(seq_lens_ptr + row)
    j = j0 + tl.arange(0, BLOCKS_PER_PROGRAM)
    ids = tl.load(ids_ptr + row * ids_stride + j)
    t = tl.arange(0, BLOCK_SIZE)[None, :]
    cols = ids[:, None] * BLOCK_SIZE + t
    if WHOLE_BLOCKS:
        # width is a whole number of blocks: a mask uniform within each block keeps it one
        # vector load, the unreachable tail dropped after it
        vals = tl.load(
            logits_ptr + row * logits_stride + cols,
            mask=((ids >= 0) & (ids < width // BLOCK_SIZE))[:, None],
            other=float("-inf"),
        )
        vals = tl.where(cols < length, vals, float("-inf"))
    else:
        vals = tl.load(
            logits_ptr + row * logits_stride + cols,
            mask=(ids[:, None] >= 0) & (cols < length) & (cols < width),
            other=float("-inf"),
        )
    tl.store(out_ptr + row * out_stride + j[:, None] * BLOCK_SIZE + t, vals)


def candidate_block_scores(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    block_size: int,
    fill_tail: bool,
) -> torch.Tensor:
    """[rows, num_blocks] fp32 block maxima of logits over the reachable positions
    (see _candidate_block_scores_kernel). seq_lens int32 [rows], contiguous."""
    assert logits.dim() == 2 and logits.dtype == torch.float32 and logits.stride(1) == 1
    assert block_size & (block_size - 1) == 0, f"{block_size = } must be a power of 2"
    rows, width = logits.shape
    num_blocks = triton.cdiv(width, block_size)
    # rows padded to 16 bytes: the top-k v2 kernel only takes 16-byte aligned rows
    scores = torch.empty(
        (rows, triton.cdiv(num_blocks, 4) * 4),
        dtype=torch.float32,
        device=logits.device,
    )[:, :num_blocks]
    grid = (rows, triton.cdiv(num_blocks, _LEVEL_ONE_BLOCKS_PER_PROGRAM))
    _candidate_block_scores_kernel[grid](
        logits,
        seq_lens,
        scores,
        logits.stride(0),
        width,
        num_blocks,
        scores.stride(0),
        BLOCK_SIZE=block_size,
        BLOCKS_PER_PROGRAM=_LEVEL_ONE_BLOCKS_PER_PROGRAM,
        FILL_TAIL=fill_tail,
    )
    return scores


@triton.jit
def _candidate_lengths_kernel(
    seq_lens_ptr,
    block_lens_ptr,
    compact_lens_ptr,
    rows,
    topk_blocks,
    BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """block_lens = ceil(len / BLOCK_SIZE): the blocks with a reachable position;
    compact_lens = min(block_lens, topk_blocks) * BLOCK_SIZE: the width of the
    compact candidate row (every block is kept while there are at most
    topk_blocks of them)."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = r < rows
    length = tl.load(seq_lens_ptr + r, mask=mask, other=0)
    block_lens = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    tl.store(block_lens_ptr + r, block_lens, mask=mask)
    tl.store(
        compact_lens_ptr + r,
        tl.minimum(block_lens, topk_blocks) * BLOCK_SIZE,
        mask=mask,
    )


@triton.jit
def _identity_candidates_kernel(
    seq_lens_ptr,
    ids_ptr,
    compact_lens_ptr,
    compact_pt_ptr,
    ids_stride,
    topk_blocks,
    BLOCK_SIZE: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Every block kept (the table has at most topk_blocks of them): ids = 0 .. block_lens - 1,
    -1 padded; compact_lens = min(block_lens, topk_blocks) * BLOCK_SIZE; compact page table 0."""
    row = tl.program_id(0)
    length = tl.load(seq_lens_ptr + row)
    nb = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    j = tl.arange(0, K_POW2)
    tl.store(ids_ptr + row * ids_stride + j, tl.where(j < nb, j, -1), mask=j < topk_blocks)
    tl.store(compact_lens_ptr + row, tl.minimum(nb, topk_blocks) * BLOCK_SIZE)
    tl.store(compact_pt_ptr + row, 0)


@triton.jit
def _map_compact_selection_kernel(
    compact_pos_ptr,
    ids_ptr,
    seq_lens_ptr,
    page_table_ptr,
    page_indices_ptr,
    raw_indices_ptr,
    ids_stride,
    pt_stride,
    out_stride,
    n_pages,
    BLOCK_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_RAW: tl.constexpr,
    SORT: tl.constexpr,
    PAD_KEY: tl.constexpr,
    RAW_ONLY: tl.constexpr = False,
):
    """Compact position c -> real position ids[c // BLOCK_SIZE] * BLOCK_SIZE + c % BLOCK_SIZE ->
    slot via the row's page table; reachable selections packed first, -1 after. With SORT the valid
    prefix is ascending by (position, slot)."""
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    in_k = j < TOPK
    if RAW_ONLY:
        # the top-k already wrote the slots and left the compact positions (all reachable)
        # in raw_indices: turn each into its real position in place
        c = tl.load(raw_indices_ptr + row * out_stride + j, mask=in_k, other=-1)
        live = c >= 0
        blk = tl.load(ids_ptr + row * ids_stride + c // BLOCK_SIZE, mask=live, other=0)
        tl.store(
            raw_indices_ptr + row * out_stride + j,
            tl.where(live, blk * BLOCK_SIZE + c % BLOCK_SIZE, -1),
            mask=in_k,
        )
        return
    length = tl.load(seq_lens_ptr + row)
    c = tl.load(compact_pos_ptr + row * TOPK + j, mask=in_k, other=-1)
    valid = c >= 0
    cc = tl.where(valid, c, 0)
    blk = tl.load(ids_ptr + row * ids_stride + cc // BLOCK_SIZE)
    real = blk * BLOCK_SIZE + cc % BLOCK_SIZE
    valid = valid & (blk >= 0) & (real < length)
    page = tl.load(
        page_table_ptr + row * pt_stride + tl.minimum(real // PAGE_SIZE, n_pages - 1),
        mask=valid,
        other=0,
    )
    slot = page * PAGE_SIZE + real % PAGE_SIZE
    if SORT:
        # BLOCK == TOPK (power of two): the sort key is the position with raw indices, else the slot
        if WRITE_RAW:
            hi = real
        else:
            hi = slot
        key = tl.where(valid, hi, PAD_KEY).to(tl.int64) << 32
        key = tl.sort(
            key | (tl.where(valid, slot, -1).to(tl.int64) & 0xFFFFFFFF), dim=0
        )
        pad = (key >> 32) == PAD_KEY
        tl.store(
            page_indices_ptr + row * out_stride + j,
            tl.where(pad, -1, (key & 0xFFFFFFFF).to(tl.int32)),
        )
        if WRITE_RAW:
            tl.store(
                raw_indices_ptr + row * out_stride + j,
                tl.where(pad, -1, (key >> 32).to(tl.int32)),
            )
    else:
        v = valid.to(tl.int32)
        count = tl.sum(v, axis=0)
        wpos = tl.cumsum(v, axis=0) - 1
        # The packed entries and the padding never share an address.
        tl.store(page_indices_ptr + row * out_stride + j, -1, mask=in_k & (j >= count))
        tl.store(page_indices_ptr + row * out_stride + wpos, slot, mask=valid)
        if WRITE_RAW:
            tl.store(
                raw_indices_ptr + row * out_stride + j, -1, mask=in_k & (j >= count)
            )
            tl.store(raw_indices_ptr + row * out_stride + wpos, real, mask=valid)


class CandidatePage8Table(NamedTuple):
    """The candidate blocks of each row as a page-8 pool's row-group sequence: one row per
    sequence, its blocks one 8-slot page each, the valid columns a prefix."""

    # int32 [rows, topk_blocks]: the kept ids, the newest (partial) block last, -1 padded
    ids: torch.Tensor
    # int32 [rows, topk_blocks]: the 8-slot pool page of each id, 0 padded
    block_tables: torch.Tensor
    # int32 [rows]: the reachable columns of the compact row
    compact_lens: torch.Tensor
    # int32 [rows + 1]: arange, one row a sequence
    query_start_loc: torch.Tensor


class CandidateBlocks(NamedTuple):
    """What the candidate-source layer publishes for the decode rows of a step."""

    # int32 [rows, topk_blocks]: kept block ids in no particular order, -1 padded after the last
    ids: torch.Tensor
    # int32 [rows]: kept blocks * block_size, the width of the compact row.
    compact_lens: torch.Tensor
    # int32 [rows, 1] zeros; with page_size = compact_page_size a position maps to itself
    compact_page_table: torch.Tensor
    compact_page_size: int
    block_size: int
    # on a page8 pool, built once and shared by the consumer layers
    page8: Optional[CandidatePage8Table] = None


def slice_candidate_blocks(candidates: CandidateBlocks, rows: slice) -> CandidateBlocks:
    """The rows rows of a per-request publication."""
    ids = candidates.ids[rows]
    page8 = candidates.page8
    if page8 is not None:
        page8 = CandidatePage8Table(
            page8.ids[rows],
            page8.block_tables[rows],
            page8.compact_lens[rows],
            page8.query_start_loc[: ids.shape[0] + 1],
        )
    return candidates._replace(
        ids=ids,
        compact_lens=candidates.compact_lens[rows],
        compact_page_table=candidates.compact_page_table[rows],
        page8=page8,
    )


def cat_candidate_blocks(pieces: List[CandidateBlocks]) -> CandidateBlocks:
    """Row chunks of one request's publication, in row order."""
    if len(pieces) == 1:
        return pieces[0]
    return pieces[0]._replace(
        ids=torch.cat([p.ids for p in pieces]),
        compact_lens=torch.cat([p.compact_lens for p in pieces]),
        compact_page_table=torch.cat([p.compact_page_table for p in pieces]),
        page8=None,
    )


def select_candidate_blocks_hip(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    topk_blocks: int,
    block_size: int,
    block_scores: Optional[torch.Tensor] = None,
    identity: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    block_lens: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> CandidateBlocks:
    """Level one over a [rows, capacity] logits rectangle, bounded by seq_lens: the topk_blocks
    best blocks of each row, the block with its newest position always among them; as a set per
    row the ids equal the reference's select_candidate_blocks. Graph-safe: no host sync.
    block_scores: [rows, cdiv(capacity, block_size)] fp32, 16-byte rows, holding the block
    maxima of every block below each row's newest one (the logits kernel's epilogue); its
    newest block is overwritten with +inf here and the logits are not read.
    identity: (ids, compact_lens, compact_page_table) already written for these seq_lens
    (the logits kernel's tail), used when every block is kept. block_lens: with
    block_scores, (block_lens, compact_lens, compact_page_table) already written for these
    seq_lens with the newest block's +inf in block_scores (the same launch): no fixup."""
    seq_lens = seq_lens.to(torch.int32).contiguous()
    written_lens = block_lens
    rows, width = logits.shape
    device = logits.device
    num_blocks = triton.cdiv(width, block_size)
    compact_width = topk_blocks * block_size
    compact_lens = torch.empty(rows, dtype=torch.int32, device=device)
    compact_page_table = torch.empty((rows, 1), dtype=torch.int32, device=device)
    if num_blocks <= topk_blocks and identity is not None:
        ids, ident_lens, ident_pt = identity
        assert ids.shape == (rows, topk_blocks) and ids.dtype == torch.int32
        assert ident_lens.shape == (rows,) and ident_pt.shape == (rows, 1)
        return CandidateBlocks(
            ids=ids,
            compact_lens=ident_lens,
            compact_page_table=ident_pt,
            compact_page_size=triton.next_power_of_2(compact_width),
            block_size=block_size,
        )
    if num_blocks <= topk_blocks and rows:
        # every block of the table is kept: the top-k of the block scores is the whole
        # reachable prefix, so the ids need no scores (one launch, exact as a set)
        ids = torch.empty((rows, topk_blocks), dtype=torch.int32, device=device)
        _identity_candidates_kernel[(rows,)](
            seq_lens,
            ids,
            compact_lens,
            compact_page_table,
            ids.stride(0),
            topk_blocks,
            BLOCK_SIZE=block_size,
            K_POW2=triton.next_power_of_2(topk_blocks),
        )
        return CandidateBlocks(
            ids=ids,
            compact_lens=compact_lens,
            compact_page_table=compact_page_table,
            compact_page_size=triton.next_power_of_2(compact_width),
            block_size=block_size,
        )
    use_kernel = topk_blocks == _BLOCK_TOPK_K
    assert logits.dim() == 2 and logits.dtype == torch.float32 and logits.stride(1) == 1
    assert block_size & (block_size - 1) == 0, f"{block_size = } must be a power of 2"
    block_lens = torch.empty(rows, dtype=torch.int32, device=device)
    # rows padded to 16 bytes: the top-k v2 kernel only takes 16-byte aligned rows
    if block_scores is not None:
        assert use_kernel and block_scores.dtype == torch.float32
        assert block_scores.shape == (rows, num_blocks) and block_scores.stride(1) == 1
        assert block_scores.stride(0) % 4 == 0
        scores = block_scores
        if written_lens is not None:
            block_lens, compact_lens, compact_page_table = written_lens
            assert block_lens.shape == compact_lens.shape == (rows,)
            assert compact_page_table.shape == (rows, 1)
        elif rows:
            _candidate_block_scores_kernel[(rows, 1)](
                logits,
                seq_lens,
                scores,
                logits.stride(0),
                width,
                num_blocks,
                scores.stride(0),
                BLOCK_SIZE=block_size,
                BLOCKS_PER_PROGRAM=_LEVEL_ONE_BLOCKS_PER_PROGRAM,
                FILL_TAIL=False,
                block_lens_ptr=block_lens,
                compact_lens_ptr=compact_lens,
                compact_pt_ptr=compact_page_table,
                topk_blocks=topk_blocks,
                WRITE_LENS=True,
                LENS_ONLY=True,
            )
    else:
        scores = torch.empty(
            (rows, triton.cdiv(num_blocks, 4) * 4), dtype=torch.float32, device=device
        )[:, :num_blocks]
    if rows and block_scores is None:
        # block maxima plus, in program (row, 0), the row's lengths and zero page table
        _candidate_block_scores_kernel[
            (rows, triton.cdiv(num_blocks, _LEVEL_ONE_BLOCKS_PER_PROGRAM))
        ](
            logits,
            seq_lens,
            scores,
            logits.stride(0),
            width,
            num_blocks,
            scores.stride(0),
            BLOCK_SIZE=block_size,
            BLOCKS_PER_PROGRAM=_LEVEL_ONE_BLOCKS_PER_PROGRAM,
            FILL_TAIL=not use_kernel,
            block_lens_ptr=block_lens,
            compact_lens_ptr=compact_lens,
            compact_pt_ptr=compact_page_table,
            topk_blocks=topk_blocks,
            WRITE_LENS=True,
            WHOLE_BLOCKS=width % block_size == 0,
        )
    if use_kernel:
        # exact top-k over the first ceil(len / block_size) block scores of each row, -1 padded
        ids = torch.empty((rows, topk_blocks), dtype=torch.int32, device=device)
        if (
            rows
            and _WIDE_MIN_BLOCKS < num_blocks <= _WIDE_MAX_BLOCKS
            and scores.dtype == torch.float32
            and scores.stride(1) == 1
            and scores.stride(0) % 4 == 0
            and block_lens.dtype == torch.int32
            and block_lens.is_contiguous()
        ):
            # rows just above 16384 blocks (the 131K source layer): one register-resident read
            _topk_wide_module().topk_block_wide(scores, block_lens, ids)
        else:
            topk_transform_paged_hip(scores, block_lens, None, ids, 1, None)
    else:
        picked = scores.topk(min(topk_blocks, num_blocks), dim=-1)
        ids = picked.indices.to(torch.int32).masked_fill(
            picked.values == -torch.inf, -1
        )
        # the gather takes the width from ids and tiles it in fixed-size block programs
        ids = F.pad(ids, (0, topk_blocks - ids.shape[1]), value=-1)
    return CandidateBlocks(
        ids=ids,
        compact_lens=compact_lens,
        compact_page_table=compact_page_table,
        compact_page_size=triton.next_power_of_2(compact_width),
        block_size=block_size,
    )


def gather_candidate_blocks(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    ids: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor:
    """The compact [rows, topk_blocks * block_size] fp32 row of each request's
    candidate positions in id order (see _gather_candidate_blocks_kernel)."""
    rows, width = logits.shape
    topk_blocks = ids.shape[1]
    assert ids.shape[0] == rows and ids.dtype == torch.int32 and ids.stride(1) == 1
    per_program = min(topk_blocks, _GATHER_BLOCKS_PER_PROGRAM)
    assert topk_blocks % per_program == 0, topk_blocks
    compact = torch.empty(
        (rows, topk_blocks * block_size), dtype=torch.float32, device=logits.device
    )
    grid = (rows, topk_blocks // per_program)
    _gather_candidate_blocks_kernel[grid](
        logits,
        seq_lens.to(torch.int32).contiguous(),
        ids,
        compact,
        logits.stride(0),
        width,
        ids.stride(0),
        compact.stride(0),
        BLOCK_SIZE=block_size,
        BLOCKS_PER_PROGRAM=per_program,
        WHOLE_BLOCKS=width % block_size == 0,
    )
    return compact


def topk_within_candidate_blocks_hip(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    candidates: CandidateBlocks,
    *,
    page_table: torch.Tensor,
    page_size: int,
    page_indices: torch.Tensor,
    raw_indices: Optional[torch.Tensor],
    sort_output: bool = False,
) -> None:
    """Level two for a consumer layer: the top-k of logits inside the published candidate
    blocks, written as the paged transform writes it (-1 padded, valid prefix first; ascending with
    sort_output, k a power of two). Runs on the compact row, so the cost stops growing with context."""
    seq_lens = seq_lens.to(torch.int32).contiguous()
    compact = gather_candidate_blocks(
        logits, seq_lens, candidates.ids, block_size=candidates.block_size
    )
    topk_compact_candidate_rows(
        compact,
        candidates.compact_lens,
        candidates.ids,
        candidates,
        seq_lens,
        page_table=page_table,
        page_size=page_size,
        page_indices=page_indices,
        raw_indices=raw_indices,
        sort_output=sort_output,
    )


@triton.jit
def _candidate_page8_table_kernel(
    ids_ptr,
    seq_lens_ptr,
    page_table_ptr,
    out_ids_ptr,
    pages_ptr,
    lens_ptr,
    query_start_loc_ptr,
    ids_stride,
    pt_stride,
    out_stride,
    n_pages,
    K,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per row (kept ids a -1 padded prefix): moves the newest, partial block
    last so the reachable columns are a prefix, and writes the physical page table and that
    exact length."""
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    in_k = j < K
    base = ids_ptr + row * ids_stride
    ids = tl.load(base + j, mask=in_k, other=-1)
    live = ids >= 0
    kept = tl.sum(live.to(tl.int32), axis=0)
    length = tl.load(seq_lens_ptr + row)
    newest = tl.maximum(length - 1, 0) // BLOCK_SIZE
    at = tl.max(tl.where(live & (ids == newest), j, -1), axis=0)
    last = kept - 1
    swap = at >= 0
    at_last = tl.sum(tl.where(j == last, ids, 0), axis=0)
    ids = tl.where(swap & (j == last), newest, tl.where(swap & (j == at), at_last, ids))
    span = tl.where(
        swap,
        tl.minimum(tl.maximum(length - newest * BLOCK_SIZE, 0), BLOCK_SIZE),
        BLOCK_SIZE,
    )
    tl.store(lens_ptr + row, tl.where(kept > 0, last * BLOCK_SIZE + span, 0))
    blk = tl.where(live, ids, 0)
    page = tl.load(
        page_table_ptr
        + row * pt_stride
        + tl.minimum(blk // BLOCKS_PER_PAGE, n_pages - 1),
        mask=live,
        other=0,
    )
    pages = page * BLOCKS_PER_PAGE + blk % BLOCKS_PER_PAGE
    tl.store(out_ids_ptr + row * out_stride + j, ids, mask=in_k)
    tl.store(pages_ptr + row * out_stride + j, tl.where(live, pages, 0), mask=in_k)
    tl.store(query_start_loc_ptr + row + 1, row + 1)
    if row == 0:
        tl.store(query_start_loc_ptr, 0)


def candidate_page8_table(
    ids: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    block_size: int,
    page_size: int,
) -> CandidatePage8Table:
    """The CandidatePage8Table of each row's kept block ids."""
    rows, k = ids.shape
    assert block_size == 8 and page_size % block_size == 0, (block_size, page_size)
    assert ids.dtype == torch.int32 and ids.stride(1) == 1
    assert page_table.dtype == torch.int32 and page_table.stride(1) == 1
    out_ids = torch.empty((rows, k), dtype=torch.int32, device=ids.device)
    pages = torch.empty_like(out_ids)
    lens = torch.empty(rows, dtype=torch.int32, device=ids.device)
    query_start_loc = torch.empty(rows + 1, dtype=torch.int32, device=ids.device)
    if not rows:
        query_start_loc.zero_()
    else:
        _candidate_page8_table_kernel[(rows,)](
            ids,
            seq_lens.to(torch.int32).contiguous(),
            page_table,
            out_ids,
            pages,
            lens,
            query_start_loc,
            ids.stride(0),
            page_table.stride(0),
            out_ids.stride(0),
            page_table.shape[1],
            k,
            BLOCK_SIZE=block_size,
            BLOCKS_PER_PAGE=page_size // block_size,
            BLOCK=triton.next_power_of_2(k),
        )
    return CandidatePage8Table(out_ids, pages, lens, query_start_loc)


def with_candidate_page8_table(
    candidates: CandidateBlocks,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    page_size: int,
) -> CandidateBlocks:
    """candidates with their page8 table attached."""
    return candidates._replace(
        page8=candidate_page8_table(
            candidates.ids,
            seq_lens,
            page_table,
            block_size=candidates.block_size,
            page_size=page_size,
        )
    )


# Rows of one decode request (one page-table row, non-decreasing bounds) and the requests
# from which the page8 consumer scores each request's rows as one row-group sequence.
_ROWS_PER_REQUEST = 6
_PAGE8_GROUPED_MIN_SEQS = 4


def _page8_grouped_full_rows(
    *,
    q_fp4: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    page_indices: torch.Tensor,
    raw_indices: Optional[torch.Tensor],
    is_decode: bool,
) -> None:
    """Every candidate block kept: score each request's rows once as a row-group sequence
    over the whole 64-slot table and take the paged top-k of the full rows."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
        _guarded_pages,
        rowgroup_paged_mqa_logits,
    )

    padded = _guarded_pages(page_table.shape[1])
    rows = page_table.shape[0]
    rps = _ROWS_PER_REQUEST if rows // _ROWS_PER_REQUEST >= _PAGE8_GROUPED_MIN_SEQS else 1
    # Each request's lead row of the table as is (strided, no copy): the kernel clamps a
    # table read past its columns to the last one, read only for keys past every bound.
    # Uniform 6-row sequences: no query_start_loc either, so the logits are the first
    # launch.
    logits = rowgroup_paged_mqa_logits(
        q_fp4=q_fp4,
        q_scale=q_scale,
        k_payload=k_payload,
        k_scale=k_scale,
        weights=weights,
        weight_scale=1.0,
        block_tables=page_table[::rps],
        query_start_loc=None,
        row_ends=seq_lens,
        max_query_len=rps,
        max_seq_len=padded * page_size,
        page8=True,
        pages_per_block=page_size // 8,
        is_decode=is_decode,
        uniform_rows=rps,
    )
    topk_transform_paged_hip(
        logits, seq_lens, page_table, page_indices, page_size, raw_indices
    )


def topk_within_candidate_blocks_page8(
    *,
    q_fp4: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    candidates: CandidateBlocks,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    page_indices: torch.Tensor,
    raw_indices: Optional[torch.Tensor],
    is_decode: bool = True,
) -> None:
    """topk_within_candidate_blocks_hip on a page8 index-K pool, scoring only the candidate
    blocks."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
        rowgroup_paged_mqa_logits,
    )

    block_size = candidates.block_size
    rows = page_table.shape[0]
    if (
        page_size == 64
        and block_size == 8
        and page_table.shape[1] * page_size <= candidates.ids.shape[1] * block_size
        and rows % _ROWS_PER_REQUEST == 0
        and page_table.dtype == torch.int32
        and page_table.stride(1) == 1
    ):
        # The table reaches at most topk_blocks blocks, so every reachable block is a
        # candidate and the top-k within the candidates is the top-k of the full row.
        _page8_grouped_full_rows(
            q_fp4=q_fp4,
            q_scale=q_scale,
            weights=weights,
            k_payload=k_payload,
            k_scale=k_scale,
            seq_lens=seq_lens.to(torch.int32).contiguous(),
            page_table=page_table,
            page_size=page_size,
            page_indices=page_indices,
            raw_indices=raw_indices,
            is_decode=is_decode,
        )
        return
    table = candidates.page8 or candidate_page8_table(
        candidates.ids, seq_lens, page_table, block_size=block_size, page_size=page_size
    )
    compact = rowgroup_paged_mqa_logits(
        q_fp4=q_fp4,
        q_scale=q_scale,
        k_payload=k_payload,
        k_scale=k_scale,
        weights=weights,
        weight_scale=1.0,
        block_tables=table.block_tables,
        query_start_loc=table.query_start_loc,
        row_ends=table.compact_lens,
        max_query_len=1,
        max_seq_len=candidates.ids.shape[1] * block_size,
        page8=True,
        pages_per_block=1,
        is_decode=is_decode,
    )
    topk_compact_candidate_rows(
        compact,
        table.compact_lens,
        table.ids,
        candidates,
        seq_lens,
        page_table=page_table,
        page_size=page_size,
        page_indices=page_indices,
        raw_indices=raw_indices,
        slot_pages=table.block_tables,
    )


def topk_compact_candidate_rows(
    compact: torch.Tensor,
    compact_lens: torch.Tensor,
    ids: torch.Tensor,
    candidates: CandidateBlocks,
    seq_lens: torch.Tensor,
    *,
    page_table: torch.Tensor,
    page_size: int,
    page_indices: torch.Tensor,
    raw_indices: Optional[torch.Tensor],
    sort_output: bool = False,
    slot_pages: Optional[torch.Tensor] = None,
) -> None:
    """The top-k of each compact candidate row (column j * block_size + t is position
    ids[j] * block_size + t, valid up to compact_lens), mapped back to pool slots as
    topk_within_candidate_blocks_hip writes them. With slot_pages (int32 [rows, >= blocks]:
    the block_size-slot pool page of each column block, every column below compact_lens
    reachable, as a CandidatePage8Table has it) the top-k writes the slots itself and only the
    raw positions are mapped afterwards."""
    rows = compact.shape[0]
    topk = page_indices.shape[1]
    block_size = candidates.block_size
    if (
        slot_pages is not None
        and not sort_output
        and raw_indices is not None
        and rows
        and slot_pages.dtype == torch.int32
        and slot_pages.stride(1) == 1
        and slot_pages.shape[0] == rows
        and slot_pages.shape[1] * block_size >= compact.shape[1]
        and page_indices.stride(1) == 1
        and raw_indices.shape == (rows, topk)
        and raw_indices.stride() == page_indices.stride()
        and raw_indices.dtype == torch.int32
        and ids.stride(1) == 1
    ):
        if (
            compact.shape[1] <= 16384
            and page_indices.stride(0) == topk
            and ids.shape[0] == rows
            and ids.dtype == torch.int32
            and compact_lens.dtype == torch.int32
            and compact.dtype == torch.float32
        ):
            # one launch: the top-k writes the slots through slot_pages and the raw
            # positions through ids (ids[c >> 3] << 3 | c & 7), no map launch after it
            _topk_two_table_hip(
                compact, compact_lens, slot_pages, page_indices, block_size, raw_indices, ids
            )
            return
        topk_transform_paged_hip(
            compact, compact_lens, slot_pages, page_indices, block_size, raw_indices
        )
        _map_compact_selection_kernel[(rows,)](
            raw_indices,
            ids,
            compact_lens,
            slot_pages,
            page_indices,
            raw_indices,
            ids.stride(0),
            slot_pages.stride(0),
            raw_indices.stride(0),
            slot_pages.shape[1],
            BLOCK_SIZE=block_size,
            PAGE_SIZE=block_size,
            TOPK=topk,
            BLOCK=triton.next_power_of_2(topk),
            WRITE_RAW=True,
            SORT=False,
            PAD_KEY=torch.iinfo(torch.int32).max,
            RAW_ONLY=True,
        )
        return
    seq_lens = seq_lens.to(torch.int32).contiguous()
    if (
        not sort_output
        and rows
        and compact.shape[1] <= 16384
        and compact.dtype == torch.float32
        and compact.stride(1) == 1
        and compact.stride(0) % 4 == 0
        and compact_lens.dtype == torch.int32
        and compact_lens.is_contiguous()
        and ids.dtype == torch.int32
        and ids.stride(1) == 1
        and ids.shape[0] == rows
        and page_table.dtype == torch.int32
        and page_table.stride(1) == 1
        and page_table.shape[0] == rows
        and page_table.shape[1] > 0
        and page_size & (page_size - 1) == 0
        and block_size & (block_size - 1) == 0
        and page_indices.shape == (rows, topk)
        and page_indices.stride() == (topk, 1)
        and (raw_indices is None or (raw_indices.shape == (rows, topk) and raw_indices.stride() == (topk, 1)
                                     and raw_indices.dtype == torch.int32))
    ):
        # one launch: the compact top-k maps its staged positions to slots (and raw
        # positions) and packs the reachable ones first, no compact_pos and no map launch
        _topk2tab_module().topk_transform_cand_map(
            compact, compact_lens, ids, seq_lens, page_table, page_indices, page_size, block_size, raw_indices
        )
        return
    assert compact.shape[1] <= candidates.compact_page_size
    compact_pos = torch.empty((rows, topk), dtype=torch.int32, device=compact.device)
    topk_transform_paged_hip(
        compact,
        compact_lens,
        candidates.compact_page_table,
        compact_pos,
        candidates.compact_page_size,
        None,
    )
    assert page_indices.stride(1) == 1 and page_indices.shape == (rows, topk)
    assert page_table.stride(1) == 1 and page_table.shape[0] == rows
    write_raw = raw_indices is not None
    if write_raw:
        assert raw_indices.shape == (rows, topk) and raw_indices.stride(1) == 1
        assert raw_indices.stride(0) == page_indices.stride(0)
    assert not sort_output or topk & (topk - 1) == 0, topk
    _map_compact_selection_kernel[(rows,)](
        compact_pos,
        ids,
        seq_lens,
        page_table,
        page_indices,
        raw_indices if write_raw else page_indices,
        ids.stride(0),
        page_table.stride(0),
        page_indices.stride(0),
        page_table.shape[1],
        BLOCK_SIZE=block_size,
        PAGE_SIZE=page_size,
        TOPK=topk,
        BLOCK=triton.next_power_of_2(topk),
        WRITE_RAW=write_raw,
        SORT=sort_output,
        PAD_KEY=torch.iinfo(torch.int32).max,
    )
