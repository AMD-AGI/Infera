"""DSA indexer decode chain (DSv4.1-Flash, gfx950): FP4 paged MQA logits (32 heads x 128, fp4 q + index-K pool with
ue8m0 scales, per-head weights) over the compressed context, then top-512 selection written as paged page/raw indices;
on the candidate-source layer also the candidate-block selection, on reindex layers the top-k within published
candidate blocks (page8 pools: one fused call). Context length L enters through the compressed lengths (the only
L-dependent op of the decode step).

entry(chain) -> list of output tensors: chain = {"logits": {"fn", "args", "kwargs"} | None, "consumers": [{"fn",
"args", "kwargs", "mutated"}]}; a consumer argument equal to "__LOGITS__" takes the logits step's result, so logits
and top-k may be fused (logits never need to be materialized). Outputs, in order: each consumer's mutated buffers
(page_indices / raw_indices) then the tensors it returns (CandidateBlocks fields). Today: FlyDSL
pa_mqa_logits_fp4(_rowgroup) (aiter/ops/flydsl/kernels/mqa_logits/) via sglang fp4_indexer_hip.py, Triton block
scores + JIT HIP top-k v2 via sglang candidate_blocks_hip.py. Editable: this file and those files in this checkout
(the JIT HIP top-k .cuh sources are not in this checkout). On the candidate-source layer with rows wider than the
candidate cap (2048 blocks of 8), the full top-512 runs on the gathered compact candidate row (the same set: every
top-512 position lies in a kept block) instead of the whole context. When the chain's candidate selection takes
8-position blocks, the row-group logits kernel also writes the block maxima, so the selection does not re-read the
logits plane; that launch also writes the selection's lengths and each row's newest-block +inf (above the
candidate cap) or the identity candidate blocks (at or below it), so the selection launches no fixup kernel.
Paged top-k rows of at most 16,384 fp32 scores (both outputs), and the compact candidate rows whose raw output maps
through a second table, run a patched build of the image's top-k v2 (same mode, no plan): a threshold bin with more than 128 ties is narrowed by one out-of-line radix round on the key relative
to the bin's lower edge, then ranked by the barrier-free warp paths, instead of four absolute 8-bit block rounds.
"""
import functools
import importlib
import importlib.abc
import importlib.util
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent


def _install_checkout_modules(names):
    """Resolve the editable kernel modules from this checkout (not the image's site-packages)."""
    hit = [m for m in names if m in sys.modules]
    if hit:
        raise RuntimeError(f"editable modules imported before the entry: {hit}")

    class _CheckoutModules(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name not in names:
                return None
            return importlib.util.spec_from_file_location(name, _ROOT.joinpath(*name.split(".")).with_suffix(".py"))

    sys.meta_path.insert(0, _CheckoutModules())
    for m in names:
        importlib.import_module(m)
        if not pathlib.Path(sys.modules[m].__file__).resolve().is_relative_to(_ROOT):
            raise RuntimeError(f"{m} resolved to {sys.modules[m].__file__}, not the checkout {_ROOT}")


_install_checkout_modules((
    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_common_kf",   # 0.5.23 port
    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4",
    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup",
    "sglang.kernels.ops.attention.dsv4.fp4_indexer_hip",
    "sglang.kernels.ops.attention.dsv4.candidate_blocks_hip",
))

import torch  # noqa: E402
from sglang.kernels.ops.attention.dsv4 import candidate_blocks_hip as _cb  # noqa: E402
from sglang.kernels.ops.attention.dsv4 import fp4_indexer_hip as _fp4  # noqa: E402

# Short-row top-k: the image's top-k v2 (mode 1) with the register path's threshold-bin ties
# resolved by one radix round on the key relative to the bin's lower edge (the bin's members
# share their top key bits, so the absolute 8-bit rounds over them are mostly spent on barriers),
# then the barrier-free warp ranks on the bucket that straddles the k-th slot.
_SHORT_IMPL_PATCHES = (
    ("#pragma once\n", "", 1),
    ("SGL_TOPK_CONCAT(topk_mode_, SGL_TOPK_MODE)", "SGL_TOPK_CONCAT(topk_short_mode_, SGL_TOPK_MODE)", 2),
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

_SHORT_HOST = r"""
namespace sglang {
inline namespace SGL_TOPK_MODE_NAMESPACE {
template <bool kUsePDL>
struct TopKShort {
  // topk_transform_paged (DUAL_OUTPUT) for rows of at most 16384 scores: one launch, no plan
  // (the plan only routes the cluster path, which these rows never take).
  static void transform(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView page_indices,
      const uint32_t page_size,
      const tvm::ffi::TensorView raw_indices) {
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
    TensorMatcher({B, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device_).verify(raw_indices);
    RuntimeCheck(std::has_single_bit(page_size), "page_size must be power of 2");
    RuntimeCheck(S.unwrap() % 4 == 0, "score_stride must be a multiple of 4 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kMaxTopK, "topk must be in (0, 2048]");
    const auto max_seq_len = static_cast<uint32_t>(L.unwrap());
    RuntimeCheck(max_seq_len <= kReg4MaxSeqLen, "short top-k: rows of at most 16384 scores");
    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    const auto params = TopKPagedParams{
        .scores = static_cast<const score_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .raw_indices = static_cast<int32_t*>(raw_indices.data_ptr()),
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
}  // namespace SGL_TOPK_MODE_NAMESPACE
}  // namespace sglang
"""


@functools.cache
def _topk_short_module():
    """The patched top-k v2 (impl text inlined in place of its include), built once."""
    import hashlib
    import tempfile

    from _kfov_kf10 import current_arch
    import _kfov_kf10
    from sglang.kernels.jit.utils import load_jit, make_cpp_args
    from sglang.kernels.ops.attention.dsv4.utils import make_name

    jit = _kfov_kf10.VENDOR
    v2 = (jit / "csrc" / "deepseek_v4" / "topk_v2.cuh").read_text()
    impl = (jit / "include_orig" / "sgl_kernel" / "deepseek_v4" / "topk_impl.cuh").read_text()
    for old, new, count in _SHORT_IMPL_PATCHES:
        if impl.count(old) != count:
            raise RuntimeError(f"topk_impl.cuh patch site changed: {old[:60]!r}")
        impl = impl.replace(old, new)
    inc = "#include <sgl_kernel/deepseek_v4/topk_impl.cuh>\n"
    if v2.count(inc) != 1:
        raise RuntimeError("topk_v2.cuh include site changed")
    text = v2.replace(inc, impl + "\n") + _SHORT_HOST
    text = _kfov_kf10.rename(text)   # ab_overlay6 0.5.23 port: private 1.0 headers only
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    out_dir = pathlib.Path(tempfile.gettempdir()) / "sglang_topk_short"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"topk_short_{digest}.cuh"
    if not out.exists():
        tmp = out.with_suffix(f".{digest}.tmp")
        tmp.write_text(text)
        tmp.replace(out)
    arch = current_arch()
    args = make_cpp_args(arch.cuda is not None and arch.supports_pdl)
    return load_jit(
        make_name("topk_short"),
        *args,
        f"mode{_cb._TOPK_V2_MODE}_{digest}",
        extra_cuda_cflags=[f"-DSGL_TOPK_MODE={_cb._TOPK_V2_MODE}"],
        cuda_files=[str(out)],
        extra_include_paths=_kfov_kf10.INCLUDES,
        cuda_wrappers=[("topk_transform_short", f"TopKShort<{args}>::transform")],
    )


# Compact candidate rows with both slot and raw tables (page8 reindex above the candidate cap):
# the same two-table epilogue as candidate_blocks_hip's build, over the short module's patched
# selection (relative-key tie round), in a namespace of its own (its params layout differs).
_SHORT2TAB_IMPL_PATCHES = tuple(
    (old, "SGL_TOPK_CONCAT(topk_short2tab_mode_, SGL_TOPK_MODE)", count) if old.startswith("SGL_TOPK_CONCAT")
    else (old, new, count) for old, new, count in _SHORT_IMPL_PATCHES)

_SHORT2TAB_HOST = r"""
namespace sglang {
inline namespace SGL_TOPK_MODE_NAMESPACE {
template <bool kUsePDL>
struct TopKShortTwoTable {
  // topk_transform_paged (DUAL_OUTPUT) whose raw output maps through id_table like the slots
  // through slot_table: one launch, no plan.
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
}  // namespace SGL_TOPK_MODE_NAMESPACE
}  // namespace sglang
"""


@functools.cache
def _topk_short2tab_module():
    """topk_v2 with the two-table epilogue and the patched selection (impl inlined), built once."""
    import hashlib
    import tempfile

    from _kfov_kf10 import current_arch
    import _kfov_kf10
    from sglang.kernels.jit.utils import load_jit, make_cpp_args
    from sglang.kernels.ops.attention.dsv4.utils import make_name

    jit = _kfov_kf10.VENDOR
    v2 = (jit / "csrc" / "deepseek_v4" / "topk_v2.cuh").read_text()
    impl = (jit / "include_orig" / "sgl_kernel" / "deepseek_v4" / "topk_impl.cuh").read_text()
    for old, new, count in _cb._TOPK2TAB_PATCHES:
        if v2.count(old) != count:
            raise RuntimeError(f"topk_v2.cuh patch site changed: {old[:60]!r}")
        v2 = v2.replace(old, new)
    for old, new, count in _SHORT2TAB_IMPL_PATCHES:
        if impl.count(old) != count:
            raise RuntimeError(f"topk_impl.cuh patch site changed: {old[:60]!r}")
        impl = impl.replace(old, new)
    inc = "#include <sgl_kernel/deepseek_v4/topk_impl.cuh>\n"
    if v2.count(inc) != 1:
        raise RuntimeError("topk_v2.cuh include site changed")
    text = v2.replace(inc, impl + "\n") + _SHORT2TAB_HOST
    text = _kfov_kf10.rename(text)   # ab_overlay6 0.5.23 port: private 1.0 headers only
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    out_dir = pathlib.Path(tempfile.gettempdir()) / "sglang_topk_short2tab"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"topk_short2tab_{digest}.cuh"
    if not out.exists():
        tmp = out.with_suffix(f".{digest}.tmp")
        tmp.write_text(text)
        tmp.replace(out)
    arch = current_arch()
    args = make_cpp_args(arch.cuda is not None and arch.supports_pdl)
    return load_jit(
        make_name("topk_short2tab"),
        *args,
        f"mode{_cb._TOPK_V2_MODE}_{digest}",
        extra_cuda_cflags=[f"-DSGL_TOPK_MODE={_cb._TOPK_V2_MODE}"],
        cuda_files=[str(out)],
        extra_include_paths=_kfov_kf10.INCLUDES,
        cuda_wrappers=[("topk_transform_short_two_table", f"TopKShortTwoTable<{args}>::transform")],
    )


def _topk_two_table(scores, seq_lens, slot_table, page_indices, page_size, raw_indices, id_table):
    """candidate_blocks_hip._topk_two_table_hip on the short module's selection."""
    assert scores.stride(0) % 4 == 0, "top-k v2 needs 16-byte aligned score rows"
    _topk_short2tab_module().topk_transform_short_two_table(
        scores, seq_lens, slot_table, page_indices, page_size, raw_indices, id_table)


# topk_compact_candidate_rows calls it through the module global
_cb._topk_two_table_hip = _topk_two_table

_topk_paged_image = _cb.topk_transform_paged_hip


def _topk_transform_paged(scores, seq_lens, page_table, page_indices, page_size, raw_indices):
    """topk_transform_paged_hip; rows of at most 16384 fp32 scores with both outputs take the short module."""
    if (page_table is not None and raw_indices is not None and scores.dtype == torch.float32
            and scores.dim() == 2 and scores.shape[1] <= 16384 and scores.stride(1) == 1
            and scores.stride(0) % 4 == 0 and page_indices.dim() == 2 and page_indices.is_contiguous()
            and raw_indices.shape == page_indices.shape and raw_indices.is_contiguous()
            and page_table.dtype == torch.int32 and page_table.stride(1) == 1
            and seq_lens.dtype == torch.int32 and page_indices.shape[1] <= 2048):
        _topk_short_module().topk_transform_short(scores, seq_lens, page_table, page_indices, page_size, raw_indices)
        return
    _topk_paged_image(scores, seq_lens, page_table, page_indices, page_size, raw_indices)


# the candidate-block routes (page8 short rows, compact rows) call it through the module global
_cb.topk_transform_paged_hip = _topk_transform_paged

_FN = {"aiter_fp4_paged_mqa_logits": _fp4.aiter_fp4_paged_mqa_logits}
for _n in ("topk_transform_paged_hip", "select_candidate_blocks_hip", "topk_within_candidate_blocks_hip",
           "topk_within_candidate_blocks_page8"):
    _FN[_n] = getattr(_cb, _n)


def _flat(v, acc):
    if isinstance(v, torch.Tensor):
        acc.append(v)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _flat(x, acc)
    return acc


def _sub(v, logits):
    return logits if isinstance(v, str) and v == "__LOGITS__" else v


def _is_logits(v):
    return isinstance(v, str) and v == "__LOGITS__"


def _within_candidates(con, args, logits, cand):
    """Source layer above the candidate cap: the full top-512 of a row lies inside its published
    candidate blocks (each top element's block max is >= the 512th value, so at most 512 blocks plus
    the forced newest one rank above it, well within the 2048 kept), so the top-k runs on the compact
    candidate row instead of the whole context. None when the call is not that shape."""
    if (cand is None or con["fn"] != "topk_transform_paged_hip" or con["kwargs"] or len(args) != 6
            or not _is_logits(con["args"][0])):
        return None
    scores, seq_lens, page_table, page_indices, page_size, raw_indices = args
    if (page_table is None or page_indices.shape[1] != 512 or seq_lens.shape != (scores.shape[0],)
            or cand.ids.shape[0] != scores.shape[0] or scores.shape[1] <= cand.ids.shape[1] * cand.block_size):
        return None
    _cb.topk_within_candidate_blocks_hip(scores, seq_lens, cand, page_table=page_table, page_size=page_size,
                                         page_indices=page_indices, raw_indices=raw_indices)
    return True


def _block_select(con):
    """The candidate selection over the logits in 8-position blocks at the block top-k's k."""
    kw = con["kwargs"]
    return (con["fn"] == "select_candidate_blocks_hip" and len(con["args"]) == 2 and _is_logits(con["args"][0])
            and set(kw) == {"topk_blocks", "block_size"} and kw["topk_blocks"] == 2048 and kw["block_size"] == 8)


def entry(chain):
    logits = None
    block_scores = None
    want_bm = False
    ident = sel = bm_lens = None
    if chain["logits"] is not None:
        lg = chain["logits"]
        want_bm = (lg["fn"] == "aiter_fp4_paged_mqa_logits" and not lg["args"]
                   and "block_max" not in lg["kwargs"] and any(_block_select(c) for c in chain["consumers"]))
        if want_bm:
            # the selection's lengths: at or below the candidate cap the launch writes
            # the identity candidates for them instead of block maxima
            sel = next(c for c in chain["consumers"] if _block_select(c))["args"][1]
            logits, block_scores = _FN[lg["fn"]](*lg["args"], **lg["kwargs"], block_max=True,
                                                 candidate_lens=sel if isinstance(sel, torch.Tensor) else None)
            if isinstance(block_scores, tuple) and len(block_scores) == 3:
                ident, block_scores = block_scores, None
            elif isinstance(block_scores, tuple):
                block_scores, bm_lens = block_scores
        else:
            logits = _FN[lg["fn"]](*lg["args"], **lg["kwargs"])
    outs = []
    cand = None
    for con in chain["consumers"]:
        args = [_sub(a, logits) for a in con["args"]]
        kwargs = {k: _sub(v, logits) for k, v in con["kwargs"].items()}
        if want_bm and block_scores is not None and _block_select(con):
            nb = -(-logits.shape[1] // 8)
            if block_scores.shape == (logits.shape[0], nb) and nb > 2048:
                kwargs["block_scores"] = block_scores
                if bm_lens is not None and con["args"][1] is sel:
                    kwargs["block_lens"] = bm_lens
        if want_bm and ident is not None and _block_select(con) and con["args"][1] is sel:
            kwargs["identity"] = ident
        ret = None
        if _within_candidates(con, args, logits, cand) is None:
            ret = _FN[con["fn"]](*args, **kwargs)
        if (con["fn"] == "select_candidate_blocks_hip" and con["args"] and _is_logits(con["args"][0])
                and isinstance(ret, _cb.CandidateBlocks) and ret.block_size == 8):
            cand = ret
        for where, key in con["mutated"]:
            outs.append(args[key] if where == "args" else kwargs[key])
        _flat(ret, outs)
    return outs
