"""MXFP4 DSA index keys (--enable-dsa-fp4-indexer, ROCm gfx950; target layers only)."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


def dsa_fp4_index_k_wanted(*, is_draft: bool) -> bool:
    """Whether a DSA pool, or an indexer layer, keeps its index-K in MXFP4.

    --enable-dsa-fp4-indexer on gfx950 turns it on for the target model only: a
    speculative draft (the NextN / MTP layer) keeps FP8 index-K, since a draft may
    not run below the precision it ships in. Pool and indexer read the same answer
    (the draft pool is its own DSATokenToKVPool), and so do both PD peers, which
    is what keeps the per-layer index-K geometry identical on prefill and decode.
    """
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.utils import is_gfx95_supported

    return (
        bool(get_exec().kernel.enable_dsa_fp4_indexer)
        and is_gfx95_supported()
        and not is_draft
    )


def validate_fp4_index_cache_config() -> None:
    """Refuse deployments whose cache paths cannot carry the split FP4 index-K.

    sglang#53424 also refuses PD disaggregation and HiCache at DCP1. This patch
    serves both for GLM-5.2's P4D4 shape: PD pairs the FP4 payload / scale entries
    by model layer id (DSATokenToKVPool.get_dsa_state_layer_ids), and the FP8
    draft index-K gets its own HiCache sidecar (base_spec_worker) instead of being
    packed into the target's FP4 host pools. L3 storage backends still are not
    supported (no INDEXER_SCALE there).
    """
    from sglang.srt.layers.dcp.layout import dsa_shards_index_k
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )
    from sglang.srt.runtime_context import get_memory, get_parallel

    mem = get_memory()
    dcp_size = get_parallel().attn_dcp_size
    if not (dsa_shards_index_k() or dcp_size == 1):
        raise ValueError(
            "--enable-dsa-fp4-indexer requires either DCP1 or DCP-sharded index-K"
        )
    if check_cuda_graph_backend(Phase.DECODE, Backend.BREAKABLE):
        raise ValueError(
            "--enable-dsa-fp4-indexer is not supported with breakable decode "
            "CUDA graphs; use --cuda-graph-backend-decode full or disabled"
        )
    if getattr(mem, "enable_flexkv", False) or (
        getattr(mem, "radix_cache_backend", None) == "flexkv"
    ):
        raise ValueError(
            "--enable-dsa-fp4-indexer is not supported with FlexKV "
            "(split FP4 scale buffers are not transferred by FlexKVConnector)"
        )
    if getattr(mem, "enable_unified_cache_external_linker", False):
        raise ValueError(
            "--enable-dsa-fp4-indexer is not supported with "
            "--enable-unified-cache-external-linker (split FP4 scale buffers "
            "are not transferred by the direct external linker)"
        )
    if getattr(mem, "enable_unified_memory", False):
        raise ValueError(
            "--enable-dsa-fp4-indexer is not supported with --enable-unified-memory"
        )
    if (
        getattr(mem, "enable_hierarchical_cache", False)
        and getattr(mem, "hicache_storage_backend", None) is not None
    ):
        raise ValueError(
            "--enable-dsa-fp4-indexer is not supported with "
            f"--hicache-storage-backend {mem.hicache_storage_backend!r} "
            "(INDEXER_SCALE sidecar is not supported in L3 HiCache backends)"
        )


class Fp4IndexKeyCache(IndexKeyCache):
    """``buffer`` holds the e2m1 pages and ``scale_buffer`` their ue8m0 exponents,
    each dense as AITER's FP4 logits address them, on the same page ids."""

    def __init__(self, pool: DSATokenToKVPool, index_buf_size: int):
        validate_fp4_index_cache_config()
        super().__init__(pool, index_buf_size)
        num_pages = (index_buf_size + pool.page_size + 1) // pool.page_size
        scale_bytes = pool.page_size // pool.index_kpool * pool.index_head_dim // 32
        with pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(pool.custom_mem_pool)
                if pool.custom_mem_pool
                else nullcontext()
            ):
                self.scale_buffer = [
                    torch.zeros(
                        (self._layer_num_pages(i, num_pages), scale_bytes),
                        dtype=pool.index_k_with_scale_buffer_dtype,
                        device=pool.device,
                    )
                    for i in range(pool.layer_num)
                ]

    def _buffer_shape(self, num_pages: int) -> tuple[int, int]:
        # 64 e2m1 bytes a 128-dim key; the exponents live in scale_buffer
        pool = self.pool
        return (
            num_pages,
            pool.page_size // pool.index_kpool * (pool.index_head_dim // 2),
        )

    def clear(self) -> None:
        super().clear()
        del self.scale_buffer

    def move(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        # sglang#53424: token moves at DCP1 (payload [4, 64, 16] and exponents
        # [4, 16, 4] of a 64-key page, as fp4_index_hip lays them out)
        if tgt_loc.numel() == 0:
            return
        from sglang.srt.runtime_context import get_parallel

        assert get_parallel().attn_dcp_size == 1, (
            "Moving sharded FP4 index keys under DCP>1 is not supported"
        )
        assert self.pool.index_kpool == 1, (
            "Moving pooled FP4 index keys is not supported"
        )
        page_size = self.pool.index_page_size
        assert page_size == 64, (
            f"FP4 index-K move expects page_size=64, got {page_size}"
        )
        tgt_flat = tgt_loc.reshape(-1).long()
        src_flat = src_loc.reshape(-1).long()
        tgt_page, tgt_slot = tgt_flat // page_size, tgt_flat % page_size
        src_page, src_slot = src_flat // page_size, src_flat % page_size
        tgt_s0, tgt_s1 = tgt_slot % 16, tgt_slot // 16
        src_s0, src_s1 = src_slot % 16, src_slot // 16
        for payload_buf, scale_buf in zip(self.buffer, self.scale_buffer):
            if payload_buf.shape[0] == 0:
                continue
            payload = self._kernel_view(payload_buf).view(-1, 4, page_size, 16)
            payload[tgt_page, :, tgt_slot, :] = payload[src_page, :, src_slot, :]
            scale = scale_buf.view(-1, 4, 16, 4)
            scale[tgt_page, :, tgt_s0, tgt_s1] = scale[src_page, :, src_s0, src_s1]

    def get_fp4_buffers(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """[pages, 4096] e2m1 bytes and [pages, 256] exponents of the layer's FP4 keys."""
        payload = self.get_local_buffer(layer_id)
        scale = self.scale_buffer[layer_id - self.pool.start_layer]
        return payload, scale.view(
            -1, self.pool.index_page_size * self.pool.index_head_dim // 32
        )

    def _page_buffers(self) -> list[torch.Tensor]:
        # every layer's key pages, then every layer's exponent pages
        return [*self.buffer, *self.scale_buffer]

    def cpu_copy(self, indices):
        # Retracted pages may be reused before resume, so offload index-K with KV.
        page_indices = indices[:: self.pool.page_size] // self.pool.page_size
        torch.cuda.synchronize()
        index_k_cpu = []
        chunk_size = self.pool.cpu_offloading_chunk_size
        page_chunk_size = max(1, chunk_size // self.pool.page_size)
        for buffer in self._page_buffers():
            index_k_cpu.append([])
            if buffer.shape[0] == 0:
                continue
            for i in range(0, len(page_indices), page_chunk_size):
                chunk_page_indices = page_indices[i : i + page_chunk_size]
                idx_cpu = buffer[chunk_page_indices].to("cpu", non_blocking=True)
                index_k_cpu[-1].append(idx_cpu)
        torch.cuda.synchronize()
        return index_k_cpu

    def load_cpu_copy(self, index_k_cpu, indices) -> None:
        page_indices = indices[:: self.pool.page_size] // self.pool.page_size
        torch.cuda.synchronize()
        chunk_size = self.pool.cpu_offloading_chunk_size
        page_chunk_size = max(1, chunk_size // self.pool.page_size)
        for buffer_id, buffer in enumerate(self._page_buffers()):
            if buffer.shape[0] == 0:
                continue
            for i in range(0, len(page_indices), page_chunk_size):
                chunk_page_indices = page_indices[i : i + page_chunk_size]
                idx_cpu = index_k_cpu[buffer_id][i // page_chunk_size]
                assert idx_cpu.shape[0] == len(chunk_page_indices)
                buffer[chunk_page_indices] = idx_cpu.to(
                    buffer.device, non_blocking=True
                )
        torch.cuda.synchronize()

    def state_buf_infos(self):
        # Both PD peers register the same order, so pages move with the generic
        # page path; a 0-row layer (skip-topk) has no item.
        buffers = self._page_buffers()
        data_ptrs = [buf.data_ptr() for buf in buffers]
        data_lens = [buf.nbytes for buf in buffers]
        item_lens = [0 if buf.shape[0] == 0 else buf[0].nbytes for buf in buffers]
        return data_ptrs, data_lens, item_lens
