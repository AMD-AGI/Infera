"""PROTECTED baseline: SGLang 5d521f0d2a hip_flash_mla.aiter_sparse_decode_fwd, installed image packages."""
from sglang.srt.layers.attention.hip_flash_mla import aiter_sparse_decode_fwd


def entry(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache, extra_indices_in_kvcache,
          topk_length=None, extra_topk_length=None):
    out, _ = aiter_sparse_decode_fwd(q=q, k_cache=k_cache, indices=indices, attn_sink=attn_sink,
                                     softmax_scale=softmax_scale, extra_k_cache=extra_k_cache,
                                     extra_indices_in_kvcache=extra_indices_in_kvcache, topk_length=topk_length,
                                     extra_topk_length=extra_topk_length)
    return out
