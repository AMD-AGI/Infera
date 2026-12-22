###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""How the framework running a refinement step turns the model into kernels.

The op graph describes the arithmetic a step must do. The same arithmetic
costs very different time depending on what runs it, and for a dLLM today the
difference is the size of the effect being modelled: a serving engine fuses
q/k/v into one GEMM and gate/up into another, runs each norm and RoPE as one
kernel, and samples with a fused kernel over the logits; the Hugging Face
reference implementations every dLLM ships as run each projection
separately, compute norms and RoPE in FP32 as chains of element-wise kernels,
and sample with an FP32 softmax, a max and a top-k.

``engine`` is the first; ``hf_eager`` is the second, calibrated on MI325X
from a kernel census of LLaDA-8B (``manual/simulation/dllm.md``):

* ``fused_projections=False``: q, k, v, gate and up are separate GEMMs.
* ``elementwise_traffic``: HBM bytes the element-wise chain moves per byte the
  fused op would, from the slope of element-wise time against tokens.
* ``elementwise_kernels_per_layer`` and ``kernel_floor_us``: the kernels that
  chain launches per layer, and what each small one costs regardless of size
  (the intercept of the same fit).
* ``sampler="eager"``: a bf16-to-fp32 cast, softmax and max over the logits,
  18 bytes per logit, instead of two bf16 passes.
* ``attention="fmha_fwd"``: SDPA's forward kernel, which does not split the KV
  across idle CUs the way a decode kernel does (``ops.fmha_fwd_ms``).
* ``kv_append="copy"``: a cached step concatenates its new K and V onto the
  cache, so every layer reads and rewrites the whole cache, not just ``q``
  positions of it.
* ``moe_dispatch="loop_all"``: the reference MoE block (Mixtral, OLMoE,
  Qwen3-MoE) visits every expert in Python, each behind a ``torch.where`` that
  syncs the host, instead of one grouped GEMM per projection. ``loop_touched``
  is DeepSeek's ``moe_infer``: one sync per layer, then only the experts that
  got tokens. Each visit to an expert with tokens costs ``expert_iter_us``
  beyond its GEMMs' arithmetic, and a ``loop_all`` visit to one without costs
  its sync; both measured by ``bench/dllm/moe_loop.py``, not fitted to a model.
  ``dense_all`` is what a static-graph export does to stay free of host loops:
  every expert runs on every token as one wide GEMM per projection and the
  routing weights zero the unselected ones -- ``experts / top-k`` times the
  arithmetic, no dispatch, no syncs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .ops import ATTENTION, ATTN_BLOCK, GEMM, MEMORY, Op

# ``host``: the step's graph ends at the logits and the sampler runs on the CPU
# (a compiled static forward driven by a Python denoising loop); its cost is the
# runtime's ``host_step_ms``.
SAMPLERS = ("fused", "eager", "host")
ATTENTIONS = ("flash", "fmha_fwd")
KV_APPENDS = ("inplace", "copy")
MOE_DISPATCHES = ("grouped", "loop_all", "loop_touched", "dense_all")
# Per visit to an expert some token reached, beyond the GEMMs' arithmetic, on
# MI325X (bench/dllm/moe_loop.py: medians over 64-256 experts, 4-16k tokens).
_EXPERT_ITER_US = {"grouped": 0.0, "loop_all": 110.0, "loop_touched": 47.5}
# A loop_all visit to an expert no token reached: its torch.where and sync alone.
_EMPTY_VISIT_US = 55.0
# Bytes per logit. The graph's sampler is two bf16 passes (confidence, then
# argmax); the eager one reads the bf16 logits, writes and reads an fp32 copy,
# writes and reads the softmax and reads it again for the max.
_SAMPLER_BYTES = {"fused": 4.0, "eager": 2.0 + 4.0 + 4.0 + 4.0 + 4.0, "host": 0.0}
_SAMPLER_KERNELS = 5
# Ops the element-wise chain multiplies; the sampler, casts and the embedding
# gather are priced on their own terms.
_NORMS = {"attn_norm", "mlp_norm", "qk_norm", "final_norm"}
_CHAIN = {
    "attn_norm",
    "qk_norm",
    "rope",
    "attn_residual",
    "mlp_norm",
    "mlp_residual",
    "mlp_act",
    "expert_act",
    "final_norm",
}


@dataclass(frozen=True)
class RuntimeConfig:
    name: str = "engine"
    fused_projections: bool = True
    elementwise_traffic: float = 1.0
    # 0 = one kernel per element-wise op in the graph.
    elementwise_kernels_per_layer: float = 0.0
    # Per-kernel cost of the element-wise chain; None = the hardware's launch.
    kernel_floor_us: float | None = None
    # Kernels one RMSNorm launches when it is not fused (pow, mean, rsqrt, scale and the
    # casts around them). 0 = norms share ``elementwise_kernels_per_layer`` with the rest of
    # the chain; > 0 = they are counted per norm and that budget covers the other ops only,
    # so a model with q/k norms launches more kernels a layer than one without.
    norm_kernels: float = 0.0
    sampler: str = "fused"
    attention: str = "flash"
    kv_append: str = "inplace"
    moe_dispatch: str = "grouped"
    # None = the measured cost for ``moe_dispatch``.
    expert_iter_us: float | None = None
    # Fractions of the peak matrix rate and peak bandwidth the runtime's GEMM kernels reach,
    # from GEMM probes on the target (a compute-bound and a bandwidth-bound shape). Every
    # GEMM takes at least as long as either bound at them; each 0 = no such bound.
    gemm_compute_eff: float = 0.0
    gemm_mem_eff: float = 0.0
    # One router top-k kernel, when the runtime's is slow enough to matter on its own; per
    # call, ``DLLMModelSpec.router_topk_calls`` per MoE layer. 0 = inside the router's cost.
    router_topk_us: float = 0.0
    # Host side of an engine that launches each kernel from Python (no graph capture): issuing
    # one op of the graph costs ``host_us_per_op`` of CPU time, overlapped with the GPU, so a
    # stage takes the larger of the two; every step also pays ``host_step_ms`` serially
    # (scheduling plus the device-to-host sync a dLLM needs to decide which positions are
    # done). Both 0 = the GPU alone sets the time (graph-captured engines).
    host_us_per_op: float = 0.0
    host_step_ms: float = 0.0
    # Engine-core work per step that tensor parallelism does not divide and that runs
    # overlapped with the GPU (async scheduling): ``host_base_ms`` plus ``host_us_per_seq``
    # per sequence in the rank's step -- per-canvas scheduling, unmasking bookkeeping and
    # output processing in the engine process. A step takes at least this long. Each
    # attention-DP rank has its own engine core, so under DP it is per rank. Both 0 = no such
    # floor.
    host_base_ms: float = 0.0
    host_us_per_seq: float = 0.0
    # Kernel-efficiency factors of a specific engine build (measured time / modeled time, per
    # category): attention, MoE expert GEMMs, other GEMMs, everything else. 1.0 = as modeled.
    scale_attention: float = 1.0
    scale_moe: float = 1.0
    scale_gemm: float = 1.0
    scale_other: float = 1.0
    # Expert-parallel capacity buffers (vLLM + MoRI with the non-AITER Triton experts): the
    # dispatch hands the experts a buffer of ep x ``max_num_batched_tokens`` rows and the
    # expert path works on all of them, padding included, so every step pays
    # ``moe_capacity_us_per_row`` per capacity row whatever the load. Applies only with
    # ``CommConfig.ep_backend == "mori"``; 0 = off. The default cost is an MI355X /
    # DiffusionGemma / vLLM fit (2.52e-5 s per row per request at ~15.3 denoising steps) and
    # is profile-specific: refit per engine build and model.
    max_num_batched_tokens: int = 0
    moe_capacity_us_per_row: float = 1.65

    def __post_init__(self) -> None:
        if self.moe_dispatch not in MOE_DISPATCHES:
            raise ValueError(f"[dllm-sim] moe_dispatch must be one of {MOE_DISPATCHES}")
        if self.sampler not in SAMPLERS:
            raise ValueError(f"[dllm-sim] sampler must be one of {SAMPLERS}")
        if self.attention not in ATTENTIONS:
            raise ValueError(f"[dllm-sim] attention must be one of {ATTENTIONS}")
        if self.kv_append not in KV_APPENDS:
            raise ValueError(f"[dllm-sim] kv_append must be one of {KV_APPENDS}")
        if self.elementwise_traffic <= 0:
            raise ValueError("[dllm-sim] elementwise_traffic must be > 0")
        if min(self.host_us_per_op, self.host_step_ms, self.host_base_ms, self.host_us_per_seq) < 0:
            raise ValueError("[dllm-sim] host terms must be >= 0")
        if self.max_num_batched_tokens < 0 or self.moe_capacity_us_per_row < 0:
            raise ValueError(
                "[dllm-sim] max_num_batched_tokens and moe_capacity_us_per_row must be >= 0"
            )


RUNTIMES = {
    "engine": RuntimeConfig(),
    "hf_eager": RuntimeConfig(
        name="hf_eager",
        fused_projections=False,
        elementwise_traffic=4.85,
        elementwise_kernels_per_layer=34.3,
        kernel_floor_us=4.4,
        sampler="eager",
        attention="fmha_fwd",
        kv_append="copy",
        moe_dispatch="loop_all",
    ),
    # SGLang dLLM path on ROCm (MI355X, v0.5.23 dev 2026-11-22): no CUDA graphs, Triton
    # attention, one Python launch per kernel. Host terms fitted leave-one-model-out on
    # LLaDA2.2-mini / SDAR-8B request latency (0.7-1.3% MAPE on the held-out model); a canvas
    # model (DiffusionGemma) needs ~2x the per-position term.
    "sglang_dllm_rocm": RuntimeConfig(
        name="sglang_dllm_rocm", host_us_per_op=55.0, host_step_ms=1.0
    ),
    # The HIP execution provider (ROCm/hip-ep) on gfx1151 (Strix Halo, Windows): the model
    # compiled from PyTorch to one static forward, the denoising loop and its sampler in
    # Python on the host. Structure from HIP EP's per-op profile (``HIPDNN_EP_PERF=1``) on
    # Qwen2.5-0.5B and SDAR-8B: every projection its own GEMM, an RMSNorm ~9.7 kernels
    # (pow, mean, div, casts, scale), the rest of a layer's element-wise chain (RoPE, masks,
    # residuals, SwiGLU) ~29, attention as matmul / softmax / matmul, a densified MoE.
    # See ``manual/simulation/dllm.md``, "Validation on gfx1151".
    "hip_ep": RuntimeConfig(
        name="hip_ep",
        fused_projections=False,
        elementwise_kernels_per_layer=29.0,
        norm_kernels=9.7,
        # Fitted on Qwen2.5-0.5B and SDAR-8B forwards (seq 64-512, bench/dllm/hip_ep_fit.py,
        # 9% MAPE; LLaDA2-mini held out at -12 / -18%). The fixed cost of a session run fits
        # to 0: input upload and launch are inside the per-kernel floor.
        kernel_floor_us=3.75,
        host_step_ms=0.0,
        sampler="host",
        moe_dispatch="dense_all",
        # GEMM probes through the same runtime: 22.4 TFLOP/s on 4096^3 bf16 (37.7% of 59.4)
        # and 166 GB/s on a 1 x 28672 x 8192 GEMV (65% of 256), measured, not fitted.
        gemm_compute_eff=0.377,
        gemm_mem_eff=0.65,
        # hip-ep's fp32 top_k over a [tokens, experts] score: 9.8 ms a call at 64 and at 128
        # tokens on LLaDA2-mini (372 ms over 38 calls), measured rather than fitted.
        router_topk_us=9800.0,
    ),
    # vLLM nightly (eff4de9) DiffusionGemma path on MI355X: graph-captured (no host term);
    # per-category kernel efficiency from a torch trace at 8 concurrent canvases (Triton
    # unified attention ~12x the FA tile model).
    "vllm_dllm_rocm": RuntimeConfig(
        name="vllm_dllm_rocm",
        scale_attention=11.7,
        scale_moe=0.98,
        scale_gemm=1.38,
        scale_other=3.15,
    ),
}


def get_runtime(r: str | RuntimeConfig | dict | None) -> RuntimeConfig:
    if r is None:
        return RUNTIMES["engine"]
    if isinstance(r, RuntimeConfig):
        return r
    if isinstance(r, dict):
        d = dict(r)
        base = RUNTIMES.get(str(d.pop("preset", d.get("name", "engine"))), RuntimeConfig())
        return replace(base, **d)
    if r not in RUNTIMES:
        raise ValueError(f"[dllm-sim] unknown runtime {r!r}; known: {', '.join(RUNTIMES)}")
    return RUNTIMES[r]


def _split(op: Op, parts: list[tuple[str, float]]) -> list[Op]:
    """``op`` as separate GEMMs along N, in the given shares of its width."""
    m, n, k, b = op.gemm
    out = []
    for name, share in parts:
        ni = max(1, round(n * share))
        f = ni / n
        out.append(
            replace(
                op,
                name=name,
                flops=op.flops * f,
                # Each reads the whole activation and its slice of the weight.
                bytes_read=(op.bytes_read - m * k * 2.0) * f + m * k * 2.0,
                bytes_written=op.bytes_written * f,
                gemm=(m, ni, k, b),
            )
        )
    return out


def apply_runtime(
    ops: list[Op],
    rt: RuntimeConfig,
    *,
    heads: int,
    kv_heads: int,
    layers: int,
    experts: float = 0.0,
    touched: float = 0.0,
    topk_calls: int = 1,
) -> list[Op]:
    """``experts`` and ``touched``: this rank's experts per MoE layer, and how
    many of them the step's tokens reach."""
    if rt == RUNTIMES["engine"]:
        return ops
    ops = _scale(ops, rt)
    if rt.gemm_compute_eff or rt.gemm_mem_eff:
        eff = (rt.gemm_compute_eff, rt.gemm_mem_eff)
        ops = [replace(o, gemm_eff=eff) if o.kind == GEMM else o for o in ops]
    out: list[Op] = []
    for op in ops:
        if not rt.fused_projections and op.kind == GEMM and op.gemm is not None:
            if op.name == "qkv_proj":
                tot = heads + 2 * kv_heads
                out += _split(
                    op,
                    [
                        ("q_proj", heads / tot),
                        ("k_proj", kv_heads / tot),
                        ("v_proj", kv_heads / tot),
                    ],
                )
                continue
            if op.name in ("up_gate_proj", "shared_up_gate"):
                out += _split(op, [(op.name + ".gate", 0.5), (op.name + ".up", 0.5)])
                continue
        out.append(op)
        if op.kind == ATTENTION and op.attn is not None:
            if rt.attention != "flash":
                op.attn_kernel = rt.attention
            batch, _h, q, kv, hd, kvh, _c = op.attn
            if rt.kv_append == "copy" and kv > q:
                per_tok = op.kv_bytes_per_token or kvh * 2 * hd * 2.0
                cache = batch * kv * per_tok
                out.append(
                    Op(
                        "kv_append",
                        MEMORY,
                        bytes_read=cache,
                        bytes_written=cache,
                        count=op.count,
                        group=ATTN_BLOCK,
                        overhead_us=2 * rt.kernel_floor_us if rt.kernel_floor_us else None,
                    )
                )
    chain = [o for o in out if o.kind == MEMORY and o.name in _CHAIN]
    spread = [o for o in chain if not (rt.norm_kernels and o.name in _NORMS)]
    per_layer = sum(o.count for o in spread) / max(1, layers)
    kernels = (
        rt.elementwise_kernels_per_layer / per_layer
        if rt.elementwise_kernels_per_layer and per_layer
        else 1.0
    )
    for o in chain:
        o.bytes_read *= rt.elementwise_traffic
        o.bytes_written *= rt.elementwise_traffic
        if rt.kernel_floor_us is not None:
            n = kernels
            if rt.norm_kernels and o.name in _NORMS:  # q and k are normed separately
                n = rt.norm_kernels * (2 if o.name == "qk_norm" else 1)
            o.overhead_us = rt.kernel_floor_us * n
    if rt.sampler == "host":
        out = [o for o in out if o.name != "unmask_select"]
    for o in out:
        if o.name == "unmask_select":
            o.bytes_read *= _SAMPLER_BYTES[rt.sampler] / _SAMPLER_BYTES["fused"]
            if rt.sampler == "eager" and rt.kernel_floor_us is not None:
                o.overhead_us = rt.kernel_floor_us * _SAMPLER_KERNELS
    router = next((o for o in out if o.name == "router"), None)
    if rt.router_topk_us and router is not None:
        out.append(
            Op(
                "router_topk",
                MEMORY,
                count=router.count,
                group=router.group,
                overhead_us=rt.router_topk_us * topk_calls,
            )
        )
    up = next((o for o in out if o.name.startswith("expert_up_gate")), None)
    if rt.moe_dispatch in ("loop_all", "loop_touched") and up is not None and experts:
        hit = min(experts, max(1.0, touched))
        per = _EXPERT_ITER_US[rt.moe_dispatch] if rt.expert_iter_us is None else rt.expert_iter_us
        us = hit * per
        if rt.moe_dispatch == "loop_all":
            us += (experts - hit) * _EMPTY_VISIT_US
        out.append(Op("expert_loop", MEMORY, count=up.count, group=up.group, overhead_us=us))
    return out


def _scale(ops: list[Op], rt: RuntimeConfig) -> list[Op]:
    """Per-category engine efficiency (``scale_*``); identity when all are 1."""
    from .ops import MOE_MLP

    if (rt.scale_attention, rt.scale_moe, rt.scale_gemm, rt.scale_other) == (1.0, 1.0, 1.0, 1.0):
        return ops

    def f(op: Op) -> float:
        if op.kind == ATTENTION:
            return rt.scale_attention
        if op.kind == GEMM:
            return rt.scale_moe if op.group == MOE_MLP else rt.scale_gemm
        return rt.scale_other

    return [replace(op, time_scale=op.time_scale * f(op)) for op in ops]
