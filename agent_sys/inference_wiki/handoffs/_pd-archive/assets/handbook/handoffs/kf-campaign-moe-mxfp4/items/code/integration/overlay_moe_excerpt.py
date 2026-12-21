# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Excerpt of the decode overlay package (__init__.py) that routes sglang's aiter MoE runner to the KF candidate.

Verbatim logic for the MoE part plus the shared helpers it uses; the module-import hook that calls _patch_moe when
`sglang.srt.layers.moe.moe_runner.aiter` is imported, and the other kernels' patches, are omitted
(full overlay: handoff:kf-overlay-integration). Names follow the redacted catalog naming (package `infera_kernels`,
switches INFERA_KERNEL_<K>, log prefix [infera-kernels]); the original names carried a personal prefix.
Activation: PYTHONPATH=<overlay> INFERA_KERNEL_MOE=1 on the decode leg.
The candidate file kf_moe.py = campaign commit 9cd51e60 (iter 14), byte-identical copy.
"""

import importlib.util
import os
import sys

_CHECK = os.environ.get("INFERA_KERNEL_CHECK", "1") == "1"
_HERE = os.path.dirname(os.path.abspath(__file__))
_stats = {}
FORCE_ORIG = False  # tests: route every call to the original (kernel-level A/B in one process)
_disabled = set()  # kernels whose KF path raised once: original from then on


def _guard(kind, fn, fallback):
    """Run the KF path; on any exception log it once, disable this kernel and run the original."""
    try:
        return fn()
    except Exception as e:
        _disabled.add(kind)
        log(f"KF {kind} RAISED {type(e).__name__}: {e} -> disabled, using the original from now on")
        return fallback()


def log(msg):
    print(f"[infera-kernels] pid={os.getpid()} {msg}", file=sys.stderr, flush=True)


def _count(key, limit=3):
    """True for the first `limit` occurrences of key (keeps the logs short)."""
    n = _stats.get(key, 0) + 1
    _stats[key] = n
    return n <= limit


def _capturing():
    import torch

    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"infera_kernels.{name}", os.path.join(_HERE, f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _snr(ref, x):
    import torch

    ref, x = ref.float(), x.float()
    n = torch.mean((x - ref) ** 2).item()
    s = torch.mean(ref**2).item()
    return 100.0 if n == 0 else 10 * __import__("math").log10(max(s, 1e-30) / n)


# ----------------------------------------------------------------------------------------------------- MoE
MOE_M_LO, MOE_M_HI = (
    97,
    455,
)  # kf_moe validated M range (decode cfg key 97..512; HIP sort M*9 <= 4096)
_kf_moe = None


def _patch_moe(mod):
    cls = mod.AiterRunnerCore
    orig = cls.run
    QT = mod.AiterQuantType
    checked = []

    def run(self, runner_input, quant_info, running_state, hooks=None):
        h = runner_input.hidden_states
        M = h.shape[0]
        kw = dict(quant_info.fused_moe_kwargs or {})
        gate = kw.pop("gate_mode", None)
        try:
            from aiter.ops.flydsl.moe_common import GateMode

            gate_ok = gate in (None, GateMode.SEPARATED.value)
        except Exception:
            gate_ok = False
        ok = (
            not FORCE_ORIG
            and "moe" not in _disabled
            and MOE_M_LO <= M <= MOE_M_HI
            and h.shape[1] == 6144
            and h.dtype.itemsize == 2
            and runner_input.quant_type == QT.PER_1X32
            and quant_info.expert_mask is None
            and runner_input.a1_scale is None
            and quant_info.a13_scale is None
            and quant_info.a2_scale is None
            and quant_info.b13 is None
            and quant_info.b2 is None
            and not quant_info.doweight_stage1
            and quant_info.hidden_pad == 0
            and quant_info.intermediate_pad == 0
            and not kw
            and gate_ok
            and runner_input.num_local_tokens is None
            and runner_input.output_dtype in (None, h.dtype)
            and not self.config.no_combine
            and self.config.activation == "silu"
            and quant_info.swiglu_limit <= 0
            and mod._MOE_SORTING_DISPATCH_POLICY == 2
            and quant_info.w13_weight.shape[0] == 257
            and runner_input.topk_ids.shape[1] == 9
            # sglang 0.5.22 fields (absent on v0.5.21): MORI output arena, fp8-activation (A8W4) MoE
            and getattr(runner_input, "output", None) is None
            and not getattr(quant_info, "fp8_activations", False)
        )
        if _count(f"moe:{ok}:{M}", 1):
            log(
                f"moe M={M} E={quant_info.w13_weight.shape[0]} topk={runner_input.topk_ids.shape[1]} "
                f"qt={runner_input.quant_type} mask={quant_info.expert_mask is not None} kw={sorted((quant_info.fused_moe_kwargs or {}).keys())} "
                f"act={self.config.activation} -> {'KF' if ok else 'orig'}{' (capture)' if _capturing() else ''}"
            )
        if not ok:
            return orig(self, runner_input, quant_info, running_state, hooks)

        def kf():
            global _kf_moe
            if _kf_moe is None:
                _kf_moe = _load("kf_moe")
            return _kf_moe.glm52_moe_mxfp4(
                h,
                quant_info.w13_weight,
                quant_info.w2_weight,
                quant_info.w13_scale,
                quant_info.w2_scale,
                runner_input.topk_weights,
                runner_input.topk_ids,
            )

        out = _guard("moe", kf, lambda: None)
        if out is None:
            return orig(self, runner_input, quant_info, running_state, hooks)
        if _CHECK and not checked and not _capturing():
            checked.append(1)
            try:
                ref = orig(self, runner_input, quant_info, running_state, hooks).hidden_states
                log(f"CHECK moe M={M}: snr(KF vs orig)={_snr(ref, out):.2f} dB")
            except Exception as e:  # a failed comparison must never take the server down
                log(f"CHECK failed: {type(e).__name__}: {e}")
        return mod.AiterRunnerOutput(hidden_states=out)

    cls.run = run
    log("patched AiterRunnerCore.run")
