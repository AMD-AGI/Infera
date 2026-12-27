"""DSV4.1 (ROCm) pipeline parallelism with DSpark: relay the aux hidden states over PP stages (ANALYSIS 8.3).

The DSpark drafter on prefill reads aux hidden states of target layers. With PP, vLLM's runner refuses DSpark unless the
decoder sets supports_aux_hidden_states_over_pp (eagle3_utils.verify_supports_aux_hidden_states_over_pp); the generic
relay (EagleModelMixin slot keys, reserve_aux_intermediate_tensor_slots, the runner's add_upstream_aux_hidden_states)
then needs each non-last stage to put the aux states it captured into its IntermediateTensors, as llama.py does with
pack_local_aux_hidden_states(). DeepseekV4Model captures them in _run_layers (after layer idx when idx + 1 is an aux
layer, i.e. layers start+1 .. end of the stage, the mixin's convention) but returns only hidden_states / pre_mix on a
non-last stage. This module sets the flag, keeps the aux list of the last _run_layers call, and adds it to the
intermediate tensors. The bounded-replay layers only exist on the last stage, so their late aux states need no relay.
The drafter also shares the target's input embedding, which DeepseekV4Model builds only on the first PP rank; like
llama / qwen3 (spec_decode_needs_target_embed), the last rank gets its own copy too (vocab x hidden bf16, ~1.3 GB),
loaded by the usual path since is_pp_missing_parameter() no longer skips it there.

Loaded through dsv41_pp_aux2.pth; does nothing unless VPD_DSV41_PP_AUX2=1.
"""

import os
import sys

_ON = os.environ.get("VPD_DSV41_PP_AUX2") == "1"
_TARGET = "vllm.models.deepseek_v41.amd.model"


def _patch(m):
    from vllm.sequence import IntermediateTensors

    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from vllm.model_executor.models.utils import PPMissingLayer, spec_decode_needs_target_embed

    cls = m.DeepseekV4Model
    cls.supports_aux_hidden_states_over_pp = True
    orig_init = cls.__init__
    orig_run = cls._run_layers
    orig_forward = cls.forward

    def __init__(self, *, vllm_config, prefix=""):
        orig_init(self, vllm_config=vllm_config, prefix=prefix)
        if isinstance(self.embed_tokens, PPMissingLayer) and spec_decode_needs_target_embed(vllm_config):
            config = vllm_config.model_config.hf_config
            self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size,
                                                       quant_config=vllm_config.quant_config,
                                                       prefix=f"{prefix}.embed_tokens")
            sys.stderr.write(f"[dsv41_pp_aux2] pid {os.getpid()}: input embedding on the last PP rank for the drafter\n")

    def _run_layers(self, *args, **kwargs):
        out = orig_run(self, *args, **kwargs)
        self._vpd_pp_aux = out[5]
        return out

    def forward(self, *args, **kwargs):
        self._vpd_pp_aux = []
        out = orig_forward(self, *args, **kwargs)
        if isinstance(out, IntermediateTensors) and self._vpd_pp_aux:
            out.tensors.update(self.pack_local_aux_hidden_states(self._vpd_pp_aux))
        return out

    cls.__init__ = __init__
    cls._run_layers = _run_layers
    cls.forward = forward
    sys.stderr.write(f"[dsv41_pp_aux2] patched {_TARGET}.DeepseekV4Model in pid {os.getpid()}\n")


if _ON:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET:
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            else:
                return None
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[dsv41_pp_aux2] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
