"""Declare vLLM's OffloadingConnector a canonical-KV restorer (needed with DSV4.1's fp8_e4m3 KV cache on ROCm).

DeepSeek-V4.1 on gfx950 with --kv-cache-dtype fp8_e4m3 needs the aiter Triton sparse MLA kernel, which vLLM turns off
when any KV connector "may load non-canonical KV" (models/deepseek_v41/amd/rocm.py _aiter_sparse_mla_enabled); the
engine then refuses to start. MultiConnector asks each child's only_restores_canonical_kv(); the Infera Mooncake
subclass and UMBP say yes, the OffloadingConnector keeps the base class's False. Its CPU tier only stores whole blocks
this engine's own cache writer produced and restores them into the same layout, which is the contract the flag states
(base.py only_restores_canonical_kv), so this module returns True for it.

Loaded through offload_canonical.pth; does nothing unless VPD_OFFLOAD_CANONICAL=1.
"""

import os
import sys

_ON = os.environ.get("VPD_OFFLOAD_CANONICAL") == "1"
_TARGET = "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector"


def _patch(m):
    m.OffloadingConnector.only_restores_canonical_kv = classmethod(lambda cls, kv_transfer_config: True)
    sys.stderr.write(f"[offload_canonical] patched {_TARGET}.OffloadingConnector in pid {os.getpid()}\n")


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
                    sys.stderr.write(f"[offload_canonical] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
