###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The GEM-backed MooncakeConnector: upstream behaviour without
``INFERA_AMD_GEM_ALLOCATOR``, a pluggable-allocator pool with it. A stub
upstream connector and a stub ``torch.cuda`` stand in, so this runs without
vLLM or a GPU."""

from __future__ import annotations

import importlib
import sys
import types

import pytest

UPSTREAM = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"


class _Upstream:
    def get_mem_pool_context(self):
        return "upstream"


@pytest.fixture
def gem(monkeypatch: pytest.MonkeyPatch):
    parts = UPSTREAM.split(".")
    for i in range(1, len(parts)):
        monkeypatch.setitem(sys.modules, ".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
    upstream = types.ModuleType(UPSTREAM)
    upstream.MooncakeConnector = _Upstream
    monkeypatch.setitem(sys.modules, UPSTREAM, upstream)

    calls: list[tuple] = []

    class _Allocator:
        def __init__(self, so, alloc, free):
            calls.append(("allocator", so, alloc, free))

        def allocator(self):
            return "raw"

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda.memory, "CUDAPluggableAllocator", _Allocator)
    monkeypatch.setattr(torch.cuda, "MemPool", lambda raw: ("pool", raw))
    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda pool: ("use", pool))
    monkeypatch.delitem(sys.modules, "infera.engine.vllm.gem_mooncake", raising=False)
    module = importlib.import_module("infera.engine.vllm.gem_mooncake")
    monkeypatch.setattr(module.MooncakeConnector, "_gem_pool", None)
    return module, calls


def test_unset_allocator_keeps_upstream(gem, monkeypatch: pytest.MonkeyPatch) -> None:
    module, calls = gem
    monkeypatch.delenv(module.ALLOCATOR_ENV, raising=False)
    assert module.MooncakeConnector().get_mem_pool_context() == "upstream"
    assert calls == []


def test_allocator_must_be_preloaded(gem, monkeypatch: pytest.MonkeyPatch) -> None:
    module, _ = gem
    monkeypatch.setenv(module.ALLOCATOR_ENV, "/opt/infera-gem/libhip_gem_alloc.so")
    monkeypatch.setenv("LD_PRELOAD", "")
    with pytest.raises(RuntimeError, match="LD_PRELOAD"):
        module.MooncakeConnector().get_mem_pool_context()


def test_allocator_pool_is_built_once(gem, monkeypatch: pytest.MonkeyPatch) -> None:
    module, calls = gem
    so = "/opt/infera-gem/libhip_gem_alloc.so"
    monkeypatch.setenv(module.ALLOCATOR_ENV, so)
    monkeypatch.setenv("LD_PRELOAD", so)
    connector = module.MooncakeConnector()
    assert connector.get_mem_pool_context() == ("use", ("pool", "raw"))
    assert connector.get_mem_pool_context() == ("use", ("pool", "raw"))
    assert calls == [("allocator", so, "hip_gem_alloc", "hip_gem_free")]
