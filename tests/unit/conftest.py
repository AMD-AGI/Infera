###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Unit-test configuration."""

from __future__ import annotations

import pytest

# Switches the code reads from the environment that change what unrelated tests see:
# INFERA_VLLM_MOONCAKE_SERIAL=1 makes parse_server_args refuse the default nats transport and
# the vLLM Mooncake protocol serial; INFERA_VLLM_DP_ENGINE_LB=1 changes a decode's DP identity.
# A shell that exports them must not fail the suite; tests that need one set it themselves.
_ROUTING_ENV = ("INFERA_VLLM_MOONCAKE_SERIAL", "INFERA_VLLM_DP_ENGINE_LB")


@pytest.fixture(autouse=True)
def _no_routing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ROUTING_ENV:
        monkeypatch.delenv(name, raising=False)
