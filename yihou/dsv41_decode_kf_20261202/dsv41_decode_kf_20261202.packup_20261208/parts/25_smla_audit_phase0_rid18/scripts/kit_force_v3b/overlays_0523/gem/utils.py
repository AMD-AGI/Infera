# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Mooncake-specific utilities for custom memory pool management."""

import logging
import os
from typing import Any, Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Global constants for custom memory pool types
SUPPORTED_MOONCAKE_CUSTOM_MEM_POOL_TYPES = [
    "NVLINK",
    "BAREX",
    "INTRA_NODE_NVLINK",
    "AMD_GEM",
]

# AMD_GEM: KV pools in amdgpu GEM buffer objects through Infera's libhip_gem_alloc.so
# (a CUDAPluggableAllocator backend that must also be in LD_PRELOAD). amdgpu-dkms
# 6.16 .. 7.1 charges a KFD BO pinned by an RDMA NIC through dma-buf twice in the KFD
# limit; a GEM BO imported into the process is charged once. Mirrors
# infera.engine.vllm.gem_mooncake (vLLM). Never falls back to the default pool.
AMD_GEM_ALLOCATOR_ENV = "INFERA_AMD_GEM_ALLOCATOR"
_amd_gem_allocator = None


def _get_amd_gem_allocator():
    global _amd_gem_allocator
    if _amd_gem_allocator is None:
        so = os.environ.get(AMD_GEM_ALLOCATOR_ENV)
        if not so:
            raise RuntimeError(
                "SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM needs "
                f"{AMD_GEM_ALLOCATOR_ENV}=<path to libhip_gem_alloc.so>"
            )
        if so not in os.environ.get("LD_PRELOAD", ""):
            raise RuntimeError(
                f"{AMD_GEM_ALLOCATOR_ENV}={so} must also be in LD_PRELOAD"
            )
        _amd_gem_allocator = torch.cuda.memory.CUDAPluggableAllocator(
            so, "hip_gem_alloc", "hip_gem_free"
        )
        logger.info("AMD_GEM: KV cache allocated from amdgpu GEM BOs (%s)", so)
    return _amd_gem_allocator


def _cuda_expandable_segments_enabled() -> Optional[str]:
    """Return the allocator env var that enables CUDA expandable segments."""
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        for field in os.environ.get(var, "").split(","):
            key, _, value = field.partition(":")
            if key.strip() == "expandable_segments" and value.strip().lower() == "true":
                return var
    return None


def _validate_efa_allocator_compatibility(
    enable_custom_mem_pool: bool, custom_mem_pool_type: Optional[str]
) -> None:
    """Reject CUDA VMM allocators unsupported by the current libfabric EFA path."""
    if envs.MOONCAKE_PROTOCOL.get().lower() != "efa":
        return

    if enable_custom_mem_pool and custom_mem_pool_type in ("NVLINK", "BAREX"):
        raise ValueError(
            f"SGLANG_MOONCAKE_CUSTOM_MEM_POOL={custom_mem_pool_type} is "
            "incompatible with MOONCAKE_PROTOCOL=efa. Mooncake custom memory "
            "pools use CUDA VMM allocations, which the current libfabric EFA "
            "provider cannot transfer. Unset SGLANG_MOONCAKE_CUSTOM_MEM_POOL."
        )

    expandable_segments_var = _cuda_expandable_segments_enabled()
    if expandable_segments_var is not None:
        raise ValueError(
            f"{expandable_segments_var} enables expandable_segments, which is "
            "incompatible with MOONCAKE_PROTOCOL=efa because the current "
            "libfabric EFA provider cannot transfer CUDA VMM allocations. "
            "Disable expandable_segments."
        )


def init_mooncake_custom_mem_pool(
    device: str,
) -> Tuple[bool, Optional[Any], Optional[str]]:
    """
    Initialize custom memory pool based on environment variable.

    Args:
        device: The device to allocate memory on

    Returns:
        Tuple of (enable_custom_mem_pool, custom_mem_pool, custom_mem_pool_type)
    """
    enable_custom_mem_pool, custom_mem_pool_type = (
        check_mooncake_custom_mem_pool_enabled()
    )

    custom_mem_pool = None

    if enable_custom_mem_pool:
        try:
            # TODO(shangming): abstract custom allocator class for more backends
            if custom_mem_pool_type == "NVLINK":
                from mooncake.allocator import NVLinkAllocator

                allocator = NVLinkAllocator.get_allocator(device)
            elif custom_mem_pool_type == "BAREX":
                from mooncake.allocator import BarexAllocator

                allocator = BarexAllocator.get_allocator(device)
            elif custom_mem_pool_type == "INTRA_NODE_NVLINK":
                return False, None, None
            elif custom_mem_pool_type == "AMD_GEM":
                allocator = _get_amd_gem_allocator()
            else:
                # This should not happen due to the enable_custom_mem_pool check above
                raise ValueError(
                    f"Unsupported custom mem pool type: {custom_mem_pool_type}"
                )

            # MemPool binds to the current device; on a non-main thread (e.g.
            # PD bootstrap) that is device 0, so ranks on other GPUs hit the
            # CUDACachingAllocator use_count assert in use_mem_pool().
            with torch.cuda.device(device):
                custom_mem_pool = torch.cuda.MemPool(allocator.allocator())
            logger.debug(
                f"Initialized custom memory pool: {custom_mem_pool_type} on device {device}"
            )
        except ImportError as e:
            if custom_mem_pool_type == "AMD_GEM":
                raise
            logger.warning(
                f"Failed to import mooncake allocator for {custom_mem_pool_type}: {e}. "
                f"Falling back to default memory pool."
            )
            enable_custom_mem_pool = False
            custom_mem_pool = None
            custom_mem_pool_type = None
        except Exception as e:
            if custom_mem_pool_type == "AMD_GEM":
                raise
            logger.error(
                f"Failed to initialize custom memory pool {custom_mem_pool_type}: {e}. "
                f"Falling back to default memory pool."
            )
            enable_custom_mem_pool = False
            custom_mem_pool = None
            custom_mem_pool_type = None
    else:
        return False, None, None

    return enable_custom_mem_pool, custom_mem_pool, custom_mem_pool_type


def check_mooncake_custom_mem_pool_enabled() -> Tuple[bool, Optional[str]]:
    """
    Check if custom memory pool is enabled without importing allocators.

    Returns:
        Tuple of (enable_custom_mem_pool, custom_mem_pool_type)
    """
    custom_mem_pool_type = envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL.get()

    if custom_mem_pool_type is not None:
        # Handle boolean True as NVLINK
        if custom_mem_pool_type.lower() == "true":
            custom_mem_pool_type = "NVLINK"
        enable_custom_mem_pool = (
            custom_mem_pool_type in SUPPORTED_MOONCAKE_CUSTOM_MEM_POOL_TYPES
        )
    else:
        enable_custom_mem_pool = False
        custom_mem_pool_type = None

    return enable_custom_mem_pool, custom_mem_pool_type
