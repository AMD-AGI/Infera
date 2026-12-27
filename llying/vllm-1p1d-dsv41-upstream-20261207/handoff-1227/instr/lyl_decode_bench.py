"""vLLM's DecodeBenchConnector (KV filled with dummy values, no prefill) declared canonical (12-25, scripts/dsweep.sh).

DeepSeek-V4.1 on ROCm keeps the aiter sparse MLA kernel, which --kv-cache-dtype fp8_e4m3 needs, only for connectors that
restore whole canonical blocks; the stock class does not claim it. The dummy values are finite (clamped to the fp8
range), so the kernel's assumption (no NaNs in the cache) holds. For step-time measurements only: outputs are garbage.
LYL_KV_REGISTERS=1 also claims that the connector registers the KV cache, as Mooncake does: vLLM then leaves the
extensible KV cache off, as in the P/D deployment.
12-25 17:4x: the stock fill writes zeros into packed (uint8) caches. DeepSeek-V4.1's index key cache is one: 64 bytes of
MXFP4 values and 4 e8m0 scales a key. With zeros every key of a row scores 0, and top-512 over all-equal scores takes
the kernels' slowest path (sweeps up to cr-DS3-010 / cr-DS2-010 did). Rows of that width now get random codes and
scales of 2^-7..2^7; LYL_INDEX_ZEROS=1 restores the zeros.
Select with "kv_connector": "LylDecodeBenchConnector", "kv_connector_module_path": "lyl_decode_bench".
"""

import logging
import os

import torch

from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.v1 import decode_bench_connector as _dbc
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
)

INDEX_VALUE_BYTES, INDEX_SCALE_BYTES = 64, 4  # head dim 128: MXFP4 values, one e8m0 scale per 32
_stock_values = _dbc.DecodeBenchConnectorWorker._make_fill_values
_seen: set = set()


def _make_fill_values(self, size, device, dtype, fill_mean, fill_std):
    if (
        dtype == torch.uint8
        and len(size) >= 2
        and size[-1] == INDEX_VALUE_BYTES + INDEX_SCALE_BYTES
        and fill_std > 0
        and os.environ.get("LYL_INDEX_ZEROS") != "1"
    ):
        if "index" not in _seen:
            _seen.add("index")
            logging.getLogger("vllm").info("LYL index key fill: random MXFP4 codes for %s", tuple(size))
        out = torch.randint(0, 256, size, dtype=torch.uint8, device=device)
        out[..., INDEX_VALUE_BYTES:] = torch.randint(
            120, 135, (*size[:-1], INDEX_SCALE_BYTES), dtype=torch.uint8, device=device
        )
        return out
    if dtype == torch.uint8 and tuple(size[1:]) not in _seen:
        _seen.add(tuple(size[1:]))
        logging.getLogger("vllm").info("LYL packed cache left at zeros: %s", tuple(size))
    return _stock_values(self, size, device, dtype, fill_mean, fill_std)


_dbc.DecodeBenchConnectorWorker._make_fill_values = _make_fill_values


class LylDecodeBenchConnector(DecodeBenchConnector):
    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config) -> bool:
        return True

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        if os.environ.get("LYL_KV_REGISTERS") == "1":
            return KVCacheAccess.REGISTERS
        return super().kv_cache_access(kv_transfer_config)
