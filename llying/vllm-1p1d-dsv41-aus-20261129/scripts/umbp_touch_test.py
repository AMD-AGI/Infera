#!/usr/bin/env python3
"""CPU unit test of instr/umbp_touch_gpu_hits.py (vllm#70776 backport) on stand-in classes. No vLLM, no GPU, no MORI.

  python3 -I w/scripts/umbp_touch_test.py

Checks: off unless enabled; an admitted request's GPU-hit blocks are queued tail first, every block once, NULL blocks
skipped; 5 s dedup; one touch in flight with later keys waiting; a runtime without touch disables the option; the
standalone handle uses batch_touch, falls back to batch_exists only with VPD_UMBP_TOUCH_VIA_LOOKUP=1, else returns None.
"""

import os
import sys
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "instr"))
os.environ.pop("VPD_UMBP_TOUCH", None)
import umbp_touch_gpu_hits as T  # noqa: E402

NULL = 0


class Logger:
    def warning(self, *a):
        self.last = a


class Base:
    """The parts of UMBPStoreConnectorScheduler the patch reads."""

    def __init__(self, vllm_config, runtime=None):
        self.store_enabled = True
        self.codec = object()
        self.topology = None
        self.hash_block_size = 128
        self.group_block_sizes = {0: 128}
        self._boundary_handoff_groups = frozenset()
        self.kv_cache_config = types.SimpleNamespace(prefix_cacheable_group_ids=[0])
        self.runtime = runtime
        self.allocs = []

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.allocs.append(request.request_id)

    def build_connector_meta(self, scheduler_output):
        return "meta"

    def request_finished(self, request, block_ids):
        return False, None

    def reset_store(self):
        return True

    def _store_mask(self, request, group_id, indices):
        return None

    def _object_hash_at_token_end(self, hashes, token_end):
        return hashes[token_end // 128 - 1]


def make_mod():
    return types.SimpleNamespace(UMBPStoreConnectorScheduler=type("S", (Base,), {}), logger=Logger(),
                                 NULL_BLOCK_ID=NULL,
                                 _rank_keys=lambda codec, topo, h, g: (f"r0:{h}", f"r1:{h}"))


class Blocks:
    def __init__(self, ids):
        self.ids = ids

    def get_block_ids(self, group_ids):
        return (self.ids,)


class Runtime:
    def __init__(self, can=True):
        self.can = can
        self.calls = []
        self.futures = []

    def touch_async(self, keys):
        if not self.can:
            return None
        self.calls.append(list(keys))
        f = Future()
        self.futures.append(f)
        return f


def cfg(extra=None):
    return types.SimpleNamespace(kv_transfer_config=types.SimpleNamespace(kv_connector_extra_config=extra or {}))


def req(rid, n):
    return types.SimpleNamespace(request_id=rid, block_hashes=[f"{rid}h{i}" for i in range(n)])


class Touch(unittest.TestCase):
    def setUp(self):
        self.mod = make_mod()
        T._patch_sched(self.mod)
        self.S = self.mod.UMBPStoreConnectorScheduler
        T._probed[0] = True  # no MORI here

    def test_off_by_default(self):
        s = self.S(cfg(), Runtime())
        r = req("a", 4)
        s.get_num_new_matched_tokens(r, 512)
        s.update_state_after_alloc(r, Blocks([5, 6, 7, 8]), 0)
        s.build_connector_meta(types.SimpleNamespace(finished_req_ids=set()))
        self.assertEqual(s.runtime.calls, [])
        self.assertEqual(s.allocs, ["a"])

    def test_queue_tail_first_dedup_inflight_and_disable(self):
        rt = Runtime()
        s = self.S(cfg({"touch_gpu_hits": True}), rt)
        out = types.SimpleNamespace(finished_req_ids=set())
        r = req("a", 6)
        s.get_num_new_matched_tokens(r, 3 * 128 + 5)  # 3 full blocks of GPU hit
        s.update_state_after_alloc(r, Blocks([5, NULL, 7, 8, 9, 10]), 0)
        self.assertEqual(s.build_connector_meta(out), "meta")
        self.assertEqual(rt.calls, [["r0:ah2", "r1:ah2", "r0:ah0", "r1:ah0"]])  # tail first, NULL block skipped
        # same blocks again within 5 s: deduped; a new request's keys wait behind the in-flight touch
        s.get_num_new_matched_tokens(r, 3 * 128)
        s.update_state_after_alloc(r, Blocks([5, NULL, 7]), 0)
        r2 = req("b", 2)
        s.get_num_new_matched_tokens(r2, 256)
        s.update_state_after_alloc(r2, Blocks([11, 12]), 0)
        s.build_connector_meta(out)
        self.assertEqual(len(rt.calls), 1)
        rt.futures[0].set_result(4)
        s.build_connector_meta(out)
        self.assertEqual(rt.calls[1], ["r0:bh1", "r1:bh1", "r0:bh0", "r1:bh0"])
        # no GPU hit -> nothing
        r3 = req("c", 2)
        s.get_num_new_matched_tokens(r3, 0)
        s.update_state_after_alloc(r3, Blocks([13, 14]), 0)
        self.assertEqual(s._touch_pending, [])
        # a runtime that cannot touch disables the option
        s2 = self.S(cfg({"touch_gpu_hits": True}), Runtime(can=False))
        s2.get_num_new_matched_tokens(r, 256)
        s2.update_state_after_alloc(r, Blocks([5, 6]), 0)
        s2.build_connector_meta(out)
        self.assertFalse(s2._touch_enabled)


class Standalone(unittest.TestCase):
    def _mod(self):
        class Pool(ThreadPoolExecutor):
            def __init__(self, n, name):
                super().__init__(n)

        class H:
            _close_timeout_s = 1.0

            def close(self):
                self.closed = True

            def _leave_open(self, reason):
                self.left = reason

        m = types.SimpleNamespace(_StandaloneSchedulerHandle=H, _DaemonTransferPool=Pool,
                                  wait_futures=lambda fs, timeout: None)
        T._patch_standalone(m)
        return m

    def test_batch_touch_and_fallback(self):
        m = self._mod()
        h = m._StandaloneSchedulerHandle()
        h._client = types.SimpleNamespace(batch_touch=lambda keys: len(keys) - 1)
        self.assertEqual(h.touch_async(["a", "b", "c"]).result(), 2)
        h.close()
        h2 = m._StandaloneSchedulerHandle()
        h2._client = types.SimpleNamespace(batch_exists=lambda keys: [True, False])
        T._VIA_LOOKUP = False
        self.assertIsNone(h2.touch_async(["a", "b"]))
        T._VIA_LOOKUP = True
        try:
            self.assertEqual(h2.touch_async(["a", "b"]).result(), 1)
        finally:
            T._VIA_LOOKUP = False
        h2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
