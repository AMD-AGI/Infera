#!/usr/bin/env python3
"""CPU tests of instr/umbp_swa_window.py (option B, analysis/swa-replay-host-tier.zh-CN.md §3, §5.2).
No vLLM, no GPU: stand-in UMBP scheduler / connector classes with the attributes the module touches.

  python3 -I w/scripts/umbp_swa_window_test.py

T1 boundaries and keys; T2 lookup decision (eligible, found, missing, short request, lookup error); T3 core decision
with a stand-in of Scheduler._load_restores_replay_window / _mark_prefix_replay (replay 0 when restored, 128 when not,
fallback after an unmark); T4 load-plan block mapping (null head, null in window -> unmark); T5 store planning (final
chunk only, both boundaries, null window skipped, skip_keys, no KV-event hashes); window lookup prefetched by p_spf's
lookahead peek, and a late lookup (beyond VPD_UMBP_SWA_WINDOW_WAIT_MS) means replay. T3-real runs in the image
(scripts/umbp_swa_window_real_test.py); T6 (numerics with the model) is scripts/umbp_swa_window_t6.py.
"""

import os
import sys
import types
import unittest
from concurrent.futures import Future
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "instr"))
os.environ.pop("VPD_UMBP_SWA_WINDOW", None)
import umbp_swa_window as sw  # noqa: E402

BLOCK, HBS, SWA_BS, WIN = 128, 128, 32, 128
PREFIX_G, SWA_GROUPS = 4, (0, 1, 2, 3)   # as the deployment: 4 SWA groups (block 32), one 128-block prefix group


# ---------------------------------------------------------------- stand-ins

@dataclass(frozen=True)
class LoadBatch:
    keys: list
    block_ids: list
    group_ids: list
    request_id: str

    def __len__(self):
        return len(self.keys)


@dataclass(frozen=True)
class StoreBatch:
    keys: list
    block_ids: list
    group_ids: list
    block_hashes: list
    parent_block_hashes: list
    token_ids: list
    block_sizes: list
    request_id: str

    def __len__(self):
        return len(self.keys)


class Codec:
    def key(self, block_hash, group_id=0):
        return f"ns:g{group_id}:{block_hash.hex()}"


def rank_keys(codec, topology, block_hash, group_id):
    return (codec.key(block_hash, group_id),)


class Group:
    def __init__(self, block_size, replay):
        self.block_size = block_size
        self.prefix_replay_tokens = replay


class KVConfig:
    kv_cache_groups = [Group(SWA_BS, WIN)] * 4 + [Group(BLOCK, 0), Group(8, 0)]
    prefix_cacheable_group_ids = (PREFIX_G,)


class Runtime:
    def __init__(self):
        self.pool = set()
        self.calls = 0
        self.fail = False

    def lookup(self, keys):
        self.calls += 1
        if self.fail:
            raise RuntimeError("pool down")
        return [k in self.pool for k in keys]


class SyncExecutor:
    """Runs submitted calls at once; `hold=True` returns futures that never complete (a busy lookup thread)."""

    def __init__(self, hold=False):
        self.hold = hold
        self.submitted = 0

    def submit(self, fn, *a, **k):
        self.submitted += 1
        f = Future()
        if not self.hold:
            f.set_result(fn(*a, **k))
        return f


class Blocks:
    def __init__(self, tables):
        self.tables = tables

    def get_block_ids(self, group_ids=None):
        return tuple(self.tables[g] for g in group_ids)


class Req:
    def __init__(self, rid, tokens, prompt=None):
        self.request_id = rid
        self.num_tokens = tokens
        self.num_prompt_tokens = tokens if prompt is None else prompt
        # identical prefixes share hashes: hash of block k = content id "c{k}"
        self.block_hashes = [f"c{k}".encode().ljust(32, b"\0") for k in range(tokens // HBS)]


class NewReq:
    def __init__(self, req_id, block_ids):
        self.req_id = req_id
        self.block_ids = block_ids


class Cached:
    req_ids = ()


class SchedOut:
    def __init__(self, new_reqs, finished=()):
        self.scheduled_new_reqs = new_reqs
        self.scheduled_cached_reqs = Cached()
        self.finished_req_ids = set(finished)
        self.kv_connector_block_state = None


def fake_sched_module():
    m = types.ModuleType("fake_umbp_scheduler")
    m._rank_keys = rank_keys

    class UMBPStoreConnectorScheduler:
        def __init__(self, ext_hits=None):
            self.kv_cache_config = KVConfig()
            self.codec = Codec()
            self.topology = None
            self.runtime = Runtime()
            self.hash_block_size = HBS
            self.block_size = BLOCK
            self.num_hash_lookahead_tokens = 0
            self.use_eagle = False
            self.store_enabled = True
            self.lazy_offload = False
            self._pending_loads = {}
            self._requests = {}
            self.ext_hits = ext_hits or {}
            self.meta_store = {}
            self._lookup_executor = SyncExecutor()

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            n = self.ext_hits.get(request.request_id, 0)
            return (n, n > 0)

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            self._requests[request.request_id] = request
            if num_external_tokens > 0:
                (table,) = blocks.get_block_ids(group_ids=[PREFIX_G])
                self._pending_loads[request.request_id] = LoadBatch(
                    [f"pfx{i}" for i in range(2)], table[:2], [PREFIX_G] * 2, request.request_id)

        def build_connector_meta(self, scheduler_output):
            for req in scheduler_output.scheduled_new_reqs:
                r = self._requests[req.req_id]
                self.meta_store[req.req_id] = self._store_plans(
                    r, None, r.num_prompt_tokens, block_ids_override=(req.block_ids[PREFIX_G],), skip_keys=set())
            return self.meta_store

        def _store_plans(self, request, tracker, token_count, block_ids_override=None, skip_keys=None):
            return StoreBatch(["p0"], [1], [PREFIX_G], [b"h"], [None], [()], [BLOCK], request.request_id)

    m.UMBPStoreConnectorScheduler = UMBPStoreConnectorScheduler
    return m


def fake_conn_module():
    m = types.ModuleType("fake_umbp_connector")

    class UMBPStoreConnector:
        def __init__(self, sched):
            self.connector_scheduler = sched

        def get_loaded_kv_cache_group_ids(self, request):
            return (PREFIX_G,)

    m.UMBPStoreConnector = UMBPStoreConnector
    return m


def swa_tables(num_tokens, first_real_token=0):
    """SWA block tables: null (0) below the block holding first_real_token, distinct ids above."""
    n = sw.cdiv(num_tokens, SWA_BS)
    first = first_real_token // SWA_BS
    return {g: [0 if i < first else 1000 * (g + 1) + i for i in range(n)] for g in SWA_GROUPS}


def all_tables(num_tokens, first_real_token=0):
    t = swa_tables(num_tokens, first_real_token)
    t[PREFIX_G] = list(range(1, sw.cdiv(num_tokens, BLOCK) + 1))
    t[5] = [7]
    return tuple(t[g] for g in range(6))


# ---------------------------------------------------------------- T1

class T1Boundaries(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(sw.window_boundaries(1000, BLOCK, WIN), (896,))            # resend 999 -> 896, ext 896
        self.assertEqual(sw.window_boundaries(1024, BLOCK, WIN), (896, 1024))       # aligned prompt: both
        self.assertEqual(sw.window_boundaries(1025, BLOCK, WIN), (1024,))
        self.assertEqual(sw.window_boundaries(255, BLOCK, WIN), ())                 # hits <= 128 are recomputed
        self.assertEqual(sw.window_boundaries(256, BLOCK, WIN), (256,))             # resend 128 dropped
        self.assertEqual(sw.window_boundaries(1024, BLOCK, WIN, use_eagle=True), (768, 896))
        self.assertEqual(sw.window_boundaries(1030, BLOCK, WIN, lookahead=8), (896, 1024))  # resend 1022

    def test_object_hash(self):
        h = b"x" * 32
        hs = {sw.window_object_hash(h, j) for j in range(4)}
        self.assertEqual(len(hs), 4)
        self.assertTrue(all(len(x) == 32 and x != h for x in hs))
        self.assertEqual(sw.window_object_hash(h, 2), sw.window_object_hash(bytes(h), 2))

    def test_indices(self):
        self.assertEqual(list(sw.window_block_indices(1024, WIN, SWA_BS)), [28, 29, 30, 31])
        with self.assertRaises(ValueError):
            sw.window_block_indices(1000, WIN, SWA_BS)

    def test_eligible(self):
        self.assertTrue(sw.eligible(1153, 1024, WIN))
        self.assertFalse(sw.eligible(1152, 1024, WIN))      # exactly 128 new tokens: replay layers read below H
        self.assertFalse(sw.eligible(10_000, 128, WIN))     # core drops hits <= 128


# ---------------------------------------------------------------- shared setup

class Base(unittest.TestCase):
    def setUp(self):
        sw._ST = sw._Stats()
        self.sm, self.cm = fake_sched_module(), fake_conn_module()
        sw._patch_sched(self.sm)
        sw._patch_conn(self.cm)
        self.s = self.sm.UMBPStoreConnectorScheduler()
        self.conn = self.cm.UMBPStoreConnector(self.s)

    def store_turn(self, rid, prompt, first_real_token=0):
        r = Req(rid, prompt)
        self.s._requests[rid] = r
        meta = self.s.build_connector_meta(SchedOut([NewReq(rid, all_tables(prompt, first_real_token))]))
        batch = meta[rid]
        self.s.runtime.pool.update(batch.keys)
        return batch


# ---------------------------------------------------------------- T5 store

class T5Store(Base):
    def test_window_stored_with_prefix_batch(self):
        batch = self.store_turn("t1", 1024)                     # boundaries 896 and 1024
        self.assertEqual(len(batch), 1 + 2 * 4 * 4)
        self.assertEqual(batch.keys[0], "p0")
        self.assertTrue(all(h is None for h in batch.block_hashes[1:]))    # no KV events
        self.assertTrue(all(sz == SWA_BS for sz in batch.block_sizes[1:]))
        tables = swa_tables(1024)
        expect = {tables[g][i] for g in SWA_GROUPS for i in list(range(24, 28)) + list(range(28, 32))}
        self.assertEqual(set(batch.block_ids[1:]), expect)
        self.assertEqual(sw._ST.c.get("windows_planned"), 2)

    def test_not_final_chunk(self):
        r = Req("c", 4096)
        self.s._requests["c"] = r
        self.s._vpd_swa_tables = {"c": all_tables(4096)}
        b = self.s._store_plans(r, None, 2048, skip_keys=set())
        self.assertEqual(len(b), 1)

    def test_null_window_skipped(self):
        batch = self.store_turn("t2", 1024, first_real_token=900)   # blocks below 896 freed -> 896 window null
        self.assertEqual(len(batch), 1 + 4 * 4)
        self.assertEqual(sw._ST.c.get("windows_skipped_null"), 1)

    def test_skip_keys(self):
        r = Req("k", 1000)
        self.s._vpd_swa_tables = {"k": all_tables(1000)}
        first = self.s._store_plans(r, None, 1000, skip_keys=set())
        again = self.s._store_plans(r, None, 1000, skip_keys=set(first.keys))
        self.assertEqual(len(again), 1)


# ---------------------------------------------------------------- T2 lookup, T4 load mapping, T3 core decision

def core_restores(sched, conn, request, ext):
    """Scheduler._load_restores_replay_window (scheduler.py:3602-3609)."""
    return bool(ext) and set(SWA_GROUPS).issubset(conn.get_loaded_kv_cache_group_ids(request))


def core_mark(request, hit, window_loaded):
    """Scheduler._mark_prefix_replay (scheduler.py:3611-3629)."""
    if window_loaded:
        request.replay_start = 0
        return 0
    n = min(WIN, hit)
    request.replay_start = hit - n
    return n


class T2T3T4Load(Base):
    def turn2(self, prompt2, local=0):
        self.store_turn("t1", 1000)                              # window at 896
        r2 = Req("t2", prompt2)
        self.s.ext_hits["t2"] = 896 - local
        n, _ = self.s.get_num_new_matched_tokens(r2, local)
        return r2, n

    def test_found_and_restored(self):
        r2, n = self.turn2(3000)
        self.assertEqual(n, 896)
        self.assertEqual(self.s._vpd_swa_reqs, {"t2": 896})
        self.assertEqual(set(self.conn.get_loaded_kv_cache_group_ids(r2)), {PREFIX_G, *SWA_GROUPS})
        # T4: load plan gets 4 blocks per SWA group at indices 24..27 of the new request's tables
        tabs = all_tables(3000, first_real_token=896 - 127)
        self.s.update_state_after_alloc(r2, Blocks(dict(enumerate(tabs))), n)
        lb = self.s._pending_loads["t2"]
        self.assertEqual(len(lb), 2 + 16)
        self.assertEqual(lb.block_ids[2:], [tabs[g][i] for g in SWA_GROUPS for i in range(24, 28)])
        self.assertEqual(lb.group_ids[2:], [g for g in SWA_GROUPS for _ in range(4)])
        self.assertTrue(all(k in self.s.runtime.pool for k in lb.keys[2:]))   # loads exactly what turn 1 stored
        # T3: core skips the replay
        wl = core_restores(self.s, self.conn, r2, n)
        self.assertTrue(wl)
        self.assertEqual(core_mark(r2, n, wl), 0)
        self.assertEqual(r2.replay_start, 0)

    def test_short_request_not_eligible(self):
        r2, n = self.turn2(896 + 128)
        self.assertNotIn("t2", self.s._vpd_swa_reqs)
        self.assertEqual(core_mark(r2, n, core_restores(self.s, self.conn, r2, n)), WIN)

    def test_window_missing(self):
        self.store_turn("t1", 1000)
        self.s.runtime.pool = {k for k in self.s.runtime.pool if not k.startswith("ns:g3:")}
        r2 = Req("t2", 3000)
        self.s.ext_hits["t2"] = 896
        n, _ = self.s.get_num_new_matched_tokens(r2, 0)
        self.assertNotIn("t2", self.s._vpd_swa_reqs)
        self.assertEqual(core_mark(r2, n, core_restores(self.s, self.conn, r2, n)), WIN)

    def test_lookup_error_means_replay(self):
        self.store_turn("t1", 1000)
        self.s.runtime.fail = True
        r2 = Req("t2", 3000)
        self.s.ext_hits["t2"] = 896
        n, _ = self.s.get_num_new_matched_tokens(r2, 0)
        self.assertEqual(n, 896)                                 # original result untouched
        self.assertNotIn("t2", self.s._vpd_swa_reqs)

    def test_null_destination_unmarks(self):
        r2, n = self.turn2(3000)
        tabs = all_tables(3000, first_real_token=896)            # block 24..27 partly null -> cannot load
        self.s.update_state_after_alloc(r2, Blocks(dict(enumerate(tabs))), n)
        self.assertNotIn("t2", self.s._vpd_swa_reqs)
        self.assertEqual(len(self.s._pending_loads["t2"]), 2)    # prefix load unchanged
        self.assertFalse(core_restores(self.s, self.conn, r2, n))  # async completion re-asks -> replay

    def test_finished_clears(self):
        r2, n = self.turn2(3000)
        self.s.build_connector_meta(SchedOut([], finished=["t2"]))
        self.assertNotIn("t2", self.s._vpd_swa_reqs)

    def test_no_external_hit(self):
        self.store_turn("t1", 1000)
        r2 = Req("t2", 3000)
        n, _ = self.s.get_num_new_matched_tokens(r2, 896)       # all local: UMBP reports 0
        self.assertEqual(n, 0)
        self.assertNotIn("t2", self.s._vpd_swa_reqs)


class Prefetch(unittest.TestCase):
    def setUp(self):
        sw._ST = sw._Stats()
        self.sm, self.cm = fake_sched_module(), fake_conn_module()
        cls = self.sm.UMBPStoreConnectorScheduler
        cls._vpd_spf_orig_match = cls.get_num_new_matched_tokens   # as p_spf installs it before this module
        sw._patch_sched(self.sm)
        sw._patch_conn(self.cm)
        self.s = cls()
        self.conn = self.cm.UMBPStoreConnector(self.s)
        r = Req("t1", 1000)
        self.s._requests["t1"] = r
        meta = self.s.build_connector_meta(SchedOut([NewReq("t1", all_tables(1000))]))
        self.s.runtime.pool.update(meta["t1"].keys)

    def test_peek_prefetches(self):
        r2 = Req("t2", 3000)
        self.s.ext_hits["t2"] = 896
        type(self.s)._vpd_spf_orig_match(self.s, r2, 0)          # lookahead peek
        self.assertIn("t2", self.s._vpd_swa_prefetch)
        calls = self.s.runtime.calls
        n, _ = self.s.get_num_new_matched_tokens(r2, 0)          # admission
        self.assertEqual(n, 896)
        self.assertEqual(self.s.runtime.calls, calls)            # no second window lookup
        self.assertEqual(self.s._vpd_swa_reqs, {"t2": 896})
        self.assertEqual(sw._ST.c.get("prefetched"), 1)

    def test_late_lookup_means_replay(self):
        self.s._lookup_executor = SyncExecutor(hold=True)
        saved, sw._WAIT_S = sw._WAIT_S, 0.001
        self.addCleanup(setattr, sw, "_WAIT_S", saved)
        r2 = Req("t2", 3000)
        self.s.ext_hits["t2"] = 896
        n, _ = self.s.get_num_new_matched_tokens(r2, 0)
        self.assertEqual(n, 896)
        self.assertNotIn("t2", self.s._vpd_swa_reqs)
        self.assertEqual(sw._ST.c.get("late"), 1)
        self.assertEqual(core_mark(r2, n, core_restores(self.s, self.conn, r2, n)), WIN)


class Install(unittest.TestCase):
    def test_env_installs_hooks(self):
        import subprocess
        env = dict(os.environ, VPD_UMBP_SWA_WINDOW="1")
        r = subprocess.run([sys.executable, "-I", "-c",
                            f"import sys; sys.path.insert(0, {os.path.join(HERE, '..', 'instr')!r}); "
                            "n = len(sys.meta_path); import umbp_swa_window; print(len(sys.meta_path) - n)"],
                           env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "2")                  # scheduler + connector hooks
        self.assertNotIn("DRAFT", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
