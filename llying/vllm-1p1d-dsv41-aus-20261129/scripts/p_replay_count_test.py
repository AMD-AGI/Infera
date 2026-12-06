#!/usr/bin/env python3
"""CPU unit test of instr/p_replay_count.py. No vLLM, no GPU: a stand-in `vllm.v1.core.sched.scheduler` module whose
Scheduler reproduces the call pattern of the real one (vllm-src-9c1d45c2 scheduler.py: _get_local_prefix_cache_hit
:671, connector.get_num_new_matched_tokens :1165, drop of hits <= 128 :1250-1266, _mark_prefix_replay :3611-3629 at
admission :1344 and after an async load :3671, schedule :706 returning num_scheduled_tokens /
total_num_scheduled_tokens).

  python3 -I w/scripts/p_replay_count_test.py

Covers: local-only hit (replay 128, counted local), async external hit (counted ext; B-eligible when > 128 new
tokens), hit <= 128 dropped, no hit, window_loaded (no replay), a marked request that is not scheduled then retried
(counted once), wrapper exceptions swallowed with the original result returned, interval flush format, and the
meta-path import hook composing with instr/p_spf.py on the same module (subprocess).
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.join(HERE, "..", "instr")
sys.path.insert(0, INSTR)
os.environ.pop("VPD_P_REPLAY_COUNT", None)  # import without installing hooks
import p_replay_count as prc  # noqa: E402

WINDOW = 128
BLOCK = 128

FAKE_SCHED_SRC = textwrap.dedent('''
    class Out:
        def __init__(self, sched):
            self.num_scheduled_tokens = dict(sched)
            self.total_num_scheduled_tokens = sum(sched.values())

    class Scheduler:
        """Stand-in with the real Scheduler's call pattern for one admission per request."""
        prefix_replay_tokens = 128
        block_size = 128

        def __init__(self, connector=None, local_hits=None, budget=10 ** 9):
            self.connector = connector
            self.local_hits = local_hits or {}
            self.budget = budget
            self.waiting = []
            self.loading = []      # (request) async loads that finish next step
            self.calls = []

        def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
            return None, self.local_hits.get(request.request_id, 0), 0, False

        def _mark_prefix_replay(self, request, num_hit_tokens, window_loaded):
            self.calls.append(("mark", request.request_id, num_hit_tokens, window_loaded))
            if not self.prefix_replay_tokens:
                return 0
            if window_loaded:
                request.replay_start = 0
                return 0
            n = min(self.prefix_replay_tokens, num_hit_tokens)
            request.replay_start = num_hit_tokens - n
            return n

        def _update_waiting_for_remote_kv(self, request):
            n = self._mark_prefix_replay(request, request.num_computed_tokens,
                                         window_loaded=getattr(request, "wl", False))
            request.num_computed_tokens -= n

        def schedule(self, throttle_prefills=False):
            sched = {}
            for r in self.loading:
                self._update_waiting_for_remote_kv(r)
                sched[r.request_id] = r.num_tokens - r.num_computed_tokens
            self.loading = []
            keep = []
            for r in self.waiting:
                _, local, _, _ = self._get_local_prefix_cache_hit(r)
                ext, load_async = (0, False)
                if self.connector is not None:
                    ext, load_async = self.connector.get_num_new_matched_tokens(r, local)
                    ext = ext or 0
                    ext -= ext % self.block_size
                hit = local + ext
                wl = bool(ext) and getattr(r, "wl", False)
                if not wl and 0 < hit <= self.prefix_replay_tokens:
                    hit, ext, load_async = 0, 0, False
                if load_async:
                    r.num_computed_tokens = hit
                    self.loading.append(r)
                    continue
                n = self._mark_prefix_replay(r, hit, wl)
                new = r.num_tokens - (hit - n)
                if new > self.budget:
                    keep.append(r)          # allocation fails: retried next step (re-lookup, re-mark)
                    continue
                r.num_computed_tokens = hit - n
                sched[r.request_id] = new
            self.waiting = keep
            return Out(sched)
''')


def make_fake_module():
    mod = types.ModuleType("fake_sched")
    exec(FAKE_SCHED_SRC, mod.__dict__)  # noqa: S102 - test fixture source above
    return mod


class R:
    def __init__(self, rid, num_tokens, wl=False):
        self.request_id = rid
        self.num_tokens = num_tokens
        self.num_computed_tokens = 0
        self.replay_start = 0
        self.wl = wl


class Conn:
    def __init__(self, ext):
        self.ext = ext

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        n = self.ext.get(request.request_id, 0)
        return n, n > 0


class Test(unittest.TestCase):
    def setUp(self):
        self.mod = make_fake_module()
        prc._W = prc._Window(interval=1e9)
        prc._patch_sched(self.mod)

    def test_patch_idempotent_and_marked(self):
        self.assertTrue(self.mod.Scheduler._vpd_replay_count_patched)
        before = self.mod.Scheduler.schedule
        prc._patch_sched(self.mod)
        self.assertIs(before, self.mod.Scheduler.schedule)

    def test_mixed_step(self):
        S = self.mod.Scheduler
        reqs = [
            R("local", 10_000),          # local hit 4096 -> replay 128, new 5904 > 128
            R("local_small", 4_200),     # local hit 4096 -> replay 128, new 104 <= 128
            R("ext", 20_000),            # local 1024 + ext 8192 async -> replay 128, B-eligible
            R("drop", 1_000),            # local 128 -> dropped (<= 128), no replay
            R("cold", 3_000),            # no hit
        ]
        s = S(connector=Conn({"ext": 8192}),
              local_hits={"local": 4096, "local_small": 4096, "ext": 1024, "drop": 128})
        s.waiting = list(reqs)
        out1 = s.schedule()
        self.assertNotIn("ext", out1.num_scheduled_tokens)      # waiting for its load
        out2 = s.schedule()
        self.assertIn("ext", out2.num_scheduled_tokens)
        c = prc._W.c
        self.assertEqual(c["admits"], 5)
        self.assertEqual(c["hit"], 3)
        self.assertEqual((c["hit_local"], c["hit_ext"]), (2, 1))
        self.assertEqual(c["dropped"], 1)
        self.assertEqual(c["replay_reqs"], 3)
        self.assertEqual(c["replay_tok"], 3 * WINDOW)
        self.assertEqual((c["replay_tok_local"], c["replay_tok_ext"]), (2 * WINDOW, WINDOW))
        self.assertEqual((c["big"], c["big_local"], c["big_ext"]), (2, 1, 1))
        self.assertEqual(c["b_tok"], WINDOW)
        total = out1.total_num_scheduled_tokens + out2.total_num_scheduled_tokens
        self.assertEqual(c["sched_tok"], total)
        self.assertEqual(c["steps"], 2)
        # replay_start as the real scheduler sets it: hit - 128
        self.assertEqual(reqs[0].replay_start, 4096 - WINDOW)
        self.assertEqual(reqs[2].replay_start, 9216 - WINDOW)
        self.assertFalse(prc._W.pending)
        self.assertFalse(prc._W.lookups)

    def test_window_loaded(self):
        s = self.mod.Scheduler(connector=Conn({"w": 8192}), local_hits={})
        s.waiting = [R("w", 10_000, wl=True)]
        s.schedule()
        s.schedule()
        c = prc._W.c
        self.assertEqual((c["hit_ext"], c["window_loaded"], c["replay_tok"]), (1, 1, 0))

    def test_retry_counted_once(self):
        s = self.mod.Scheduler(connector=None, local_hits={"x": 4096}, budget=1000)
        r = R("x", 10_000)
        s.waiting = [r]
        s.schedule()                      # marked, allocation fails -> not scheduled
        self.assertEqual(prc._W.c["admits"], 0)
        s.budget = 10 ** 9
        s.schedule()                      # retried: re-lookup, re-mark, scheduled
        c = prc._W.c
        self.assertEqual((c["admits"], c["replay_reqs"], c["replay_tok"]), (1, 1, WINDOW))
        self.assertEqual(len([x for x in s.calls if x[0] == "mark"]), 2)

    def test_errors_swallowed(self):
        s = self.mod.Scheduler(connector=None, local_hits={"x": 4096})
        s.waiting = [R("x", 10_000)]
        orig_mark = prc._W.mark
        prc._W.mark = lambda *a, **k: 1 / 0
        try:
            out = s.schedule()
        finally:
            prc._W.mark = orig_mark
        self.assertEqual(out.num_scheduled_tokens["x"], 10_000 - 4096 + WINDOW)

    def test_flush_line(self):
        s = self.mod.Scheduler(connector=Conn({"e": 8192}), local_hits={"l": 4096})
        s.waiting = [R("l", 10_000), R("e", 20_000)]
        s.schedule()
        s.schedule()
        line = prc._W.maybe_flush(now=prc._W.t0 + 2e9)
        self.assertIsNotNone(line)
        for frag in ("[p_replay_count] pid", "admits=2", "hit=2 (local=1 ext=1)", "replay reqs=2 tok=256",
                     "(local=128 ext=128)", "hit_new>128 reqs=2 (local=1 ext=1)", "share replay=", "B_eligible="):
            self.assertIn(frag, line)
        self.assertEqual(prc._W.c["admits"], 0)            # window reset
        print("\nsample line:", line)


HOOK_SCRIPT = textwrap.dedent('''
    import os, sys
    sys.path.insert(0, sys.argv[1])            # instr
    sys.path.insert(0, sys.argv[2])            # fake vllm package root
    import p_spf, p_replay_count               # both hooks on vllm.v1.core.sched.scheduler
    from vllm.v1.core.sched import scheduler as m
    S = m.Scheduler
    print("spf", getattr(S, "_vpd_spf_patched", False), "replay", getattr(S, "_vpd_replay_count_patched", False))
''')


class HookTest(unittest.TestCase):
    def test_import_hook_composes_with_p_spf(self):
        with tempfile.TemporaryDirectory() as root:
            d = os.path.join(root, "vllm", "v1", "core", "sched")
            os.makedirs(d)
            for p in ("vllm", "vllm/v1", "vllm/v1/core", "vllm/v1/core/sched"):
                open(os.path.join(root, p, "__init__.py"), "w").close()
            with open(os.path.join(d, "scheduler.py"), "w") as f:
                f.write(FAKE_SCHED_SRC)
            script = os.path.join(root, "run.py")
            with open(script, "w") as f:
                f.write(HOOK_SCRIPT)
            env = dict(os.environ, VPD_P_REPLAY_COUNT="1", VPD_P_SPF="1")
            r = subprocess.run([sys.executable, "-I", script, os.path.abspath(INSTR), root],
                               env=env, capture_output=True, text=True, timeout=60)
            sys.stdout.write(r.stderr)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("spf True replay True", r.stdout)
            self.assertEqual(r.stderr.count("[p_replay_count] patched"), 1)
            self.assertNotIn("failed", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
