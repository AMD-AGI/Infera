"""DSV4.1 SWA bounded-replay accounting on the prefill scheduler: diagnostics only (12-06, cluster B;
analysis/swa-replay-host-tier.zh-CN.md §4-5, step 0 / arm a05).

Why: a prefix hit on DeepSeek-V4.1 recomputes the hit's last 128 tokens (SWA bounded replay: the sliding-window KV is
not prefix-cached; vllm/v1/core/sched/scheduler.py:3611-3629). Option B of the analysis (UMBP restores the window)
only helps requests whose hit ends in an external (UMBP host) segment and that bring > 128 new tokens. This module
measures exactly those shares, per engine-core process, every VPD_P_REPLAY_COUNT_S (60) seconds.

What it wraps (vllm-src-9c1d45c2, vllm/v1/core/sched/scheduler.py, class Scheduler), all on the scheduler thread:
- `_get_local_prefix_cache_hit` (:671): records the request's local (GPU prefix cache) hit tokens.
- the connector instance's `get_num_new_matched_tokens` (called at :1165; wrapped on the instance on the first step):
  records the external hit tokens the connector reported (before core's 128-alignment / caps).
- `_update_waiting_for_remote_kv` (:3631): marks that a `_mark_prefix_replay` call inside it comes from a finished
  async KV load, i.e. a hit that includes external tokens.
- `_mark_prefix_replay` (:3611; callers :1344 sync admission, :3671 async-load completion): one pending record per
  admission -- hit tokens (local + external, after core's drop of hits <= 128), replayed tokens, window_loaded, the
  request's new tokens past the hit (num_tokens - hit), and the source (local only / includes external).
- `schedule` (:706): commits a pending record when its request appears in SchedulerOutput.num_scheduled_tokens (so a
  request that was marked but then failed allocation and is retried counts once), adds
  SchedulerOutput.total_num_scheduled_tokens, and prints the window.
Per admission: a few dict operations; no tensor or per-token work.

Line format (one per engine-core process, only if it scheduled anything in the window):
  [p_replay_count] pid P win=60s steps=N sched_tok=T | admits=A hit=H (local=.. ext=..) dropped_le128=D
  window_loaded=W | replay reqs=R tok=K (local=.. ext=..) | hit_new>128 reqs=.. (local=.. ext=..) avg_new_tok=..
  | share replay=x% ext_replay=y% B_eligible=z%
- dropped_le128: admissions whose lookup found 1..128 tokens, which core recomputes in full (scheduler.py:1250-1266);
  their tokens are not "replay" (they are in the normal compute).
- share replay = replayed tokens / scheduled tokens; ext_replay = the part from hits that include external tokens;
  B_eligible = replayed tokens of hits that include external tokens AND have > 128 new tokens (what option B removes).

Enable: VPD_P_REPLAY_COUNT=1 on the prefill leg (P_ENV_X); VPD_P_REPLAY_COUNT_S sets the interval. Loaded through
p_replay_count.pth. Any exception inside a wrapper is swallowed after (or instead of only recording around) the
original call, whose result is always returned; a patch that fails to install logs one line and leaves the original.
Unit test (CPU, no vLLM): w/scripts/p_replay_count_test.py.
"""

import os
import sys
import threading
import time

_ON = os.environ.get("VPD_P_REPLAY_COUNT") == "1"
_TAG = "[p_replay_count]"
try:
    _INTERVAL = float(os.environ.get("VPD_P_REPLAY_COUNT_S", "60") or 60)
except ValueError:
    _INTERVAL = 60.0
_SCHED = "vllm.v1.core.sched.scheduler"
_WINDOW_NEW = 128  # option B needs > window new tokens (replay layers' kv_floor above the hit)
_MAX_TRACKED = 100000  # per dict; cleared beyond it (aborted / never-scheduled requests)
_find_guard = threading.local()

_COUNTERS = ("steps", "sched_tok", "admits", "hit", "hit_local", "hit_ext", "dropped", "window_loaded",
             "replay_reqs", "replay_tok", "replay_tok_local", "replay_tok_ext", "big", "big_local", "big_ext",
             "new_tok_hit", "b_tok")


class _Window:
    """Counters of one process; the scheduler thread is the only writer."""

    def __init__(self, interval=None):
        self.interval = _INTERVAL if interval is None else interval
        self.t0 = time.monotonic()
        self.c = dict.fromkeys(_COUNTERS, 0)
        self.lookups = {}   # request_id -> [local_tokens, external_tokens] of the latest lookup
        self.pending = {}   # request_id -> record dict from _mark_prefix_replay, until scheduled
        self.in_async = False
        self.lines = []     # kept for the unit test; capped

    def record_local(self, rid, tokens):
        if len(self.lookups) > _MAX_TRACKED:
            self.lookups.clear()
        self.lookups[rid] = [int(tokens), 0]

    def record_ext(self, rid, tokens):
        entry = self.lookups.get(rid)
        if entry is None:
            if len(self.lookups) > _MAX_TRACKED:
                self.lookups.clear()
            entry = self.lookups[rid] = [0, 0]
        entry[1] = int(tokens or 0)

    def mark(self, request, num_hit_tokens, window_loaded, num_replay):
        rid = request.request_id
        local, ext = self.lookups.pop(rid, (0, 0))
        hit = int(num_hit_tokens)
        rec = {
            "hit": hit,
            "replay": int(num_replay),
            "window_loaded": bool(window_loaded),
            "new": int(request.num_tokens) - hit,
            "ext": bool(self.in_async or ext > 0),
            "dropped": hit == 0 and (local + ext) > 0,
        }
        if len(self.pending) > _MAX_TRACKED:
            self.pending.clear()
        self.pending[rid] = rec

    def commit(self, scheduler_output):
        c = self.c
        c["steps"] += 1
        c["sched_tok"] += int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
        if self.pending:
            for rid in getattr(scheduler_output, "num_scheduled_tokens", None) or ():
                rec = self.pending.pop(rid, None)
                if rec is None:
                    continue
                c["admits"] += 1
                if rec["dropped"]:
                    c["dropped"] += 1
                if rec["hit"] <= 0:
                    continue
                src = "ext" if rec["ext"] else "local"
                c["hit"] += 1
                c["hit_" + src] += 1
                c["new_tok_hit"] += rec["new"]
                if rec["window_loaded"]:
                    c["window_loaded"] += 1
                if rec["replay"] > 0:
                    c["replay_reqs"] += 1
                    c["replay_tok"] += rec["replay"]
                    c["replay_tok_" + src] += rec["replay"]
                if rec["new"] > _WINDOW_NEW:
                    c["big"] += 1
                    c["big_" + src] += 1
                    if rec["ext"]:
                        c["b_tok"] += rec["replay"]
        self.maybe_flush()

    def maybe_flush(self, now=None):
        now = time.monotonic() if now is None else now
        win = now - self.t0
        if win < self.interval:
            return None
        c = self.c
        self.c = dict.fromkeys(_COUNTERS, 0)
        self.t0 = now
        if not c["sched_tok"] and not c["admits"]:
            return None
        st = max(c["sched_tok"], 1)

        def pct(x):
            return f"{100.0 * x / st:.2f}%"

        line = (f"{_TAG} pid {os.getpid()} win={win:.0f}s steps={c['steps']} sched_tok={c['sched_tok']} | "
                f"admits={c['admits']} hit={c['hit']} (local={c['hit_local']} ext={c['hit_ext']}) "
                f"dropped_le128={c['dropped']} window_loaded={c['window_loaded']} | "
                f"replay reqs={c['replay_reqs']} tok={c['replay_tok']} (local={c['replay_tok_local']} "
                f"ext={c['replay_tok_ext']}) | hit_new>{_WINDOW_NEW} reqs={c['big']} (local={c['big_local']} "
                f"ext={c['big_ext']}) avg_new_tok={c['new_tok_hit'] / max(c['hit'], 1):.0f} | "
                f"share replay={pct(c['replay_tok'])} ext_replay={pct(c['replay_tok_ext'])} "
                f"B_eligible={pct(c['b_tok'])}")
        try:
            sys.stderr.write(line + "\n")
        except Exception:  # noqa: BLE001
            pass
        if len(self.lines) < 1000:
            self.lines.append(line)
        return line


_W = _Window()


def _wrap_connector(sched):
    """Wrap the scheduler's connector instance once, to see the external hit it reports."""
    conn = getattr(sched, "connector", None)
    if conn is None or getattr(conn, "_vpd_replay_count_wrapped", False):
        return
    orig = conn.get_num_new_matched_tokens

    def get_num_new_matched_tokens(request, num_computed_tokens):
        result = orig(request, num_computed_tokens)
        try:
            ext = result[0] if isinstance(result, tuple) else None
            _W.record_ext(request.request_id, ext if ext is not None else 0)
        except Exception:  # noqa: BLE001
            pass
        return result

    conn.get_num_new_matched_tokens = get_num_new_matched_tokens
    conn._vpd_replay_count_wrapped = True


def _patch_sched(m):
    cls = m.Scheduler
    if getattr(cls, "_vpd_replay_count_patched", False):
        return
    orig_local = cls._get_local_prefix_cache_hit
    orig_mark = cls._mark_prefix_replay
    orig_update = cls._update_waiting_for_remote_kv
    orig_schedule = cls.schedule

    def _get_local_prefix_cache_hit(self, request, *a, **kw):
        result = orig_local(self, request, *a, **kw)
        try:
            _W.record_local(request.request_id, result[1])
        except Exception:  # noqa: BLE001
            pass
        return result

    def _mark_prefix_replay(self, request, num_hit_tokens, window_loaded):
        num_replay = orig_mark(self, request, num_hit_tokens, window_loaded)
        try:
            _W.mark(request, num_hit_tokens, window_loaded, num_replay)
        except Exception:  # noqa: BLE001
            pass
        return num_replay

    def _update_waiting_for_remote_kv(self, request):
        prev = _W.in_async
        _W.in_async = True
        try:
            return orig_update(self, request)
        finally:
            _W.in_async = prev

    def schedule(self, *a, **kw):
        try:
            _wrap_connector(self)
        except Exception:  # noqa: BLE001
            pass
        out = orig_schedule(self, *a, **kw)
        try:
            _W.commit(out)
        except Exception:  # noqa: BLE001
            pass
        return out

    cls._get_local_prefix_cache_hit = _get_local_prefix_cache_hit
    cls._mark_prefix_replay = _mark_prefix_replay
    cls._update_waiting_for_remote_kv = _update_waiting_for_remote_kv
    cls.schedule = schedule
    cls._vpd_replay_count_patched = True
    sys.stderr.write(f"{_TAG} patched {_SCHED}.Scheduler (_mark_prefix_replay, _get_local_prefix_cache_hit, "
                     f"_update_waiting_for_remote_kv, schedule; interval {_INTERVAL:g}s) in pid {os.getpid()}\n")


def _safe(patch, target):
    def run(module):
        try:
            patch(module)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"{_TAG} patch of {target} failed, left unpatched: {e!r}\n")
    return run


def _hook(target, patch):
    patch = _safe(patch, target)
    mod = sys.modules.get(target)
    if mod is not None:
        patch(mod)
        return
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target_=None):
            if fullname != target or getattr(_find_guard, "on", False):
                return None
            _find_guard.on = True  # other hooks on this module that ask every finder must not re-enter this one
            try:
                for finder in sys.meta_path:
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target_)
                    if spec is not None:
                        break
                else:
                    return None
            finally:
                _find_guard.on = False
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                patch(module)

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())


if _ON:
    _hook(_SCHED, _patch_sched)
