"""Option B of analysis/swa-replay-host-tier.zh-CN.md §3: UMBP stores each prefill's DeepSeek-V4.1 sliding-window
(SWA) KV at the 128-aligned boundaries a later request's prefix hit can end at, and restores it with an external hit,
so the core scheduler skips SWA bounded replay (128 recomputed tokens per hit) for those requests.

Status (12-06): T3-real PASSED in the engine image (w/scripts/umbp_swa_window_real_test.py via swa_window_test.sh,
logs/swa-window/t3real-*.log: real Scheduler + KV cache manager + UMBPStoreConnector(+Scheduler/Worker), MORI faked;
also composed with p_replay_count + p_spf lookahead). CPU tests: w/scripts/umbp_swa_window_test.py. T6 (end-to-end
numerics with the model) NOT run yet: it needs one free GPU *and* ~200 GB host RAM for the Engram tables, so it is
designed (w/scripts/umbp_swa_window_t6.py) for a slot without a live round. Enable with VPD_UMBP_SWA_WINDOW=1 (P leg).

Real-image checks (12-06):
1. block_hash None in BlockStoreBatch: the worker's store path uses only keys / group ids / block ids
   (worker.py:254-286, runtime/embedded.py:580-680); block_hash feeds only failed-object bookkeeping and KV events,
   which skip None (worker.py:207-213, scheduler.py:1808-1813). T3-real: real worker stores all 55 objects, the store
   event completes and the scheduler releases the SWA pins (ref_cnt 2 -> 1).
2. Eviction events: take_evicted_keys() returns () in embedded and standalone runtimes (embedded.py:749), and the
   scheduler's event reconcile only tracks objects with a block hash: window objects never produce KV events.
3. Chunked prefill: the scheduler hands every scheduled request's current block table to the connector each step
   (KVConnectorBlockState, scheduler.py:1729-1742); T3-real: a 40k prompt chunked at 32k stores its window once, from
   the final chunk.
4. Lookup cost: the deployment runs sync lookups (no lookup_async) and the standalone handle serializes every server
   call on one thread (runtime/standalone.py:210-250; a05/g01: lookup p50 4-5 ms, p90 28 ms). So the window lookup is
   prefetched when p_spf's lookahead peek computes the hit (UMBPStoreConnectorScheduler._vpd_spf_orig_match wrapped)
   and admission waits at most VPD_UMBP_SWA_WINDOW_WAIT_MS (5) for it; a late answer means replay, never a wrong load.

Mechanism (vllm-src-9c1d45c2; core already supports "a load that carries the window replays nothing"):
- core asks the connector which KV groups a load restores: `Scheduler._load_restores_replay_window`
  (scheduler.py:3602-3609) at admission (:1179-1191, :1247-1249) and after an async load (:3671-3676); if every
  bounded-replay SWA group is included, `_mark_prefix_replay` sets replay_start = 0 and rewinds nothing (:3622-3626),
  and `skip_zeroing_group_ids` follows the same set (:1501-1505). A failed load falls back to replay (:3673-3676).
- UMBP answers with the base default (prefix-cacheable groups only, base.py:549-557), so it always replays. This
  module overrides `UMBPStoreConnector.get_loaded_kv_cache_group_ids` per request: prefix groups + the bounded-replay
  SWA groups when the window at the hit end was found in the pool.
- UMBP's worker layout already covers the SWA groups (umbp/data.py:440-447, every enable_kv_transfer group; Mooncake
  moves the same tensors), so loads/stores of SWA blocks need no worker change: only scheduler-side plans.

Correctness constraint (analysis §3.2): the previous prefill wrote SWA KV for every row only in layers 0-20; layers
21-39 (decoder replay layers) ran on its last 128 rows only, so their window slots below that are garbage. They are
not read iff the new request has > window new tokens (replay layers' kv_floor = seq_len - window > H,
models/deepseek_v41/nvidia/model_state.py:571-590). So the window is claimed only when num_tokens - H > window.
Compressor (ratio 2, H even) and Engram (stateless lookback) need no extra state (compressor.py:224-233,
common/engram.py:375-379).

Objects: per bounded-replay SWA group g and boundary H, the cdiv(window, swa_block) = 4 SWA blocks covering
[H - window, H), keyed by codec.key(window_object_hash(hash of the 128-block ending at H, j), g), j = 0..3. Stored
with block_hash None, so no BlockStored KV events reach the router (worker.py:210-212, scheduler.py:1808-1813).
Boundaries: the positions a later prompt's hit can end at, as core's `replay_boundaries` (kv_cache_coordinator.py:62-90)
but floored to the 128-token scheduler block: resend (P - max(1, lookahead)) and extension (P) floored, P =
num_prompt_tokens; EAGLE-style drop shifts both one block down.

Patched (vllm/distributed/kv_transfer/kv_connector/v1/umbp/):
- scheduler.py UMBPStoreConnectorScheduler.__init__ (:220): window groups / sizes.
- scheduler.py get_num_new_matched_tokens (:476): after a positive external hit ending at H that is eligible, uses the
  window lookup prefetched for (request, H) or submits one to the UMBP lookup executor, and waits at most
  VPD_UMBP_SWA_WINDOW_WAIT_MS; all window keys present -> request marked.
- p_spf's UMBPStoreConnectorScheduler._vpd_spf_orig_match (lookahead peek), when present: prefetches the window lookup.
- scheduler.py update_state_after_alloc (:705): adds the window blocks (SWA block table indices H/32-4 .. H/32-1) to
  the request's BlockLoadBatch; a null destination unmarks the request (-> core replays; safe because UMBP loads are
  async for multi-group models, so core re-asks at load completion).
- scheduler.py build_connector_meta (:742): stashes this step's full block tables (kv_connector_block_state, or the new
  requests' block_ids) for _store_plans; drops marks of finished requests.
- scheduler.py _store_plans (:1381): when the planned save reaches the prompt end, appends the window blocks for each
  boundary whose 4 blocks are allocated (non-null) to the returned BlockStoreBatch, so they are pinned and stored by
  the existing write-through path in the same step.
- connector.py UMBPStoreConnector.get_loaded_kv_cache_group_ids (base default, called via MultiConnector :501-503).

Counters (one line per process every VPD_UMBP_SWA_WINDOW_S, default 60): windows planned / skipped (null blocks),
lookups / found / ineligible (<= window new tokens), loads added / unmarked.
"""

import hashlib
import os
import sys
import threading
import time

_ON = os.environ.get("VPD_UMBP_SWA_WINDOW") == "1"
try:
    _WAIT_S = float(os.environ.get("VPD_UMBP_SWA_WINDOW_WAIT_MS", "5") or 5) / 1e3
except ValueError:
    _WAIT_S = 0.005
_TAG = "[umbp_swa_window]"
try:
    _INTERVAL = float(os.environ.get("VPD_UMBP_SWA_WINDOW_S", "60") or 60)
except ValueError:
    _INTERVAL = 60.0
_SCHED = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler"
_CONN = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector"
_NULL_BLOCK_ID = 0
_find_guard = threading.local()


# ---------------------------------------------------------------- pure helpers (T1, T2, T4)

def cdiv(a, b):
    return -(-a // b)


def window_boundaries(num_prompt_tokens, block, window, use_eagle=False, lookahead=0):
    """128-aligned positions a later request's hit can end at, > window (shorter hits are recomputed in full)."""
    p = int(num_prompt_tokens)
    resend = (p - max(1, int(lookahead))) // block * block
    extension = p // block * block
    if use_eagle:
        resend, extension = resend - block, extension - block
    return tuple(sorted(h for h in {resend, extension} if h > window))


def window_object_hash(boundary_hash, j):
    """Synthetic object hash of window block j at a boundary; same length as the block hash, never equal to one."""
    h = hashlib.sha256(b"vpd-swa-window\0" + bytes(boundary_hash) + int(j).to_bytes(2, "little")).digest()
    return h[: max(len(boundary_hash), 16)]


def window_block_indices(boundary, window, swa_block):
    """SWA block-table indices covering [boundary - window, boundary); boundary and window are swa_block multiples."""
    if boundary % swa_block or window % swa_block:
        raise ValueError(f"boundary {boundary} / window {window} not multiples of the SWA block {swa_block}")
    end = boundary // swa_block
    return range(end - window // swa_block, end)


def eligible(num_tokens, hit_end, window):
    """Option B may claim the window: a real replay would happen (hit > window) and the replay layers stay above it."""
    return hit_end > window and int(num_tokens) - int(hit_end) > window


def boundary_hash(block_hashes, boundary, hash_block_size):
    index = boundary // hash_block_size - 1
    if index < 0 or index >= len(block_hashes):
        return None
    return bytes(block_hashes[index])


def window_entries(block_hashes, hash_block_size, boundary, window, swa_tables, swa_block):
    """[(object_hash, group_id, block_id)] for one boundary, or None when the hash or any destination is missing.

    swa_tables: {group_id: block table (list of block ids, null = 0)}.
    """
    bh = boundary_hash(block_hashes, boundary, hash_block_size)
    if bh is None:
        return None
    out = []
    for group_id, table in swa_tables.items():
        for j, index in enumerate(window_block_indices(boundary, window, swa_block)):
            if index < 0 or index >= len(table) or table[index] == _NULL_BLOCK_ID:
                return None
            out.append((window_object_hash(bh, j), group_id, table[index]))
    return out


# ---------------------------------------------------------------- counters

class _Stats:
    def __init__(self):
        self.t0 = time.monotonic()
        self.c = {}
        self.lock = threading.Lock()

    def add(self, **kw):
        with self.lock:
            for k, v in kw.items():
                self.c[k] = self.c.get(k, 0) + v
            now = time.monotonic()
            if now - self.t0 < _INTERVAL:
                return
            c, self.c, win, self.t0 = self.c, {}, now - self.t0, now
        try:
            sys.stderr.write(f"{_TAG} pid {os.getpid()} win={win:.0f}s "
                             + " ".join(f"{k}={v}" for k, v in sorted(c.items())) + "\n")
        except Exception:  # noqa: BLE001
            pass


_ST = _Stats()


# ---------------------------------------------------------------- scheduler patches

def _window_groups(kv_cache_config):
    """{group_id: swa block size} of the bounded-replay SWA groups, and the common window (0 if none)."""
    groups, windows = {}, set()
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        replay = int(getattr(group, "prefix_replay_tokens", 0) or 0)
        if replay > 0:
            groups[group_id] = int(group.block_size)
            windows.add(replay)
    if len(windows) > 1 or len(set(groups.values())) > 1:
        raise RuntimeError(f"window groups disagree: windows {windows}, blocks {set(groups.values())}")
    return groups, (windows.pop() if windows else 0)


def _patch_sched(m):
    cls = m.UMBPStoreConnectorScheduler
    if getattr(cls, "_vpd_swa_window_patched", False):
        return
    orig_init = cls.__init__
    orig_gnmt = cls.get_num_new_matched_tokens
    orig_alloc = cls.update_state_after_alloc
    orig_meta = cls.build_connector_meta
    orig_store = cls._store_plans
    rank_keys = m._rank_keys

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._vpd_swa_groups, self._vpd_swa_window = {}, 0
        self._vpd_swa_reqs = {}      # request_id -> hit end H whose window is in the pool
        self._vpd_swa_tables = {}    # request_id -> full block tables of this step (all groups)
        self._vpd_swa_prefetch = {}  # request_id -> (hit end, Future of the window lookup)
        try:
            self._vpd_swa_groups, self._vpd_swa_window = _window_groups(self.kv_cache_config)
            sys.stderr.write(f"{_TAG} window groups {sorted(self._vpd_swa_groups)} window {self._vpd_swa_window} "
                             f"swa block {set(self._vpd_swa_groups.values())} in pid {os.getpid()}\n")
        except Exception as e:  # noqa: BLE001
            self._vpd_swa_groups = {}
            sys.stderr.write(f"{_TAG} disabled for this scheduler: {e!r}\n")

    def _swa_block(self):
        return next(iter(self._vpd_swa_groups.values()))

    def _window_keys(self, request, hit_end):
        bh = boundary_hash(request.block_hashes, hit_end, self.hash_block_size)
        if bh is None:
            return None
        keys = []
        nblocks = len(window_block_indices(hit_end, self._vpd_swa_window, _swa_block(self)))
        for group_id in self._vpd_swa_groups:
            for j in range(nblocks):
                keys.extend(rank_keys(self.codec, self.topology, window_object_hash(bh, j), group_id))
        return keys

    def _submit_window_lookup(self, request, hit_end):
        """Future of the window lookup for (request, hit_end) on UMBP's lookup executor, or None."""
        keys = _window_keys(self, request, hit_end)
        if not keys:
            return None
        prefetch = self._vpd_swa_prefetch
        if len(prefetch) > 4096:
            prefetch.clear()
        future = self._lookup_executor.submit(self.runtime.lookup, keys)
        prefetch[request.request_id] = (hit_end, len(keys), future)
        return future

    def _window_eligible(self, request, num_computed_tokens, n):
        if not self._vpd_swa_groups or not n or n <= 0 or self.codec is None or self.runtime is None:
            return None
        hit_end = num_computed_tokens + n
        if not eligible(request.num_tokens, hit_end, self._vpd_swa_window):
            return None
        return hit_end

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        result = orig_gnmt(self, request, num_computed_tokens)
        rid = getattr(request, "request_id", None)
        try:
            self._vpd_swa_reqs.pop(rid, None)
            n = result[0] if isinstance(result, tuple) else None
            if n is None:
                return result   # lookup still pending: core asks again
            hit_end = _window_eligible(self, request, num_computed_tokens, n)
            entry = self._vpd_swa_prefetch.pop(rid, None)
            if hit_end is None:
                if n and n > 0:
                    _ST.add(ineligible=1)
                return result
            if entry is not None and entry[0] == hit_end:
                _, nkeys, future = entry
                _ST.add(prefetched=1)
            else:
                future = _submit_window_lookup(self, request, hit_end)
                self._vpd_swa_prefetch.pop(rid, None)
                if future is None:
                    return result
                nkeys = None
            try:
                hits = future.result(timeout=_WAIT_S)
            except Exception:  # noqa: BLE001 - late or failed: replay
                future.cancel()
                _ST.add(lookups=1, late=1)
                return result
            found = bool(hits) and (nkeys is None or len(hits) == nkeys) and all(bool(h) for h in hits)
            _ST.add(lookups=1, found=int(found))
            if found:
                self._vpd_swa_reqs[rid] = hit_end
        except Exception as e:  # noqa: BLE001 - a miss only means replay
            self._vpd_swa_reqs.pop(rid, None)
            _ST.add(lookup_err=1)
            if not getattr(self, "_vpd_swa_err", False):
                self._vpd_swa_err = True
                sys.stderr.write(f"{_TAG} window lookup failed (replay instead): {e!r}\n")
        return result

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        orig_alloc(self, request, blocks, num_external_tokens)
        rid = request.request_id
        hit_end = self._vpd_swa_reqs.get(rid)
        if hit_end is None:
            return
        try:
            batch = self._pending_loads.get(rid)
            if num_external_tokens <= 0 or batch is None:
                self._vpd_swa_reqs.pop(rid, None)
                return
            ids = blocks.get_block_ids(group_ids=list(self._vpd_swa_groups))
            tables = dict(zip(self._vpd_swa_groups, ids))
            entries = window_entries(request.block_hashes, self.hash_block_size, hit_end, self._vpd_swa_window,
                                     tables, _swa_block(self))
            if entries is None:
                self._vpd_swa_reqs.pop(rid, None)
                _ST.add(unmarked_null=1)
                return
            keys = [self.codec.key(h, group_id=g) for h, g, _ in entries]
            self._pending_loads[rid] = type(batch)(
                list(batch.keys) + keys,
                list(batch.block_ids) + [b for _, _, b in entries],
                list(batch.group_ids) + [g for _, g, _ in entries],
                batch.request_id,
            )
            _ST.add(loads_added=1, load_objs=len(entries))
        except Exception as e:  # noqa: BLE001
            self._vpd_swa_reqs.pop(rid, None)
            _ST.add(alloc_err=1)
            sys.stderr.write(f"{_TAG} window load planning failed for {rid} (replay instead): {e!r}\n")

    def build_connector_meta(self, scheduler_output):
        tables = {}
        try:
            for rid in getattr(scheduler_output, "finished_req_ids", ()) or ():
                self._vpd_swa_reqs.pop(rid, None)
                entry = self._vpd_swa_prefetch.pop(rid, None)
                if entry is not None:
                    entry[2].cancel()
            if self._vpd_swa_groups and self.store_enabled and not self.lazy_offload:
                state = getattr(scheduler_output, "kv_connector_block_state", None)
                for req in scheduler_output.scheduled_new_reqs:
                    tables[req.req_id] = req.block_ids
                if state is not None:
                    for rid in scheduler_output.scheduled_cached_reqs.req_ids:
                        current = state.get_block_ids(rid)
                        if current is not None:
                            tables[rid] = current
        except Exception:  # noqa: BLE001
            tables = {}
        self._vpd_swa_tables = tables
        try:
            return orig_meta(self, scheduler_output)
        finally:
            self._vpd_swa_tables = {}

    def _store_plans(self, request, tracker, token_count, block_ids_override=None, skip_keys=None):
        batch = orig_store(self, request, tracker, token_count, block_ids_override, skip_keys)
        try:
            rid = getattr(request, "request_id", None) or request.req_id
            full = self._vpd_swa_tables.get(rid)
            prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
            if full is None or not prompt or token_count < prompt or self.codec is None:
                return batch
            keys, block_ids, group_ids = [], [], []
            planned = skipped = 0
            tables = {g: full[g] for g in self._vpd_swa_groups}
            use_eagle = bool(getattr(self, "use_eagle", False))
            for h in window_boundaries(prompt, self.block_size, self._vpd_swa_window, use_eagle,
                                       self.num_hash_lookahead_tokens):
                entries = window_entries(request.block_hashes, self.hash_block_size, h, self._vpd_swa_window,
                                         tables, _swa_block(self))
                if entries is None:
                    skipped += 1
                    continue
                for obj_hash, g, b in entries:
                    key = self.codec.key(obj_hash, group_id=g)
                    if skip_keys is not None and key in skip_keys:
                        continue
                    keys.append(key)
                    block_ids.append(b)
                    group_ids.append(g)
                planned += 1
            _ST.add(windows_planned=planned, windows_skipped_null=skipped, store_objs=len(keys))
            if not keys:
                return batch
            n = len(keys)
            return type(batch)(
                list(batch.keys) + keys,
                list(batch.block_ids) + block_ids,
                list(batch.group_ids) + group_ids,
                list(batch.block_hashes) + [None] * n,      # no KV events for window objects
                list(batch.parent_block_hashes) + [None] * n,
                list(batch.token_ids) + [()] * n,
                list(batch.block_sizes) + [_swa_block(self)] * n,
                batch.request_id,
            )
        except Exception as e:  # noqa: BLE001 - a missing window only means a later replay
            _ST.add(store_err=1)
            if not getattr(self, "_vpd_swa_store_err", False):
                self._vpd_swa_store_err = True
                sys.stderr.write(f"{_TAG} window store planning failed (prefix stores unchanged): {e!r}\n")
            return batch

    orig_peek = getattr(cls, "_vpd_spf_orig_match", None)
    if orig_peek is not None:
        def _vpd_spf_orig_match(self, request, num_computed_tokens):
            result = orig_peek(self, request, num_computed_tokens)
            try:
                n = result[0] if isinstance(result, tuple) else None
                hit_end = _window_eligible(self, request, num_computed_tokens, n)
                if hit_end is not None:
                    entry = self._vpd_swa_prefetch.get(request.request_id)
                    if entry is None or entry[0] != hit_end:
                        _submit_window_lookup(self, request, hit_end)
                        _ST.add(prefetch_submit=1)
            except Exception:  # noqa: BLE001
                pass
            return result

        cls._vpd_spf_orig_match = _vpd_spf_orig_match
    cls.__init__ = __init__
    cls.get_num_new_matched_tokens = get_num_new_matched_tokens
    cls.update_state_after_alloc = update_state_after_alloc
    cls.build_connector_meta = build_connector_meta
    cls._store_plans = _store_plans
    cls._vpd_swa_window_patched = True
    sys.stderr.write(f"{_TAG} patched {_SCHED}.UMBPStoreConnectorScheduler in pid {os.getpid()} (wait "
                     f"{_WAIT_S * 1e3:g} ms, p_spf peek prefetch {orig_peek is not None})\n")


def _patch_conn(m):
    cls = m.UMBPStoreConnector
    if getattr(cls, "_vpd_swa_window_patched", False):
        return
    orig = cls.get_loaded_kv_cache_group_ids

    def get_loaded_kv_cache_group_ids(self, request):
        base = orig(self, request)
        try:
            sched = self.connector_scheduler
            if sched is not None and request.request_id in getattr(sched, "_vpd_swa_reqs", {}):
                return tuple(base) + tuple(g for g in sched._vpd_swa_groups if g not in base)
        except Exception:  # noqa: BLE001
            pass
        return base

    cls.get_loaded_kv_cache_group_ids = get_loaded_kv_cache_group_ids
    cls._vpd_swa_window_patched = True
    sys.stderr.write(f"{_TAG} patched {_CONN}.UMBPStoreConnector.get_loaded_kv_cache_group_ids "
                     f"in pid {os.getpid()}\n")


# ---------------------------------------------------------------- import hooks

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
            _find_guard.on = True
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
    _hook(_CONN, _patch_conn)
