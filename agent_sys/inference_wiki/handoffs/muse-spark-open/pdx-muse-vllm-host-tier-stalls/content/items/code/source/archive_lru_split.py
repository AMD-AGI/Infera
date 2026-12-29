# SPDX-License-Identifier: Apache-2.0
"""archive lru_split: the deployed LRU host-cache policy with an O(log n) exact order index instead of the lazy
min-heap whose compaction rebuilds over every evictable chunk (O(E), ~1 s at E ~ 2M chunks).

Enabled only with MAINTAINER_LRU_SPLIT=1 (hook at the end of vllm/v1/kv_offload/cpu/policies/lru.py rebinds
LRUCachePolicy to make_split_class(LRUCachePolicy)); off = the original class, untouched.

Exactness. In the original, every evictable key always has one current heap entry ((rank, key) with
rank == _ranks[key]); stale entries are skipped. evict(n, protected) therefore selects, in increasing (rank, key)
order, the first n evictable keys not in `protected`, and fails atomically if there are fewer. This class keeps
exactly the evictable keys in a two-part ordered index and selects the same keys in the same order:
  * _fin: OrderedDict key -> rank, appended only when (rank, key) exceeds its current last element, so its
    iteration order is increasing (rank, key). Re-ranking by _assign_new_rank (fresh global maximum rank) - the
    bulk of the traffic, on_request_finished - lands here in O(1).
  * _sl: a sorted list of (rank, key) for every other evictable key (provisional request ranks, re-marked keys).
evict merges both in (rank, key) order. Rank bookkeeping (_ranks, _next_rank, request ranks, chunks,
_evictable) is inherited unchanged; only the order index replaces _heap.
"""

import bisect
import heapq
from collections import OrderedDict

_LOAD = 512


class _SortedList:
    """Minimal sorted list of comparable, distinct items (list of sorted sublists; bisect + local insort)."""

    __slots__ = ("_lists", "_maxes", "_len")

    def __init__(self):
        self._lists: list[list] = []
        self._maxes: list = []
        self._len = 0

    def __len__(self):
        return self._len

    def clear(self):
        self._lists.clear()
        self._maxes.clear()
        self._len = 0

    def add(self, x):
        lists, maxes = self._lists, self._maxes
        if not maxes:
            lists.append([x])
            maxes.append(x)
        else:
            i = bisect.bisect_left(maxes, x)
            if i == len(maxes):
                i -= 1
                lists[i].append(x)
                maxes[i] = x
            else:
                bisect.insort(lists[i], x)
            if len(lists[i]) > 2 * _LOAD:
                sub = lists[i]
                half = sub[_LOAD:]
                del sub[_LOAD:]
                maxes[i] = sub[-1]
                lists.insert(i + 1, half)
                maxes.insert(i + 1, half[-1])
        self._len += 1

    def remove(self, x):
        lists, maxes = self._lists, self._maxes
        i = bisect.bisect_left(maxes, x)
        if i == len(maxes):
            raise ValueError("not in list")
        sub = lists[i]
        j = bisect.bisect_left(sub, x)
        if j == len(sub) or sub[j] != x:
            raise ValueError("not in list")
        del sub[j]
        self._len -= 1
        if not sub:
            del lists[i]
            del maxes[i]
        elif j == len(sub):
            maxes[i] = sub[-1]

    def __iter__(self):
        for sub in self._lists:
            yield from sub


def make_split_class(base):
    """Subclass of the deployed LRUCachePolicy (passed in, so no import cycle)."""

    class LRUSplitCachePolicy(base):
        maintainer_lru_split = True

        def __init__(self, cache_capacity: int):
            super().__init__(cache_capacity)
            self._fin: OrderedDict = OrderedDict()
            self._sl = _SortedList()
            self._sl_rank: dict = {}  # key -> rank it is indexed under in _sl

        # ---- order index (replaces the heap) -------------------------------------------------------
        def _unindex(self, key):
            if self._fin.pop(key, None) is None:
                r = self._sl_rank.pop(key, None)
                if r is not None:
                    self._sl.remove((r, key))

        def _index(self, key):
            """key is evictable: (re)index it under its current rank."""
            fin = self._fin
            slr = self._sl_rank
            if fin.pop(key, None) is None:
                r0 = slr.pop(key, None)
                if r0 is not None:
                    self._sl.remove((r0, key))
            r = self._ranks[key]
            if fin:
                lk = next(reversed(fin))
                if (r, key) > (fin[lk], lk):
                    fin[key] = r
                    return
            elif not slr:
                fin[key] = r
                return
            self._sl.add((r, key))
            slr[key] = r

        def _update_recency(self, keys):
            """Same rank assignment as the base (fresh global-maximum ranks, in order); every re-ranked evictable key
            therefore sorts after everything indexed and is appended to _fin without a comparison."""
            updated = [key for key in keys if self._assign_new_rank(key)]
            fin, slr, sl, ranks = self._fin, self._sl_rank, self._sl, self._ranks
            for key in updated:
                if fin.pop(key, None) is None:
                    r0 = slr.pop(key, None)
                    if r0 is not None:
                        sl.remove((r0, key))
                fin[key] = ranks[key]

        # ---- heap primitives of the base class, redirected ------------------------------------------
        def _push_evictable(self, key):
            self._index(key)

        def _maybe_compact_heap(self):
            return

        def _update_heap(self, updated_evictable):
            for key in updated_evictable:
                self._index(key)

        # ---- overridden public methods --------------------------------------------------------------
        def remove(self, key):
            super().remove(key)
            self._unindex(key)

        def clear(self):
            super().clear()
            self._fin.clear()
            self._sl.clear()
            self._sl_rank.clear()

        def mark_evictable(self, key):
            self._evictable.add(key)
            self._index(key)

        def mark_non_evictable(self, key):
            self._evictable.remove(key)
            self._unindex(key)

        def _ordered(self):
            fin = ((r, k) for k, r in self._fin.items())
            if not self._sl_rank:
                return fin
            return heapq.merge(fin, iter(self._sl))

        def evict(self, n, protected):
            if n == 0:
                return []
            selected = []
            for r, key in self._ordered():
                if key in protected:
                    continue
                selected.append(key)
                if len(selected) == n:
                    break
            if len(selected) < n:
                return None
            candidates = []
            for key in selected:
                chunk = self.chunks[key]
                assert chunk.ref_cnt == 0
                self._evictable.remove(key)
                del self.chunks[key]
                del self._ranks[key]
                self._unindex(key)
                candidates.append((key, chunk))
            return candidates

    try:
        from vllm.logger import init_logger

        init_logger("vllm.archive_lru_split").info(
            "MAINTAINER_LRU_SPLIT active: host-cache LRU uses the exact split order index (no heap compaction)")
    except Exception:  # noqa: BLE001
        pass
    LRUSplitCachePolicy.__name__ = "LRUSplitCachePolicy"
    LRUSplitCachePolicy.__qualname__ = "LRUSplitCachePolicy"
    return LRUSplitCachePolicy
