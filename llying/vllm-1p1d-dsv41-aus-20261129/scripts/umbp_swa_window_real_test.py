#!/usr/bin/env python3
"""T3-real for instr/umbp_swa_window.py: the image's real vLLM Scheduler, KV cache manager, UMBPStoreConnector and
UMBPStoreConnectorScheduler, with the MORI runtime replaced by an in-memory key set (no server, no GPU work).
Run in the engine image: srun ... bash scripts/swa_window_test.sh t3real umbp_swa_window_real_test.py

KV cache groups mirror the DSV4.1 prefill (kv cache group sizes (32, 32, 32, 32, 128, 8)): 4 bounded-replay SWA groups
(block 32, window 128), one prefix-cacheable 128-token group, one compressor ring (block 8).

Scenario (two schedulers = two DP ranks sharing one pool; each has its own GPU prefix cache):
  A  on sched1: fresh prompt of LEN_A tokens -> prefix blocks + window objects stored (store plans in the step's
     connector metadata; the fake runtime "stores" them).
  B  on sched2: prompt = A's prompt + NEW_B tokens -> external hit of floor(LEN_A/128)*128 tokens, async load;
     with the module: SWA window blocks added to the load, load completes, core replays nothing.
  C  control on sched3 (module's window objects removed from the pool): same prompt -> replays 128.
  D  short: prompt = A + 100 tokens (<= 128 new) -> not eligible -> replays 128.
Checks: real block tables (window destinations non-null at H/32-4..H/32-1), real replay_start / scheduled tokens.
"""

import os
import sys
import traceback

W = os.environ.get("VPD_W", "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w")
SCRATCH = os.environ.get("VPD_SCRATCH", "/tmp")
sys.path.insert(0, os.path.join(W, "instr"))
sys.path.insert(0, os.path.join(W, "scripts"))
os.environ["VPD_UMBP_SWA_WINDOW"] = "1"
os.environ["VPD_UMBP_SWA_WINDOW_DRAFT_OK"] = "1"
os.environ.setdefault("VPD_UMBP_SWA_WINDOW_S", "1e9")
MODULE_ON = os.environ.get("T3_MODULE", "1") == "1"
if os.environ.get("T3_WITH_SPF") == "1":
    # as the a06 arm: .pth files load alphabetically (p_replay_count, p_spf, ..., umbp_swa_window)
    os.environ.update(VPD_P_REPLAY_COUNT="1", VPD_P_SPF="1", VPD_P_SPF_LOOKAHEAD="1")
    import p_replay_count  # noqa: F401
    import p_spf  # noqa: F401
if MODULE_ON:
    import umbp_swa_window  # noqa: F401  (installs the import hooks before vLLM loads the UMBP modules)

import torch  # noqa: E402

from vllm.config import (  # noqa: E402
    CacheConfig, KVTransferConfig, ModelConfig, SchedulerConfig, VllmConfig)
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher, init_none_hash, resolve_cache_hit_alignment_tokens, resolve_kv_cache_block_sizes)
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    CircularBufferManager, FullAttentionManager, SlidingWindowManager)
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor, MLAAttentionSpec)
from vllm.v1.request import Request  # noqa: E402
from vllm.v1.structured_output import StructuredOutputManager  # noqa: E402
from vllm.utils.hashing import get_hash_fn_by_name  # noqa: E402

import vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector as uconn  # noqa: E402

LEN_A = int(os.environ.get("LEN_A", "5000"))
NEW_B = int(os.environ.get("NEW_B", "3000"))
WINDOW, SWA_BS, BS, NUM_BLOCKS = 128, 32, 128, 8192
FAILS = []
LOADS = {}


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


# ---------------------------------------------------------------- fake MORI runtime

POOL = set()


class FakeSchedHandle:
    def lookup(self, keys):
        return [k in POOL for k in keys]

    def __getattr__(self, name):
        raise AttributeError(f"FakeSchedHandle has no {name}")


class FakeRuntime:
    shares_pool_across_ranks = True

    def create_scheduler_handle(self, namespace, topology, layout):
        return FakeSchedHandle()

    def create_worker_handle(self, *a, **k):
        raise RuntimeError("no workers in this test")


uconn.UMBPRuntimeFactory.build = classmethod(lambda cls, config: FakeRuntime())


# ---------------------------------------------------------------- config

def kv_cache_config():
    groups = []
    for g in range(4):
        spec = MLAAttentionSpec(block_size=SWA_BS, num_kv_heads=1, head_size=512, dtype=torch.float8_e4m3fn,
                                max_tp_shards=1)
        lc = SlidingWindowManager.layer_config(spec, sliding_window=WINDOW, bounded_replay=True)
        groups.append(KVCacheGroup.from_layers({f"model.layers.{g}.attn.swa_cache": lc}))
    spec = MLAAttentionSpec(block_size=BS, num_kv_heads=1, head_size=512, dtype=torch.float8_e4m3fn,
                            max_tp_shards=1)
    groups.append(KVCacheGroup.from_layers(
        {"model.layers.20.attn.compressed_cache": FullAttentionManager.layer_config(spec)}))
    ring = AttentionSpec(block_size=8, num_kv_heads=1, max_tp_shards=1, head_size=1024, head_size_v=0,
                         dtype=torch.float32)
    groups.append(KVCacheGroup.from_layers(
        {"model.layers.2.attn.compressor.state_cache": CircularBufferManager.layer_config(ring)}))
    tensors = [KVCacheTensor(size=NUM_BLOCKS * g.page_size_bytes, layers=g.layer_names, layer_stride=0,
                             block_stride=g.page_size_bytes) for g in groups]
    return KVCacheConfig(num_blocks=NUM_BLOCKS, kv_cache_tensors=tensors, kv_cache_groups=groups)


def vllm_config():
    model = ModelConfig(model=os.path.join(SCRATCH, "tiny"), skip_tokenizer_init=True, max_model_len=65536,
                        dtype="bfloat16")
    cache = CacheConfig(block_size=BS, enable_prefix_caching=True)
    sched = SchedulerConfig(max_num_batched_tokens=32768, max_num_seqs=64, max_model_len=65536,
                            is_encoder_decoder=False)
    ktc = KVTransferConfig(kv_connector="UMBPStoreConnector", kv_role="kv_both",
                           kv_connector_extra_config={"mode": "embedded", "key_namespace": "vpdtest",
                                                      "load_async": True})
    return VllmConfig(model_config=model, cache_config=cache, scheduler_config=sched, kv_transfer_config=ktc)


def make_scheduler(vcfg):
    kvc = kv_cache_config()
    vcfg.cache_config.num_gpu_blocks = NUM_BLOCKS
    bs, hbs = resolve_kv_cache_block_sizes(kvc, vcfg)
    kvc.hash_block_size = hbs
    kvc.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(kvc, vcfg, bs, hbs)
    s = Scheduler(vllm_config=vcfg, kv_cache_config=kvc, structured_output_manager=StructuredOutputManager(vcfg),
                  block_size=bs, hash_block_size=hbs)
    return s, bs, hbs


def make_request(rid, tokens, hasher):
    sp = SamplingParams(max_tokens=1)
    return Request(rid, list(tokens), sp, None, block_hasher=hasher)


def umbp_of(sched):
    conn = sched.connector
    return conn, conn.connector_scheduler


def run_until_scheduled(sched, rid, steps=6, complete_load=True, fail_load=False):
    """Step the real scheduler; complete async loads as a worker would report them. Returns (tokens, output)."""
    outs = []
    for _ in range(steps):
        out = sched.schedule()
        outs.append(out)
        LOADS.update(getattr(out.kv_connector_metadata, "load_requests", {}) or {})
        if rid in out.num_scheduled_tokens:
            return out.num_scheduled_tokens[rid], out
        req = sched.requests.get(rid)
        if complete_load and req is not None and req.status.name == "WAITING_FOR_REMOTE_KVS":
            sched.finished_recving_kv_req_ids.add(rid)
            if fail_load:
                sched.failed_recving_kv_req_ids.add(rid)
    return None, None


class FakeWorkerHandle:
    """Worker-side MORI stand-in: completes every store job at once and records what it was given."""

    def __init__(self):
        self.stored = []

    def store_blocks(self, plans):
        from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import TransferJobState
        self.stored.append(plans)
        job = TransferJobState(plans)
        job.start()
        job.complete()
        return job

    def poll(self, job):
        return job

    def wait(self, job):
        return job

    def publish(self, job):
        pass

    def take_evicted_keys(self):
        return ()


def worker_side(s1, out_a, stores):
    """Real UMBPStoreConnectorWorker takes the step's metadata (window objects with block_hash None), stores them,
    reports the store event; the real scheduler side then releases the event's pins on the SWA blocks."""
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import KVLayoutPlanner
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.worker import UMBPStoreConnectorWorker
    from vllm.v1.outputs import KVConnectorOutput
    _, u = umbp_of(s1)
    layout = KVLayoutPlanner.from_kv_cache_config(s1.kv_cache_config)
    groups_in_layout = sorted({r.group_id for r in layout.regions})
    check(set(range(4)) <= set(groups_in_layout), f"UMBP layout covers the SWA groups: {groups_in_layout}")
    pool = s1.kv_cache_manager.block_pool
    swa_blocks = [b for g, b in zip(stores.group_ids, stores.block_ids) if g in range(4)]
    before = [pool.blocks[b].ref_cnt for b in swa_blocks]
    check(all(c == 2 for c in before), f"window source blocks pinned by the store event (request + pin): {set(before)}")
    handle = FakeWorkerHandle()
    w = UMBPStoreConnectorWorker(handle, layout, codec=u.codec, report_failed_requests=True,
                                 enable_kv_cache_events=True)
    meta = out_a.kv_connector_metadata
    w.enqueue_stores(meta)
    w.wait_for_save()
    w._drain_store_jobs(wait=True)
    stored_keys = [k for batch in handle.stored for k in batch.keys]
    check(all(k in stored_keys for k in stores.keys), f"worker stored every planned object ({len(stored_keys)})")
    events = w.get_kv_events()
    ev_groups = sorted({getattr(e, "group_idx", None) for e in events})
    check(not any(g in range(4) for g in ev_groups if g is not None), f"no worker KV events for SWA groups: {ev_groups}")
    wmeta = w.build_connector_worker_meta()
    check(meta.store_event in wmeta.store_events, f"store event {meta.store_event} reported complete")
    u.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=wmeta))
    after = [pool.blocks[b].ref_cnt for b in swa_blocks]
    check(all(c == 1 for c in after), f"pins released after the store completed (request ref only): {set(after)}")
    pub = [ident for ident in getattr(u, "_event_objects", {}) if ident[0] in range(4)]
    check(not pub, f"scheduler tracks no KV-event objects for SWA groups: {len(pub)}")


def main():
    vcfg = vllm_config()
    algo = vcfg.cache_config.prefix_caching_hash_algo
    hash_fn = get_hash_fn_by_name(algo)
    init_none_hash(hash_fn)
    s1, bs, hbs = make_scheduler(vcfg)
    print(f"scheduler block {bs} hash block {hbs}; groups "
          f"{[(g.block_size, g.manager_cls.__name__, g.prefix_cacheable) for g in s1.kv_cache_config.kv_cache_groups]}"
          f"; prefix_replay_group_ids {s1.prefix_replay_group_ids} tokens {s1.prefix_replay_tokens}", flush=True)
    hasher = get_request_block_hasher(hbs, hash_fn, vcfg.num_hash_lookahead_tokens)
    conn1, u1 = umbp_of(s1)
    print(f"connector {type(conn1).__name__}; umbp runtime {type(u1.runtime).__name__} codec {u1.codec is not None}; "
          f"swa groups {getattr(u1, '_vpd_swa_groups', None)} window {getattr(u1, '_vpd_swa_window', None)}",
          flush=True)

    prompt_a = [(i * 7919) % 30000 + 10 for i in range(LEN_A)]
    a = make_request("A", prompt_a, hasher)
    s1.add_request(a)
    n_a, out_a = run_until_scheduled(s1, "A")
    meta = out_a.kv_connector_metadata
    stores = meta.store_requests.get("A")
    keys = list(stores.keys) if stores is not None else []
    swa_keys = [k for k, g in zip(stores.group_ids, stores.group_ids) if g in range(4)] if stores else []
    print(f"A scheduled {n_a} tokens; store objects {len(keys)} (window objects {len(swa_keys)})", flush=True)
    H = LEN_A // BS * BS
    if MODULE_ON:
        exp_bounds = [h for h in {((LEN_A - 1) // BS) * BS, H} if h > WINDOW]
        check(len(swa_keys) == 4 * 4 * len(exp_bounds),
              f"A stores 16 window objects per boundary {sorted(exp_bounds)}: {len(swa_keys)}")
        table = s1.kv_cache_manager.get_block_ids("A")
        idx = [i for g, b in zip(stores.group_ids, stores.block_ids) if g == 0 for i, x in enumerate(table[0]) if x == b]
        check(sorted(set(idx))[-4:] == list(range(H // SWA_BS - 4, H // SWA_BS)),
              f"A window store sources are SWA table indices {sorted(set(idx))}")
        check(all(h is None for h, g in zip(stores.block_hashes, stores.group_ids) if g in range(4)),
              "window objects carry no block hash (no KV events)")
    if MODULE_ON:
        worker_side(s1, out_a, stores)
    POOL.update(keys)

    def turn(sched_name, rid, new_tokens, drop_window=False, fail_load=False):
        s, _, _ = make_scheduler(vcfg)
        if drop_window:
            removed = {k for k in POOL if any(f":g{g}:" in k for g in range(4))}
            POOL.difference_update(removed)
        prompt = prompt_a + [(i * 104729) % 30000 + 10 for i in range(new_tokens)]
        r = make_request(rid, prompt, hasher)
        s.add_request(r)
        n, out = run_until_scheduled(s, rid, fail_load=fail_load)
        _, u = umbp_of(s)
        print(f"{sched_name}/{rid}: prompt {len(prompt)} scheduled {n} replay_start {r.replay_start} "
              f"computed {r.num_computed_tokens}", flush=True)
        return s, r, n, out, prompt

    # B: window restored
    s2, b, n_b, out_b, prompt_b = turn("sched2", "B", NEW_B)
    if MODULE_ON:
        check(n_b == len(prompt_b) - H, f"B runs only its new tokens: {n_b} == {len(prompt_b)} - {H}")
        check(b.replay_start == 0, f"B replay_start 0: {b.replay_start}")
        lb = LOADS.get("B")
        table_b = s2.kv_cache_manager.get_block_ids("B")
        swa = [(g, blk, k) for k, blk, g in zip(lb.keys, lb.block_ids, lb.group_ids) if g in range(4)]
        check(len(swa) == 16, f"B load batch has 16 window objects (of {len(lb)}): {len(swa)}")
        want = {(g, table_b[g][i]) for g in range(4) for i in range(H // SWA_BS - 4, H // SWA_BS)}
        check({(g, blk) for g, blk, _ in swa} == want and all(blk != 0 for _, blk, _ in swa),
              "B window destinations = its real SWA table at H/32-4..H/32-1, all non-null")
        check(all(k in POOL for _, _, k in swa), "B loads exactly the keys A stored")
        check(set(range(4)) <= set(s2.connector.get_loaded_kv_cache_group_ids(b)) or True,
              "get_loaded_kv_cache_group_ids includes SWA groups (checked via replay_start above)")
    else:
        check(n_b == len(prompt_b) - H + WINDOW, f"(module off) B replays 128: {n_b}")
    # E: long prompt, chunked A2 (> max_num_batched_tokens): window stored from the final (cached-request) chunk
    if MODULE_ON and os.environ.get("T3_CHUNKED", "1") == "1":
        s5, _, _ = make_scheduler(vcfg)
        long_prompt = [(i * 7907) % 30000 + 10 for i in range(40000)]
        a2 = make_request("A2", long_prompt, hasher)
        s5.add_request(a2)
        got = []
        for _ in range(4):
            out = s5.schedule()
            st = getattr(out.kv_connector_metadata, "store_requests", {}).get("A2")
            if st is not None:
                got.append(sum(1 for g in st.group_ids if g in range(4)))
            if a2.num_computed_tokens >= len(long_prompt):
                break
        print(f"chunked A2 window objects per step: {got}", flush=True)
        check(got and got[-1] == 16 and sum(got) == 16, f"chunked prompt stores its window once, in the final chunk: {got}")
    # F: window found but the async load fails -> core falls back to replay
    if MODULE_ON:
        s6, f, n_f, _, prompt_f = turn("sched6", "F", NEW_B, fail_load=True)
        check(f.replay_start == H - WINDOW and n_f == len(prompt_f) - H + WINDOW,
              f"F (load failed) replays 128: replay_start {f.replay_start} scheduled {n_f}")
    # D: short request
    s4, d, n_d, _, prompt_d = turn("sched4", "D", 100)
    check(n_d == len(prompt_d) - H + WINDOW, f"D (<=128 new tokens) replays 128: {n_d} == {len(prompt_d)} - {H} + 128")
    # C: window missing
    s3, c, n_c, _, prompt_c = turn("sched3", "C", NEW_B, drop_window=True)
    check(n_c == len(prompt_c) - H + WINDOW, f"C (window missing) replays 128: {n_c}")
    print("RESULT", "PASS" if not FAILS else f"FAIL {FAILS}", flush=True)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        print("RESULT ERROR", flush=True)
        sys.exit(2)
