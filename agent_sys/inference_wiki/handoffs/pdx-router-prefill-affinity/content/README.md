# PD prefill router: keep per-conversation affinity (switch policy, or enlarge the cache_aware tree) -> +63-68% AgentX

## Purpose

One lever, measured: in SGLang PD disaggregation with several prefill (P) DP ranks, on a long multi-turn agentic workload
(AgentX), **the router must send each conversation's next turn to the P rank that still holds its prefix**. The old
SGLang router (sgl-model-gateway, shipped in the 2026-11-11 ROCm image) with `--prefill-policy cache_aware` keeps an
approximate per-rank prefix tree capped at `--max-tree-size` = 67,108,864 characters (2^26) and LRU-trims it every 60 s.
On this workload that tree is smaller than the live conversation set, so the router forgets conversations whose KV is
still in the engine (GPU or HiCache host tier), routes the next turn by load to another rank, and the whole context is
recomputed. Either change restores affinity:

- **switch the router policy**: old gateway `--prefill-policy consistent_hashing` (hash of `X-SMG-Routing-Key`, which the
  AgentX client sets per conversation), or the newer Rust `sgl-router --policy sticky --routing-key-header
  x-smg-routing-key --sticky-fallback-policy round_robin`;
- **enlarge the tree**: keep `cache_aware` and pass `--max-tree-size 1073741824` (2^30).

Success criterion used: score at c768 vs the same stack with the default router (r57, 202,045.1 tok/s/GPU), engine
flags unchanged. Result: +63.2% (policy switch) and +68.0% (bigger tree) - PASS, single runs.

Not the cause [first-hand]: engine/HiCache code (the 11-11 engine reaches the newer nightly's numbers once routing is
fixed), kernels (P uncached compute ~133k tok/s in every run), decode, KV transfer, speculative decoding.

Transferability: any SGLang PD deployment with >1 prefill DP rank and conversations whose context per rank exceeds what
the router tree holds (here ~17.7M tokens per rank at 3.8 request bytes per token, vs ~36M GPU + ~55M host tokens of
engine cache per rank). The bigger the engine's cache (HiCache host tier) relative to the router tree, the larger the loss.

## Design trap: the router forgets what the engine still stores (why this is the headline)

The engine's cache and the router's routing metadata are sized and evicted **independently**. In the old
sgl-model-gateway, `cache_aware` keeps its own approximate text tree per P DP rank, capped by `--max-tree-size`
(default 2^26 = 67,108,864 characters, ~17.7M tokens here) and trimmed by LRU every 60 s, with no link to what the
engine actually holds. The engine keeps far more per rank: ~36M tokens of GPU KV plus ~55M tokens in the HiCache host
tier. Once the router's metadata for a conversation is evicted, the router no longer knows which rank holds its KV,
routes the next turn by load (wrong rank ~3/4 of the time with 4 ranks), and the KV that is still cached is never
used: the request is recomputed elsewhere.

Measured cost of that mismatch on r57 (first-hand, cumulative per P engine incl. warmup): the HiCache host tier was
written in full (write-through backups 190-196M tokens per P engine, host pool 100% used, 0 tokens dropped), but only
71-74 load-backs (11-12M tokens) ever read it back; host-tier hits were 1.0% of prompt tokens. With affinity kept (same
engine, E1/E1b) the same host tier served 8.3-8.6% of prompt tokens, and with the nightly's sticky router 678-791
load-backs per P engine (135-188M tokens). In other words, on the default router the host memory spent on HiCache
(~100 GB per P rank here) bought almost nothing, and GPU-resident prefixes were lost to misrouting too
(P miss 8.6% vs 4.5-4.7%).

Rule for any PD deployment with HiCache or a large KV pool: the router's affinity memory must be at least as large as
the engine's cache (GPU + host) for the live set, or the router must not rely on its own memory at all
(session-affinity hashing / sticky routing, or a cache_aware that is fed by the engines' KV events, as in the newer
sgl-router). Check it: router tree capacity (chars) / request bytes-per-token >= engine cached tokens per rank.

## Router policies tried: cache_aware vs sticky (old gateway and new sgl-router)

All on DeepSeek-V4.1-Flash 2P1D (2 P engines x DPA2 + D TP4 DPA4), c768, HiCache 1.5; single runs; first-hand unless
marked. "Collapsed" = one P received almost all prefill traffic and the other went idle (per-P `Prefill batch`
queue / last-batch times, router `/metrics`); such runs were stopped without a score.

| router | policy / flags | how it keeps affinity | outcome |
|---|---|---|---|
| old sgl-model-gateway (11-11 image) | `--prefill-policy cache_aware` (default `--max-tree-size` 2^26 chars, LRU every 60 s) | own approximate TEXT tree per DP rank; above match 0.3 -> deepest-match rank, else min-load | r57 **202,045**: affinity lost once the tree evicts a live conversation; host tier unused (1.0%) |
| old sgl-model-gateway | `cache_aware --max-tree-size 1073741824` | same tree, 16x larger | E1b **339,481** |
| old sgl-model-gateway | `--prefill-policy consistent_hashing` | hash of `X-SMG-Routing-Key` (per conversation); no load term, no memory to evict | E1 **329,794**, P balanced |
| new Rust sgl-router (SGLang 1.0) | `--policy cache_aware` (official AgentX recipe defaults; P publish `--kv-events-config` + `--load-publish-endpoint auto`) | tree fed by the engines' KV events (device + host blocks), not by the router's own guess | collapsed onto p0 in nt1e (p1 idle after ~6 min); with `--worker-queue-limit 64` once balanced (nt1f, rocm724 image: **296,127**, host share 7.6%) but collapsed again in nt2r; adding `--cache-affinity-min-match-ratio 0.3` (nt2s collapsed, nt1s balanced) and `--cache-pending-prefix-max-followers 16 --cache-pending-prefix-ttl-ms 30000` (nt2t, nt1t both collapsed) did not fix it. Cause not established [H: the first warmup burst shares a cold prefix and pending-prefix stakes put it all on one P, the other P never becomes a candidate] |
| new sgl-router | `--policy sticky --routing-key-header x-smg-routing-key --sticky-idle-secs 3600 --sticky-fallback-policy power_of_two` | key -> worker binding kept for 3600 s idle; NEW keys placed by the fallback | collapsed: first warmup wave split ~10:1 (prefill requests 298 vs 84; p1 idle after ~4.5 min); bindings then pin all later turns to that split |
| new sgl-router | same, `--sticky-fallback-policy round_robin` (sgl-router's default fallback) | key binding + deterministic alternation for new keys | balanced (371/363 -> 141/140 queue in the first 7 min); v187n3 **324,644** native, n33n1w 321,960 (other cluster), v187n2 332,472 with vLLM-aligned kernels |

Takeaways: (1) a cache_aware router is only as good as its memory of where prefixes live - the old one's own text tree
is too small by default, the new one's KV-event tree is accurate but its admission/fallback logic collapsed here;
(2) sticky (new) / consistent_hashing (old) needs no cache memory at all and was the robust choice; (3) with sticky, the
fallback policy for NEW keys matters: power_of_two herded the first burst, round_robin did not.

## How to run

`items/command` (executable, placeholder form) shows the three router command lines and the client. Knobs:

| knob | where | value |
|---|---|---|
| `--prefill-policy cache_aware` (reference) | old router `python3 -m sglang_router.launch_router --pd-disaggregation ... --dp-aware` | default `--max-tree-size 67108864`, `--eviction-interval-secs 60` (logged at start), `cache_threshold 0.3`, `balance_abs/rel 64/1.5` |
| `--prefill-policy consistent_hashing` (E1) | same router | key = request header `X-SMG-Routing-Key` (client sets it from the conversation's correlation id) |
| `--max-tree-size 1073741824` (E1b) | same router, cache_aware | 16x the default |
| `--policy sticky --routing-key-header x-smg-routing-key --sticky-fallback-policy round_robin --sticky-idle-secs 3600` | new Rust `sgl-router` (SGLang 1.0 images) | its `cache_aware` and `sticky` with `power_of_two` fallback collapsed onto one P in our tests; use round_robin fallback |

Read the effect from the P engines' `Prefill batch` log lines (`#new-token`, `#cached-token`, `#queue-req`) and the
decode `Decode batch` lines (`#running-req`, `#transfer-req`); `items/code/state.py` (with `ts.py`) prints the
steady-window table; `items/code/reuse_dist.py` computes per-conversation LRU reuse distance from the client trace.

## Result

| run | router (P side) | tok/s/GPU | P hit (steady) | host-tier share | P queue per P | decode running / waiting-for-KV per rank | TTFT p50/p90 | ITL p50 |
|---|---|---|---|---|---|---|---|---|
| r57 reference | cache_aware, tree 2^26 | 202,045.1 | 0.914 | 1.0% | 113 / 116 | 39 / 120 | 1.54 / 3.23 s | 10.7 ms |
| E1 | consistent_hashing | **329,793.7** (+63.2%) | 0.953 | 8.3% | 24 / 17 | 99.6 / 29.0 | 1.60 / 2.87 s | 17.6 ms |
| E1b | cache_aware, tree 2^30 | **339,481.3** (+68.0%) | 0.955 / 0.953 | 8.6% | 10.9 / 12.3 | 104.6 / 20.0 | 1.60 / 2.46 s | 18.0 ms |
| v187n3 cross-check | SGLang 1.0 nightly, sgl-router sticky | 324,644.0 | 0.951 | 9.8% | 11 / 17 | 97.5 / 21.9 | 2.03 / 7.84 s | 17.4 ms |

Chain: same P compute (~133k uncached tok/s) -> miss share 8.6% -> ~4.7% -> P stops saturating -> decode admits ~2.5x
more requests -> closed loop runs faster (qps 14.7 -> 21-22). Offline replay of r57's request sequence had predicted a
steady miss of ~4.6% for an unbounded tree; E1b measured 4.5-4.7%. Engine counters: HiCache load-backs per P engine 71-74
(r57) vs 678-791 (nightly sticky): the host tier is filled in both, but only used when returns land on the right rank.

## Environment

See `items/env/environment.md`. 8x MI355X per node; images `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`
(SGLang 6be0d75ae, old gateway 0.3.2) for r57/E1/E1b and `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`
(SGLang 5d521f0d2a) for v187n3. Runs 2026-12-01 (r57, v187n3) and 2026-12-02 (E1, E1b).

## Watch out

See `items/watchout`. Short form: single runs and cross-cluster; ITL/interactivity get worse because decode carries
2.5x more requests (throughput-oriented trade); the new sgl-router's default cache_aware and sticky+power_of_two
fallback collapsed onto one P in our runs (cause not established) - use round_robin fallback; a baseline measured with the
default old router understates every later A/B on this workload.
