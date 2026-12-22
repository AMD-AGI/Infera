- Running: go_r16p3.sh (scripts/launch) -> s12-<recorded-node>-base (GSM8K 0.91, warmup) then s12-<recorded-node>-p3; traces + GSM8K per half. ETA ~18:30Z.
- 16:40Z overlays/rsv_equal_v2 (md5 2da781d3): rsv overlay + one-time WARNING on first collapse / first unequal-size call, to verify the branch in the next rsv run (v1 untouched).

## Update 2026-11-29 17:15Z (packup trigger)
- s12-<recorded-node>-base (job <allocation>) 203,116.5, qps 14.48, TTFT 1.71/3.52, GSM8K 0.91; P trace sparse MLA OPUS 69.7 ms/step, step 501 ms.
- s12-<recorded-node>-p3 booting/warmup: SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 and overlay confirmed inside the P container; smoke 17:08:44Z;


## Update 2026-11-30 01:15Z (packup trigger)
- r20 base 205,711.8 (P hit 0.687; TTFT p50/p90/p99 1.69/3.45/202 s). Same-node SPF base over 3 jobs: 194,136 / 193,042 / 205,712 (6.6% spread).
- r20 p3 running (env confirmed, GSM8K 0.875), score ~01:59Z. Next allocation <request> pending (go_r21host.sh ready: md5 673d6a44).
- New: overlays/hicache_rc (formatter fix) and scripts/launch/go_r21host.sh; UMBP backend finding (mori.umbp -> user decision pending).
- 01:40Z r20 P3 trace: steps 0-6 474-486 ms vs base 503-505 ms (sparse_mla ~51 vs ~73 ms); step 7's 2654 ms wall is profiler-stop idle (busy 476 ms).
- 02:02Z r20 P3 repeat: 208,814.0 vs base 205,711.8 (+1.5%, inside the 6.6% same-node spread); <recorded-node> pair -0.5%. Trace win repeats.
  DECISION: keep P3 in the stack (kernel win, GSM8K unchanged, op semantics = OPUS). <recorded-node> (<allocation>) released 02:01Z.

## Update 2026-11-30 02:15Z (packup trigger)
- Machines: <recorded-node> job <allocation> released 02:01Z; granted <recorded-node> job <allocation> (<qos>, <request>, to 06:05Z after the pool's extension).
- r21 host-tier A/B (scripts/launch/go_r21host.sh md5 673d6a44) started 02:04:34Z: node limits captured (RAM 2,751 GiB / 2,535 avail,
  memlock unlimited, no hugepages, GTT 1.34 TiB per card); model staged in 198 s; h3 (ratio 3 + overlays/hicache_rc) booting since 02:10:16Z.
- Decision 02:02Z: P3 kept in the stack (pairs -0.5% / +1.5%; trace -21.5 / -22.7 ms/step; GSM8K unchanged).
