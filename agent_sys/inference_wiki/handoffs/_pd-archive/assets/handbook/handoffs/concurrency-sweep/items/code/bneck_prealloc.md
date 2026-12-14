# bneck_prealloc.py - what / why / how

What: a log-statistics script (standard library only) that reads the SGLang PD decode and prefill server logs of one
run and prints, per decode DP rank, running requests, KV token usage, the prealloc-req queue (requests whose decode KV
is being allocated / waiting for allocation) with the fraction of samples where it is > 0, transfer-req, queue-req,
generation tok/s and the implied decode step time; and for the prefill PP0 rank, batches/s, new vs cached token rates
(prefix hit), queue, bootstrap and inflight counts. It is the campaign's `bneck` script with the log paths turned into
arguments; logic unchanged.

Why: in the GLM-5.2 concurrency sweeps the prealloc-wait fraction tracked the throughput peak (C80 0.11, C88 0.35,
C96 0.59 on one stack; C96 0.35, C104 0.58, C108 0.73, C112 0.90 on the next; peak around 0.5-0.6). Prefill batches/s
told a prefill-bound stack (garble-free settings, 1.5-1.7/s) from a decode-bound one (1.93/s).

How: `python3 -I bneck_prealloc.py <decode.log> <prefill0.log> 10 3` after a run; the window skips 10 min after the
decode first runs >= 8 requests (AgentX warm-up sends max_tokens=1 requests, so no decode batch lines appear for a long
time) and the last 3 min. It requires SGLang's periodic "Decode batch," / "Prefill batch," log lines with the
`#running-req`, `#prealloc-req`, `#transfer-req`, `token usage`, `accept len`, `gen throughput (token/s)` fields
(field names can differ between SGLang versions; check one log line first).
