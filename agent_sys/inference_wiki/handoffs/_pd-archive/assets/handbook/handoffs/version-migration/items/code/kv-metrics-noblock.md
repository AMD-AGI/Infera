# KV-metrics ZMQ PUSH: non-blocking send

What: in SGLang v0.5.21 the scheduler's auxiliary KV-metrics socket is a ZMQ PUSH that connects to an IPC endpoint
that nothing binds in a PD deployment. With KV events on (prefill leg, needed for kv-aware routing), the blocking
`sock_send` hangs the scheduler event loop once the send queue is full: the prefill answered one `/health`, then
nothing, with idle GPUs and no error.

Why this fix: telemetry must not be able to stall the scheduler. The patch sends with `zmq.NOBLOCK`, drops the
message on `zmq.Again` and warns once. KV events and Prometheus metrics are unaffected.

How: mount the patched file read-only over the image's file on both legs (decode never calls it with `--kv-events`
off), or bake it in. Failing-first test: 100 sends to an unbound PUSH with SNDHWM 4; stock file blocks > 10 s,
patched file returns and logs one warning. Upstream: sglang PR #46820 (ready for review at the time of writing).
Base: SGLang v0.5.21 image sources (`kv_events_publisher.py`); a teammate re-cut it for v0.5.22 as an image patch.
