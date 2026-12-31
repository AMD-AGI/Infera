###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
from __future__ import annotations

import argparse
import os

from infera.router.policy.factory import POLICY_NAMES
from infera.router.policy.session_affinity import SESSION_AFFINITY_MODES


def _session_ttl(raw: str) -> int:
    ttl = int(raw)
    if not 1 <= ttl <= 86400:
        raise argparse.ArgumentTypeError(f"must be 1..86400 seconds, got {ttl}")
    return ttl


def _non_negative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def parse_server_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infera server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--timeout-keep-alive",
        type=int,
        default=int(os.environ.get("INFERA_TIMEOUT_KEEP_ALIVE", "900") or 900),
        help="Seconds the router keeps an idle client connection open (uvicorn "
        "timeout_keep_alive, whose own default is 5). Agentic clients reuse one "
        "connection per session across idle turns, and one that resends just as "
        "the router closes it fails with a server disconnect, so keep it above the "
        "longest idle gap. Python backend only: the Rust backend never closes "
        "idle connections. Overrides $INFERA_TIMEOUT_KEEP_ALIVE.",
    )
    parser.add_argument(
        "--discovery-backend",
        choices=("etcd", "kubernetes"),
        default="kubernetes",
        help="Worker discovery transport. 'kubernetes' (default) watches worker "
        "Pods via the in-cluster API server (no etcd; workers self-register into "
        "their Pod annotation; requires --k8s-label-selector / "
        "$INFERA_K8S_LABEL_SELECTOR). 'etcd' watches an external etcd "
        "(--etcd-endpoint). 'kubernetes' is the infera analogue of dynamo's "
        "discoveryBackend=kubernetes.",
    )
    parser.add_argument(
        "--etcd-endpoint",
        default=None,
        help="Etcd endpoint (host:port, host, or http(s)://...). Required for "
        "--discovery-backend=etcd. The server watches --etcd-prefix for worker "
        "register / lease-expire events. Multiple servers can share one etcd.",
    )
    parser.add_argument(
        "--etcd-prefix",
        default="/infera/workers/",
        help="Etcd key prefix for worker records (default: /infera/workers/)",
    )
    parser.add_argument(
        "--k8s-label-selector",
        default=os.environ.get("INFERA_K8S_LABEL_SELECTOR"),
        help="Label selector for worker Pods with --discovery-backend=kubernetes "
        "(e.g. 'infera.amd.com/deployment=my-idep'). Required for that backend; "
        "scope it to this deployment's workers. Defaults to "
        "$INFERA_K8S_LABEL_SELECTOR (injected by the operator).",
    )
    parser.add_argument(
        "--k8s-namespace",
        default=None,
        help="Namespace to watch with --discovery-backend=kubernetes (default: "
        "the Pod's own namespace from the mounted ServiceAccount).",
    )
    parser.add_argument(
        "--request-transport",
        choices=("http", "nats"),
        default="nats",
        help="How the router reaches the selected worker. 'nats' (default) "
        "publishes to the worker's per-instance NATS subject and streams the reply "
        "over a reply inbox (dynamo-style; worker selection / kv-aware are "
        "unchanged; requires the workers to run request-transport=nats and a "
        "reachable --nats-server). 'http' forwards directly to the worker URL.",
    )
    parser.add_argument(
        "--router-backend",
        choices=("python", "rust"),
        default=os.environ.get("INFERA_ROUTER_BACKEND", "python"),
        help="Router data-plane implementation. 'python' (default) runs the "
        "in-process asyncio router. 'rust' execs the infera-router binary "
        "(multi-core data plane) for the hot path; it covers every choice of "
        "--router-policy, --discovery-backend, --request-transport and "
        "--kv-event-transport, but not --router-mode direct or "
        "--enable-profiling. Overrides $INFERA_ROUTER_BACKEND.",
    )
    parser.add_argument(
        "--router-mode",
        choices=("auto", "direct"),
        default=os.environ.get("INFERA_ROUTER_MODE", "auto"),
        help="Worker selection mode. 'auto' (default) selects the worker "
        "in-process via --router-policy (kv-aware / round-robin) and PD-preferred "
        "AutoRouter. 'direct' trusts an upstream GAIE Inference Gateway EPP: it "
        "dispatches to the worker named by the 'x-worker-instance-id' request "
        "header and skips in-process selection (falls back to policy pick when the "
        "header is absent). Overrides $INFERA_ROUTER_MODE.",
    )
    parser.add_argument(
        "--router-policy",
        choices=POLICY_NAMES,
        default="kv-aware",
        help="Worker selection strategy (used when --router-mode=auto). 'kv-aware' "
        "(default) subscribes to worker kv events and routes by prefix-cache "
        "locality (workers must publish kv events). 'round-robin' for a stateless "
        "spread.",
    )
    parser.add_argument(
        "--session-affinity",
        choices=SESSION_AFFINITY_MODES,
        default="off",
        help="On top of --router-policy, keep each session (x-session-id "
        "header) on the target it used last. 'prefill' pins prefill picks only; "
        "'both' also pins decode and mixed picks. Both router backends.",
    )
    parser.add_argument(
        "--session-affinity-ttl-seconds",
        type=_session_ttl,
        default=3600,
        help="Idle seconds before a session binding is dropped (1-86400, default 3600).",
    )
    parser.add_argument(
        "--decode-input-demand",
        choices=("off", "shadow", "on"),
        default=None,
        help="Rust backend with kv-aware only: pick Decode targets by in-flight "
        "input tokens. 'shadow' books demand and reports a suggestion without "
        "changing selection. Unset defers to $INFERA_DECODE_INPUT_DEMAND, else off.",
    )
    parser.add_argument(
        "--decode-request-weight",
        type=_non_negative_int,
        default=None,
        help="Rust backend with --decode-input-demand: input tokens charged per "
        "request a Decode target already holds, so DP ranks are balanced by "
        "request count as well as tokens. Unset defers to "
        "$INFERA_DECODE_REQUEST_WEIGHT, else 0 (tokens only).",
    )
    parser.add_argument(
        "--pd-prefill-guard-release",
        choices=("decode", "completion"),
        default=None,
        help="Rust backend only: release a PD request's Prefill load when its "
        "Decode response ends ('decode') or when the Prefill response completes "
        "('completion'). Unset defers to $INFERA_PD_PREFILL_GUARD_RELEASE, else decode.",
    )
    parser.add_argument(
        "--listen-backlog",
        type=_non_negative_int,
        default=None,
        help="Rust backend only: accept backlog of the HTTP listener (capped by "
        "net.core.somaxconn). Unset defers to $INFERA_ROUTER_LISTEN_BACKLOG, else 4096.",
    )
    parser.add_argument(
        "--vllm-mooncake-serial",
        action="store_true",
        default=None,
        help="Rust backend with --request-transport http only: post a vLLM Mooncake "
        "PD request's Decode leg after its Prefill leg has answered, instead of "
        "both at once. A prefill that reorders its queue (cache-aware admission) "
        "can otherwise hold finished KV the decode has not reserved while the "
        "decode holds KV for requests the prefill has not started.",
    )
    parser.add_argument(
        "--kv-event-transport",
        choices=("zmq", "nats"),
        default="nats",
        help="Transport for the kv-aware policy's per-worker event feed. "
        "'nats' (default) subscribes once to a NATS broker (infera.kv.events.>); "
        "workers must run a relay (kv-event-transport=nats) to forward their engine "
        "events. 'zmq' opens one SUB socket per worker directly to its "
        "kv_events_endpoint.",
    )
    parser.add_argument(
        "--nats-server",
        default=None,
        help="NATS server URL for --kv-event-transport=nats (default: "
        "$NATS_SERVER or nats://127.0.0.1:4222).",
    )
    parser.add_argument(
        "--nats-req-idle-timeout",
        type=float,
        default=None,
        help="NATS request IDLE (inactivity / stall) timeout in seconds: max wait "
        "for the NEXT reply chunk (reset per chunk; NOT an overall deadline). On "
        "expiry the router returns 504 and aborts the worker. Built-in default 900: a "
        "backstop, because this transport has no connection to lose when a worker "
        "dies mid-stream. 0 = wait forever. "
        "Overrides $INFERA_NATS_REQ_IDLE_TIMEOUT.",
    )
    parser.add_argument(
        "--nats-req-max-duration",
        type=float,
        default=None,
        help="NATS request TOTAL (overall) timeout in seconds: hard wall-clock "
        "cap on the whole request regardless of token flow. On expiry the router "
        "interrupts the stream, returns 504 and aborts the worker. Built-in "
        "default 0 = OFF. Overrides $INFERA_NATS_REQ_MAX_DURATION when given.",
    )
    parser.add_argument(
        "--nats-req-max-pending",
        type=int,
        default=None,
        help="NATS request per-worker admission limit: max in-NATS backlog "
        "(num_pending + num_ack_pending) before the router returns 429. >0 makes "
        "the request path JetStream-backed. Built-in default 0 = OFF. Overrides "
        "$INFERA_NATS_REQ_MAX_PENDING when given.",
    )
    parser.add_argument(
        "--router-tokenizer-path",
        required=True,
        help="HuggingFace model id (e.g. Qwen/Qwen3-0.6B) or local path to a "
        "tokenizer.json file / directory containing one. Must match the "
        "tokenizer the workers use.",
    )
    parser.add_argument(
        "--kv-overlap-weight",
        type=float,
        default=1.0,
        help="kv-aware only: weight on the cache-locality term in "
        "cost = w * (request_blocks - hits) + load, where load counts blocks "
        "in flight plus a decayed total of blocks recently dispatched. Larger "
        "values favour cache reuse over load balance (default: 1.0). Used for "
        "mixed-pool routing and as the fallback when the prefill/decode "
        "weights below are unset.",
    )
    parser.add_argument(
        "--kv-prefill-overlap-weight",
        type=float,
        default=None,
        help="kv-aware + PD only: overlap weight when picking a PREFILL "
        "worker. Prefill is compute-bound and benefits enormously from "
        "cache hits (a hit skips the entire prefill pass), so this is "
        "set high. Defaults to --kv-overlap-weight if unset; typical "
        "production value: 20.0.",
    )
    parser.add_argument(
        "--kv-decode-overlap-weight",
        type=float,
        default=None,
        help="kv-aware + PD only: overlap weight when picking a DECODE "
        "worker. Decode is memory-bound on KV transfer and doesn't get "
        "much from a prefill-time cache hit, so this is low — routing "
        "by load is more important. Defaults to --kv-overlap-weight if "
        "unset; typical production value: 2.0.",
    )
    parser.add_argument(
        "--kv-default-chat-template-kwargs",
        default=None,
        help="kv-aware only: JSON object matching the workers' sglang "
        '--default-chat-template-kwargs, e.g. \'{"reasoning_effort": "high"}\'. '
        "The engine merges these into every request BEFORE the chat template "
        "runs, and nothing tells the router — so without this the router "
        "renders a different preamble than the worker and every block hash "
        "misses, silently, with the policy degrading to load balancing. Only "
        "needed as a fallback: the render probe reads the real value from each "
        "worker's /get_server_info at registration and prefers that.",
    )
    parser.add_argument(
        "--kv-token-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Rust backend, kv-aware only: keep the token ids of recent prompts "
        "and tokenize only the new text of a follow-up turn. "
        "--no-kv-token-cache makes the router tokenize every prompt in full. "
        "Unset defers to $INFERA_KV_TOKEN_CACHE, else on. "
        "Size it with INFERA_KV_TOKEN_CACHE_MB (default 2048).",
    )
    parser.add_argument(
        "--kv-default-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Rust backend, DeepSeek-V4.1: the workers' SGLANG_DEFAULT_THINKING. "
        "Unset defers to $INFERA_KV_DEFAULT_THINKING, else off.",
    )
    parser.add_argument(
        "--kv-dsv41-reasoning-effort",
        default=None,
        help="Rust backend, DeepSeek-V4.1: the workers' SGLANG_DSV41_REASONING_EFFORT "
        "(a tier, an integer budget 1-100 or a float 0-0.99). Unset defers to "
        "$INFERA_KV_DSV41_REASONING_EFFORT.",
    )
    parser.add_argument(
        "--kv-per-worker-template-kwargs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="kv-aware only: let each worker's own /get_server_info override "
        "--kv-default-chat-template-kwargs (default: on). Turning it off pins "
        "the whole fleet to the flag; it exists as a kill switch for a fleet "
        "where that endpoint reports something the router mishandles.",
    )
    parser.add_argument(
        "--router-tokenize",
        choices=("off", "on"),
        default=None,
        help="Rust backend only: router-side tokenization. 'on' tokenizes each "
        "chat request once in the router (through the --kv-token-cache prefix "
        "cache, off the async runtime) and forwards the ids as `input_ids` to "
        "SGLang workers whose render the startup probe confirmed (both PD legs "
        "get the same ids). Uses --router-tokenizer-path. Unset defers to "
        "$INFERA_ROUTER_TOKENIZE, else off (bodies unchanged).",
    )
    parser.add_argument(
        "--tokenizer-threads",
        type=_non_negative_int,
        default=None,
        help="Rust backend with --router-tokenize: concurrent tokenizations on "
        "the blocking pool (default 0 = number of CPUs).",
    )
    parser.add_argument(
        "--tokenizer-inline-max-bytes",
        type=_non_negative_int,
        default=None,
        help="Rust backend with --router-tokenize: request bodies up to this "
        "size are tokenized inline on the event loop thread, larger ones on "
        "the blocking pool (default 16384).",
    )
    # Issue #20 item 3 / PD §6.2 — speculative L3 prefetch endpoint.
    parser.add_argument(
        "--kvd-socket-path",
        default=None,
        help="UDS path for the kvd daemon. When set, exposes "
        "POST /v1/cache/prewarm so agentic harnesses can fire "
        "PrefetchHint frames at kvd (warms L3 → host RAM ahead of "
        "the next inference call). Without this flag the endpoint "
        "returns 503. Mirrors Anthropic's `cache_control` + NVIDIA "
        "Dynamo's `nvext.cache_control`; see PD §6.2.",
    )
    parser.add_argument(
        "--enable-profiling",
        action="store_true",
        default=os.environ.get("INFERA_ENABLE_PROFILING", "").lower() in ("1", "true", "yes"),
        help="Enable the unified torch-profiler control plane: "
        "POST /v1/admin/profile/start|stop forwards to each worker's native "
        "engine /start_profile|/stop_profile (SGLang/vLLM). Default OFF "
        "(returns 403), mirroring dynamo's system status server being disabled "
        "unless DYN_SYSTEM_PORT is set. Also enabled via "
        "$INFERA_ENABLE_PROFILING=1.",
    )
    parser.add_argument(
        "--enable-sla-metrics",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("INFERA_ENABLE_SLA_METRICS", "1").lower()
        not in ("0", "false", "no"),
        help="Enable TTFT/ITL/ISL/OSL and token counters on /metrics (default: "
        "on). Disable with --no-enable-sla-metrics or "
        "INFERA_ENABLE_SLA_METRICS=0 (python backend only; rust rejects the "
        "off switch). Required for useful Prometheus latency and throughput "
        "scrapes; the optional SLA planner reads the same histograms.",
    )
    parser.add_argument(
        "--enable-scaling-api",
        action="store_true",
        default=os.environ.get("INFERA_ENABLE_SCALING_API", "").lower() in ("1", "true", "yes"),
        help="Enable pool resizing over the admin API: GET/POST /v1/admin/scale "
        "reads and writes the replica counts on the InferaDeployment this "
        "server belongs to. Needs the operator (the deployment is found from "
        "this Pod's labels) and RBAC to patch inferadeployments. Default OFF "
        "(returns 403), since /v1/admin carries no authentication of its own. "
        "Also enabled via $INFERA_ENABLE_SCALING_API=1.",
    )
    parser.add_argument(
        "--request-max-retries",
        type=int,
        default=int(os.environ.get("INFERA_REQUEST_MAX_RETRIES", "1") or 1),
        help="Bounded failover: number of ALTERNATE mixed workers to try if a "
        "dispatch fails BEFORE any response data has reached the client "
        "(unreachable / NATS error / idle-timeout-before-first-token / 429 "
        "backlog). Mid-stream failures are not retried here; see "
        "--migration-limit for those. Default 1; 0 disables. "
        "Overrides $INFERA_REQUEST_MAX_RETRIES.",
    )
    parser.add_argument(
        "--migration-limit",
        type=int,
        default=int(os.environ.get("INFERA_MIGRATION_LIMIT", "0") or 0),
        help="Carry a streaming generation to another worker when its own goes "
        "away mid-stream, instead of ending the response with an error. The "
        "text produced so far is appended to the prompt so the client sees one "
        "uninterrupted stream. Requires the NATS transport, applies to mixed "
        "(non-PD) workers, and does not preserve sampling state -- the "
        "continuation is not byte-identical to what the original worker would "
        "have produced. Default 0 (disabled). Overrides $INFERA_MIGRATION_LIMIT.",
    )
    parser.add_argument(
        "--breaker-failure-threshold",
        type=int,
        default=int(os.environ.get("INFERA_BREAKER_FAILURE_THRESHOLD", "3") or 3),
        help="Consecutive pre-first-byte worker faults (5xx / unreachable; 4xx "
        "and 429 excluded) before the router takes a worker out of rotation. "
        "Failover alone forgets between requests, so a worker that is ACTIVE in "
        "discovery but broken for inference is otherwise re-picked forever. "
        "0 disables the breaker. Overrides $INFERA_BREAKER_FAILURE_THRESHOLD.",
    )
    parser.add_argument(
        "--breaker-cooldown-s",
        type=float,
        default=float(os.environ.get("INFERA_BREAKER_COOLDOWN_S", "5") or 5),
        help="Seconds a tripped worker is excluded before one probe request is "
        "admitted. Overrides $INFERA_BREAKER_COOLDOWN_S.",
    )
    parser.add_argument(
        "--breaker-max-cooldown-s",
        type=float,
        default=float(os.environ.get("INFERA_BREAKER_MAX_COOLDOWN_S", "60") or 60),
        help="Ceiling for the cooldown, which doubles on each failed probe. "
        "Overrides $INFERA_BREAKER_MAX_COOLDOWN_S.",
    )
    args = parser.parse_args(argv)
    rust_only = [
        flag
        for flag, value in (
            ("--decode-input-demand", args.decode_input_demand),
            ("--decode-request-weight", args.decode_request_weight),
            ("--pd-prefill-guard-release", args.pd_prefill_guard_release),
            ("--listen-backlog", args.listen_backlog),
            ("--vllm-mooncake-serial", args.vllm_mooncake_serial),
            # `off` is what the Python backend does anyway.
            ("--router-tokenize", None if args.router_tokenize == "off" else args.router_tokenize),
            ("--tokenizer-threads", args.tokenizer_threads),
            ("--tokenizer-inline-max-bytes", args.tokenizer_inline_max_bytes),
        )
        if value is not None
    ]
    if rust_only and args.router_backend != "rust":
        parser.error(f"{', '.join(rust_only)} requires --router-backend rust")
    # The Python router's twin of --vllm-mooncake-serial is INFERA_VLLM_MOONCAKE_SERIAL=1 (read by
    # VllmMooncakeProtocol). Its serial dispatcher posts both legs over HTTP, so with NATS-registered
    # workers it would skip their NATS admission limits; refuse it, as the Rust router refuses the flag.
    if (
        args.router_backend == "python"
        and os.environ.get("INFERA_VLLM_MOONCAKE_SERIAL") == "1"
        and args.request_transport != "http"
    ):
        parser.error("INFERA_VLLM_MOONCAKE_SERIAL=1 requires --request-transport http")
    return args
