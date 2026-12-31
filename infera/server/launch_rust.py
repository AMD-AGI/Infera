###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Hand off to the Rust router binary (``--router-backend rust``).

Validates the requested config against the Rust MVP's supported subset,
translates the server flags to the binary's CLI, and ``os.execvp``s it — the
Python process is replaced, so there's no supervisor or extra hop. Anything the
Rust backend doesn't cover yet errors with a pointer to ``--router-backend
python``.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

# (arg attr, required value, human name for the error message)
_REQUIRED = [
    ("router_mode", "auto", "GAIE direct mode"),
]

# Discovery backends the Rust binary implements.
_SUPPORTED_DISCOVERY = ("etcd", "kubernetes")

# Request transports the Rust binary implements.
_SUPPORTED_TRANSPORT = ("http", "nats")

# kv-event sources the Rust binary implements.
_SUPPORTED_KV_TRANSPORT = ("zmq", "nats")

# Routing policies the Rust backend implements.
_SUPPORTED_POLICIES = ("round-robin", "kv-aware")

# Where the Linux x86_64 wheel puts the router built from the same commit.
_BUNDLED_BINARY = Path(__file__).resolve().parents[1] / "_bin" / "infera-router"


def _find_binary() -> str:
    if env := os.environ.get("INFERA_ROUTER_BIN"):
        return env
    # Ahead of PATH: the bundled binary is the one this launcher's argv is
    # written for, while a copy on PATH may come from any other release.
    if _BUNDLED_BINARY.is_file():
        if not os.access(_BUNDLED_BINARY, os.X_OK):
            raise SystemExit(f"bundled infera-router is not executable: {_BUNDLED_BINARY}")
        return str(_BUNDLED_BINARY)
    if found := shutil.which("infera-router"):
        return found
    repo_root = Path(__file__).resolve().parents[2]  # infera/server/ -> repo
    for profile in ("release", "debug"):
        cand = repo_root / "rust" / "target" / profile / "infera-router"
        if cand.exists():
            return str(cand)
    raise SystemExit(
        "infera-router binary not found. The Linux x86_64 wheel (glibc >= 2.28) "
        "bundles it; otherwise build it (`cd rust && cargo build --release`) or "
        "set INFERA_ROUTER_BIN=/path/to/infera-router."
    )


def exec_rust(args: argparse.Namespace) -> None:
    """Validate + exec the Rust router. Never returns (replaces the process)."""
    unsupported = [hint for attr, want, hint in _REQUIRED if getattr(args, attr, None) != want]
    if args.enable_profiling:
        unsupported.append("the profiling control plane")
    # Rust always records serving metrics today; refusing the off switch makes
    # that explicit instead of silently ignoring --no-enable-sla-metrics.
    # Missing attribute means the caller did not opt out (the flag defaults on).
    if not getattr(args, "enable_sla_metrics", True):
        unsupported.append("--no-enable-sla-metrics")
    if args.router_policy not in _SUPPORTED_POLICIES:
        unsupported.append(f"--router-policy {args.router_policy}")
    if args.discovery_backend not in _SUPPORTED_DISCOVERY:
        unsupported.append(f"--discovery-backend {args.discovery_backend}")
    if args.request_transport not in _SUPPORTED_TRANSPORT:
        unsupported.append(f"--request-transport {args.request_transport}")
    if args.kv_event_transport not in _SUPPORTED_KV_TRANSPORT:
        unsupported.append(f"--kv-event-transport {args.kv_event_transport}")
    if unsupported:
        raise SystemExit(
            "--router-backend rust does not support " + ", ".join(unsupported) + ".\n"
            "Use --router-backend python for these."
        )
    if args.discovery_backend == "etcd" and not args.etcd_endpoint:
        raise SystemExit("--router-backend rust requires --etcd-endpoint")
    if args.discovery_backend == "kubernetes" and not args.k8s_label_selector:
        raise SystemExit(
            "--router-backend rust with kubernetes discovery requires "
            "--k8s-label-selector (or INFERA_K8S_LABEL_SELECTOR)"
        )

    binary = _find_binary()
    argv = [
        binary,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--etcd-prefix",
        args.etcd_prefix,
        "--router-policy",
        args.router_policy,
        "--discovery-backend",
        args.discovery_backend,
        "--request-transport",
        args.request_transport,
        "--request-max-retries",
        str(args.request_max_retries),
        "--breaker-failure-threshold",
        str(args.breaker_failure_threshold),
        "--breaker-cooldown-s",
        str(args.breaker_cooldown_s),
        "--breaker-max-cooldown-s",
        str(args.breaker_max_cooldown_s),
    ]
    # Only when it means something: --etcd-endpoint has no default, so passing
    # it unconditionally hands execvp a None on the kubernetes path -- which is
    # the path this backend exists to serve.
    if args.discovery_backend == "etcd":
        argv += ["--etcd-endpoint", args.etcd_endpoint]
    else:
        argv += ["--k8s-label-selector", args.k8s_label_selector]
        # Left unset, the Rust side reads the Pod's own namespace, which is
        # what the Python backend does too.
        if args.k8s_namespace:
            argv += ["--k8s-namespace", args.k8s_namespace]
    argv += ["--kv-event-transport", args.kv_event_transport]
    if args.nats_server:
        argv += ["--nats-server", args.nats_server]
    # Only when given: these default to None because the resolution order is
    # flag > env > built-in, and the Rust side reads the same environment
    # variables. Forwarding a None would override the environment with the
    # string "None"; forwarding nothing at all silently dropped a flag the user
    # did pass.
    for flag, value in (
        ("--nats-req-idle-timeout-s", args.nats_req_idle_timeout),
        ("--nats-req-max-duration-s", args.nats_req_max_duration),
        ("--nats-req-max-pending", args.nats_req_max_pending),
        ("--decode-input-demand", args.decode_input_demand),
        ("--decode-request-weight", args.decode_request_weight),
        ("--pd-prefill-guard-release", args.pd_prefill_guard_release),
        ("--listen-backlog", args.listen_backlog),
    ):
        if value is not None:
            argv += [flag, str(value)]
    if args.vllm_mooncake_serial:
        argv.append("--vllm-mooncake-serial")
    # Router-side tokenization: forwarded only when given, like the flags
    # above, so a default launch still starts a binary that predates it.
    router_tokenize = getattr(args, "router_tokenize", None)
    if router_tokenize == "off":
        # An explicit `off` must win over $INFERA_ROUTER_TOKENIZE, which the
        # binary reads too. The flag itself is not passed (older binaries do
        # not know it), so drop the variable from the environment exec hands on.
        os.environ.pop("INFERA_ROUTER_TOKENIZE", None)
    for flag, value in (
        # `off` is the binary's default: passing it only breaks older binaries.
        ("--router-tokenize", None if router_tokenize == "off" else router_tokenize),
        ("--tokenizer-threads", getattr(args, "tokenizer_threads", None)),
        ("--tokenizer-inline-max-bytes", getattr(args, "tokenizer_inline_max_bytes", None)),
    ):
        if value is not None:
            argv += [flag, str(value)]
    # The binary also reads $INFERA_ROUTER_TOKENIZE; either way it needs the tokenizer.
    effective = router_tokenize or os.environ.get("INFERA_ROUTER_TOKENIZE") or "off"
    tokenizing = effective != "off"
    # kv-aware needs the tokenizer + overlap weights, or it degrades to
    # load-only routing (no cache locality). Resolve HF ids to a local path
    # (same as the Python router) since the Rust binary loads from disk.
    # Router-side tokenization renders prompts the same way kv-aware does, so
    # it needs the same tokenizer and template-kwargs flags under any policy.
    if args.router_policy == "kv-aware" or tokenizing:
        if args.router_tokenizer_path:
            from infera.common.tokenizer import resolve_tokenizer_path

            argv += ["--kv-tokenizer-path", resolve_tokenizer_path(args.router_tokenizer_path)]
    if args.router_policy == "kv-aware":
        argv += ["--kv-overlap-weight", str(args.kv_overlap_weight)]
        if args.kv_prefill_overlap_weight is not None:
            argv += ["--kv-prefill-overlap-weight", str(args.kv_prefill_overlap_weight)]
        if args.kv_decode_overlap_weight is not None:
            argv += ["--kv-decode-overlap-weight", str(args.kv_decode_overlap_weight)]
    if args.router_policy == "kv-aware" or tokenizing:
        if args.kv_default_chat_template_kwargs:
            argv += [
                "--kv-default-chat-template-kwargs",
                args.kv_default_chat_template_kwargs,
            ]
        # Only when it is OFF. `true` is both this launcher's default and the
        # Rust binary's, so passing it explicitly buys nothing and costs
        # compatibility: an unconditional append makes every new launcher
        # refuse to start an older binary, which clap rejects as an unknown
        # argument. Off is a deliberate non-default, and a binary too old to
        # understand it is one that would silently ignore the request -- there,
        # failing to start is the right answer.
        if not args.kv_per_worker_template_kwargs:
            argv += ["--kv-per-worker-template-kwargs", "false"]
        # Only when given, so a default launch still starts an older binary
        # and $INFERA_KV_TOKEN_CACHE decides; an explicit flag, on or off,
        # must win over that variable.
        if args.kv_token_cache is not None:
            argv += ["--kv-token-cache", "true" if args.kv_token_cache else "false"]
        # DeepSeek-V4.1 render defaults: only when given, for the same reason.
        if args.kv_default_thinking is not None:
            argv += ["--kv-default-thinking", "true" if args.kv_default_thinking else "false"]
        if args.kv_dsv41_reasoning_effort is not None:
            argv += ["--kv-dsv41-reasoning-effort", args.kv_dsv41_reasoning_effort]
    # Only when on, so the default argv still starts an older binary.
    if args.session_affinity != "off":
        argv += [
            "--session-affinity",
            args.session_affinity,
            "--session-affinity-ttl-seconds",
            str(args.session_affinity_ttl_seconds),
        ]
    print(f"[infera] --router-backend rust: exec {binary}", flush=True)
    os.execvp(binary, argv)
