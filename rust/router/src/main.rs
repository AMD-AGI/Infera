///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////
//! Binary entry point. The router itself lives in the `infera_router` library
//! crate (see `lib.rs`); this just wires config → discovery → server.

use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use tracing_subscriber::EnvFilter;

use infera_router::block_hasher::BlockHasher;
use infera_router::breaker;
use infera_router::config::Config;
use infera_router::handlers::{app, AppState};
use infera_router::kv_event::KvEventClient;
use infera_router::policy::{KvEventAwarePolicy, Policy, RoundRobin};
use infera_router::pool::Snapshot;
use infera_router::render_variant::{RenderVariant, VariantRegistry};
use infera_router::session_affinity;
use infera_router::{
    discovery, discovery_k8s, k8s, kv_event_nats, kv_selfheal, nats_request, proxy, token_service,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cfg = Config::parse_and_validate()?;

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    tracing::info!(?cfg, "starting infera-router (rust data plane)");

    // Built before the policy because kv-aware's self-heal needs it too: it is
    // the only client configured for talking to workers, and a second one would
    // mean a second connection pool.
    let upstream = proxy::build_upstream_client(cfg.http_req_idle_timeout_s)?;

    // Router-side tokenization owns the tokenizer, the render-probe verdicts
    // and the variants when it is on; the policy then shares them, so the ids
    // it hashes are the ids that get forwarded. Off builds nothing.
    let token_service = (cfg.router_tokenize != token_service::Mode::Off).then(|| {
        let path = cfg
            .kv_tokenizer_path
            .as_deref()
            .expect("validated: --router-tokenize requires --kv-tokenizer-path");
        // The one token prefix cache: the kv-aware policy adopts this hasher.
        let svc = token_service::TokenService::new(
            BlockHasher::load(path)
                .with_token_cache(cfg.kv_token_cache_bytes(), cfg.kv_token_cache_verify_every)
                .with_dsv41_defaults(cfg.dsv41_defaults().expect("validated at startup")),
            VariantRegistry::new(
                RenderVariant::from_default_chat_template_kwargs(
                    cfg.kv_default_chat_template_kwargs
                        .as_deref()
                        .map(|raw| serde_json::from_str(raw).expect("validated as JSON at startup"))
                        .as_ref(),
                ),
                cfg.kv_per_worker_template_kwargs,
            ),
            token_service::ServiceConfig {
                mode: cfg.router_tokenize,
                threads: cfg.tokenizer_threads,
                inline_max_bytes: cfg.tokenizer_inline_max_bytes,
                routing_uses_tokens: cfg.router_policy == "kv-aware",
            },
        );
        if !svc.is_enabled() {
            tracing::error!(
                "--router-tokenize: no tokenizer could be loaded from --kv-tokenizer-path; \
                 every request is forwarded unchanged"
            );
        }
        svc
    });

    // Build the routing policy from config. kv-aware owns a kv-event subscriber
    // + tokenizer; round-robin is stateless.
    let policy: Arc<dyn Policy> = if cfg.router_policy == "kv-aware" {
        let over_nats = cfg.kv_event_transport == "nats";
        let kv = Arc::new(if over_nats {
            KvEventClient::nats_fed()
        } else {
            KvEventClient::new()
        });
        if over_nats {
            // One subscription for the whole fleet, rather than a socket per
            // worker. Failing to reach the broker must not take the router
            // down: routing still works, it just loses cache locality.
            let feed = kv.clone();
            let url = cfg.nats_server.clone();
            tokio::spawn(async move {
                // `run` reconnects internally and does not return while the
                // process lives, so anything arriving here has given up for
                // good -- and a silent give-up is the failure mode that looks
                // healthy from every angle.
                let outcome = kv_event_nats::run(feed, url.as_deref()).await;
                tracing::error!(
                    "kv events (nats) stopped ({outcome:?}); kv-aware routing is \
                     load-only for the rest of this process"
                );
            });
        }
        // Validated at startup (config::validate), so a parse failure here is
        // impossible rather than tolerated.
        let parsed_default_ctk: Option<serde_json::Value> = cfg
            .kv_default_chat_template_kwargs
            .as_deref()
            .map(|raw| serde_json::from_str(raw).expect("validated as JSON at startup"));
        // With router-side tokenization on, the policy adopts the service's
        // tokenizer (and its cache) instead of loading another.
        let hasher = match cfg
            .kv_tokenizer_path
            .as_ref()
            .filter(|_| token_service.is_none())
        {
            Some(p) => BlockHasher::load(p)
                .with_token_cache(cfg.kv_token_cache_bytes(), cfg.kv_token_cache_verify_every)
                .with_dsv41_defaults(cfg.dsv41_defaults().expect("validated at startup")),
            None => BlockHasher::disabled(),
        };
        // The flush actor reports each answer back to the view it repairs.
        let kv_heal = kv.clone();
        Arc::new(
            KvEventAwarePolicy::new(
                kv,
                hasher,
                cfg.kv_overlap_weight,
                cfg.kv_prefill_overlap_weight,
                cfg.kv_decode_overlap_weight,
            )
            .with_variants(VariantRegistry::new(
                RenderVariant::from_default_chat_template_kwargs(parsed_default_ctk.as_ref()),
                cfg.kv_per_worker_template_kwargs,
            ))
            .with_decode_input_demand(cfg.decode_input_demand)
            .with_decode_request_weight(cfg.decode_request_weight)
            .with_token_service(token_service.clone())
            // A worker that served traffic before the router subscribed emits
            // its one rooted event to nobody, and no later event can rebuild
            // the chain. Asking it to flush is the only repair, so the router
            // does it itself rather than waiting for someone to read a warning.
            .with_self_heal(kv_selfheal::spawn(upstream.clone(), kv_heal)),
        )
    } else {
        Arc::new(RoundRobin::new().with_token_service(token_service.clone()))
    };

    // Lock-free pool: discovery swaps an immutable Snapshot; handlers load it
    // without locking, so reads scale across cores.
    let pool = Arc::new(ArcSwap::from_pointee(Snapshot::empty()));

    // Built before discovery starts: the reconcile loop prunes its entries
    // against the live fleet, the same way it reconciles the policy's.
    let breaker = Arc::new(breaker::CircuitBreaker::new(
        cfg.breaker_failure_threshold,
        Duration::from_secs_f64(cfg.breaker_cooldown_s),
        Duration::from_secs_f64(cfg.breaker_max_cooldown_s),
    ));

    {
        let pool = pool.clone();
        let policy = policy.clone();
        let breaker = breaker.clone();
        if cfg.discovery_backend == "kubernetes" {
            // validate() has already established the selector is present.
            let selector = cfg.k8s_label_selector.clone().unwrap_or_default();
            let ns = cfg
                .k8s_namespace
                .clone()
                .unwrap_or_else(k8s::in_cluster_namespace);
            tracing::info!("discovery: kubernetes, selector {selector:?} in ns {ns}");
            tokio::spawn(
                async move { discovery_k8s::run(selector, ns, pool, policy, breaker).await },
            );
        } else {
            let base = cfg.etcd_base();
            let prefix = cfg.etcd_prefix.clone();
            tracing::info!("discovery: etcd at {base}");
            tokio::spawn(async move { discovery::run(base, prefix, pool, policy, breaker).await });
        }
    }

    let nats = if cfg.request_transport == "nats" {
        Some(Arc::new(
            nats_request::NatsRequestClient::connect(
                cfg.nats_server.as_deref(),
                cfg.nats_req_idle_timeout_s,
                cfg.nats_req_max_duration_s,
                cfg.nats_req_max_pending,
            )
            .await?,
        ))
    } else {
        None
    };

    let sessions = Arc::new(session_affinity::Sessions::new(
        cfg.session_affinity,
        Duration::from_secs(cfg.session_affinity_ttl_seconds),
        session_affinity::MAX_SESSIONS,
    ));
    let state = AppState {
        sessions,
        pool,
        policy,
        http: upstream,
        started: Instant::now(),
        retries: cfg.request_max_retries,
        breaker,
        nats,
        pd_prefill_guard_release: cfg.pd_prefill_guard_release,
        vllm_mooncake_serial: cfg.vllm_mooncake_serial,
        pd_prefill_drain_timeout: Duration::from_secs_f64(cfg.pd_prefill_drain_timeout_s.max(0.0)),
        stream_stall_warn: proxy::StallWarn {
            before_first_byte: Duration::from_secs_f64(cfg.stream_admission_warn_s.max(0.0)),
            mid_stream: Duration::from_secs_f64(cfg.stream_stall_warn_s.max(0.0)),
        },
        tokens: token_service,
    };

    // A worker that reached the broker registers itself as `nats`, and one that
    // could not registers as `http` -- so the transport is negotiated per
    // worker and a broker outage heals itself. The case that does not heal is a
    // router with no NATS at all facing workers that have it: those workers can
    // never be dispatched to. That surfaces today as a 502 per request, which
    // is accurate but says nothing about what to change, so say it once, here.
    if state.nats.is_none() {
        let pool = state.pool.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(10)).await;
                let stranded: Vec<String> = pool
                    .load()
                    .all
                    .iter()
                    .filter(|w| w.request_transport == "nats")
                    .map(|w| w.worker_id.clone())
                    .collect();
                if !stranded.is_empty() {
                    tracing::error!(
                        "{} worker(s) registered the nats request transport, but this \
                         router has none and cannot dispatch to them: {}. Either start \
                         it with --request-transport nats --nats-server <url>, or start \
                         those workers with --request-transport http.",
                        stranded.len(),
                        stranded.join(", ")
                    );
                    return;
                }
            }
        });
    }

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = bind_listener(&addr, cfg.listen_backlog).await?;
    tracing::info!("infera-router listening on http://{}", addr);

    axum::serve(listener, app(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

/// Binds the HTTP listener with an explicit accept backlog. `TcpListener::bind`
/// listens with a backlog of 128 (mio's default), so a burst of new client
/// connections (an agentic benchmark opening hundreds at once) overflows the
/// SYN/accept queue and clients see connect timeouts or resets; the kernel
/// still caps the value at net.core.somaxconn. Like `TcpListener::bind`, any
/// failure on one resolved address (socket, option, bind or listen) moves on
/// to the next.
async fn bind_listener(addr: &str, backlog: u32) -> std::io::Result<tokio::net::TcpListener> {
    let bind_one = |sock_addr: std::net::SocketAddr| {
        let socket = if sock_addr.is_ipv4() {
            tokio::net::TcpSocket::new_v4()?
        } else {
            tokio::net::TcpSocket::new_v6()?
        };
        socket.set_reuseaddr(true)?;
        socket.bind(sock_addr)?;
        socket.listen(backlog)
    };
    let mut last_err = None;
    for sock_addr in tokio::net::lookup_host(addr).await? {
        match bind_one(sock_addr) {
            Ok(listener) => return Ok(listener),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AddrNotAvailable,
            format!("no address for {addr}"),
        )
    }))
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutdown signal received; draining");
}

#[cfg(test)]
mod bind_tests {
    use super::bind_listener;

    #[tokio::test]
    async fn binds_and_reports_a_taken_port() {
        let first = bind_listener("127.0.0.1:0", 16).await.expect("bind");
        let addr = first.local_addr().unwrap();
        // SO_REUSEADDR does not let a second listener take a port that is listening.
        let err = bind_listener(&addr.to_string(), 16).await.unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);
    }
}
