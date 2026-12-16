///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////
//! axum HTTP surface + shared app state.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::StreamExt;
use serde_json::{json, Value};

use crate::anthropic::{self, SseTranslator};
use crate::breaker::CircuitBreaker;
use crate::cache_control::{attach_cache_hints, parse_cache_hints};
use crate::policy::Policy;
use crate::pool::SharedPool;
use crate::proxy;

const REQUEST_ID_HEADER: &str = "x-infera-request-id";
const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone)]
pub struct AppState {
    pub pool: SharedPool,
    pub sessions: Arc<crate::session_affinity::Sessions>,
    pub policy: Arc<dyn Policy>,
    pub http: reqwest::Client,
    pub started: Instant,
    pub retries: usize,
    /// Per-worker failure memory. Shared across threads and across requests —
    /// that persistence across requests is the whole point (see breaker.rs).
    pub breaker: Arc<CircuitBreaker>,
    /// Present only with `--request-transport nats`. Which workers actually go
    /// over it is still per-worker: one that failed to start its NATS consumer
    /// registers itself as `http` and is dialled directly, exactly as on the
    /// Python side.
    pub nats: Option<Arc<crate::nats_request::NatsRequestClient>>,
    /// Wall-clock cap on a detached PD prefill POST. 0 means no cap.
    pub pd_prefill_drain_timeout: Duration,
    pub pd_prefill_guard_release: crate::config::PrefillGuardRelease,
    /// `--vllm-mooncake-serial`: vLLM Mooncake legs one after the other.
    pub vllm_mooncake_serial: bool,
    /// Windows after which a silent stream is reported. Observability only:
    /// the stream keeps waiting, because ending it is the caller's decision.
    pub stream_stall_warn: crate::proxy::StallWarn,
    /// `--router-tokenize`: `None` when off, which leaves every body exactly
    /// as the client sent it.
    pub tokens: Option<Arc<crate::token_service::TokenService>>,
}

pub fn app(state: AppState) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/v1/responses/input_tokens", post(responses_input_tokens))
        .route("/v1/responses", post(responses))
        .route("/v1/messages", post(messages))
        .route("/health", get(health))
        .route("/v1/workers", get(workers))
        .route("/v1/models", get(models))
        .route("/metrics", get(metrics))
        // axum's default 2 MiB cap on `Bytes` would 413 long-context prompts, but
        // fully disabling the limit allows unbounded buffering into memory (DoS).
        // Raise the limit enough for expected prompts; the engine still enforces `--context-length`.
        .layer(DefaultBodyLimit::max(8 * 1024 * 1024))
        .with_state(state)
}

async fn chat(State(st): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    proxy::dispatch_headers(&st, body, "/v1/chat/completions", &headers).await
}

async fn completions(State(st): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    proxy::dispatch_headers(&st, body, "/v1/completions", &headers).await
}

/// OpenAI Responses API — the wire protocol the Codex CLI/SDK speaks by default.
///
/// Stateless calls only. SGLang keeps `store`/`previous_response_id` state in a
/// per-process dict (`serving_responses.py`'s `response_store`), so the
/// retrieve/cancel sub-routes and conversation continuation cannot be routed
/// across a fleet; clients should send `store: false`.
///
/// kv-aware DOES cover these: `BlockHasher::hash_for` normalises the `input`
/// field into the chat body `OpenAIServingResponses._make_request` builds and
/// renders that, so `/v1/responses` and `/v1/chat/completions` hash identically.
/// The exception is a `previous_response_id` whose history lives in the engine
/// -- unreproducible by construction -- which routes on load and logs why.
async fn responses(State(st): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    proxy::dispatch_headers(&st, body, "/v1/responses", &headers).await
}

/// OpenAI Responses input-token probe (`POST /v1/responses/input_tokens`).
///
/// LiteLLM CountTokens concatenates `{api_base}/responses/input_tokens` and
/// expects HTTP 200 `{"input_tokens": N}`. Count with the same tokenizer
/// kv-aware routing uses so the number matches the prompt the engine will
/// see. Stateless bodies only: `previous_response_id` history lives in the
/// engine and is refused rather than guessed.
async fn responses_input_tokens(State(st): State<AppState>, body: Bytes) -> Response {
    let body: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(_) => {
            return openai_error(StatusCode::BAD_REQUEST, "malformed JSON in request body");
        }
    };
    let model_ok = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .is_some();
    if !model_ok {
        return openai_error(StatusCode::BAD_REQUEST, "`model` is required");
    }
    if body.get("input").is_none() {
        return openai_error(StatusCode::BAD_REQUEST, "`input` is required");
    }
    if body
        .get("previous_response_id")
        .is_some_and(|value| !value.is_null())
    {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "`previous_response_id` is not countable; send a fully inlined `input`",
        );
    }
    match st.policy.count_input_tokens(&body) {
        Some(n) => Json(json!({
            "object": "response.input_tokens",
            "input_tokens": n,
        }))
        .into_response(),
        None => openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "input token counting requires a kv-aware tokenizer",
        ),
    }
}

/// Anthropic Messages API translated through the OpenAI Chat worker path.
async fn messages(State(st): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let received = Instant::now();
    if let Some(version) = headers
        .get("anthropic-version")
        .and_then(|value| value.to_str().ok())
        .filter(|version| *version != "2023-06-01")
    {
        tracing::info!(
            anthropic_version = version,
            "accepting an Anthropic API version not covered by regression tests"
        );
    }
    if headers.contains_key("x-api-key") || headers.contains_key(header::AUTHORIZATION) {
        tracing::debug!("Anthropic auth header accepted without router-side validation");
    }

    let mut anthropic_body: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            tracing::warn!(%error, "Anthropic Messages request contains malformed JSON");
            return anthropic_error(StatusCode::BAD_REQUEST, "malformed JSON in request body");
        }
    };
    let model = match anthropic_body
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
    {
        Some(model) => model.to_string(),
        None => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "missing or empty 'model' field (required by Anthropic Messages spec)",
            )
        }
    };

    crate::cache_control::strip_internal_hints(&mut anthropic_body);
    let hints = parse_cache_hints(&anthropic_body);
    let mut openai_body = match anthropic::translate_request(&anthropic_body) {
        Ok(value) => value,
        Err(message) => return anthropic_error(StatusCode::BAD_REQUEST, &message),
    };
    let stream = openai_body
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if stream {
        let obj = openai_body
            .as_object_mut()
            .expect("translated Anthropic request is an object");
        let options = obj
            .entry("stream_options")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .expect("stream_options inserted as an object");
        options.entry("include_usage").or_insert(Value::Bool(true));
    }

    let worker_body = match serde_json::to_vec(&openai_body) {
        Ok(encoded) => Bytes::from(encoded),
        Err(error) => {
            tracing::error!(%error, "failed to encode translated Anthropic request");
            return anthropic_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "failed to encode translated request",
            );
        }
    };
    let mut routing_request = openai_body;
    attach_cache_hints(&mut routing_request, &hints);
    // `message_start` precedes the engine's usage chunk, so count the prompt
    // with the router's tokenizer while the engine prefills.
    let input_tokens = stream.then(|| {
        let policy = Arc::clone(&st.policy);
        let request = routing_request.clone();
        tokio::task::spawn_blocking(move || policy.count_input_tokens(&request).map(|n| n as u64))
    });

    let request_id = headers
        .get(REQUEST_ID_HEADER)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{:032x}", rand::random::<u128>()));
    let session = match st.sessions.header(&headers) {
        Ok(id) => id,
        Err(error) => return anthropic_error(StatusCode::BAD_REQUEST, error),
    };
    let upstream = proxy::dispatch_routed_session(
        &st,
        &routing_request,
        worker_body,
        "/v1/chat/completions",
        session,
        received,
    )
    .await;
    let status = upstream.status();
    if status.is_client_error() || status.is_server_error() {
        return with_request_id(upstream, &request_id);
    }

    if stream {
        let input_tokens = match input_tokens {
            Some(task) => task.await.ok().flatten(),
            None => None,
        };
        return translate_anthropic_stream(upstream, &model, &request_id, input_tokens);
    }

    let (parts, upstream_body) = upstream.into_parts();
    let bytes = match to_bytes(upstream_body, MAX_RESPONSE_BYTES).await {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!(%error, "failed to read OpenAI response for Anthropic translation");
            return anthropic_error(StatusCode::BAD_GATEWAY, "failed to read worker response");
        }
    };
    let openai_response: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(_) => {
            let response = Response::from_parts(parts, Body::from(bytes));
            return with_request_id(response, &request_id);
        }
    };
    let translated =
        anthropic::translate_response(&openai_response, Some(&model), Some(&request_id));
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .header(REQUEST_ID_HEADER, request_id)
        .body(Body::from(translated.to_string()))
        .expect("Anthropic JSON response is valid")
}

/// Convert an OpenAI SSE body to Anthropic events without buffering the stream.
fn translate_anthropic_stream(
    upstream: Response,
    model: &str,
    request_id: &str,
    input_tokens: Option<u64>,
) -> Response {
    let (_, body) = upstream.into_parts();
    let source = body.into_data_stream();
    let translator = SseTranslator::new(model, Some(request_id)).with_input_tokens(input_tokens);
    let translated = futures::stream::unfold(
        (source, translator, false, request_id.to_string()),
        |(mut source, mut translator, finished, rid)| async move {
            if finished {
                return None;
            }
            loop {
                match source.next().await {
                    Some(Ok(chunk)) => {
                        let output = translator.push(&chunk);
                        if !output.is_empty() {
                            return Some((
                                Ok::<Bytes, axum::Error>(Bytes::from(output)),
                                (source, translator, false, rid),
                            ));
                        }
                    }
                    Some(Err(error)) => {
                        // The client is mid-body, so the only place left to
                        // report this is inside the stream -- which leaves no
                        // trace on this side unless it is logged here.
                        tracing::warn!(
                            request_id = %rid,
                            %error,
                            "anthropic stream failed mid-body"
                        );
                        let output = translator.error(&format!("worker stream failed: {error}"));
                        return Some((
                            Ok::<Bytes, axum::Error>(Bytes::from(output)),
                            (source, translator, true, rid),
                        ));
                    }
                    None => {
                        let output = translator.finish();
                        if output.is_empty() {
                            return None;
                        }
                        return Some((Ok(Bytes::from(output)), (source, translator, true, rid)));
                    }
                }
            }
        },
    );
    proxy::sse_response()
        .header(REQUEST_ID_HEADER, request_id)
        .body(Body::from_stream(translated))
        .expect("Anthropic SSE response is valid")
}

fn openai_error(status: StatusCode, message: &str) -> Response {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                }
            })
            .to_string(),
        ))
        .expect("error response is valid")
}

/// Build an Anthropic-compatible error response.
fn anthropic_error(status: StatusCode, message: &str) -> Response {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": message,
                },
            })
            .to_string(),
        ))
        .expect("Anthropic error response is valid")
}

/// Attach the router request id to an existing response.
fn with_request_id(mut response: Response, request_id: &str) -> Response {
    if let Ok(value) = request_id.parse() {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    response
}

async fn health(State(st): State<AppState>) -> impl IntoResponse {
    let snap = st.pool.load();
    Json(json!({ "status": "ok", "active_workers": snap.active_count() }))
}

async fn workers(State(st): State<AppState>) -> impl IntoResponse {
    let snap = st.pool.load();
    let list: Vec<&crate::pool::Worker> = snap.all.iter().map(|w| w.as_ref()).collect();
    Json(json!({ "workers": list }))
}

async fn models(State(st): State<AppState>) -> impl IntoResponse {
    let snap = st.pool.load();
    let mut seen = std::collections::BTreeSet::new();
    for w in &snap.all {
        if w.is_active() && !w.model_name.is_empty() {
            seen.insert(w.model_name.clone());
        }
    }
    let data: Vec<_> = seen
        .into_iter()
        .map(|id| json!({ "id": id, "object": "model", "owned_by": "infera" }))
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

async fn metrics(State(st): State<AppState>) -> impl IntoResponse {
    let _scrape = crate::metrics::scrape_lock().await;
    let snap = st.pool.load();
    let active: HashSet<String> = snap
        .all
        .iter()
        .filter(|w| w.is_active())
        .map(|w| w.worker_id.clone())
        .collect();
    crate::metrics::prune_departed_workers(&active);
    crate::metrics::set_active_workers_from_snapshot(&snap);
    let federated = scrape_engine_metrics(&st, &snap).await;
    let (prom_body, content_type) = crate::metrics::render();
    let mut out = String::from_utf8_lossy(&prom_body).into_owned();
    if !federated.is_empty() {
        out.push('\n');
        out.push_str(&federated);
    }
    out.push_str("\n# HELP infera_router_breaker_and_parity router-local gauges\n");
    out.push_str(&st.sessions.metrics());
    // Non-zero state means the router is routing around a worker that
    // discovery still reports ACTIVE — the gap this metric exists to show.
    for (worker_id, state, trips) in st.breaker.snapshot() {
        let v = match state {
            crate::breaker::BreakerState::Closed => 0,
            crate::breaker::BreakerState::HalfOpen => 1,
            crate::breaker::BreakerState::Open => 2,
        };
        // Escaped: worker ids come from discovery records, and a stray quote,
        // backslash or newline in one would not corrupt a single line but end
        // the whole exposition, failing every scrape of this endpoint.
        let worker_id = escape_label_value(&worker_id);
        out.push_str(&format!(
            "infera_router_worker_breaker_state{{worker_id=\"{worker_id}\"}} {v}\n\
             infera_router_worker_breaker_trips_total{{worker_id=\"{worker_id}\"}} {trips}\n"
        ));
    }
    // A 0 here means kv-aware routing is silently off for that worker: every
    // block hash misses, the policy degrades to load balancing, and no other
    // signal shows it. Alert on 0; -1 just means the engine served no tokenize
    // endpoint to check against.
    out.push_str(
        "# HELP infera_router_render_parity 1 = this worker confirmed the router renders \
             the prompt it does, 0 = DIVERGED (kv-aware is off for it), -1 = not checkable\n\
         # TYPE infera_router_render_parity gauge\n",
    );
    for (worker_id, model, v) in st.policy.render_parity() {
        out.push_str(&format!(
            "infera_router_render_parity{{worker_id=\"{}\",model=\"{}\"}} {v}\n",
            escape_label_value(&worker_id),
            escape_label_value(&model),
        ));
    }
    // Survives the worker, unlike the gauge above: `retain` drops a departed
    // worker's series, so a fleet rolling THROUGH broken replicas leaves no
    // gauge behind to alert on. Mirrors the Python router's counter of the
    // same name -- an alert on `increase(...[1h]) > 0` used to be silently
    // dead on this backend.
    let diverged = st.policy.render_parity_diverged();
    if !diverged.is_empty() {
        out.push_str(
            "# HELP infera_router_render_parity_diverged_total workers ever found to render \
                 prompts differently from this router\n\
             # TYPE infera_router_render_parity_diverged_total counter\n",
        );
        for (model, n) in diverged {
            out.push_str(&format!(
                "infera_router_render_parity_diverged_total{{model=\"{}\"}} {n}\n",
                escape_label_value(&model),
            ));
        }
    }
    // The server-side template defaults each worker reported. Watch the number
    // of DISTINCT variant labels before trusting any of this: 1 means the fleet
    // is uniform and a single --kv-default-chat-template-kwargs would have been
    // enough; 2 or more means it would not, and the per-worker tier is load
    // bearing. A worker missing from here is one the router could not ask, and
    // is being hashed with the router's own default.
    let variants = st.policy.render_variants();
    if !variants.is_empty() {
        out.push_str(
            "# HELP infera_router_render_variant the --default-chat-template-kwargs this \
                 worker reported, which the router renders its requests with\n\
             # TYPE infera_router_render_variant gauge\n",
        );
        for (worker_id, label) in variants {
            out.push_str(&format!(
                "infera_router_render_variant{{worker_id=\"{}\",variant=\"{}\"}} 1\n",
                escape_label_value(&worker_id),
                escape_label_value(&label),
            ));
        }
    }
    ([(header::CONTENT_TYPE, content_type)], out)
}

/// Bound worker /metrics scrapes so one unreachable peer cannot stall Prometheus.
const ENGINE_METRICS_SCRAPE_TIMEOUT: Duration = Duration::from_secs(1);

/// Scrape workers: update infera_engine_* gauges and federate allowlisted series.
async fn scrape_engine_metrics(st: &AppState, snap: &crate::pool::Snapshot) -> String {
    crate::metrics::clear_engine_gauges();
    // Scrape every active worker over its HTTP /metrics URL. NATS is only the
    // request path; the engine still exposes Prometheus on w.url. Skip engines
    // nothing here is read from (ATOM): each scrape costs the engine's API
    // process a render, and under a 3/s client scrape that doubled its GC load.
    let workers: Vec<_> = snap
        .all
        .iter()
        .filter(|w| w.is_active() && crate::metrics::frontend_reads(&w.engine))
        .cloned()
        .collect();
    if workers.is_empty() {
        return String::new();
    }
    let futs = workers.into_iter().map(|w| {
        let http = st.http.clone();
        async move {
            let url = format!("{}/metrics", w.url.trim_end_matches('/'));
            // Per-request timeout: connect + headers + body, so a wedged worker
            // cannot hold the frontend scrape past a typical Prometheus interval.
            let Ok(resp) = http
                .get(&url)
                .timeout(ENGINE_METRICS_SCRAPE_TIMEOUT)
                .send()
                .await
            else {
                return String::new();
            };
            if !resp.status().is_success() {
                return String::new();
            }
            let Ok(text) = resp.text().await else {
                return String::new();
            };
            let mode = match w.disagg_mode {
                crate::pool::DisaggMode::Mixed => "mixed",
                crate::pool::DisaggMode::Prefill => "prefill",
                crate::pool::DisaggMode::Decode => "decode",
            };
            let engine = if w.engine.is_empty() {
                "unknown"
            } else {
                w.engine.as_str()
            };
            crate::metrics::apply_engine_scrape(&w.worker_id, engine, mode, &text);
            crate::metrics::federate_engine_metrics(&text, &w.worker_id, engine)
        }
    });
    let parts: Vec<String> = futures::future::join_all(futs).await;
    crate::metrics::merge_federated_exposition(&parts)
}

/// Escape a Prometheus label value: backslash, double quote and newline, per
/// the text exposition format.
fn escape_label_value(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    for c in v.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out
}
