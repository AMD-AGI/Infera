//! The startup check that kv-aware routing is actually going to work.
//!
//! Every test here is really the same assertion: a router whose render
//! disagrees with the engine's must SAY SO, because nothing else will. That
//! failure produces no error, no dropped request and no unhealthy worker --
//! only a hit rate of zero, which looks exactly like a cold cache.
//!
//! These drive a real HTTP server rather than a mocked client, because half of
//! what the probe has to get right is HTTP-shaped: the 404 fallback to the
//! unprefixed alias, a refusal that must read as "unknown" rather than
//! "diverged", and a worker that never answers at all.

use std::sync::Arc;

use axum::{routing::post, Json, Router};
use infera_router::block_hasher::BlockHasher;
use infera_router::pool::Worker;
use infera_router::render_probe::{probe_worker, Parity, ParityRegistry};
use infera_router::render_variant::RenderVariant;
use serde_json::{json, Value};

/// What the fake engine answers with.
#[derive(Clone)]
enum Engine {
    /// Echo back exactly what the router would produce, so the bodies agree.
    Agree,
    /// Agree, then corrupt one token, so exactly one body diverges.
    Corrupt(usize),
    /// Refuse with this status on both paths.
    Refuse(u16),
    /// 404 on `/v1/tokenize`, agree on `/tokenize`.
    OnlyAlias,
    /// Agree, but dump tools the way sglang 0.5.23 does (client key order).
    ClientOrderTools,
}

#[derive(Clone)]
struct Fake {
    engine: Engine,
    hasher: Arc<BlockHasher>,
    paths: Arc<std::sync::Mutex<Vec<String>>>,
}

async fn tokenize(prefixed: bool, f: Fake, body: Value) -> axum::response::Response {
    use axum::response::IntoResponse;
    f.paths.lock().unwrap().push(
        if prefixed {
            "/v1/tokenize"
        } else {
            "/tokenize"
        }
        .to_string(),
    );
    let ids = match f.engine {
        Engine::ClientOrderTools => f
            .hasher
            .token_ids_with(&body, infera_router::block_hasher::ToolDump::ClientOrder),
        _ => f.hasher.token_ids_for(&body),
    }
    .unwrap_or_default();
    match f.engine {
        Engine::Refuse(code) => axum::http::StatusCode::from_u16(code)
            .unwrap()
            .into_response(),
        Engine::OnlyAlias if prefixed => axum::http::StatusCode::NOT_FOUND.into_response(),
        Engine::Corrupt(n) => {
            let mut ids = ids;
            if body.get("tools").is_some() && !ids.is_empty() {
                let at = n.min(ids.len() - 1);
                ids[at] = 999_999;
            }
            Json(json!({"tokens": ids, "count": ids.len()})).into_response()
        }
        _ => Json(json!({"tokens": ids, "count": ids.len()})).into_response(),
    }
}

/// A worker backed by an engine that tokenizes with the very hasher under test.
/// Agreement is therefore the *default*, and each test perturbs one thing --
/// which is the right polarity: we are testing that the probe notices trouble,
/// not that two copies of the same code agree.
async fn fake_worker(engine: Engine, hasher: Arc<BlockHasher>) -> (Arc<Worker>, Fake) {
    let f = Fake {
        engine,
        hasher,
        paths: Arc::new(std::sync::Mutex::new(Vec::new())),
    };
    let app = Router::new()
        .route(
            "/v1/tokenize",
            post({
                let f = f.clone();
                move |Json(b): Json<Value>| tokenize(true, f.clone(), b)
            }),
        )
        .route(
            "/tokenize",
            post({
                let f = f.clone();
                move |Json(b): Json<Value>| tokenize(false, f.clone(), b)
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let w: Worker = serde_json::from_value(json!({
        "worker_id": "w1",
        "url": format!("http://127.0.0.1:{port}"),
        "model_name": "glm53",
        "engine": "sglang",
    }))
    .unwrap();
    (Arc::new(w), f)
}

fn hasher() -> Arc<BlockHasher> {
    // No tokenizer configured: `token_ids_for` declines every body, which is
    // the "router already knows it cannot reproduce this" state. Tests that
    // need real ids set INFERA_TEST_RENDER_PARITY (see block_hasher.rs).
    Arc::new(BlockHasher::disabled())
}

fn model_hasher() -> Option<Arc<BlockHasher>> {
    let spec = std::env::var("INFERA_TEST_RENDER_PARITY").ok()?;
    let path = spec.split(',').next()?.split_once('=')?.1.to_string();
    Some(Arc::new(BlockHasher::load(&path)))
}

#[tokio::test]
async fn a_router_that_cannot_render_does_not_bother_the_engine() {
    // `token_ids_for` returning None is a KNOWN gap, honestly handled: the
    // request routes on load. The probe exists to find the cases where we are
    // confidently wrong, so this must read as "unknown", not "diverged" -- and
    // must not ask the engine a question whose answer it could not use.
    let h = hasher();
    let (w, f) = fake_worker(Engine::Agree, Arc::clone(&h)).await;
    let (verdict, _) =
        probe_worker(&h, &reqwest::Client::new(), &w, &RenderVariant::default()).await;
    assert_eq!(verdict, Parity::Unknown);
    assert!(f.paths.lock().unwrap().is_empty());
}

#[tokio::test]
async fn an_unreachable_worker_is_unknown_not_diverged() {
    // This runs from the discovery hook. A probe that treated "engine down" as
    // "engine disagrees" would page the moment a worker restarted.
    let h = hasher();
    let w: Worker = serde_json::from_value(json!({
        "worker_id": "w1",
        // Reserved-for-documentation address: guaranteed not to answer.
        "url": "http://192.0.2.1:9",
        "model_name": "glm53",
        "engine": "sglang",
    }))
    .unwrap();
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(300))
        .build()
        .unwrap();
    let (verdict, _) = probe_worker(&h, &client, &Arc::new(w), &RenderVariant::default()).await;
    assert_eq!(verdict, Parity::Unknown);
}

#[tokio::test]
async fn agreement_is_confirmed() {
    let Some(h) = model_hasher() else { return };
    let (w, _) = fake_worker(Engine::Agree, Arc::clone(&h)).await;
    let (verdict, detail) =
        probe_worker(&h, &reqwest::Client::new(), &w, &RenderVariant::default()).await;
    assert_eq!(verdict, Parity::Confirmed, "{detail}");
}

#[tokio::test]
async fn one_bad_body_among_good_ones_still_fails() {
    // Divergence is usually conditional -- plain chat renders fine, a body with
    // tools does not. Passing on the majority would miss exactly the agentic
    // traffic kv-aware is bought for. The message must also name the token
    // index: an operator's first question is whether we diverge in the preamble
    // (template/kwargs, every prompt affected) or deep in the conversation.
    let Some(h) = model_hasher() else { return };
    let (w, _) = fake_worker(Engine::Corrupt(3), Arc::clone(&h)).await;
    let (verdict, detail) =
        probe_worker(&h, &reqwest::Client::new(), &w, &RenderVariant::default()).await;
    assert_eq!(verdict, Parity::Diverged, "{detail}");
    assert!(detail.contains("diverges at token 3"), "{detail}");
    assert!(detail.contains("tools"), "{detail}");
}

#[tokio::test]
async fn falls_back_to_the_unprefixed_alias() {
    let Some(h) = model_hasher() else { return };
    let (w, f) = fake_worker(Engine::OnlyAlias, Arc::clone(&h)).await;
    let (verdict, detail) =
        probe_worker(&h, &reqwest::Client::new(), &w, &RenderVariant::default()).await;
    assert_eq!(verdict, Parity::Confirmed, "{detail}");
    assert_eq!(f.paths.lock().unwrap()[0], "/v1/tokenize");
    assert_eq!(f.paths.lock().unwrap()[1], "/tokenize");
}

#[tokio::test]
async fn a_refusing_endpoint_is_unknown() {
    let Some(h) = model_hasher() else { return };
    let (w, _) = fake_worker(Engine::Refuse(500), Arc::clone(&h)).await;
    let (verdict, _) =
        probe_worker(&h, &reqwest::Client::new(), &w, &RenderVariant::default()).await;
    assert_eq!(verdict, Parity::Unknown);
}

#[test]
fn a_departed_worker_stops_being_reported() {
    // The gauge is keyed by worker_id. One that outlives its worker keeps
    // exporting a verdict -- possibly a 0 -- about something not running, which
    // is how a fixed fleet keeps paging.
    let reg = ParityRegistry::default();
    for id in ["w1", "w2"] {
        let epoch = reg.claim(id, "glm53").expect("first claim");
        reg.record(id, epoch, "glm53", Parity::Confirmed);
    }
    reg.retain(|id| id == "w2");
    assert_eq!(
        reg.snapshot(),
        vec![("w2".to_string(), "glm53".to_string(), 1)]
    );
}

#[test]
fn a_worker_is_only_probed_once() {
    // A verdict takes four round trips to earn, which is longer than the gap
    // between discovery snapshots. Without a claim, every snapshot spawns
    // another probe against a worker still answering the last one.
    let reg = ParityRegistry::default();
    let epoch = reg.claim("w1", "glm53").expect("first claim");
    assert!(
        reg.claim("w1", "glm53").is_none(),
        "a probe is already in flight"
    );
    reg.record("w1", epoch, "glm53", Parity::Confirmed);
    assert!(
        reg.claim("w1", "glm53").is_none(),
        "this one already has a verdict"
    );
}

#[test]
fn a_replacement_process_on_the_same_worker_id_is_re_probed() {
    let reg = ParityRegistry::default();
    let (epoch, replaced) = reg
        .claim_identity("w1", "glm53", "tcp://10.0.0.1:5557|Some(64)")
        .expect("first");
    assert!(!replaced, "first registration is not a replacement");
    reg.record("w1", epoch, "glm53", Parity::Confirmed);
    assert!(
        reg.claim_identity("w1", "glm53", "tcp://10.0.0.1:5557|Some(64)")
            .is_none(),
        "same process must not be probed again"
    );
    let again = reg
        .claim_identity("w1", "glm53", "tcp://10.0.0.1:41907|Some(64)")
        .expect("a new kv endpoint is a new process");
    assert!(again.1);
}

#[test]
fn an_unknown_verdict_is_retried() {
    // `Unknown` means the probe never reached the engine -- a worker still
    // starting, a transient 503. Treating it as final pins -1 for the life of
    // the router on a worker that is now perfectly answerable.
    let reg = ParityRegistry::default();
    let epoch = reg.claim("w1", "glm53").expect("first claim");
    reg.record("w1", epoch, "glm53", Parity::Unknown);
    let again = reg
        .claim("w1", "glm53")
        .expect("an Unknown must be re-probed");
    reg.record("w1", again, "glm53", Parity::Confirmed);
    assert_eq!(
        reg.snapshot(),
        vec![("w1".to_string(), "glm53".to_string(), 1)]
    );
    assert!(
        reg.claim("w1", "glm53").is_none(),
        "and a settled verdict stays settled"
    );
}

#[test]
fn a_stale_probe_cannot_consume_a_replacement_probes_reservation() {
    // Probe #1 in flight -> worker leaves -> `retain` clears it -> worker
    // rejoins -> probe #2 claims. Keyed by worker id alone, probe #1's
    // `record` consumed probe #2's reservation: the DEAD instance's verdict
    // was written, probe #2's fresh one was dropped as "left the fleet", and
    // `claim` refused forever after.
    let reg = ParityRegistry::default();
    let stale = reg.claim("w1", "glm53").expect("probe #1");
    reg.retain(|_| false);
    let fresh = reg
        .claim("w1", "glm53")
        .expect("probe #2 after it rejoined");
    assert_ne!(stale, fresh);

    reg.record("w1", stale, "glm53", Parity::Diverged);
    assert!(
        reg.snapshot().is_empty(),
        "the dead instance's verdict must not land"
    );

    reg.record("w1", fresh, "glm53", Parity::Confirmed);
    assert_eq!(
        reg.snapshot(),
        vec![("w1".to_string(), "glm53".to_string(), 1)]
    );
}

#[test]
fn an_abandoned_probe_gives_its_reservation_back() {
    // Claiming happens in the caller and recording only inside the spawned
    // task. Without `release`, a client that would not build (or a panic)
    // strands every claimed worker: never re-probed, and no gauge series at
    // all -- which reads as "this policy does no parity checking".
    let reg = ParityRegistry::default();
    let epoch = reg.claim("w1", "glm53").expect("claim");
    reg.release("w1", epoch);
    let again = reg.claim("w1", "glm53").expect("must be claimable again");
    reg.record("w1", again, "glm53", Parity::Confirmed);
    assert_eq!(reg.snapshot().len(), 1);
}

#[test]
fn a_verdict_for_a_departed_worker_is_dropped() {
    // `retain` runs while a probe is in flight -- it holds a 10s timeout per
    // body against a worker that may be shutting down, which is exactly when
    // it is slowest to answer. Recording behind `retain`'s back resurrects the
    // gauge for a worker that is gone.
    let reg = ParityRegistry::default();
    let epoch = reg.claim("w1", "glm53").expect("claim");
    reg.retain(|_| false);
    reg.record("w1", epoch, "glm53", Parity::Diverged);
    assert!(reg.snapshot().is_empty());
}

#[test]
fn the_gauge_encoding_keeps_diverged_distinct_from_unchecked() {
    // Both are "not confirmed", and collapsing them is the whole trap: -1 is
    // normal on an engine without the endpoint, 0 means kv-aware is off.
    let reg = ParityRegistry::default();
    for (id, verdict) in [
        ("a", Parity::Confirmed),
        ("b", Parity::Diverged),
        ("c", Parity::Unknown),
    ] {
        let epoch = reg.claim(id, "m").expect("claim");
        reg.record(id, epoch, "m", verdict);
    }
    let v: Vec<i8> = reg.snapshot().into_iter().map(|(_, _, g)| g).collect();
    assert_eq!(v, vec![1, 0, -1]);
}

/// A worker on sglang 0.5.23 dumps tools in the client's key order. The first
/// probe (the router's default 0.5.22 shape) diverges on the tool bodies only;
/// the probe then retries with the other shape, confirms, and records it on
/// the worker's variant -- which is what hashing and forwarding read.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_with_the_other_tool_dump_shape_is_adopted() {
    use infera_router::block_hasher::ToolDump;
    use infera_router::render_variant::VariantRegistry;
    let _serial = SPAWNED_PROBES.lock().await;
    let h = match model_hasher() {
        Some(h) => h,
        None if std::path::Path::new("/data/models/Qwen3-0.6B/tokenizer.json").exists() => {
            Arc::new(BlockHasher::load("/data/models/Qwen3-0.6B"))
        }
        None => return,
    };
    let (w, _) = fake_worker(Engine::ClientOrderTools, Arc::clone(&h)).await;
    let (first, detail) =
        probe_worker(&h, &reqwest::Client::new(), &w, &RenderVariant::default()).await;
    assert_eq!(first, Parity::Diverged, "{detail}");
    assert!(detail.contains("tools"), "{detail}");

    let registry = Arc::new(ParityRegistry::default());
    let variants = Arc::new(VariantRegistry::default());
    infera_router::render_probe::spawn_probes(
        Arc::clone(&h),
        Arc::clone(&registry),
        Arc::clone(&variants),
        &[Arc::clone(&w)],
    );
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        while registry.verdict(&w.worker_id).is_none() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(registry.verdict(&w.worker_id), Some(Parity::Confirmed));
    let v = variants.for_worker(&w.worker_id);
    assert_eq!(v.tool_dump(), ToolDump::ClientOrder);
    assert_ne!(v.id(), 0);
    assert_eq!(v.label(), "tool_dump=client_order");
}

/// Serialises the tests that run `spawn_probes`: one registering the probe's
/// log callsites without a subscriber while the other captures them can leave
/// them disabled for the capturing test (seen as 3 failures in 20 runs).
static SPAWNED_PROBES: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Clone, Default)]
struct Captured(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Captured {
    type Writer = Self;
    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

/// Adopting the other tool dump shape is an INFO naming that shape, not the
/// launch-config WARN about server-side template defaults; and the verdict line
/// reports the variant actually adopted. Current-thread runtime, so the probe
/// task spawned by `spawn_probes` logs into this test's subscriber.
#[tokio::test]
async fn adopting_a_tool_dump_shape_logs_what_was_adopted() {
    use infera_router::render_variant::VariantRegistry;
    let _serial = SPAWNED_PROBES.lock().await;
    let h = match model_hasher() {
        Some(h) => h,
        None if std::path::Path::new("/data/models/Qwen3-0.6B/tokenizer.json").exists() => {
            Arc::new(BlockHasher::load("/data/models/Qwen3-0.6B"))
        }
        None => return,
    };
    let logs = Captured::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(logs.clone())
        .with_ansi(false)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    // The other `spawn_probes` test, running with no subscriber, may have
    // cached the probe's callsites as disabled; re-evaluate with this one set.
    tracing::callsite::rebuild_interest_cache();

    let (w, _) = fake_worker(Engine::ClientOrderTools, Arc::clone(&h)).await;
    let registry = Arc::new(ParityRegistry::default());
    infera_router::render_probe::spawn_probes(
        Arc::clone(&h),
        Arc::clone(&registry),
        Arc::new(VariantRegistry::default()),
        &[Arc::clone(&w)],
    );
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        while registry.verdict(&w.worker_id).is_none() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    let text = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
    assert!(
        text.contains("INFO") && text.contains("dumps tools in the client_order shape"),
        "{text}"
    );
    assert!(!text.contains("server-side template defaults"), "{text}");
    let verified = text
        .lines()
        .find(|l| l.contains("render verified"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(
        verified.contains("variant=tool_dump=client_order"),
        "{verified}"
    );
}
