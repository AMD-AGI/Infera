use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use serde_json::json;

use super::*;
use crate::render_probe::Parity;

const QWEN: &str = "/data/models/Qwen3-0.6B";

fn qwen_dir() -> Option<&'static str> {
    if std::path::Path::new(QWEN).join("tokenizer.json").exists() {
        Some(QWEN)
    } else {
        eprintln!("skipping: {QWEN} not present");
        None
    }
}

/// The committed synthetic ChatML tokenizer: core forwarding tests run with
/// no model files on the runner.
pub(crate) fn fixture_dir() -> String {
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chatml_tiny").to_string()
}

fn service(dir: &str, mode: Mode, inline_max_bytes: usize) -> Arc<TokenService> {
    TokenService::new(
        BlockHasher::load(dir).with_token_cache(1 << 20, 1),
        VariantRegistry::default(),
        ServiceConfig {
            mode,
            threads: 2,
            inline_max_bytes,
            routing_uses_tokens: false,
        },
    )
}

fn worker(id: &str, engine: &str) -> Arc<Worker> {
    Arc::new(
        serde_json::from_value(json!({"worker_id": id, "url": "http://x", "engine": engine}))
            .unwrap(),
    )
}

fn chat() -> serde_json::Value {
    json!({"model": "m", "messages": [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "What is 2+2?"}]})
}

/// A probe verdict, plus the engine version check (>= 0.5.13) it runs.
fn confirm(svc: &TokenService, w: &Worker, verdict: Parity) {
    let epoch = svc.parity.claim(&w.worker_id, "m").unwrap();
    svc.parity.record(&w.worker_id, epoch, "m", verdict);
    svc.parity.record_input_ids(&w.worker_id, Some(true));
}

/// Inline and pool paths fill `RequestTokens` with exactly the ids the
/// uncached `BlockHasher::token_ids_for` gives, under the key the policy reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pretokenize_matches_the_uncached_path_inline_and_on_the_pool() {
    let dir = fixture_dir();
    let dir = dir.as_str();
    let want = BlockHasher::load(dir).token_ids_for(&chat()).unwrap();
    for inline_max in [usize::MAX, 0] {
        let svc = service(dir, Mode::On, inline_max);
        let tokens = RequestTokens::default();
        let w = worker("p", "sglang");
        svc.pretokenize(forward::CHAT_PATH, &chat(), 100, [&w], &tokens)
            .await;
        let got = tokens.get(0).expect("variant 0 filled").expect("rendered");
        assert_eq!(&*got, want.as_slice());
        // Already filled: a second call is a no-op.
        svc.pretokenize(forward::CHAT_PATH, &chat(), 100, [&w], &tokens)
            .await;
        assert_eq!(&*tokens.get(0).unwrap().unwrap(), want.as_slice());
    }
}

#[tokio::test]
async fn forwarding_is_gated_on_parity_engine_and_mode() {
    let dir = fixture_dir();
    let dir = dir.as_str();
    let p = worker("p", "sglang");
    let d = worker("d", "sglang");
    let body = chat();
    let path = forward::CHAT_PATH;

    let on = service(dir, Mode::On, usize::MAX);
    let tokens = RequestTokens::default();
    on.pretokenize(forward::CHAT_PATH, &body, 10, [&p, &d], &tokens)
        .await;
    // No verdict yet: `on` waits for the probe, `force` does not.
    assert_eq!(
        on.forward_ids(path, &body, &p, Some(&d), &tokens),
        Err("unverified")
    );
    confirm(&on, &p, Parity::Confirmed);
    // The decode's engine version is not known yet: `on` keeps both legs
    // unchanged, because a decode that ignores input_ids would build its own.
    assert_eq!(
        on.forward_ids(path, &body, &p, Some(&d), &tokens),
        Err("decode_capability")
    );
    on.parity.record_input_ids("d", Some(true));
    let ids = on.forward_ids(path, &body, &p, Some(&d), &tokens).unwrap();
    assert_eq!(
        &*ids,
        BlockHasher::load(dir)
            .token_ids_for(&body)
            .unwrap()
            .as_slice()
    );
    // Only the prefill's verdict gates; a vLLM partner does not take ids.
    assert_eq!(
        on.forward_ids(path, &body, &p, Some(&worker("v", "vllm")), &tokens),
        Err("engine")
    );
    assert_eq!(
        on.forward_ids("/v1/responses", &body, &p, Some(&d), &tokens),
        Err("endpoint")
    );
    // A body nobody tokenized for this variant is not guessed at.
    assert_eq!(
        on.forward_ids(path, &body, &p, Some(&d), &RequestTokens::default()),
        Err("not_tokenized")
    );

    let force = service(dir, Mode::Force, usize::MAX);
    let tokens = RequestTokens::default();
    force
        .pretokenize(forward::CHAT_PATH, &body, 10, [&p], &tokens)
        .await;
    assert!(force.forward_ids(path, &body, &p, None, &tokens).is_ok());
    // `force` takes an unknown version, but not one known to be too old.
    force.parity.record_input_ids("p", Some(false));
    assert_eq!(
        force.forward_ids(path, &body, &p, None, &tokens),
        Err("engine_capability")
    );
    confirm(&force, &p, Parity::Diverged);
    assert_eq!(
        force.forward_ids(path, &body, &p, None, &tokens),
        Err("diverged")
    );
}

/// A worker the probe recorded with the 0.5.23 tool dump gets ids rendered
/// that way, under its own variant key, and those are the ids forwarded.
#[tokio::test]
async fn a_client_order_worker_gets_client_order_ids() {
    use crate::block_hasher::ToolDump;
    use crate::render_variant::RenderVariant;
    let Some(dir) = qwen_dir() else { return };
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "weather in Paris?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather",
            "description": "Get the weather.", "parameters": {"type": "object"}}}]});
    let svc = service(dir, Mode::On, usize::MAX);
    let p = worker("p", "sglang");
    let v = RenderVariant::default().with_tool_dump(ToolDump::ClientOrder);
    svc.variants.record("p", v.clone());
    confirm(&svc, &p, Parity::Confirmed);
    let tokens = RequestTokens::default();
    svc.pretokenize(forward::CHAT_PATH, &body, 10, [&p], &tokens)
        .await;
    let want = BlockHasher::load(dir)
        .token_ids_with(&body, ToolDump::ClientOrder)
        .unwrap();
    assert_ne!(
        Some(want.clone()),
        BlockHasher::load(dir).token_ids_with(&body, ToolDump::Pydantic)
    );
    assert!(
        tokens.get(0).is_none(),
        "default variant must not be filled"
    );
    let ids = svc
        .forward_ids(forward::CHAT_PATH, &body, &p, None, &tokens)
        .unwrap();
    assert_eq!(&*ids, want.as_slice());
}

/// With a policy that does not hash, a request that cannot be forwarded is not
/// tokenized at all; with one that does, it still is.
#[tokio::test]
async fn only_forwardable_requests_are_tokenized_when_routing_does_not_hash() {
    let dir = fixture_dir();
    let dir = dir.as_str();
    let cfg_svc = |routing: bool| {
        TokenService::new(
            BlockHasher::load(dir),
            VariantRegistry::default(),
            ServiceConfig {
                mode: Mode::On,
                threads: 2,
                inline_max_bytes: usize::MAX,
                routing_uses_tokens: routing,
            },
        )
    };
    let sg = worker("p", "sglang");
    let vl = worker("v", "vllm");
    for (path, w, routing, filled) in [
        (forward::CHAT_PATH, &sg, false, true),
        ("/v1/responses", &sg, false, false),
        (forward::CHAT_PATH, &vl, false, false),
        ("/v1/responses", &sg, true, true),
        (forward::CHAT_PATH, &vl, true, true),
    ] {
        let svc = cfg_svc(routing);
        let tokens = RequestTokens::default();
        svc.pretokenize(path, &chat(), 10, [w], &tokens).await;
        assert_eq!(
            tokens.contains(0),
            filled,
            "{path} {} routing={routing}",
            w.engine
        );
    }
}

/// Round-robin with a token service reports input tokens (Anthropic usage),
/// through the service.
#[test]
fn round_robin_counts_input_tokens_through_the_service() {
    use crate::policy::{Policy, RoundRobin};
    let dir = fixture_dir();
    let dir = dir.as_str();
    let svc = service(dir, Mode::On, usize::MAX);
    let want = BlockHasher::load(dir).token_ids_for(&chat()).unwrap().len();
    assert_eq!(RoundRobin::new().count_input_tokens(&chat()), None);
    let rr = RoundRobin::new().with_token_service(svc);
    assert_eq!(rr.count_input_tokens(&chat()), Some(want));
}

/// The pool path (`block_in_place`) with two distinct variants: each gets its
/// own ids, equal to the uncached render with that variant's tool dump.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_variants_on_the_pool_get_their_own_ids() {
    use crate::block_hasher::ToolDump;
    use crate::render_variant::RenderVariant;
    let Some(dir) = qwen_dir() else { return };
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather",
            "description": "Get the weather.", "parameters": {"type": "object"}}}]});
    let svc = service(dir, Mode::On, 0);
    let (p, d) = (worker("p", "sglang"), worker("d", "sglang"));
    let client = RenderVariant::default().with_tool_dump(ToolDump::ClientOrder);
    svc.variants.record("d", client.clone());
    let tokens = RequestTokens::default();
    svc.pretokenize(forward::CHAT_PATH, &body, 1 << 20, [&p, &d], &tokens)
        .await;
    let h = BlockHasher::load(dir);
    assert_eq!(
        &*tokens.get(0).unwrap().unwrap(),
        h.token_ids_with(&body, ToolDump::Pydantic)
            .unwrap()
            .as_slice()
    );
    assert_eq!(
        &*tokens.get(client.id()).unwrap().unwrap(),
        h.token_ids_with(&body, ToolDump::ClientOrder)
            .unwrap()
            .as_slice()
    );
}

/// The token prefix cache turns itself off when a background check catches a
/// wrong hit; ids served before that may be wrong, so forwarding stops there
/// (routing goes on with them).
#[tokio::test]
async fn a_tripped_token_cache_stops_forwarding() {
    let dir = fixture_dir();
    let dir = dir.as_str();
    let svc = TokenService::new(
        BlockHasher::load(dir).with_token_cache(1 << 20, 0),
        VariantRegistry::default(),
        ServiceConfig {
            mode: Mode::On,
            threads: 1,
            inline_max_bytes: usize::MAX,
            routing_uses_tokens: true,
        },
    );
    let p = worker("p", "sglang");
    confirm(&svc, &p, Parity::Confirmed);
    let tokens = RequestTokens::default();
    svc.pretokenize(forward::CHAT_PATH, &chat(), 10, [&p], &tokens)
        .await;
    assert!(svc
        .forward_ids(forward::CHAT_PATH, &chat(), &p, None, &tokens)
        .is_ok());
    assert!(
        svc.hasher.trip_token_cache(),
        "the fixture template has cache markers"
    );
    assert_eq!(
        svc.forward_ids(forward::CHAT_PATH, &chat(), &p, None, &tokens),
        Err("token_cache_mismatch")
    );
}

/// In-flight counter with a high-water mark.
#[derive(Default)]
pub(crate) struct Gauge {
    now: AtomicUsize,
    pub(crate) max: AtomicUsize,
}

pub(crate) struct Running<'a>(&'a Gauge);

impl Gauge {
    pub(crate) fn enter(&self) -> Running<'_> {
        let n = self.now.fetch_add(1, Ordering::SeqCst) + 1;
        self.max.fetch_max(n, Ordering::SeqCst);
        // Long enough that two encodes started together overlap.
        std::thread::sleep(std::time::Duration::from_millis(50));
        Running(self)
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.now.fetch_sub(1, Ordering::SeqCst);
    }
}

/// `--tokenizer-threads 1` with two render variants on the pool path: never
/// more than one encode at a time (the bound was the permit count only for
/// one variant per request before).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_pool_never_runs_more_encodes_than_threads() {
    use crate::block_hasher::ToolDump;
    use crate::render_variant::RenderVariant;
    let dir = fixture_dir();
    for (threads, want_max) in [(1, 1), (2, 2)] {
        let svc = TokenService::new(
            BlockHasher::load(&dir),
            VariantRegistry::default(),
            ServiceConfig {
                mode: Mode::On,
                threads,
                inline_max_bytes: 0,
                routing_uses_tokens: true,
            },
        );
        let (p, d) = (worker("p", "sglang"), worker("d", "sglang"));
        svc.variants.record(
            "d",
            RenderVariant::default().with_tool_dump(ToolDump::ClientOrder),
        );
        let tokens = RequestTokens::default();
        svc.pretokenize(forward::CHAT_PATH, &chat(), 1 << 20, [&p, &d], &tokens)
            .await;
        assert_eq!(
            svc.running.max.load(Ordering::SeqCst),
            want_max,
            "threads={threads}"
        );
    }
}
