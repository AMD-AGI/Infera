use std::sync::Arc;

use serde_json::json;

use super::*;
use crate::render_probe::{Parity, ProbeResult};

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
            demand_uses_tokens: false,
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

/// A probe result for `w`: its verdict and the engine version check
/// (>= 0.5.13) it runs.
fn probed(svc: &TokenService, w: &Worker, verdict: Parity, accepts: Option<bool>) {
    let epoch = svc.parity.claim(&w.worker_id, "m").unwrap();
    let result = ProbeResult {
        verdict,
        accepts_input_ids: accepts,
    };
    assert!(svc.parity.commit(&w.worker_id, epoch, "m", result, || {}));
}

fn confirm(svc: &TokenService, w: &Worker, verdict: Parity) {
    probed(svc, w, verdict, Some(true));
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
    // No verdict yet: wait for the probe.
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
    probed(&on, &d, Parity::Unknown, Some(true));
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

    assert_eq!(
        on.forward_ids("/v1/completions", &body, &p, Some(&d), &tokens),
        Err("endpoint")
    );
    // A version known to be too old, or a diverged render, keeps the body.
    let old = worker("o", "sglang");
    probed(&on, &old, Parity::Confirmed, Some(false));
    assert_eq!(
        on.forward_ids(path, &body, &old, Some(&d), &tokens),
        Err("engine_capability")
    );
    let q = worker("q", "sglang");
    confirm(&on, &q, Parity::Diverged);
    assert_eq!(
        on.forward_ids(path, &body, &q, Some(&d), &tokens),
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
                demand_uses_tokens: false,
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

/// Forwarding off under a hashing policy (kv-aware's default): ids are made
/// ahead of the pick, and only for the workers the policy reads them for -- one
/// whose blocks it hashes, or a decode worker when the demand ledger counts
/// tokens. Nothing is forwarded.
#[tokio::test]
async fn forwarding_off_tokenizes_ahead_of_the_pick_for_the_policy_only() {
    let dir = fixture_dir();
    let svc_with = |demand: bool| {
        TokenService::new(
            BlockHasher::load(&dir),
            VariantRegistry::default(),
            ServiceConfig {
                mode: Mode::Off,
                threads: 2,
                inline_max_bytes: usize::MAX,
                routing_uses_tokens: true,
                demand_uses_tokens: demand,
            },
        )
    };
    let w = |mode: &str, block: Option<u64>| -> Arc<Worker> {
        Arc::new(
            serde_json::from_value(json!({"worker_id": "w", "url": "http://x",
                "engine": "sglang", "disagg_mode": mode, "kv_block_size": block}))
            .unwrap(),
        )
    };
    for (worker, demand, filled) in [
        (w("mixed", Some(16)), false, true),
        (w("mixed", None), false, false),
        (w("mixed", Some(0)), false, false),
        (w("decode", None), false, false),
        (w("decode", None), true, true),
        (w("prefill", None), true, false),
    ] {
        let svc = svc_with(demand);
        assert!(!svc.forwards());
        let tokens = RequestTokens::default();
        svc.pretokenize(forward::CHAT_PATH, &chat(), 10, [&worker], &tokens)
            .await;
        assert_eq!(
            tokens.contains(0),
            filled,
            "{:?} block={:?} demand={demand}",
            worker.disagg_mode,
            worker.kv_block_size
        );
        if filled {
            let h = BlockHasher::load(&dir);
            assert_eq!(
                &*tokens.get(0).unwrap().unwrap(),
                h.token_ids_with(&chat(), ToolDump::Pydantic)
                    .unwrap()
                    .as_slice()
            );
        }
        assert_eq!(
            svc.forward_ids(forward::CHAT_PATH, &chat(), &worker, None, &tokens)
                .err(),
            Some("off")
        );
    }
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
            demand_uses_tokens: false,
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

/// A new process behind the same worker id (same id, new kv endpoint) voids
/// what the old one was found to be -- verdict, capability and variant --
/// until its own probe commits: neither leg forwards meanwhile.
#[tokio::test]
async fn a_replaced_instance_forwards_nothing_until_its_own_probe_commits() {
    let dir = fixture_dir();
    let on = service(&dir, Mode::On, usize::MAX);
    let (p, d) = (worker("p", "sglang"), worker("d", "sglang"));
    let body = chat();
    let path = forward::CHAT_PATH;
    let tokens = RequestTokens::default();
    on.pretokenize(path, &body, 10, [&p, &d], &tokens).await;
    for w in [&p, &d] {
        let (epoch, _) = on.parity.claim_identity(&w.worker_id, "m", "old").unwrap();
        let result = ProbeResult {
            verdict: Parity::Confirmed,
            accepts_input_ids: Some(true),
        };
        assert!(on.parity.commit(&w.worker_id, epoch, "m", result, || {}));
    }
    assert!(on.forward_ids(path, &body, &p, Some(&d), &tokens).is_ok());

    // The decode restarts (possibly onto an engine without input_ids).
    let (_new_d, replaced) = on.parity.claim_identity("d", "m", "new").unwrap();
    assert!(replaced);
    assert_eq!(on.parity.accepts_input_ids("d"), None);
    assert_eq!(
        on.forward_ids(path, &body, &p, Some(&d), &tokens),
        Err("decode_capability")
    );
    // So does the prefill.
    let (_new_p, replaced) = on.parity.claim_identity("p", "m", "new").unwrap();
    assert!(replaced);
    assert_eq!(
        on.forward_ids(path, &body, &p, Some(&d), &tokens),
        Err("unverified")
    );
}

/// A probe of the old instance that answers after the replacement's probe
/// has committed changes nothing: its epoch is no longer the reservation.
#[test]
fn a_late_probe_of_the_old_instance_is_ignored() {
    let reg = crate::render_probe::ParityRegistry::default();
    let (stale, _) = reg.claim_identity("d", "m", "old").unwrap();
    let (fresh, replaced) = reg.claim_identity("d", "m", "new").unwrap();
    assert!(replaced);
    let ok = ProbeResult {
        verdict: Parity::Confirmed,
        accepts_input_ids: Some(true),
    };
    assert!(reg.commit("d", fresh, "m", ok, || {}));
    let late = ProbeResult {
        verdict: Parity::Diverged,
        accepts_input_ids: Some(false),
    };
    let mut published = false;
    assert!(!reg.commit("d", stale, "m", late, || published = true));
    assert!(
        !published,
        "the stale probe's variant must not be published"
    );
    assert_eq!(reg.verdict("d"), Some(Parity::Confirmed));
    assert_eq!(reg.accepts_input_ids("d"), Some(true));
    // The same holds when the stale probe answers before the fresh one.
    let (stale, _) = reg.claim_identity("e", "m", "old").unwrap();
    let (fresh, _) = reg.claim_identity("e", "m", "new").unwrap();
    assert!(!reg.commit("e", stale, "m", late, || {}));
    assert_eq!(reg.accepts_input_ids("e"), None);
    assert!(reg.commit("e", fresh, "m", ok, || {}));
    assert_eq!(reg.accepts_input_ids("e"), Some(true));
}
