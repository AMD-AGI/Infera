//! Router-side tokenization against tokenizers built here, so behaviour that
//! depends on the tokenizer's own configuration is tested without a model.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::json;

use infera_router::block_hasher::BlockHasher;
use infera_router::policy::RequestTokens;
use infera_router::pool::Worker;
use infera_router::render_probe::Parity;
use infera_router::token_service::{forward, Mode, ServiceConfig, TokenService};

/// A WordLevel tokenizer, optionally with a post-processor that prepends
/// `<s>` when `add_special_tokens` is set (as BOS-adding models do).
fn tokenizer_dir(name: &str, bos: bool) -> PathBuf {
    let special = |id: u32, s: &str| {
        json!({"id": id, "content": s, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false, "special": true})
    };
    let post = if bos {
        json!({"type": "TemplateProcessing",
               "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                          {"Sequence": {"id": "A", "type_id": 0}}],
               "pair": [{"Sequence": {"id": "A", "type_id": 0}},
                        {"Sequence": {"id": "B", "type_id": 1}}],
               "special_tokens": {"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}}})
    } else {
        serde_json::Value::Null
    };
    let spec = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [special(0, "<s>"), special(1, "</s>")],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": post, "decoder": null,
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
            "<s>": 0, "</s>": 1, "[UNK]": 2, "hello": 3, "world": 4}}
    });
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tokenizer.json"), spec.to_string()).unwrap();
    dir
}

fn service(dir: &Path) -> Arc<TokenService> {
    TokenService::new(
        BlockHasher::load(dir.to_str().unwrap()),
        Default::default(),
        ServiceConfig {
            // Completions are rewritten in `force` only (a worker's completion
            // template could reformat the prompt).
            mode: Mode::Force,
            threads: 1,
            inline_max_bytes: usize::MAX,
            routing_uses_tokens: true,
        },
    )
}

/// SGLang encodes completion text with the tokenizer default
/// (`add_special_tokens=True`); the router renders it plainly. Where the
/// tokenizer adds a BOS the two differ, so the router must not forward.
#[tokio::test]
async fn completions_are_forwarded_only_where_the_tokenizer_adds_nothing() {
    let w: Arc<Worker> = Arc::new(
        serde_json::from_value(json!({"worker_id": "p", "url": "http://x", "engine": "sglang"}))
            .unwrap(),
    );
    let body = json!({"model": "m", "prompt": "hello world"});
    for (name, bos, want) in [
        ("tok-plain", false, Ok(())),
        ("tok-bos", true, Err("completion_specials")),
    ] {
        let svc = service(&tokenizer_dir(name, bos));
        let epoch = svc.parity().claim("p", "m").unwrap();
        svc.parity().record("p", epoch, "m", Parity::Confirmed);
        svc.parity().record_input_ids("p", Some(true));
        let tokens = RequestTokens::default();
        svc.pretokenize(forward::COMPLETIONS_PATH, &body, 10, [&w], &tokens)
            .await;
        let got = svc
            .forward_ids(forward::COMPLETIONS_PATH, &body, &w, None, &tokens)
            .map(|_| ());
        assert_eq!(got, want, "{name}");
    }
}
