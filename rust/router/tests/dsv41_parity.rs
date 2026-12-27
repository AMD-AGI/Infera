//! DeepSeek-V4.1 prompts against the engine's own path: `fixtures/dsv41_recipe`
//! is written by `gen.py` there (the request model and recipe renderer of
//! every engine its header lists: sglang 6be0d75ae0 and 1.0's 5d521f0d2a,
//! which agree on every case they run; declined cases run on neither). Byte
//! for byte always; token for token when
//! `INFERA_DSV41_TOKENIZER_DIR` holds the DeepSeek-V4.1-Flash `config.json` and
//! `tokenizer.json` (not vendored). A case the engine refuses or the router
//! must decline renders and hashes to nothing. Bodies take the policy's path:
//! the `/v1/responses` view, the request model, the server kwargs, the render.

use infera_router::block_hasher::{BlockHasher, ToolDump};
use infera_router::encoding_dsv41::{
    budget_line, normalize_request, render_chat, Dsv41Defaults, Effort, BUDGET_TIER_VALUE,
};
use infera_router::render_variant::RenderVariant;
use infera_router::responses_input::{is_responses_body, normalised};
use serde_json::Value;

fn cases() -> Vec<Value> {
    let doc: Value = serde_json::from_str(include_str!("fixtures/dsv41_recipe/expected.json"))
        .expect("fixture parses");
    doc["cases"].as_array().expect("cases").clone()
}

fn defaults(case: &Value) -> Dsv41Defaults {
    Dsv41Defaults {
        thinking: case["thinking"].as_bool().unwrap(),
        effort: Effort::parse(&case["effort"]).expect("a valid engine default"),
    }
}

fn variant(case: &Value) -> RenderVariant {
    RenderVariant::from_default_chat_template_kwargs(case.get("kwargs"))
}

/// What the engine renders, or `None` for a case that must not hash.
fn expected(case: &Value) -> Option<&Value> {
    let skip = |k: &str| case.get(k).and_then(Value::as_bool) == Some(true);
    (!skip("refused") && !skip("declined")).then_some(case)
}

#[test]
fn every_case_renders_the_engine_prompt_byte_for_byte() {
    let mut failures = Vec::new();
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let raw = &case["body"];
        let got = (!is_responses_body(raw))
            .then(|| normalize_request(raw))
            .flatten()
            .and_then(|b| render_chat(&variant(&case).apply(&b), &defaults(&case)))
            .map(|r| {
                let text = r.prompt.text();
                match r.budget {
                    Some(b) => text.replacen(&budget_line(BUDGET_TIER_VALUE), &budget_line(b), 1),
                    None => text.to_string(),
                }
            });
        let want = expected(&case).map(|c| c["prompt"].as_str().unwrap().to_string());
        if got != want {
            failures.push(format!("{name}:\n  router {got:?}\n  engine {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_case_tokenizes_to_the_engine_ids() {
    let Ok(dir) = std::env::var("INFERA_DSV41_TOKENIZER_DIR") else {
        eprintln!("INFERA_DSV41_TOKENIZER_DIR unset; token parity skipped");
        return;
    };
    let mut failures = Vec::new();
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let hasher = BlockHasher::load(&dir).with_dsv41_defaults(defaults(&case));
        assert!(hasher.is_dsv41(), "{dir} is not detected as DeepSeek-V4.1");
        let raw = &case["body"];
        let base = normalised(raw);
        let got = hasher
            .normalise_request(raw, &base)
            .and_then(|b| hasher.token_ids_with(&variant(&case).apply(&b), ToolDump::default()));
        let want: Option<Vec<u32>> =
            expected(&case).map(|c| serde_json::from_value(c["ids"].clone()).expect("ids"));
        if got != want {
            let at = got.iter().flatten().zip(want.iter().flatten());
            let at = at.take_while(|(a, b)| a == b).count();
            failures.push(format!("{name}: first difference at token {at}"));
        }
        // Without server kwargs, `token_ids_for` is the same path.
        if variant(&case).is_empty() && hasher.token_ids_for(raw) != want {
            failures.push(format!("{name}: token_ids_for disagrees"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
