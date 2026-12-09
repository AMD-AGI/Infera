///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////
//! Whether a request's router-side ids may replace the engine's own render,
//! and the body rewrite that hands them over.
//!
//! The contract is SGLang's (v0.5.13+):
//!
//! * `/v1/chat/completions` takes `input_ids` next to `messages`. The engine
//!   then skips its template and tokenizer, and still reads `messages`,
//!   `tools`, `chat_template_kwargs`, `reasoning_effort` for stop handling,
//!   tool-call constraints and output parsing -- so the body keeps every
//!   field and only gains `input_ids`.
//! * `/v1/completions` takes a token-id `prompt` in place of the string.
//!
//! Everything this module cannot vouch for keeps the body unchanged; each
//! refusal has a reason label on `infera_router_tokenize_forward_total`.

use std::sync::Arc;

use axum::body::Bytes;
use serde_json::{Map, Value};

use crate::policy::RequestTokens;
use crate::pool::Worker;
use crate::render_probe::Parity;

use super::{Mode, TokenService};

pub const CHAT_PATH: &str = "/v1/chat/completions";
pub const COMPLETIONS_PATH: &str = "/v1/completions";

/// Why a body was left as the client sent it.
pub type Reason = &'static str;

impl TokenService {
    /// The ids to forward for `body` on `path` to `prefill` (and, in PD, its
    /// `decode` partner, which must receive the very same ids). `Err` names
    /// why the body should go out unchanged instead.
    ///
    /// The ids are the prefill worker's: they come from that worker's render
    /// variant, and its render-probe verdict gates them. The decode leg gets
    /// them too, whatever its own variant -- its KV is the prefill's.
    pub fn forward_ids(
        &self,
        path: &str,
        body: &Value,
        prefill: &Worker,
        decode: Option<&Worker>,
        tokens: &RequestTokens,
    ) -> Result<Arc<[u32]>, Reason> {
        let strict = self.body_checks(path, body)?;
        if !is_sglang(prefill) || !decode.is_none_or(is_sglang) {
            return Err("engine");
        }
        // The token prefix cache turned itself off after a background check
        // caught a wrong hit; hits served before that check may be wrong, and
        // ids are what the engine would run. Routing can live with them.
        if self.hasher.token_cache_tripped() {
            return Err("token_cache_mismatch");
        }
        match self.parity.verdict(&prefill.worker_id) {
            Some(Parity::Confirmed) => {}
            Some(Parity::Diverged) => return Err("diverged"),
            Some(Parity::Unknown) | None if strict => return Err("unverified"),
            Some(Parity::Unknown) | None => {}
        }
        // Every leg that gets ids must consume them: chat `input_ids` exists
        // from SGLang 0.5.13. An older decode would render the prompt itself
        // and size its KV from its own ids, not the prefill's. Read per worker
        // from `/server_info`'s `version` by the render probe. `on` needs it
        // known on both legs; `force` refuses only a version known too old.
        let capable = |w: &Worker| self.parity.accepts_input_ids(&w.worker_id);
        let refuse = |c: Option<bool>| {
            if strict {
                c != Some(true)
            } else {
                c == Some(false)
            }
        };
        if refuse(capable(prefill)) {
            return Err("engine_capability");
        }
        if decode.is_some_and(|d| refuse(capable(d))) {
            return Err("decode_capability");
        }
        let variant = self.variants.for_worker(&prefill.worker_id);
        match tokens.get(variant.id()) {
            None => Err("not_tokenized"),
            Some(None) => Err("render_failed"),
            Some(Some(ids)) if ids.is_empty() => Err("render_failed"),
            Some(Some(ids)) => Ok(ids),
        }
    }
}

impl TokenService {
    /// Every check that needs neither a worker nor the ids; `Ok(strict)`.
    /// Cheap, so `pretokenize` runs it first when only forwarding wants ids.
    pub(crate) fn body_checks(&self, path: &str, body: &Value) -> Result<bool, Reason> {
        let strict = match self.mode {
            Mode::Off => return Err("off"),
            Mode::On => true,
            Mode::Force => false,
        };
        if !self.is_enabled() {
            return Err("no_tokenizer");
        }
        if path != CHAT_PATH && path != COMPLETIONS_PATH {
            return Err("endpoint");
        }
        // A completion prompt can be reformatted by the worker before it is
        // tokenized (`--completion-template`, FIM: the formatter runs whether or
        // not the request has a `suffix`), which a token prompt would bypass
        // or garble, and no probe can see that flag. `force` only.
        if path == COMPLETIONS_PATH && strict {
            return Err("completions_need_force");
        }
        eligible(path, body, strict)?;
        if path == COMPLETIONS_PATH {
            // SGLang encodes completion text with the tokenizer default
            // (`add_special_tokens=True`); the router encodes it plainly. They
            // agree only where the tokenizer adds nothing.
            if !self.completion_ids_exact {
                return Err("completion_specials");
            }
        } else if strict && self.hasher.uses_native_encoder() {
            // The native encoders render chat; a completion prompt is text.
            return Err("native_encoder");
        }
        Ok(strict)
    }
}

pub(crate) fn is_sglang(w: &Worker) -> bool {
    w.engine.eq_ignore_ascii_case("sglang")
}

/// Body-shape checks that do not depend on the worker.
///
/// `strict` (`--router-tokenize on`) additionally keeps to the shapes the
/// render probe actually exercises: string message content (and the tool
/// text-part lists the renderer models), and no forced `tool_choice`, which
/// SGLang feeds into some templates on a path the probe does not cover.
pub fn eligible(path: &str, body: &Value, strict: bool) -> Result<(), Reason> {
    let Some(obj) = body.as_object() else {
        return Err("not_object");
    };
    // The ids come from the router's shared renderer, which picks its source
    // from the body's fields (a token `prompt` wins over `messages`, which win
    // over a text `prompt`). The engine reads only its own endpoint's field.
    // A body carrying the other endpoint's field could have its ids rendered
    // from the field the engine ignores, so it goes out unchanged.
    let foreign = if path == COMPLETIONS_PATH {
        "messages"
    } else {
        "prompt"
    };
    if obj.get(foreign).is_some_and(|v| !v.is_null()) {
        return Err("foreign_prompt_field");
    }
    if path == COMPLETIONS_PATH {
        if !obj.get("prompt").is_some_and(Value::is_string) {
            // Token ids already, a batch of prompts, or nothing to tokenize.
            return Err("prompt_shape");
        }
        if obj.get("echo").is_some_and(|v| v.as_bool() == Some(true))
            || obj.get("suffix").is_some_and(|v| !v.is_null())
        {
            return Err("echo_suffix");
        }
        return Ok(());
    }
    if obj.get("input_ids").is_some_and(|v| !v.is_null()) {
        return Err("client_ids");
    }
    if obj
        .get("continue_final_message")
        .is_some_and(|v| v.as_bool() == Some(true))
    {
        return Err("continue_final_message");
    }
    let Some(messages) = obj.get("messages").and_then(Value::as_array) else {
        return Err("no_messages");
    };
    if messages.is_empty() {
        return Err("no_messages");
    }
    for m in messages {
        // SGLang lower-cases `role` during request validation and then renders
        // the canonical role, while the router renders what the client sent
        // (`"System"` would drop out of the template). Ids are forwarded only
        // for roles already in SGLang's canonical spelling; anything else is
        // left for the engine to normalise or reject.
        if !m
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|r| CANONICAL_ROLES.contains(&r))
        {
            return Err("role_not_canonical");
        }
        // The engine's template path rejects assistant history whose
        // `function.arguments` is not a JSON object (serving_chat
        // `parse_tool_call_arguments`); `input_ids` skips that path, so such a
        // request would be served instead of refused.
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            if m.get("role").and_then(Value::as_str) == Some("assistant")
                && !calls.iter().all(tool_call_arguments_are_object)
            {
                return Err("tool_args_not_object");
            }
        }
        match m.get("content") {
            None | Some(Value::Null) | Some(Value::String(_)) => {}
            Some(Value::Array(parts)) => {
                let mut all_text = true;
                for p in parts {
                    match p.get("type").and_then(Value::as_str) {
                        Some("text") => {}
                        // A bare string part is text too (OpenAI accepts it for tools).
                        None if p.is_string() => {}
                        _ => all_text = false,
                    }
                }
                if !all_text {
                    return Err("multimodal");
                }
                let is_tool = m.get("role").and_then(Value::as_str) == Some("tool");
                if strict && !is_tool {
                    return Err("content_parts");
                }
            }
            Some(_) => return Err("content_shape"),
        }
    }
    if strict {
        match obj.get("tool_choice") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) if s == "auto" => {}
            Some(_) => return Err("tool_choice"),
        }
    }
    Ok(())
}

/// The chat roles SGLang accepts, in the lower-case form its request model
/// normalises to (`ChatCompletionMessageGenericParam._GenericMessageRole` plus
/// the user message): 0.5.22 protocol.py:724-726, 0.5.23 adds `root`.
const CANONICAL_ROLES: [&str; 8] = [
    "system",
    "user",
    "assistant",
    "tool",
    "function",
    "developer",
    "latest_reminder",
    "root",
];

/// A tool call whose `function.arguments` the engine's template path would
/// accept: absent, an object, or a string that parses as a JSON object.
fn tool_call_arguments_are_object(call: &Value) -> bool {
    let Some(function) = call.get("function").and_then(Value::as_object) else {
        return true; // not a dict: the engine skips it too
    };
    match function.get("arguments") {
        None | Some(Value::Object(_)) => true,
        Some(Value::String(s)) => matches!(serde_json::from_str::<Value>(s), Ok(Value::Object(_))),
        Some(_) => true, // not a string: the engine does not parse it
    }
}

/// Bytes `ids` add to a body as `,"input_ids":[..]` (or as a token `prompt`
/// replacing a string): an upper bound for the transport size check.
pub fn ids_json_len(ids: &[u32]) -> usize {
    let digits: usize = ids
        .iter()
        .map(|&id| if id == 0 { 1 } else { id.ilog10() as usize + 1 })
        .sum();
    digits + ids.len() + 16
}

fn ids_value(ids: &[u32]) -> Value {
    Value::Array(ids.iter().map(|&id| Value::from(id)).collect())
}

/// Put `ids` into a parsed body for `path` (PD legs).
pub fn apply_to_map(path: &str, body: &mut Map<String, Value>, ids: &[u32]) {
    if path == COMPLETIONS_PATH {
        body.insert("prompt".into(), ids_value(ids));
    } else {
        body.insert("input_ids".into(), ids_value(ids));
    }
}

/// Put `ids` into an encoded body for `path` (mixed dispatch). `None` if the
/// bytes are not the JSON object they should be; the caller then sends them
/// unchanged.
///
/// Chat bodies gain a trailing `"input_ids"` member by splicing bytes rather
/// than re-encoding the whole body: everything the client sent goes out byte
/// for byte, and a long conversation is not parsed a second time.
/// `eligible` has already established there is no `input_ids` key to collide
/// with.
pub fn apply_to_bytes(path: &str, raw: &Bytes, ids: &[u32]) -> Option<Bytes> {
    // A client's `"input_ids": null` (which `eligible` lets through) is
    // replaced rather than followed by a second `input_ids` key.
    let has_key = raw.windows(11).any(|w| w == b"\"input_ids\"");
    if path == COMPLETIONS_PATH || has_key {
        let Ok(Value::Object(mut map)) = serde_json::from_slice::<Value>(raw) else {
            return None;
        };
        apply_to_map(path, &mut map, ids);
        return serde_json::to_vec(&map).ok().map(Bytes::from);
    }
    let end = raw.iter().rposition(|b| !b.is_ascii_whitespace())?;
    if raw[end] != b'}' {
        return None;
    }
    let start = raw.iter().position(|b| !b.is_ascii_whitespace())?;
    if raw[start] != b'{' || start >= end {
        return None;
    }
    let empty = raw[start + 1..end].iter().all(u8::is_ascii_whitespace);
    let mut out = Vec::with_capacity(raw.len() + 16 + ids.len() * 7);
    out.extend_from_slice(&raw[..end]);
    if !empty {
        out.push(b',');
    }
    out.extend_from_slice(b"\"input_ids\":[");
    let mut buf = itoa_buf();
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(fmt_u32(&mut buf, *id));
    }
    out.extend_from_slice(b"]}");
    Some(Bytes::from(out))
}

fn itoa_buf() -> [u8; 10] {
    [0u8; 10]
}

fn fmt_u32(buf: &mut [u8; 10], mut n: u32) -> &[u8] {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    &buf[i..]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_bytes_gain_input_ids_and_keep_everything_else() {
        let raw = Bytes::from_static(
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
        );
        let out = apply_to_bytes(CHAT_PATH, &raw, &[1, 0, 4294967295]).unwrap();
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"input_ids":[1,0,4294967295]}"#
        );
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["input_ids"], json!([1, 0, 4294967295u32]));
        // Trailing whitespace and an empty object are handled; non-objects refused.
        let ws = apply_to_bytes(CHAT_PATH, &Bytes::from_static(b" {} \n"), &[7]).unwrap();
        assert_eq!(&ws[..], b" {\"input_ids\":[7]}");
        assert!(apply_to_bytes(CHAT_PATH, &Bytes::from_static(b"[1]"), &[7]).is_none());
    }

    /// `"input_ids": null` passes `eligible`; it must be replaced, not
    /// followed by a second `input_ids` key.
    #[test]
    fn a_null_input_ids_is_replaced_not_duplicated() {
        let raw = Bytes::from_static(br#"{"model":"m","input_ids":null,"messages":[]}"#);
        let out = apply_to_bytes(CHAT_PATH, &raw, &[3, 4]).unwrap();
        let text = std::str::from_utf8(&out).unwrap();
        assert_eq!(text.matches("input_ids").count(), 1, "{text}");
        assert_eq!(text, r#"{"model":"m","input_ids":[3,4],"messages":[]}"#);
    }

    #[test]
    fn completion_prompt_becomes_ids() {
        let raw = Bytes::from_static(br#"{"model":"m","prompt":"hello","max_tokens":3}"#);
        let out = apply_to_bytes(COMPLETIONS_PATH, &raw, &[5, 6]).unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v, json!({"model":"m","prompt":[5,6],"max_tokens":3}));
    }

    /// What SGLang itself does with each role spelling and each assistant
    /// `function.arguments` string, per version: produced by running SGLang's
    /// own validators (tests/fixtures/sglang_chat_semantics/gen.py).
    const SGLANG_CHAT_SEMANTICS: &str =
        include_str!("../../tests/fixtures/sglang_chat_semantics/expected.json");

    /// Ids may be forwarded only for messages the engine would render exactly
    /// as sent: a role it keeps as is, and tool-call arguments its template
    /// path accepts. A role it re-spells (`System` -> `system`) or arguments
    /// it rejects (`"[]"`) must leave the body to the engine.
    #[test]
    fn role_and_tool_arguments_follow_sglang() {
        let golden: Value = serde_json::from_str(SGLANG_CHAT_SEMANTICS).unwrap();
        for (version, sem) in golden.as_object().unwrap() {
            for (role, engine) in sem["roles"].as_object().unwrap() {
                let body = json!({"messages": [{"role": role, "content": "hi"}]});
                let ours = eligible(CHAT_PATH, &body, true);
                match engine.as_str() {
                    Some(canonical) if canonical == role => {
                        assert_eq!(ours, Ok(()), "{version}: {role} is kept as is")
                    }
                    Some(_) => assert_eq!(
                        ours,
                        Err("role_not_canonical"),
                        "{version}: the engine re-spells {role}"
                    ),
                    // Rejected by the request model, which runs with or
                    // without input_ids: either outcome serves the same error.
                    None => {}
                }
            }
            for (args, engine) in sem["arguments"].as_object().unwrap() {
                let body = json!({"messages": [
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": args}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "18C"}]});
                let want = if engine == "ok" {
                    Ok(())
                } else {
                    Err("tool_args_not_object")
                };
                for strict in [true, false] {
                    assert_eq!(
                        eligible(CHAT_PATH, &body, strict),
                        want,
                        "{version}: {args}"
                    );
                }
            }
        }
    }

    /// The ids must come from the endpoint's own field: a chat body that also
    /// carries a `prompt`, or a completion body that carries `messages`, could
    /// have them rendered from the field the engine ignores.
    #[test]
    fn a_foreign_prompt_field_is_left_alone() {
        let chat = json!({"messages": [{"role": "user", "content": "hi"}], "prompt": [42]});
        assert_eq!(
            eligible(CHAT_PATH, &chat, false),
            Err("foreign_prompt_field")
        );
        let completion = json!({"prompt": "Another text",
                                "messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(
            eligible(COMPLETIONS_PATH, &completion, false),
            Err("foreign_prompt_field")
        );
        // An explicit null is not a field the engine reads.
        let chat_null = json!({"messages": [{"role": "user", "content": "hi"}], "prompt": null});
        assert_eq!(eligible(CHAT_PATH, &chat_null, true), Ok(()));
    }

    /// The transport size check counts at least what the ids add.
    #[test]
    fn ids_json_len_bounds_the_growth() {
        for ids in [
            vec![],
            vec![0],
            vec![7, 42, 4294967295],
            (0..1000).collect::<Vec<u32>>(),
        ] {
            let raw = Bytes::from_static(br#"{"messages":[]}"#);
            let grown = apply_to_bytes(CHAT_PATH, &raw, &ids).unwrap().len() - raw.len();
            assert!(
                ids_json_len(&ids) >= grown,
                "{grown} > {}",
                ids_json_len(&ids)
            );
            assert!(ids_json_len(&ids) <= grown + 16);
        }
    }

    #[test]
    fn eligibility_reasons() {
        let chat = |extra: Value| {
            let mut b = json!({"messages":[{"role":"user","content":"hi"}]});
            for (k, v) in extra.as_object().unwrap() {
                b[k] = v.clone();
            }
            b
        };
        assert_eq!(eligible(CHAT_PATH, &chat(json!({})), true), Ok(()));
        assert_eq!(
            eligible(
                CHAT_PATH,
                &chat(json!({"continue_final_message": true})),
                false
            ),
            Err("continue_final_message")
        );
        assert_eq!(
            eligible(CHAT_PATH, &chat(json!({"input_ids": [1]})), false),
            Err("client_ids")
        );
        let image = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":"what"},{"type":"image_url","image_url":{"url":"x"}}]}]});
        assert_eq!(eligible(CHAT_PATH, &image, false), Err("multimodal"));
        let parts = json!({"messages":[{"role":"user","content":[{"type":"text","text":"a"}]}]});
        assert_eq!(eligible(CHAT_PATH, &parts, true), Err("content_parts"));
        assert_eq!(eligible(CHAT_PATH, &parts, false), Ok(()));
        let tool_parts =
            json!({"messages":[{"role":"tool","content":[{"type":"text","text":"a"}]}]});
        assert_eq!(eligible(CHAT_PATH, &tool_parts, true), Ok(()));
        assert_eq!(
            eligible(CHAT_PATH, &chat(json!({"tool_choice": "required"})), true),
            Err("tool_choice")
        );
        assert_eq!(
            eligible(CHAT_PATH, &chat(json!({"tool_choice": "auto"})), true),
            Ok(())
        );
        assert_eq!(
            eligible(COMPLETIONS_PATH, &json!({"prompt": [1, 2]}), false),
            Err("prompt_shape")
        );
        assert_eq!(
            eligible(
                COMPLETIONS_PATH,
                &json!({"prompt": "x", "echo": true}),
                false
            ),
            Err("echo_suffix")
        );
        assert_eq!(
            eligible(COMPLETIONS_PATH, &json!({"prompt": "x"}), true),
            Ok(())
        );
    }
}
