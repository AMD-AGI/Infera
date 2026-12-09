///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////
//! Whether a chat request's router-side ids may replace the engine's own
//! render, and the body rewrite that hands them over.
//!
//! The contract is SGLang's (v0.5.13+): `/v1/chat/completions` takes
//! `input_ids` next to `messages`. The engine then skips its template and
//! tokenizer, and still reads `messages`, `tools`, `chat_template_kwargs`,
//! `reasoning_effort` for stop handling, tool-call constraints and output
//! parsing -- so the body keeps every field and only gains `input_ids`.
//!
//! Everything this module cannot vouch for keeps the body unchanged, with a
//! reason label on `infera_router_tokenize_forward_total`. Other endpoints
//! (`/v1/completions` included) always go out unchanged.

use std::io::Write as _;
use std::sync::Arc;

use axum::body::Bytes;
use serde_json::{Map, Value};

use crate::policy::RequestTokens;
use crate::pool::Worker;
use crate::render_probe::Parity;

use super::{Mode, TokenService};

pub const CHAT_PATH: &str = "/v1/chat/completions";

/// Why a body was left as the client sent it.
pub type Reason = &'static str;

impl TokenService {
    /// The ids to forward for `body` on `path` to `prefill` (and, in PD, its
    /// `decode` partner, which must receive the very same ids), or why the
    /// body goes out unchanged.
    ///
    /// The ids come from the prefill worker's render variant and are gated on
    /// its probe verdict. The decode gets them whatever its own variant: its
    /// KV is the prefill's.
    pub fn forward_ids(
        &self,
        path: &str,
        body: &Value,
        prefill: &Worker,
        decode: Option<&Worker>,
        tokens: &RequestTokens,
    ) -> Result<Arc<[u32]>, Reason> {
        self.body_checks(path, body)?;
        if !is_sglang(prefill) || !decode.is_none_or(is_sglang) {
            return Err("engine");
        }
        // The token prefix cache turned itself off after a background check
        // caught a wrong hit; hits served before that may be wrong. Routing
        // can live with that, the engine's input cannot.
        if self.hasher.token_cache_tripped() {
            return Err("token_cache_mismatch");
        }
        match self.parity.verdict(&prefill.worker_id) {
            Some(Parity::Confirmed) => {}
            Some(Parity::Diverged) => return Err("diverged"),
            Some(Parity::Unknown) | None => return Err("unverified"),
        }
        // Every leg must consume the ids (chat `input_ids` exists from SGLang
        // 0.5.13): an older decode would render the prompt itself and size its
        // KV from its own ids, not the prefill's. Known per worker from the
        // `version` its server info reports (`render_probe`).
        let capable = |w: &Worker| self.parity.accepts_input_ids(&w.worker_id) == Some(true);
        if !capable(prefill) {
            return Err("engine_capability");
        }
        if !decode.is_none_or(capable) {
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

    /// Every check that needs neither a worker nor the ids. Cheap, so
    /// `pretokenize` runs it first when only forwarding wants ids.
    pub(crate) fn body_checks(&self, path: &str, body: &Value) -> Result<(), Reason> {
        if self.mode == Mode::Off {
            return Err("off");
        }
        if !self.is_enabled() {
            return Err("no_tokenizer");
        }
        if path != CHAT_PATH {
            return Err("endpoint");
        }
        eligible(body)?;
        if self.hasher.uses_native_encoder() {
            return Err("native_encoder");
        }
        if self.hasher.engine_may_render_in_python() {
            return Err("python_template");
        }
        Ok(())
    }
}

pub(crate) fn is_sglang(w: &Worker) -> bool {
    w.engine.eq_ignore_ascii_case("sglang")
}

/// Body-shape checks: only shapes whose engine render the router reproduces
/// exactly and the render probe exercises. Everything SGLang (0.5.22, 0.5.23)
/// rewrites between the HTTP body and the chat template, the router does not
/// model, so such a body keeps its own render (golden data:
/// tests/fixtures/sglang_chat_semantics).
pub fn eligible(body: &Value) -> Result<(), Reason> {
    let Some(obj) = body.as_object() else {
        return Err("not_object");
    };
    // The shared renderer prefers a token `prompt` over `messages`; the chat
    // engine ignores `prompt`. Such a body could get ids from the wrong field.
    if obj.get("prompt").is_some_and(|v| !v.is_null()) {
        return Err("foreign_prompt_field");
    }
    if obj.get("input_ids").is_some_and(|v| !v.is_null()) {
        return Err("client_ids");
    }
    // Request validators turn these into template kwargs
    // (`normalize_reasoning_inputs`: thinking / enable_thinking), and the
    // serving layer moves `chat_template_kwargs.reasoning_effort` onto the
    // request field before merging server defaults.
    let ctk_effort = obj
        .get("chat_template_kwargs")
        .and_then(Value::as_object)
        .is_some_and(|k| k.contains_key("reasoning_effort"));
    if obj.get("reasoning_effort").is_some_and(|v| !v.is_null()) || ctk_effort {
        return Err("reasoning_effort");
    }
    if ["reasoning", "thinking"]
        .iter()
        .any(|k| obj.get(*k).is_some_and(|v| !v.is_null()))
    {
        return Err("reasoning_config");
    }
    // Pydantic coerces `"true"`, `1`, ... to a bool; only a literal `false`
    // is the default.
    if obj
        .get("continue_final_message")
        .is_some_and(|v| *v != Value::Bool(false))
    {
        return Err("continue_final_message");
    }
    let messages = match obj.get("messages").and_then(Value::as_array) {
        Some(m) if !m.is_empty() => m,
        _ => return Err("no_messages"),
    };
    // `_handle_last_assistant_message`: a trailing assistant turn becomes a
    // user turn (or, continued, an unterminated prefix).
    if messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("assistant")
    {
        return Err("trailing_assistant");
    }
    for (i, m) in messages.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str);
        // SGLang lower-cases `role` during request validation and renders the
        // canonical role; the router renders what the client sent (`"System"`
        // would drop out of the template). Other spellings stay with the
        // engine to normalise or reject.
        if !role.is_some_and(|r| CANONICAL_ROLES.contains(&r)) {
            return Err("role_not_canonical");
        }
        // SGLang's template path rejects assistant history whose
        // `function.arguments` is not a JSON object (serving_chat
        // `parse_tool_call_arguments`); `input_ids` skips that path.
        if role == Some("assistant") {
            if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                if !calls.iter().all(tool_call_arguments_are_object) {
                    return Err("tool_args_not_object");
                }
                if !calls.iter().all(tool_call_fields_are_modelled) {
                    return Err("message_field");
                }
                if tool_results_reordered(calls, &messages[i + 1..]) {
                    return Err("tool_result_order");
                }
            }
        }
        message_fields(m, role == Some("user"))?;
        match m.get("content") {
            None | Some(Value::Null) | Some(Value::String(_)) => {}
            Some(Value::Array(parts)) => {
                let text = |p: &Value| {
                    p.get("type").and_then(Value::as_str) == Some("text") || p.is_string()
                };
                if !parts.iter().all(text) {
                    return Err("multimodal");
                }
                // The renderer models text-part lists for tool messages only.
                if role != Some("tool") {
                    return Err("content_parts");
                }
            }
            Some(_) => return Err("content_shape"),
        }
    }
    // A forced tool_choice reaches some templates on a path the probe does
    // not cover.
    match obj.get("tool_choice") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) if s == "auto" => Ok(()),
        Some(_) => Err("tool_choice"),
    }
}

/// The chat roles SGLang accepts, in the lower-case form its request model
/// normalises to (`_GenericMessageRole` plus the user message): 0.5.22
/// protocol.py:724-726; 0.5.23 adds `root`.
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

/// The engine templates `message.model_dump()` with `None` values dropped
/// (`process_content_for_template_format`): a key its message model does not
/// declare disappears, and so does an explicit `null`. The router renders the
/// message as sent, so either would differ. `tools` on a message also feeds
/// `_effective_tools` and the `tool_choice` default.
fn message_fields(m: &Value, user: bool) -> Result<(), Reason> {
    let Some(fields) = m.as_object() else {
        return Err("content_shape");
    };
    for (k, v) in fields {
        let k = k.as_str();
        if k == "tools" {
            return Err("message_tools");
        }
        let declared = if user {
            USER_MESSAGE_FIELDS.contains(&k)
        } else {
            GENERIC_MESSAGE_FIELDS.contains(&k)
        };
        if !declared || (v.is_null() && k != "content") {
            return Err("message_field");
        }
    }
    Ok(())
}

/// `ChatCompletionMessageUserParam` (0.5.22 and 0.5.23).
const USER_MESSAGE_FIELDS: [&str; 2] = ["role", "content"];

/// `ChatCompletionMessageGenericParam`'s fields the router renders as sent;
/// `tools` is checked apart and 0.5.23's `prefix` is not modelled.
const GENERIC_MESSAGE_FIELDS: [&str; 7] = [
    "role",
    "content",
    "tool_call_id",
    "name",
    "phase",
    "reasoning_content",
    "tool_calls",
];

/// `ToolCall` / `FunctionResponse` declare these; anything else is dropped by
/// the engine's model. Absent ones it materialises as null, which the render
/// probe's tool-call body exercises.
fn tool_call_fields_are_modelled(call: &Value) -> bool {
    let Some(call) = call.as_object() else {
        return false;
    };
    let function_ok = match call.get("function") {
        Some(Value::Object(f)) => f.keys().all(|k| k == "name" || k == "arguments"),
        _ => false,
    };
    function_ok
        && call
            .keys()
            .all(|k| ["id", "index", "type", "function"].contains(&k.as_str()))
}

/// `_canonicalize_tool_message_order` (0.5.23, MiniMax-M3 templates; any
/// template once a result carries media) sorts the tool results that follow
/// an assistant turn into `tool_calls` order when their ids are a permutation
/// of the call ids. Results already in order are left as they are.
fn tool_results_reordered(calls: &[Value], rest: &[Value]) -> bool {
    let call_ids: Vec<Option<&str>> = calls
        .iter()
        .map(|c| c.get("id").and_then(Value::as_str))
        .collect();
    let result_ids: Vec<Option<&str>> = rest
        .iter()
        .take_while(|m| {
            matches!(
                m.get("role").and_then(Value::as_str),
                Some("tool") | Some("function")
            )
        })
        .map(|m| m.get("tool_call_id").and_then(Value::as_str))
        .collect();
    let distinct = |ids: &[Option<&str>]| {
        ids.iter().all(Option::is_some)
            && ids.iter().collect::<std::collections::HashSet<_>>().len() == ids.len()
    };
    if result_ids.len() < 2 || !distinct(&call_ids) || !distinct(&result_ids) {
        return false;
    }
    let positions: Option<Vec<usize>> = result_ids
        .iter()
        .map(|r| call_ids.iter().position(|c| c == r))
        .collect();
    positions.is_some_and(|p| p.windows(2).any(|w| w[0] > w[1]))
}

/// Arguments the engine's template path accepts: absent, an object, or a
/// string that parses as a JSON object (non-strings are not parsed there).
fn tool_call_arguments_are_object(call: &Value) -> bool {
    let Some(function) = call.get("function").and_then(Value::as_object) else {
        return true;
    };
    match function.get("arguments") {
        Some(Value::String(s)) => matches!(serde_json::from_str::<Value>(s), Ok(Value::Object(_))),
        _ => true,
    }
}

/// Upper bound on the bytes `ids` add to a body, for the transport size check.
pub fn ids_json_len(ids: &[u32]) -> usize {
    let digits: usize = ids
        .iter()
        .map(|&id| id.checked_ilog10().unwrap_or(0) as usize + 1)
        .sum();
    digits + ids.len() + 16
}

/// Put `ids` into a parsed body (PD legs).
pub fn apply_to_map(body: &mut Map<String, Value>, ids: &[u32]) {
    let ids = ids.iter().map(|&id| Value::from(id)).collect();
    body.insert("input_ids".into(), Value::Array(ids));
}

/// Put `ids` into an encoded body (mixed dispatch); `None` if the bytes are
/// not a JSON object.
///
/// Splices a trailing `"input_ids"` member rather than re-encoding: the
/// client's bytes go out as sent, and a long conversation is not parsed again.
/// A client's `"input_ids": null` (which `eligible` lets through) is replaced
/// through a parse instead of being followed by a second key.
pub fn apply_to_bytes(raw: &Bytes, ids: &[u32]) -> Option<Bytes> {
    if raw.windows(11).any(|w| w == b"\"input_ids\"") {
        let Ok(Value::Object(mut map)) = serde_json::from_slice::<Value>(raw) else {
            return None;
        };
        apply_to_map(&mut map, ids);
        return serde_json::to_vec(&map).ok().map(Bytes::from);
    }
    let end = raw.iter().rposition(|b| !b.is_ascii_whitespace())?;
    let start = raw.iter().position(|b| !b.is_ascii_whitespace())?;
    if raw[end] != b'}' || raw[start] != b'{' || start >= end {
        return None;
    }
    let empty = raw[start + 1..end].iter().all(u8::is_ascii_whitespace);
    let mut out = Vec::with_capacity(raw.len() + ids_json_len(ids));
    out.extend_from_slice(&raw[..end]);
    if !empty {
        out.push(b',');
    }
    out.extend_from_slice(b"\"input_ids\":[");
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write!(out, "{id}").expect("writing to a Vec");
    }
    out.extend_from_slice(b"]}");
    Some(Bytes::from(out))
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
        let out = apply_to_bytes(&raw, &[1, 0, 4294967295]).unwrap();
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"input_ids":[1,0,4294967295]}"#
        );
        // Trailing whitespace and an empty object are handled; non-objects refused.
        let ws = apply_to_bytes(&Bytes::from_static(b" {} \n"), &[7]).unwrap();
        assert_eq!(&ws[..], b" {\"input_ids\":[7]}");
        assert!(apply_to_bytes(&Bytes::from_static(b"[1]"), &[7]).is_none());
    }

    /// `"input_ids": null` passes `eligible`; it must be replaced, not
    /// followed by a second `input_ids` key.
    #[test]
    fn a_null_input_ids_is_replaced_not_duplicated() {
        let raw = Bytes::from_static(br#"{"model":"m","input_ids":null,"messages":[]}"#);
        let out = apply_to_bytes(&raw, &[3, 4]).unwrap();
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"model":"m","input_ids":[3,4],"messages":[]}"#
        );
    }

    /// What SGLang itself does with each role spelling, each assistant
    /// `function.arguments` string and each request shape, per version:
    /// produced by running SGLang's own code
    /// (tests/fixtures/sglang_chat_semantics/gen.py).
    const SGLANG_CHAT_SEMANTICS: &str =
        include_str!("../../tests/fixtures/sglang_chat_semantics/expected.json");

    /// Ids may be forwarded only for messages the engine renders exactly as
    /// sent: a role it keeps as is, and tool-call arguments its template path
    /// accepts. A role it re-spells (`System` -> `system`) or arguments it
    /// rejects (`"[]"`) must leave the body to the engine.
    #[test]
    fn role_and_tool_arguments_follow_sglang() {
        let golden: Value = serde_json::from_str(SGLANG_CHAT_SEMANTICS).unwrap();
        for (version, sem) in versions(&golden) {
            for (role, engine) in sem["roles"].as_object().unwrap() {
                let ours = eligible(&json!({"messages": [
                    {"role": role, "content": "hi"},
                    {"role": "user", "content": "go"}]}));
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
                    {"role": "tool", "tool_call_id": "c1", "content": "18C"},
                    {"role": "user", "content": "and?"}]});
                let want = if engine == "ok" {
                    Ok(())
                } else {
                    Err("tool_args_not_object")
                };
                assert_eq!(eligible(&body), want, "{version}: {args}");
            }
        }
    }

    fn versions(golden: &Value) -> impl Iterator<Item = (&String, &Value)> {
        golden
            .as_object()
            .unwrap()
            .iter()
            .filter(|(k, _)| *k != "shapes")
    }

    /// What the router hands its template for `body`: the messages as sent
    /// (null content as ""), `reasoning_effort` and the client's kwargs spread,
    /// and never a continued assistant prefix.
    fn router_view(body: &Value) -> Value {
        let mut messages = body["messages"].clone();
        for m in messages.as_array_mut().unwrap() {
            if m["content"].is_null() {
                m["content"] = json!("");
            }
        }
        let mut kwargs = Map::new();
        if let Some(e) = body.get("reasoning_effort").filter(|e| !e.is_null()) {
            kwargs.insert("reasoning_effort".into(), e.clone());
        }
        if let Some(ctk) = body.get("chat_template_kwargs").and_then(Value::as_object) {
            kwargs.extend(ctk.clone());
        }
        json!({"messages": messages, "template_kwargs": kwargs, "assistant_prefix": null})
    }

    /// SGLang's view, less the `index: null` its `ToolCall` model adds to a
    /// call the client sent without one -- the render probe's tool-call body
    /// covers that difference.
    fn engine_view(engine: &Value) -> Value {
        let mut v = engine.clone();
        for m in v["messages"].as_array_mut().unwrap() {
            if let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for c in calls {
                    if c["index"].is_null() {
                        c.as_object_mut().unwrap().remove("index");
                    }
                }
            }
        }
        v
    }

    /// Every body `eligible` lets through reaches SGLang's chat template
    /// exactly as the router renders it; every shape SGLang rewrites first
    /// falls back. Across 0.5.22, 0.5.23 and 703e763d.
    #[test]
    fn eligible_bodies_reach_the_template_unchanged() {
        let golden: Value = serde_json::from_str(SGLANG_CHAT_SEMANTICS).unwrap();
        let shapes = golden["shapes"].as_object().unwrap();
        let mut forwarded = 0;
        for (version, sem) in versions(&golden) {
            for (name, engine) in sem["normalization"].as_object().unwrap() {
                let body = &shapes[name];
                if engine == "rejected" || eligible(body).is_err() {
                    continue;
                }
                forwarded += 1;
                assert_eq!(
                    engine_view(engine),
                    router_view(body),
                    "{version}/{name}: forwarded, but SGLang templates something else"
                );
            }
        }
        assert!(
            forwarded >= 3 * 6,
            "too few shapes are forwarded: {forwarded}"
        );
        for (name, reason) in [
            ("effort_none", "reasoning_effort"),
            ("effort_low", "reasoning_effort"),
            ("kwargs_effort", "reasoning_effort"),
            ("kwargs_null_effort", "reasoning_effort"),
            ("reasoning_object", "reasoning_config"),
            ("thinking_object", "reasoning_config"),
            ("assistant_tail", "trailing_assistant"),
            ("assistant_tail_no_continue", "trailing_assistant"),
            ("assistant_tail_continue_str", "continue_final_message"),
            ("continue_user_tail", "continue_final_message"),
            ("tool_call_tail", "trailing_assistant"),
            ("user_name", "message_field"),
            ("null_field", "message_field"),
            ("unknown_field", "message_field"),
            ("prefix_field", "message_field"),
        ] {
            assert_eq!(eligible(&shapes[name]), Err(reason), "{name}");
        }
        for name in [
            "plain",
            "kwargs_thinking",
            "no_continue_user_tail",
            "tool_history",
            "system_name",
            "reasoning_history",
        ] {
            assert_eq!(eligible(&shapes[name]), Ok(()), "{name}");
        }
    }

    #[test]
    fn tool_results_out_of_call_order_fall_back() {
        let call = |id: &str| {
            json!({"id": id, "type": "function",
            "function": {"name": "f", "arguments": "{}"}})
        };
        let body = |order: [&str; 2]| {
            json!({"messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
                {"role": "tool", "tool_call_id": order[0], "content": "1"},
                {"role": "tool", "tool_call_id": order[1], "content": "2"},
                {"role": "user", "content": "next"}]})
        };
        assert_eq!(eligible(&body(["a", "b"])), Ok(()));
        assert_eq!(eligible(&body(["b", "a"])), Err("tool_result_order"));
    }

    /// The transport size check counts at least what the ids add.
    #[test]
    fn ids_json_len_bounds_the_growth() {
        for ids in [
            vec![],
            vec![0],
            vec![7, 42, 4294967295],
            (0..1000).collect(),
        ] {
            let raw = Bytes::from_static(br#"{"messages":[]}"#);
            let grown = apply_to_bytes(&raw, &ids).unwrap().len() - raw.len();
            assert!(ids_json_len(&ids) >= grown);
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
        assert_eq!(eligible(&chat(json!({}))), Ok(()));
        for (extra, reason) in [
            (
                json!({"continue_final_message": true}),
                "continue_final_message",
            ),
            (json!({"input_ids": [1]}), "client_ids"),
            (json!({"prompt": [42]}), "foreign_prompt_field"),
            (json!({"tool_choice": "required"}), "tool_choice"),
        ] {
            assert_eq!(eligible(&chat(extra)), Err(reason));
        }
        // An explicit null is not a field the engine reads.
        assert_eq!(
            eligible(&chat(json!({"prompt": null, "tool_choice": "auto"}))),
            Ok(())
        );
        let image = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":"what"},{"type":"image_url","image_url":{"url":"x"}}]}]});
        assert_eq!(eligible(&image), Err("multimodal"));
        let parts = json!({"messages":[{"role":"user","content":[{"type":"text","text":"a"}]}]});
        assert_eq!(eligible(&parts), Err("content_parts"));
        let tool_parts =
            json!({"messages":[{"role":"tool","content":[{"type":"text","text":"a"}]}]});
        assert_eq!(eligible(&tool_parts), Ok(()));
    }
}
