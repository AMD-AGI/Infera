///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////
//! DeepSeek-V4.1 chat encoding, as SGLang (>= 0.5.23, checked at 6be0d75ae0)
//! renders it through `deepseek-recipe` 0.2.0 (`DeepseekV41Encoding`, MIT,
//! Copyright (c) 2026 DeepSeek): `entrypoints/openai/serving_deepseek_recipe.py`,
//! `parser/deepseek_recipe_renderer.py`, and the request handling in
//! `protocol.py` / `serving_chat.py` around them.
//!
//! The output is a [`Prompt`]: text plus the ranges recipe encodes as special
//! tokens (`PromptTokenizer::encode_ids` encodes the rest without the added
//! vocabulary). Anything not modelled exactly returns `None` and is routed on
//! load. Golden data: `tests/fixtures/dsv41_recipe`.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use serde_json::{Map, Value};

use crate::encoding_dsv4::{
    to_json, truthy, ASSISTANT_SP_TOKEN as ASSISTANT, BOS_TOKEN as BOS, DSML_TOKEN as DSML,
    EOS_TOKEN as EOS, LATEST_REMINDER_SP_TOKEN as LATEST_REMINDER, THINKING_END_TOKEN as THINK_END,
    THINKING_START_TOKEN as THINK_START, USER_SP_TOKEN as USER,
};

const SYSTEM: &str = "<｜System｜>";
/// recipe `ASSISTANT_SPECIAL_TOKENS`: the only spellings assistant text keeps
/// as special tokens.
const GROUNDING: [&str; 8] = [
    "<｜ref｜>",
    "<｜/ref｜>",
    "<｜box｜>",
    "<｜/box｜>",
    "<｜point｜>",
    "<｜/point｜>",
    "<｜polygon｜>",
    "<｜/polygon｜>",
];
const SCHEMA_TYPES: [&str; 7] = [
    "null", "boolean", "object", "array", "number", "string", "integer",
];

/// recipe's tool prompt; `§D§`, `§S§`, `§E§` are DSML, `<think>`, `</think>`.
const TOOLS_PROMPT: &str = "## Tools\n\nYou have access to a set of tools to help answer the \
user's question. You can invoke tools by writing a \"<§D§ calls>\" block like the following:\n\n\
<§D§ calls>\n<§D§ invoke name=\"$TOOL_NAME\">\n<§D§ parameter name=\"$PARAMETER_NAME\" \
string=\"true|false\">$PARAMETER_VALUE</§D§ parameter>\n...\n</§D§ invoke>\n\
<§D§ invoke name=\"$TOOL_NAME2\">\n...\n</§D§ invoke>\n</§D§ calls>\n\nString parameters \
should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, \
arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode \
is enabled (triggered by §S§), you MUST output your complete reasoning inside §S§...§E§ BEFORE \
any tool calls or final response.\n\nOtherwise, output directly after §E§ with tool calls or \
final response.\n\n### Available Tool Schemas\n\n";
const TOOLS_PROMPT_END: &str = "\n\nYou MUST strictly follow the above defined tool name and \
parameter schemas to invoke tool calls.\n";

/// The effort line's tier score, which an integer budget replaces
/// (`deepseek_recipe_renderer.BUDGET_TIER_VALUE` / `BUDGET_LINE`).
pub const BUDGET_TIER_VALUE: u32 = 75;

pub fn budget_line(score: u32) -> String {
    format!("Reasoning Effort: {score}")
}

/// A reasoning effort as the recipe path resolves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    /// A recipe tier, by the score its effort line carries.
    Tier(u32),
    /// An integer budget in [1, 100], spliced into the `high` tier's line.
    Budget(u32),
}

impl Effort {
    /// `_numeric_effort` then `parse_effort_budget` or recipe's tier names.
    /// `Ok(None)` is unset (null or `"none"`): the server default applies.
    pub fn parse(v: &Value) -> Result<Option<Effort>, String> {
        let budget = |f: f64, int: bool| match (int, f) {
            (true, f) if (1.0..=100.0).contains(&f) => Ok(Some(Effort::Budget(f as u32))),
            (false, f) if (0.0..=0.99).contains(&f) => Ok(Some(Effort::Budget(
                ((f * 100.0).round_ties_even() as u32).max(1),
            ))),
            _ => Err(format!(
                "reasoning_effort {v} is outside [1, 100] and [0, 0.99]"
            )),
        };
        match v {
            Value::Null => Ok(None),
            Value::Number(n) => budget(n.as_f64().unwrap_or(f64::NAN), !n.is_f64()),
            Value::String(s) => {
                // `re.fullmatch(r"\d+(\.\d+)?", effort.strip())`, ASCII only.
                let t = s.trim_matches(|c: char| c.is_ascii_whitespace());
                let digits = |d: &str| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit());
                let (int, frac) = t.split_once('.').unwrap_or((t, "0"));
                if digits(int) && digits(frac) {
                    return budget(t.parse().map_err(|e| format!("{e}"))?, !t.contains('.'));
                }
                match s.as_str() {
                    "none" => Ok(None),
                    "minimal" | "low" => Ok(Some(Effort::Tier(50))),
                    "medium" | "high" | "xhigh" => Ok(Some(Effort::Tier(75))),
                    "ultra" | "max" => Ok(Some(Effort::Tier(100))),
                    _ => Err(format!("unknown reasoning_effort {s:?}")),
                }
            }
            _ => Err(format!("reasoning_effort must be a string or number: {v}")),
        }
    }
}

/// The engine settings a render depends on and no request carries:
/// `SGLANG_DEFAULT_THINKING` and `SGLANG_DSV41_REASONING_EFFORT`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dsv41Defaults {
    pub thinking: bool,
    pub effort: Option<Effort>,
}

/// A rendered prompt: its text and the byte ranges that are special tokens.
#[derive(Clone, Debug, Default)]
pub struct Prompt {
    text: String,
    special: Vec<Range<usize>>,
}

impl Prompt {
    fn plain(&mut self, s: &str) {
        self.text.push_str(s);
    }

    fn special(&mut self, s: &str) {
        let start = self.text.len();
        self.text.push_str(s);
        self.special.push(start..self.text.len());
    }

    /// A static template with `§D§` / `§S§` / `§E§` special tokens.
    fn template(&mut self, t: &str) {
        for (i, piece) in t.split('§').enumerate() {
            match (i % 2, piece) {
                (0, _) => self.plain(piece),
                (_, "S") => self.special(THINK_START),
                (_, "E") => self.special(THINK_END),
                _ => self.special(DSML),
            }
        }
    }

    /// Assistant text: grounding tokens are special, anything else is text.
    /// One pass: every grounding token starts with '<' and none prefixes another.
    fn assistant_text(&mut self, s: &str) {
        let (mut from, mut at) = (0, 0);
        while let Some(off) = s[at..].find('<') {
            let start = at + off;
            match GROUNDING.iter().find(|t| s[start..].starts_with(*t)) {
                Some(t) => {
                    self.plain(&s[from..start]);
                    self.special(t);
                    (from, at) = (start + t.len(), start + t.len());
                }
                None => at = start + 1,
            }
        }
        self.plain(&s[from..]);
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    /// Alternating plain (`false`, possibly empty) and special pieces.
    pub fn segments(&self) -> Vec<(&str, bool)> {
        let mut out = Vec::with_capacity(self.special.len() * 2 + 1);
        let mut cursor = 0;
        for r in &self.special {
            out.push((&self.text[cursor..r.start], false));
            out.push((&self.text[r.clone()], true));
            cursor = r.end;
        }
        out.push((&self.text[cursor..], false));
        out
    }
}

pub struct Rendered {
    pub prompt: Prompt,
    /// An integer budget the engine splices into the effort line's ids.
    pub budget: Option<u32>,
}

/// `json.dumps` style; `None` for a float whose Python repr serde_json might
/// not reproduce (exponent form, or four or more leading fraction zeros).
fn stringify(v: &Value) -> Option<String> {
    fn plain_floats(v: &Value) -> bool {
        match v {
            Value::Number(n) if n.is_f64() => {
                let s = n.to_string();
                !s.contains('e') && !s.trim_start_matches('-').starts_with("0.0000")
            }
            Value::Array(a) => a.iter().all(plain_floats),
            Value::Object(o) => o.values().all(plain_floats),
            _ => true,
        }
    }
    plain_floats(v).then(|| to_json(v))?
}

/// Every `type` under `v` is a standard JSON Schema type, listed once, so
/// sglang's `normalize_json_schema_types` (`function_call/utils.py`, applied by
/// `serving_chat._validate_request`) leaves the schema as the client sent it.
fn standard_types(v: &Value) -> bool {
    let standard = |t: &Value| t.as_str().is_some_and(|s| SCHEMA_TYPES.contains(&s));
    match v {
        Value::Array(a) => a.iter().all(standard_types),
        Value::Object(o) => o.iter().all(|(k, v)| {
            let ok = k != "type"
                || match v {
                    Value::String(_) => standard(v),
                    Value::Array(a) => {
                        !a.is_empty()
                            && a.iter()
                                .enumerate()
                                .all(|(i, t)| standard(t) && !a[..i].contains(t))
                    }
                    Value::Object(_) => true,
                    _ => false,
                };
            ok && standard_types(v)
        }),
        _ => true,
    }
}

struct ToolCall {
    name: String,
    arguments: String,
}

enum Msg {
    System(String),
    User(String),
    Reminder(String),
    Tool(String),
    Assistant {
        content: String,
        reasoning: Option<String>,
        calls: Vec<ToolCall>,
    },
}

/// A string, or text parts joined with a blank line; null is "".
fn text_content(v: Option<&Value>) -> Option<String> {
    match v.unwrap_or(&Value::Null) {
        Value::Null => Some(String::new()),
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => {
            let mut texts = Vec::with_capacity(parts.len());
            for p in parts {
                if p.get("type").and_then(Value::as_str) != Some("text") {
                    return None;
                }
                texts.push(p.get("text")?.as_str()?);
            }
            Some(texts.join("\n\n"))
        }
        _ => None,
    }
}

/// The messages as recipe's `transform_messages` and `normalize_messages`
/// leave them, after `_null_content_as_empty` and `_trailing_assistant_turn`.
fn convert_messages(raw: &[Value]) -> Option<Vec<Msg>> {
    let mut out: Vec<Msg> = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let m = &raw[i];
        i += 1;
        let content = m.get("content");
        let mut role = m.get("role")?.as_str()?;
        // sglang 1.0 refuses an unnamed assistant call, even in a trailing turn.
        let unnamed = |c: &Value| {
            c.pointer("/function/name")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
        };
        if role == "assistant"
            && m.get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|c| c.iter().any(unnamed))
        {
            return None;
        }
        // A trailing assistant text turn is re-sent as a user turn.
        if i == raw.len() && role == "assistant" {
            if !matches!(content, None | Some(Value::Null | Value::String(_))) {
                return None;
            }
            role = "user";
        }
        let msg = match role {
            "system" | "developer" => {
                if m.get("tools").is_some_and(|t| !t.is_null()) {
                    return None;
                }
                // recipe `strip_billing_header`.
                let mut text = text_content(content)?;
                if text.starts_with("x-anthropic-billing-header") {
                    text = match ["\n", "You are"].iter().filter_map(|p| text.find(p)).min() {
                        Some(at) => text[at..].trim_start().to_string(),
                        None => String::new(),
                    };
                }
                if text.is_empty() {
                    continue;
                }
                Msg::System(text)
            }
            "user" => Msg::User(text_content(content)?),
            "latest_reminder" => match content {
                None | Some(Value::Null) => Msg::Reminder(String::new()),
                Some(c) => Msg::Reminder(c.as_str()?.to_string()),
            },
            "assistant" => {
                if truthy(m.get("prefix")) {
                    return None;
                }
                let reasoning = match m.get("reasoning_content") {
                    None | Some(Value::Null) => None,
                    Some(r) => Some(r.as_str()?.to_string()),
                };
                let mut calls = Vec::new();
                let mut slots = HashMap::new();
                if let Some(tcs) = m.get("tool_calls").filter(|v| !v.is_null()) {
                    for (k, tc) in tcs.as_array().filter(|a| !a.is_empty())?.iter().enumerate() {
                        let f = tc.get("function")?;
                        if tc.get("type")?.as_str()? != "function"
                            || slots.insert(tc.get("id")?.as_str()?, k).is_some()
                        {
                            return None;
                        }
                        calls.push(ToolCall {
                            name: f.get("name")?.as_str()?.to_string(),
                            arguments: f.get("arguments")?.as_str()?.to_string(),
                        });
                    }
                }
                // One tool message per call follows, in any order; recipe's
                // `sort_tool_results_by_call_order` puts them in call order.
                let mut results: Vec<Option<String>> = vec![None; calls.len()];
                for _ in 0..calls.len() {
                    let t = raw.get(i)?;
                    i += 1;
                    if t.get("role")?.as_str()? != "tool" {
                        return None;
                    }
                    let slot = &mut results[*slots.get(t.get("tool_call_id")?.as_str()?)?];
                    if slot.replace(text_content(t.get("content"))?).is_some() {
                        return None;
                    }
                }
                out.push(Msg::Assistant {
                    content: text_content(content)?,
                    reasoning,
                    calls,
                });
                out.extend(results.into_iter().flatten().map(Msg::Tool));
                continue;
            }
            _ => return None,
        };
        // recipe `normalize_messages`: consecutive user turns join with a blank
        // line; a reminder right after a reminder is dropped.
        match (out.last_mut(), msg) {
            (Some(Msg::User(prev)), Msg::User(next)) => {
                prev.push_str("\n\n");
                prev.push_str(&next);
            }
            (Some(Msg::Reminder(_)), Msg::Reminder(_)) => {}
            (_, msg) => out.push(msg),
        }
    }
    (!out.is_empty()).then_some(out)
}

struct ToolDef<'a> {
    name: &'a str,
    description: &'a str,
    parameters: Value,
}

/// The tools the engine renders: none for `tool_choice` `"none"`, only the
/// named one for a named choice (`serving_chat`). Declined: a `strict` tool
/// (recipe rewrites its schema; pydantic reads `"true"`, `1` as true), a
/// schema sglang would normalize, and what the engine refuses (a name outside
/// recipe's `validate_tool_name`, a choice no tool satisfies).
fn convert_tools(body: &Value) -> Option<Vec<ToolDef<'_>>> {
    let tools = match body.get("tools") {
        None | Some(Value::Null) => &[][..],
        Some(v) => v.as_array()?,
    };
    let choice = body.get("tool_choice").unwrap_or(&Value::Null);
    let named = match choice {
        Value::Object(_) => Some(choice.get("function")?.get("name")?.as_str()?),
        Value::Null => None,
        Value::String(s) if ["auto", "required", "none"].contains(&s.as_str()) => None,
        _ => return None,
    };
    let mut names = HashSet::new();
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let f = t.get("function")?;
        let name = f.get("name")?.as_str()?;
        let parameters = f.get("parameters").filter(|p| !p.is_null());
        if t.get("type").and_then(Value::as_str).unwrap_or("function") != "function"
            || !(1..=128).contains(&name.len())
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
            || !matches!(
                f.get("strict"),
                None | Some(Value::Null | Value::Bool(false))
            )
            || !parameters.is_none_or(standard_types)
        {
            return None;
        }
        if choice == "none" || named.is_some_and(|n| n != name) {
            continue;
        }
        if !names.insert(name)
            || parameters.is_some_and(|p| p.get("type").and_then(Value::as_str) != Some("object"))
        {
            return None;
        }
        out.push(ToolDef {
            name,
            description: match f.get("description") {
                None | Some(Value::Null) => "",
                Some(d) => d.as_str()?,
            },
            parameters: parameters
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new())),
        });
    }
    let unsatisfied = out.is_empty() && (named.is_some() || choice == "required");
    (!unsatisfied).then_some(out)
}

fn tool_calls(p: &mut Prompt, calls: &[ToolCall]) -> Option<()> {
    p.template("\n\n<§D§ calls>\n");
    for (i, call) in calls.iter().enumerate() {
        p.plain(if i > 0 { "\n<" } else { "<" });
        p.special(DSML);
        p.plain(&format!(" invoke name=\"{}\">\n", call.name));
        // recipe `parse_tool_call_arguments`: anything but a JSON object is one
        // `arguments` string parameter holding the original text.
        let args: Map<String, Value> = serde_json::from_str(&call.arguments).unwrap_or_else(|_| {
            Map::from_iter([("arguments".into(), Value::String(call.arguments.clone()))])
        });
        for (j, (key, value)) in args.iter().enumerate() {
            let (is_str, value) = match value.as_str() {
                Some(s) => ("true", s.to_string()),
                None => ("false", stringify(value)?),
            };
            p.plain(if j > 0 { "\n<" } else { "<" });
            p.special(DSML);
            p.plain(&format!(
                " parameter name=\"{key}\" string=\"{is_str}\">{value}</"
            ));
            p.template("§D§ parameter>");
        }
        p.template("\n</§D§ invoke>");
    }
    p.template("\n</§D§ calls>");
    Some(())
}

/// recipe `DeepseekV41Encoding::render_conversation`.
fn render(mut messages: Vec<Msg>, tools: &[ToolDef], thinking: bool, score: u32) -> Option<Prompt> {
    // The tool prompt joins the first system turn, inserted empty if none.
    if !tools.is_empty() && !matches!(messages.first(), Some(Msg::System(_))) {
        messages.insert(0, Msg::System(String::new()));
    }
    let mut p = Prompt::default();
    p.special(BOS);
    for (index, m) in messages.iter().enumerate() {
        if index == 0 && (thinking || matches!(m, Msg::System(_))) {
            p.special(SYSTEM);
        }
        if index == 0 && thinking {
            p.plain(&format!(
                "{} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                budget_line(score)
            ));
        }
        let user_or_separator = |p: &mut Prompt| {
            if index > 0 && matches!(messages[index - 1], Msg::User(_) | Msg::Tool(_)) {
                p.plain("\n\n");
            } else {
                p.special(USER);
            }
        };
        match m {
            Msg::System(content) => {
                if index > 0 {
                    p.special(SYSTEM);
                }
                p.plain(content);
                if index == 0 && !tools.is_empty() {
                    p.plain("\n\n");
                    p.template(TOOLS_PROMPT);
                    let mut schemas = Vec::with_capacity(tools.len());
                    for t in tools {
                        let mut def = Map::new();
                        def.insert("name".into(), t.name.into());
                        def.insert("description".into(), t.description.into());
                        def.insert("parameters".into(), t.parameters.clone());
                        schemas.push(stringify(&Value::Object(def))?);
                    }
                    p.plain(&schemas.join("\n"));
                    p.plain(TOOLS_PROMPT_END);
                }
            }
            Msg::User(content) => {
                user_or_separator(&mut p);
                p.plain(content);
            }
            Msg::Tool(content) => {
                user_or_separator(&mut p);
                p.plain(&format!("<tool_result>{content}</tool_result>"));
            }
            Msg::Reminder(content) => {
                p.special(LATEST_REMINDER);
                p.plain(content);
            }
            Msg::Assistant {
                content,
                reasoning,
                calls,
            } => {
                p.special(ASSISTANT);
                // Earlier reasoning is rendered only with the tool prompt, in
                // thinking mode (recipe `normalize_reasoning_content`).
                if thinking && index > 0 && !tools.is_empty() {
                    p.special(THINK_START);
                    p.assistant_text(reasoning.as_deref().unwrap_or(""));
                }
                p.special(THINK_END);
                p.assistant_text(content);
                if !calls.is_empty() {
                    tool_calls(&mut p, calls)?;
                }
                p.special(EOS);
            }
        }
    }
    p.special(ASSISTANT);
    p.special(if thinking { THINK_START } else { THINK_END });
    Some(p)
}

/// SGLang's request model for the top-level `reasoning_effort`
/// (`ChatCompletionRequest.normalize_reasoning_inputs` and the field type,
/// `protocol.py`): a tier or a float in [0, 0.99], which sets
/// `chat_template_kwargs.thinking` (to `effort != "none"`) unless the client
/// did. Then `serving_chat._convert_to_internal_request` pops
/// `chat_template_kwargs.reasoning_effort` and, unless null, assigns it to the
/// field unvalidated. Both run before `--default-chat-template-kwargs` is
/// merged, so call this before `RenderVariant::apply`. Numeric strings in the
/// field are declined.
pub fn normalize_request(body: &Value) -> Option<std::borrow::Cow<'_, Value>> {
    let effort = match body.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(e @ Value::String(s))
            if s == "none" || matches!(Effort::parse(e), Ok(Some(Effort::Tier(_)))) =>
        {
            Some(e.clone())
        }
        // A float field: what `Effort::parse` takes as a fraction.
        Some(Value::Number(n)) => {
            Some(Some(Value::from(n.as_f64()?)).filter(|f| Effort::parse(f).is_ok())?)
        }
        Some(_) => return None,
    };
    if effort.is_none()
        && body
            .pointer("/chat_template_kwargs/reasoning_effort")
            .is_none()
    {
        return Some(std::borrow::Cow::Borrowed(body));
    }
    let mut out = body.as_object()?.clone();
    let mut ctk = match out.remove("chat_template_kwargs") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(o)) => o,
        Some(_) => return None,
    };
    if let Some(effort) = effort {
        ctk.entry("thinking")
            .or_insert(Value::Bool(effort.as_str() != Some("none")));
        out.insert("reasoning_effort".into(), effort);
    }
    if let Some(kwarg) = ctk.remove("reasoning_effort").filter(|v| !v.is_null()) {
        out.insert("reasoning_effort".into(), kwarg);
    }
    out.insert("chat_template_kwargs".into(), Value::Object(ctk));
    Some(std::borrow::Cow::Owned(Value::Object(out)))
}

/// Render a chat body (after [`normalize_request`] and `RenderVariant::apply`)
/// the way SGLang renders it for DeepSeek-V4.1, or `None`.
pub fn render_chat(body: &Value, defaults: &Dsv41Defaults) -> Option<Rendered> {
    // Not modelled: prefix continuation, tasks, `reasoning` / `thinking`
    // request fields, JSON response formats.
    if truthy(body.get("continue_final_message"))
        || ["task", "thinking", "reasoning"]
            .iter()
            .any(|k| body.get(*k).is_some_and(|v| !v.is_null()))
    {
        return None;
    }
    if let Some(rf) = body.get("response_format").filter(|v| !v.is_null()) {
        if !matches!(
            rf.get("type").and_then(Value::as_str),
            Some("text" | "structural_tag")
        ) {
            return None;
        }
    }
    let empty = Map::new();
    let ctk = match body.get("chat_template_kwargs") {
        None | Some(Value::Null) => &empty,
        Some(v) => v.as_object()?,
    };
    // The client's effort is the field by now; a server default fills it only
    // when unset (`_process_messages`).
    let field = body.get("reasoning_effort").filter(|v| !v.is_null());
    let effort = Effort::parse(
        field
            .or(ctk.get("reasoning_effort"))
            .unwrap_or(&Value::Null),
    )
    .ok()?
    .or(defaults.effort);
    let thinking = ctk
        .get("thinking")
        .map_or(defaults.thinking, |v| truthy(Some(v)));
    let tools = convert_tools(body)?;
    let messages = convert_messages(body.get("messages")?.as_array()?)?;
    let score = match effort {
        Some(Effort::Tier(score)) => score,
        _ => BUDGET_TIER_VALUE,
    };
    Some(Rendered {
        prompt: render(messages, &tools, thinking, score)?,
        budget: match effort {
            Some(Effort::Budget(b)) if thinking => Some(b),
            _ => None,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn efforts_parse_like_the_engine() {
        let p = |v: Value| Effort::parse(&v);
        assert_eq!(p(json!("high")), Ok(Some(Effort::Tier(75))));
        assert_eq!(p(json!("minimal")), Ok(Some(Effort::Tier(50))));
        assert_eq!(p(json!("ultra")), Ok(Some(Effort::Tier(100))));
        assert_eq!(p(json!("none")), Ok(None));
        assert_eq!(p(json!(" 30 ")), Ok(Some(Effort::Budget(30))));
        assert_eq!(p(json!("0.3")), Ok(Some(Effort::Budget(30))));
        assert_eq!(p(json!(7)), Ok(Some(Effort::Budget(7))));
        assert_eq!(
            p(json!(0.425)),
            Ok(Some(Effort::Budget(42))),
            "half to even"
        );
        assert_eq!(p(json!(0.0)), Ok(Some(Effort::Budget(1))));
        for bad in [
            json!(0),
            json!(101),
            json!(30.0),
            json!(-1),
            json!("High"),
            json!(true),
        ] {
            assert!(p(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_effort_field_sets_thinking_unless_the_client_did() {
        let n = |extra: Value| {
            let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            normalize_request(&body).map(std::borrow::Cow::into_owned)
        };
        let out = n(json!({"reasoning_effort": 0})).unwrap();
        assert_eq!(out["reasoning_effort"], json!(0.0));
        assert_eq!(out["chat_template_kwargs"], json!({"thinking": true}));
        let out = n(json!({"reasoning_effort": "none", "chat_template_kwargs": {"a": 1}})).unwrap();
        assert_eq!(
            out["chat_template_kwargs"],
            json!({"a": 1, "thinking": false})
        );
        let out = n(json!({"reasoning_effort": "low",
                           "chat_template_kwargs": {"thinking": false}}))
        .unwrap();
        assert_eq!(out["chat_template_kwargs"], json!({"thinking": false}));
        // The engine's 422s, and shapes declined rather than modelled.
        for bad in [
            json!(30),
            json!(1.5),
            json!(true),
            json!("bogus"),
            json!("0.5"),
            json!(" low"),
        ] {
            assert!(n(json!({"reasoning_effort": bad})).is_none(), "{bad}");
        }
        assert!(n(json!({"reasoning_effort": "low", "chat_template_kwargs": "x"})).is_none());
        // serving_chat moves a kwargs effort onto the field as is; a null goes.
        let out = n(json!({"reasoning_effort": "low",
                           "chat_template_kwargs": {"reasoning_effort": 30}}))
        .unwrap();
        assert_eq!(out["reasoning_effort"], json!(30));
        assert_eq!(out["chat_template_kwargs"], json!({"thinking": true}));
        let out = n(json!({"chat_template_kwargs": {"reasoning_effort": null}})).unwrap();
        assert_eq!(out["chat_template_kwargs"], json!({}));
    }

    #[test]
    fn unmodelled_shapes_are_declined() {
        let d = Dsv41Defaults::default();
        let user = json!([{"role": "user", "content": "hi"}]);
        let f = |function: Value| json!({"messages": user, "tools": [{"type": "function", "function": function}]});
        let schema = |t: Value| {
            f(
                json!({"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": t}}}}),
            )
        };
        let w = || json!({"type": "function", "function": {"name": "w"}});
        let c = |id: &str| json!({"id": id, "type": "function", "function": {"name": "w", "arguments": "{}"}});
        let r = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": "x"});
        let call_turn = |calls: Value, results: Value| {
            let mut m = vec![
                json!({"role": "user", "content": "go"}),
                json!({"role": "assistant", "content": "", "tool_calls": calls}),
            ];
            m.extend(results.as_array().unwrap().iter().cloned());
            m.push(json!({"role": "user", "content": "next"}));
            json!({"messages": m})
        };
        let nameless = |f: Value| {
            call_turn(
                json!([{"id": "a", "type": "function", "function": f}]),
                json!([r("a")]),
            )
        };
        for body in [
            json!({"messages": user, "task": "query"}),
            json!({"messages": user, "thinking": true}),
            json!({"messages": user, "reasoning": {"effort": "low"}}),
            json!({"messages": user, "response_format": {"type": "json_schema"}}),
            json!({"messages": user, "reasoning_effort": "bogus"}),
            json!({"messages": user, "chat_template_kwargs": {"reasoning_effort": 0}}),
            json!({"messages": [{"role": "tool", "tool_call_id": "a", "content": "x"}]}),
            json!({"messages": [{"role": "latest_reminder", "content": [{"type": "text", "text": "x"}]}]}),
            json!({"messages": [{"role": "assistant", "content": "a", "prefix": true}, {"role": "user", "content": "b"}]}),
            json!({"messages": []}),
            f(json!({"name": "f", "strict": true})),
            f(json!({"name": "f", "strict": 1})),
            f(json!({"name": "f", "parameters": {"type": "array"}})),
            schema(json!("String")),
            schema(json!(["integer", 1])),
            schema(json!(7)),
            f(
                json!({"name": "f", "parameters": {"type": "object", "$defs": {"a": {"type": "uuid"}}}}),
            ),
            f(
                json!({"name": "f", "parameters": {"type": "object", "properties": {"x": {"default": 1e-7}}}}),
            ),
            f(
                json!({"name": "f", "parameters": {"type": "object", "properties": {"x": {"default": 1e16}}}}),
            ),
            f(
                json!({"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": []}}}}),
            ),
            f(json!({"name": "f.g"})),
            f(json!({"name": ""})),
            json!({"messages": user, "tools": [w(), w()]}),
            json!({"messages": user, "tools": [w()], "tool_choice": "any"}),
            json!({"messages": user, "tools": [w()], "tool_choice": {"type": "function", "function": {"name": "zz"}}}),
            json!({"messages": user, "tool_choice": "required"}),
            json!({"messages": user, "tools": [], "tool_choice": "required"}),
            json!({"messages": user, "chat_template_kwargs": "x"}),
            call_turn(json!([]), json!([])),
            call_turn(json!([c("a"), c("a")]), json!([r("a"), r("a")])),
            call_turn(json!([c("a"), c("b")]), json!([r("a")])),
            call_turn(json!([c("a")]), json!([r("a"), r("a")])),
            call_turn(json!([c("a"), c("b")]), json!([r("a"), r("a")])),
            call_turn(json!([c("a")]), json!([r("b")])),
            nameless(json!({"name": "", "arguments": "{}"})),
            nameless(json!({"arguments": "{}"})),
        ] {
            assert!(render_chat(&body, &d).is_none(), "{body}");
        }
        // A property named "type" is a schema, not a type name.
        let ok = f(
            json!({"name": "f", "strict": false, "parameters": {"type": "object",
            "properties": {"type": {"type": ["string", "null"]}}}}),
        );
        assert!(render_chat(&ok, &d).is_some());
    }

    #[test]
    fn tool_results_and_grounding_tokens_are_linear() {
        let n = 20_000;
        let calls: Vec<Value> = (0..n)
            .map(|k| {
                json!({"id": format!("c{k}"), "type": "function",
                            "function": {"name": "f", "arguments": "{}"}})
            })
            .collect();
        let mut messages = vec![
            json!({"role": "user", "content": "go"}),
            json!({"role": "assistant", "content": "<<x<｜point｜>".repeat(n), "tool_calls": calls}),
        ];
        messages.extend((0..n).rev().map(|k| {
            json!({"role": "tool", "tool_call_id": format!("c{k}"), "content": format!("r{k}")})
        }));
        let r = render_chat(&json!({"messages": messages}), &Dsv41Defaults::default()).unwrap();
        let text = r.prompt.text();
        assert!(text.find("<tool_result>r0<").unwrap() < text.find("<tool_result>r1<").unwrap());
        let points = r
            .prompt
            .segments()
            .iter()
            .filter(|(t, s)| *s && *t == "<｜point｜>")
            .count();
        assert_eq!(points, n);
    }
}
