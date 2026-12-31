//! Ask a worker what it would actually tokenize, and check we agree.
//!
//! kv-aware routing rests on an assumption this router cannot verify on its
//! own: that the prompt it renders is the prompt the engine renders, byte for
//! byte. When that stops being true nothing fails. The block hashes simply
//! never match, every lookup misses, the policy quietly degrades to load
//! balancing, and every health signal -- readiness, kv event flow, cache view
//! size -- stays green. We have found these by noticing a flat 0% hit rate days
//! later.
//!
//! sglang serves `/v1/tokenize`, and for a `messages` body it runs the real
//! `OpenAIServingChat._process_messages`. That makes it ground truth rather
//! than a second opinion: it sees the engine's own template, its own tokenizer,
//! and the server-side merges this router is never told about --
//! `--default-chat-template-kwargs` above all, which has broken kv-aware here
//! before and is invisible from the router by construction.
//!
//! This router carries the larger risk of the two: it re-implements Jinja
//! (minijinja plus hand-written shims for the Python string methods templates
//! call) and hand-ports the native encoders, so it can diverge in ways the
//! Python router -- which drives real `transformers` -- cannot.
//!
//! So on each discovery snapshot we render a few small probe bodies both ways
//! and compare token ids. The verdict is remembered per worker and exported on
//! `/metrics`; a worker is probed once and not re-probed while it stays in the
//! fleet. Best-effort throughout: a worker we cannot confirm still takes
//! traffic, it just cannot be trusted to hit cache -- and now we know that at
//! startup instead of at post-mortem.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use serde_json::{json, Value};

use crate::block_hasher::BlockHasher;
use crate::pool::Worker;
use crate::render_variant::{RenderVariant, VariantRegistry};

/// Deliberately tiny, and deliberately not the unit-test corpus: this runs
/// against production workers at registration, so it must cost the engine
/// almost nothing (`/v1/tokenize` never schedules a forward pass). Each body
/// earns its place by covering a divergence we have actually shipped.
fn probe_bodies(dsv41: bool) -> Vec<(&'static str, Value)> {
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    }]);
    vec![
        // The template preamble. GLM-5.3 opens with a "Reasoning Effort: High"
        // system line, so a router that gets the defaults wrong diverges in the
        // FIRST block of every prompt, and in everything chained after it.
        (
            "plain",
            json!({"messages": [{"role": "user", "content": "What is 2+2?"}]}),
        ),
        // An explicit reasoning_effort, which the engine forwards into template
        // scope and, for some templates, remaps onto a boolean toggle instead.
        (
            "effort",
            json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low"}),
        ),
        // Tools rendered from a full pydantic `Tool.model_dump()`, whose
        // materialised defaults the client never sent.
        (
            "tools",
            json!({"messages": [{"role": "user", "content": "weather in Paris?"}], "tools": tools}),
        ),
        // An assistant turn carrying `tool_calls` with `arguments` in the
        // OpenAI string form. Templates disagree about parsing it; get it wrong
        // and every agentic conversation loses its cache from the second turn
        // on, which is nearly the whole workload.
        (
            "tool_call",
            json!({
                "messages": [
                    {"role": "user", "content": "weather in Paris?"},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "18C, clear"}
                ],
                "tools": tools
            }),
        ),
        // The live failure this file exists for: a `/v1/responses` body hashes
        // to nothing unless `responses_input` rebuilds the chat request. Chat
        // probes stay green through that. Tokenise the converted chat body --
        // `/v1/tokenize` runs `_process_messages`, not `_make_request`.
        if dsv41 {
            // DeepSeek-V4.1 `/v1/responses` bodies are never hashed. Thinking
            // shows the default effort (--kv-dsv41-reasoning-effort) instead.
            let thinking = json!({"thinking": true});
            (
                "thinking",
                json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": thinking}),
            )
        } else {
            ("responses", json!({"input": "What is 2+2?"}))
        },
    ]
}

/// A three-state verdict, and the third state matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
    /// Every probe body matched; kv-aware is known good on this worker.
    Confirmed,
    /// At least one diverged; kv-aware is known broken on this worker.
    Diverged,
    /// We could not tell -- no such endpoint, unreachable, refused. Reporting
    /// that as a failure would alert on every engine that simply does not serve
    /// `/v1/tokenize`; reporting it as a pass would claim a guarantee we never
    /// obtained.
    Unknown,
}

impl Parity {
    fn gauge(self) -> i8 {
        match self {
            Parity::Confirmed => 1,
            Parity::Diverged => 0,
            Parity::Unknown => -1,
        }
    }
}

/// What one probe learned about one engine instance. Committed as a whole,
/// so a reader never pairs one instance's verdict with another's capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeResult {
    pub verdict: Parity,
    /// Whether its SGLang consumes chat `input_ids` (>= 0.5.13), from the
    /// `version` its server info reports; `None` when that could not be read.
    pub accepts_input_ids: Option<bool>,
}

/// Per-worker verdicts, for `/metrics` and for "have we already asked this one".
#[derive(Default)]
pub struct ParityRegistry {
    /// worker_id -> (model, the last committed probe result).
    state: Mutex<HashMap<String, (String, ProbeResult)>>,
    /// Workers with a probe already running. A verdict is only recorded once
    /// all four bodies have round-tripped, which takes longer than the gap
    /// between discovery snapshots, so `state` alone does not answer "have we
    /// already asked this one" -- every snapshot would spawn another probe
    /// against a worker still answering the last one.
    /// worker_id -> the epoch of the probe currently reserved for it. Keyed by
    /// probe, not by worker: a bare set cannot tell one probe from the next, so
    /// a probe still in flight when its worker left and rejoined would consume
    /// the REPLACEMENT probe's reservation, write the dead instance's verdict,
    /// and send the fresh one down the "left the fleet mid-probe" path -- after
    /// which `claim` refuses forever and the gauge is stuck on a verdict about
    /// an engine that is gone.
    pending: Mutex<HashMap<String, u64>>,
    next_epoch: AtomicU64,
    /// model -> how many workers have ever been judged `Diverged`.
    ///
    /// The gauge cannot answer this: `retain` drops a worker's series the
    /// moment it leaves, so a fleet that rolls THROUGH broken replicas -- each
    /// one diverged, each one replaced before anyone looked -- leaves no trace
    /// at all. A counter survives the worker, which is the whole reason the
    /// Python side has one; this port exported the gauge and not the counter,
    /// so an alert written on it silently never fired on --router-backend rust.
    diverged: Mutex<HashMap<String, u64>>,
    /// Fingerprint of the process last probed under this worker_id. An in-place
    /// restart keeps the id and changes the kv endpoint; without this a
    /// Confirmed/Diverged latch would skip the replacement.
    identity: Mutex<HashMap<String, String>>,
    /// worker_id -> the engine version last read from it. An in-place image
    /// change keeps the registration, and so the identity, but not this.
    versions: Mutex<HashMap<String, String>>,
}

impl ParityRegistry {
    /// Reserve this worker for a probe, returning the epoch to record under, or
    /// `None` if one is already running or its verdict already stands.
    /// Reserving and probing are separate steps, so this must be called before
    /// the spawn, not inside it -- which is also why every path that abandons a
    /// probe has to `release`.
    ///
    /// An `Unknown` verdict is not final: it means the probe could not reach
    /// the engine, and a worker that was merely slow to start would otherwise
    /// export -1 for the life of the router.
    ///
    /// `identity` is the process fingerprint (kv endpoint + page size). A
    /// change drops a settled verdict so a replacement on the same worker_id
    /// is probed again.
    pub fn claim(&self, worker_id: &str, model: &str) -> Option<u64> {
        self.claim_identity(worker_id, model, "")
            .map(|(epoch, _)| epoch)
    }

    /// Second value is true when `worker_id` already had a different process
    /// fingerprint: the Confirmed/Diverged latch and recorded variant belong
    /// to the engine that just died.
    pub fn claim_identity(
        &self,
        worker_id: &str,
        model: &str,
        identity: &str,
    ) -> Option<(u64, bool)> {
        let process_replaced = {
            let mut ids = self
                .identity
                .lock()
                .expect("parity identity mutex poisoned");
            match ids.get(worker_id) {
                Some(prev) if prev == identity => false,
                Some(_) => {
                    ids.insert(worker_id.to_string(), identity.to_string());
                    true
                }
                None => {
                    ids.insert(worker_id.to_string(), identity.to_string());
                    false
                }
            }
        };
        // Lock order everywhere: `pending`, then `state`. Holding `pending`
        // across the invalidation makes it atomic with `commit`, which checks
        // its epoch under the same lock: a probe of the replaced instance can
        // no longer publish anything once this returns.
        let mut pending = self.pending.lock().expect("parity pending mutex poisoned");
        {
            let mut state = self.state.lock().expect("parity registry mutex poisoned");
            if process_replaced {
                // Verdict and capability together: both described the old process.
                state.remove(worker_id);
                pending.remove(worker_id);
            }
            if let Some((m, r)) = state.get(worker_id) {
                if r.verdict != Parity::Unknown && m == model {
                    return None;
                }
            }
        }
        if pending.contains_key(worker_id) {
            return None;
        }
        let epoch = self.next_epoch.fetch_add(1, Ordering::Relaxed);
        pending.insert(worker_id.to_string(), epoch);
        Some((epoch, process_replaced))
    }

    /// `commit` of a verdict alone, with no capability and nothing else to
    /// publish.
    pub fn record(&self, worker_id: &str, epoch: u64, model: &str, verdict: Parity) {
        let result = ProbeResult {
            verdict,
            accepts_input_ids: None,
        };
        self.commit(worker_id, epoch, model, result, || {});
    }

    /// Store a finished probe's result, and run `publish` (the worker's render
    /// variant) first under the same check -- unless the worker left the fleet
    /// while it was in flight, or this probe's reservation has since been
    /// superseded (a later probe, or a replacement process on the same id), in
    /// which case nothing is written. A probe outlives its worker often enough
    /// to matter: it holds a 10s timeout per body against a worker that may be
    /// shutting down, which is exactly when it is slowest to answer.
    ///
    /// Returns whether the result was committed.
    pub fn commit(
        &self,
        worker_id: &str,
        epoch: u64,
        model: &str,
        result: ProbeResult,
        publish: impl FnOnce(),
    ) -> bool {
        let mut pending = self.pending.lock().expect("parity pending mutex poisoned");
        if pending.get(worker_id) != Some(&epoch) {
            tracing::debug!(
                worker = worker_id,
                "render probe: reservation gone (worker left, or superseded by a \
                 later probe); result dropped"
            );
            return false;
        }
        pending.remove(worker_id);
        // Before the verdict, so no reader sees this verdict with the
        // previous variant.
        publish();
        if result.verdict == Parity::Diverged {
            *self
                .diverged
                .lock()
                .expect("parity diverged mutex poisoned")
                .entry(model.to_string())
                .or_insert(0) += 1;
        }
        self.state
            .lock()
            .expect("parity registry mutex poisoned")
            .insert(worker_id.to_string(), (model.to_string(), result));
        true
    }

    /// `(model, count)` for the exposition. Never pruned by `retain`: outliving
    /// the worker is the point.
    pub fn diverged_totals(&self) -> Vec<(String, u64)> {
        let mut out: Vec<_> = self
            .diverged
            .lock()
            .expect("parity diverged mutex poisoned")
            .iter()
            .map(|(m, n)| (m.clone(), *n))
            .collect();
        out.sort();
        out
    }

    /// Hand a reservation back unused.
    ///
    /// Claiming happens in the caller and recording only inside the spawned
    /// task, so every path that abandons the probe in between -- a client that
    /// would not build, a panic, runtime shutdown -- must come through here.
    /// Without it those workers sit in `pending` forever: `claim` refuses them
    /// on every later snapshot, `state` never gains a row, and `/metrics`
    /// exports no series at all for them, which reads as "this policy does no
    /// parity checking" rather than "we never managed to ask".
    pub fn release(&self, worker_id: &str, epoch: u64) {
        let mut pending = self.pending.lock().expect("parity pending mutex poisoned");
        if pending.get(worker_id) == Some(&epoch) {
            pending.remove(worker_id);
        }
    }

    /// Forget workers that left the fleet. A gauge keyed by `worker_id` that
    /// outlives its worker keeps exporting a verdict -- possibly a `0` -- about
    /// something that is no longer running.
    pub fn retain<F: Fn(&str) -> bool>(&self, alive: F) {
        self.state
            .lock()
            .expect("parity registry mutex poisoned")
            .retain(|id, _| alive(id));
        self.pending
            .lock()
            .expect("parity pending mutex poisoned")
            .retain(|id, _| alive(id));
        self.identity
            .lock()
            .expect("parity identity mutex poisoned")
            .retain(|id, _| alive(id));
        let mut versions = self.versions.lock().unwrap_or_else(PoisonError::into_inner);
        versions.retain(|id, _| alive(id));
    }

    /// Record the engine version just read from `worker_id`; true if it
    /// differs from the one read before.
    pub fn note_version(&self, worker_id: &str, version: &str) -> bool {
        let mut versions = self.versions.lock().unwrap_or_else(PoisonError::into_inner);
        let old = versions.insert(worker_id.to_string(), version.to_string());
        old.is_some_and(|old| old != version)
    }

    /// Whether this worker's current instance consumes chat `input_ids`;
    /// `None` until its probe has committed, or when the version was unread.
    pub fn accepts_input_ids(&self, worker_id: &str) -> Option<bool> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(worker_id)
            .and_then(|(_, r)| r.accepts_input_ids)
    }

    /// Whether this worker's render was probed and found to differ from ours.
    /// Called on demand-routed Decode picks, so a poisoned lock is recovered.
    pub fn diverged(&self, worker_id: &str) -> bool {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(worker_id)
            .is_some_and(|(_, r)| r.verdict == Parity::Diverged)
    }

    /// This worker's verdict, if one has been recorded. `None` until its probe
    /// has finished -- which router-side tokenization treats like `Unknown`.
    pub fn verdict(&self, worker_id: &str) -> Option<Parity> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(worker_id)
            .map(|(_, r)| r.verdict)
    }

    /// `(worker_id, model, gauge value)` for the metrics exposition.
    pub fn snapshot(&self) -> Vec<(String, String, i8)> {
        let mut out: Vec<_> = self
            .state
            .lock()
            .expect("parity registry mutex poisoned")
            .iter()
            .map(|(id, (model, r))| (id.clone(), model.clone(), r.verdict.gauge()))
            .collect();
        out.sort();
        out
    }
}

/// What the worker says it was launched with.
///
/// `--default-chat-template-kwargs` is merged into every request *before* the
/// template runs and is invisible from everywhere else the router looks, so
/// this endpoint is the only way to know a worker renders a different preamble
/// than we do. `None` means we could not ask -- older engine, non-sglang,
/// unreachable -- which is not the same as "it has none", so the caller keeps
/// its existing assumption rather than recording an empty variant.
pub async fn engine_render_variant(
    client: &reqwest::Client,
    base_url: &str,
) -> Option<RenderVariant> {
    for path in ["/get_server_info", "/v1/server_info"] {
        let resp = match client.get(format!("{base_url}{path}")).send().await {
            Ok(r) => r,
            Err(e) => {
                tracing::debug!(url = %base_url, path, err = %e, "render probe: server info unreachable");
                return None;
            }
        };
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            continue;
        }
        if !resp.status().is_success() {
            return None;
        }
        let parsed: Value = resp.json().await.ok()?;
        // sglang has served this both flat and nested under `server_args`.
        // `Value::get` answers PRESENCE, so an explicit `null`/`{}` still
        // arrives as `Some` and is recorded as the empty variant -- the engine
        // genuinely has no defaults, and that must win over a fleet flag which
        // does not apply to this worker.
        if let Some(field) = parsed
            .get("default_chat_template_kwargs")
            .or_else(|| parsed.pointer("/server_args/default_chat_template_kwargs"))
        {
            return Some(RenderVariant::from_default_chat_template_kwargs(Some(
                field,
            )));
        }
        // Answered, but does not carry the field at all -- an engine older than
        // the flag, a renamed key, a proxy that trims the payload. That is "we
        // could not ask", not "it has none". Returning the empty variant here
        // would have it RECORDED against this worker, and `for_worker` prefers
        // a recorded entry over the fleet default, so an operator who set
        // --kv-default-chat-template-kwargs to match their fleet would have it
        // silently discarded for every worker and every request.
        tracing::debug!(
            url = %base_url, path,
            "render probe: answered without default_chat_template_kwargs; keeping the \
             router's existing assumption for this worker"
        );
        return None;
    }
    None
}

/// The version a worker's engine reports: SGLang's `version` in `/server_info`
/// (0.5.23; its deprecated `/get_server_info` alias and older engines, 0.5.22),
/// else vLLM's `/version`. `None` when no endpoint answers with one, and then
/// an engine upgraded in place is not re-probed (`spawn_probes`).
pub async fn engine_version(client: &reqwest::Client, base_url: &str) -> Option<String> {
    // `/version` last: SGLang does not serve it, and vLLM's `/server_info` (dev
    // mode only) carries no `version`, so each engine answers on its own path.
    for path in [
        "/server_info",
        "/get_server_info",
        "/v1/server_info",
        "/version",
    ] {
        let Ok(resp) = client.get(format!("{base_url}{path}")).send().await else {
            return None;
        };
        if !resp.status().is_success() {
            continue;
        }
        let parsed: Value = resp.json().await.ok()?;
        if let Some(v) = parsed.get("version").and_then(Value::as_str) {
            return Some(v.to_string());
        }
    }
    None
}

/// Whether an SGLang version string is one whose chat endpoint consumes
/// `input_ids` (added in 0.5.13). Reads the leading `major.minor.patch`
/// (`0.5.23`, `0.5.23.dev12+g703e763d`, `0.5.23rc1`); `None` when there is no
/// such prefix.
pub fn accepts_chat_input_ids(version: &str) -> Option<bool> {
    let mut nums = version.trim_start_matches('v').split('.').map(|part| {
        let digits: String = part.chars().take_while(char::is_ascii_digit).collect();
        digits.parse::<u64>().ok()
    });
    let (major, minor, patch) = (nums.next()??, nums.next()??, nums.next()??);
    Some((major, minor, patch) >= (0, 5, 13))
}

/// Whether this SGLang version renders DeepSeek-V4.1 through deepseek-recipe,
/// whose per-segment tokenization the router reproduces (sglang e22a530859,
/// merged 2026-10-24 01:05 UTC, first released in v0.5.23). Older builds encode
/// the whole rendered string, so a message quoting `<｜User｜>` gets its id.
/// True for releases from 0.5.23, nightlies (`X.Y.Z.devYYYYMMDD`) built from
/// 2026-10-25 and scm builds past 0.5.23; anything else cannot tell or is older.
pub fn dsv41_recipe_path(version: &str) -> bool {
    let v = version.trim_start_matches('v');
    let v = v.split('+').next().unwrap_or(v);
    let (release, dev) = match v.split_once(".dev") {
        Some((release, dev)) => (release, Some(dev)),
        None => (v, None),
    };
    let Ok([major, minor, patch]) = release
        .split('.')
        .map(str::parse::<u64>)
        .collect::<Result<Vec<_>, _>>()
        .map(<[u64; 3]>::try_from)
        .unwrap_or(Err(Vec::new()))
    else {
        return false;
    };
    let mmp = (major, minor, patch);
    match dev {
        None => mmp >= (0, 5, 23),
        Some(d) if d.len() == 8 && d.starts_with("20") => {
            mmp >= (0, 5, 22) && d.parse::<u64>().is_ok_and(|date| date >= 20261025)
        }
        Some(_) => mmp > (0, 5, 23),
    }
}

/// The verdict for a DeepSeek-V4.1 SGLang worker off the recipe path, which is
/// never probed (so never Confirmed, so never hashed): Diverged, or Unknown when
/// its version cannot be read. `None`: probe it -- a recipe-path SGLang, or a
/// vLLM worker, whose version says nothing about its render and whose ids the
/// probe compares directly.
pub fn dsv41_gate(is_dsv41: bool, engine: &str, version: Option<&str>) -> Option<Parity> {
    match version {
        _ if !is_dsv41 || !engine.eq_ignore_ascii_case("sglang") => None,
        Some(v) if dsv41_recipe_path(v) => None,
        Some(_) => Some(Parity::Diverged),
        None => Some(Parity::Unknown),
    }
}

/// Compare our render against the worker's for every probe body.
///
/// `variant` is the server-side template default this worker was found to
/// render with; the probe applies it exactly as the policy will, so a
/// `Confirmed` here means the policy's hashes are the worker's hashes -- and a
/// mistake in modelling the variant shows up as `Diverged` rather than as a
/// hit rate nobody is watching.
pub async fn probe_worker(
    hasher: &BlockHasher,
    client: &reqwest::Client,
    worker: &Worker,
    variant: &RenderVariant,
) -> (Parity, String) {
    let bodies = probe_bodies(hasher.is_dsv41());
    let mut unknown: Vec<String> = Vec::new();
    let mut declined: Vec<String> = Vec::new();
    let mut mismatches: Vec<String> = Vec::new();

    for (name, template) in &bodies {
        let mut body = template.clone();
        body["model"] = json!(worker.model_name);
        // Normalise before applying the variant, in the engine's order:
        // `_make_request` first, `_process_messages` (which merges
        // --default-chat-template-kwargs) second. The other way round, a
        // Responses probe body silently loses the variant and the probe reports
        // a parity the live path does not have.
        let normalised = crate::responses_input::normalised(&body);
        let Some(ours) = hasher
            .normalise_request(&body, &normalised)
            .and_then(|b| hasher.token_ids_with(&variant.apply(&b), variant.tool_dump()))
        else {
            // NOT folded in with "engine did not answer". The two look alike --
            // neither produced a comparison -- and mean opposite things. An
            // engine that cannot be asked is a limit on the probe. A body the
            // ROUTER declined is a kv-aware outage for that request shape, on
            // this worker, already decided: those requests hash to nothing and
            // route on load. Reporting it as a gap and then returning
            // `Confirmed` is how a DSv4 worker, whose two tool-carrying probe
            // bodies `render_dsv4` refuses and whose model ships no chat
            // template, exports the same green 1 as a worker that matched on
            // all four.
            declined.push(format!("{name}: router declined to render"));
            continue;
        };
        match engine_token_ids(client, &worker.url, &normalised).await {
            Some(theirs) if theirs != ours => mismatches.push(describe(name, &ours, &theirs)),
            Some(_) => {}
            None => unknown.push(format!("{name}: engine did not answer")),
        }
    }

    if !mismatches.is_empty() {
        return (Parity::Diverged, mismatches.join("; "));
    }
    if !declined.is_empty() && declined.len() < bodies.len() {
        // PARTIAL decline is the dangerous shape, and `Diverged` is the honest
        // verdict: the router demonstrably renders for this model, just not for
        // these request shapes, so those requests hash to nothing and route on
        // load while the rest look fine. Folded into `unknown` it returned
        // `Confirmed`, and under the documented "alert on 0" rule a DSv4 worker
        // -- whose two tool-carrying probe bodies `render_dsv4` refuses and
        // whose model ships no chat template -- read as verified-good.
        declined.extend(unknown);
        return (Parity::Diverged, declined.join("; "));
    }
    if !declined.is_empty() || !unknown.is_empty() {
        // Nothing rendered at all (a hasher with no tokenizer), or the engine
        // never answered. Neither is a statement about this worker's render,
        // so neither may claim one.
        declined.extend(unknown);
        return (Parity::Unknown, declined.join("; "));
    }
    (
        Parity::Confirmed,
        format!("matched on {} probe bodies", bodies.len()),
    )
}

/// `/v1/tokenize` for a chat body, or `None` if this worker cannot answer.
async fn engine_token_ids(
    client: &reqwest::Client,
    base_url: &str,
    body: &Value,
) -> Option<Vec<u32>> {
    let mut req = body.clone();
    // Mirrors what the chat path does with an already-templated string. For a
    // `messages` body sglang returns `_process_messages`' ids and ignores the
    // flag, but pinning it keeps the request honest against an engine that
    // routes the two the same way.
    req["add_special_tokens"] = json!(false);

    for path in ["/v1/tokenize", "/tokenize"] {
        let resp = match client
            .post(format!("{base_url}{path}"))
            .json(&req)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                tracing::debug!(url = %base_url, path, err = %e, "render probe: unreachable");
                return None;
            }
        };
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            continue; // older engine, or a non-sglang one; try the alias
        }
        if !resp.status().is_success() {
            tracing::debug!(
                url = %base_url, path, status = %resp.status(),
                "render probe: tokenize endpoint refused"
            );
            return None;
        }
        let parsed: Value = resp.json().await.ok()?;
        let tokens = parsed.get("tokens")?.as_array()?;
        return tokens
            .iter()
            .map(|t| t.as_u64().map(|v| v as u32))
            .collect();
    }
    None
}

fn describe(name: &str, ours: &[u32], theirs: &[u32]) -> String {
    let at = ours
        .iter()
        .zip(theirs)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.len().min(theirs.len()));
    let lo = at.saturating_sub(4);
    fn window(v: &[u32], lo: usize, hi: usize) -> &[u32] {
        &v[lo.min(v.len())..hi.min(v.len())]
    }
    format!(
        "{name}: diverges at token {at} of {} (router {:?} vs engine {:?})",
        theirs.len(),
        window(ours, lo, at + 4),
        window(theirs, lo, at + 4)
    )
}

/// Probe every worker we have not yet judged, in the background.
///
/// Called from the (synchronous) discovery-snapshot hook, so it must not block
/// and must not care whether the probes finish. Off a Tokio runtime it does
/// nothing rather than starting one behind the caller's back.
pub fn spawn_probes(
    hasher: Arc<BlockHasher>,
    registry: Arc<ParityRegistry>,
    variants: Arc<VariantRegistry>,
    workers: &[Arc<Worker>],
) {
    if !hasher.is_enabled() || tokio::runtime::Handle::try_current().is_err() {
        return;
    }
    // Workers already judged (or being probed): their engine version is read
    // again below, and a change re-probes them.
    let mut recheck: Vec<(Arc<Worker>, String)> = Vec::new();
    let todo: Vec<(Arc<Worker>, u64)> = workers
        .iter()
        // sglang (`/v1/tokenize`) and vLLM (`/tokenize`) both answer a `messages`
        // body with the prompt's ids in `tokens`; any other engine would only
        // produce 404 noise -- and an `Unknown` we never asked an honest
        // question to earn.
        .filter(|w| {
            w.engine.eq_ignore_ascii_case("sglang") || w.engine.eq_ignore_ascii_case("vllm")
        })
        .filter_map(|w| {
            let identity = format!(
                "{}|{:?}|{:?}|{:?}",
                w.kv_events_endpoint.as_deref().unwrap_or(""),
                w.kv_block_size,
                w.dp_size,
                w.dp_rank
            );
            let claimed = registry.claim_identity(&w.worker_id, &w.model_name, &identity);
            if claimed.is_none() {
                recheck.push((Arc::clone(w), identity));
            }
            claimed.map(|(epoch, replaced)| {
                if replaced {
                    variants.forget(&w.worker_id);
                }
                (Arc::clone(w), epoch)
            })
        })
        .collect();
    if todo.is_empty() && recheck.is_empty() {
        return;
    }
    tokio::spawn(async move {
        let client = match reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                // Claimed in the caller, so give every reservation back or
                // these workers are never probed again -- and export no gauge
                // series at all, which reads as "no parity checking here"
                // rather than "we never managed to ask".
                tracing::debug!(err = %e, "render probe: no http client");
                for (w, epoch) in &todo {
                    registry.release(&w.worker_id, *epoch);
                }
                return;
            }
        };
        let mut todo = todo;
        for (w, identity) in recheck {
            let Some(version) = engine_version(&client, &w.url).await else {
                continue;
            };
            if registry.note_version(&w.worker_id, &version) {
                registry.retain(|id| id != w.worker_id);
                variants.forget(&w.worker_id);
                if let Some((epoch, _)) =
                    registry.claim_identity(&w.worker_id, &w.model_name, &identity)
                {
                    todo.push((w, epoch));
                }
            }
        }
        for (w, epoch) in todo {
            // Whether this worker can take router ids at all, independent of
            // whether its render matches ours.
            let version = engine_version(&client, &w.url).await;
            if let Some(v) = &version {
                registry.note_version(&w.worker_id, v);
            }
            // An SGLang version: another engine's says nothing about `input_ids`.
            let accepts = version
                .as_deref()
                .filter(|_| w.engine.eq_ignore_ascii_case("sglang"))
                .and_then(accepts_chat_input_ids);
            tracing::info!(
                worker = %w.worker_id,
                version = version.as_deref().unwrap_or("unknown"),
                accepts_chat_input_ids = ?accepts,
                "render probe: engine version"
            );
            // Ask what it renders with BEFORE checking whether we agree, so the
            // parity verdict is about the render we will actually route on.
            // Published with the verdict, in `commit`.
            let mut learned: Option<Arc<RenderVariant>> = None;
            let mut variant = if variants.per_worker_enabled() {
                match engine_render_variant(&client, &w.url).await {
                    Some(v) => {
                        let v = Arc::new(v);
                        learned = Some(Arc::clone(&v));
                        v
                    }
                    None => variants.for_worker(&w.worker_id),
                }
            } else {
                variants.for_worker(&w.worker_id)
            };
            let gate = dsv41_gate(hasher.is_dsv41(), &w.engine, version.as_deref());
            let (mut verdict, mut detail) = match gate {
                Some(verdict) => (verdict, format!("SGLang version {version:?}")),
                None => probe_worker(&hasher, &client, &w, &variant).await,
            };
            // sglang 0.5.23 changed how `Tool.model_dump()` orders and omits
            // fields, which only the tool-carrying probes see. Before calling
            // the worker diverged, try the other shape; if every probe then
            // matches, that is the engine's, and the worker is recorded with it
            // so hashing and forwarding render tools its way.
            if verdict == Parity::Diverged && gate.is_none() {
                let alt = Arc::new(
                    (*variant)
                        .clone()
                        .with_tool_dump(variant.tool_dump().other()),
                );
                let (alt_verdict, alt_detail) = probe_worker(&hasher, &client, &w, &alt).await;
                if alt_verdict == Parity::Confirmed {
                    tracing::info!(
                        worker = %w.worker_id,
                        tool_dump = alt.tool_dump().as_str(),
                        variant = %alt.label(),
                        first_attempt = %detail,
                        "kv-aware: this worker's engine dumps tools in the {} shape; adopting it \
                         for hashing and forwarding",
                        alt.tool_dump().as_str()
                    );
                    learned = Some(Arc::clone(&alt));
                    verdict = alt_verdict;
                    detail = alt_detail;
                    // Every line below reports the render actually adopted.
                    variant = alt;
                }
            }
            // Whether `variant` came from the worker itself (SGLang's server info) or
            // is the router's own configuration (e.g. any vLLM worker).
            let read_back = learned.is_some();
            match verdict {
                _ if gate.is_some() => tracing::warn!(
                    worker = %w.worker_id, model = %w.model_name, detail,
                    "kv-aware: an SGLang worker's DeepSeek-V4.1 render is hashed only from \
                     deepseek-recipe (0.5.23+), and this one is older or its version unreadable; \
                     routing it on load"
                ),
                Parity::Diverged if read_back => tracing::error!(
                    worker = %w.worker_id, model = %w.model_name,
                    variant = %variant.label(), detail,
                    "kv-aware: this worker does NOT render prompts the way the router does, so \
                     cache lookups for it will always miss and it will be routed on load only. \
                     The `variant` field is the server-side --default-chat-template-kwargs the \
                     router read back and already accounted for, so the remaining cause is \
                     something it cannot read: most likely this worker's model directory has a \
                     different chat template than --kv-tokenizer-path, or it was started with \
                     --chat-template"
                ),
                Parity::Diverged => tracing::error!(
                    worker = %w.worker_id, model = %w.model_name,
                    variant = %variant.label(), detail,
                    "kv-aware: this worker does NOT render prompts the way the router does, so \
                     cache lookups for it will always miss and it will be routed on load only. \
                     The router could not read this worker's server-side render defaults, so the \
                     `variant` field is the router's own configuration: compare it with the \
                     engine's (e.g. vLLM's --default-chat-template-kwargs, or a renderer default \
                     such as DeepSeek-V4.1's thinking mode; router side: --kv-default-thinking, \
                     --kv-default-chat-template-kwargs), then the chat template \
                     (--kv-tokenizer-path, --chat-template)"
                ),
                Parity::Unknown => tracing::info!(
                    worker = %w.worker_id, model = %w.model_name, detail,
                    "kv-aware: could not verify prompt rendering against this worker"
                ),
                Parity::Confirmed => tracing::info!(
                    worker = %w.worker_id, model = %w.model_name,
                    variant = %variant.label(), detail,
                    "kv-aware: render verified against this worker"
                ),
            }
            let result = ProbeResult {
                verdict,
                accepts_input_ids: accepts,
            };
            registry.commit(&w.worker_id, epoch, &w.model_name, result, || {
                if let Some(v) = learned {
                    variants.record(&w.worker_id, (*v).clone());
                }
            });
        }
    });
}

#[cfg(test)]
mod version_tests {
    use super::{accepts_chat_input_ids, dsv41_gate, dsv41_recipe_path, Parity};

    #[test]
    fn dsv41_workers_off_the_recipe_path_are_never_probed() {
        let old = Some("0.5.22.dev20261018+g8dee3f6bdb");
        assert_eq!(dsv41_gate(true, "sglang", old), Some(Parity::Diverged));
        assert_eq!(dsv41_gate(true, "sglang", None), Some(Parity::Unknown));
        assert_eq!(dsv41_gate(true, "sglang", Some("0.5.23")), None);
        assert_eq!(dsv41_gate(false, "sglang", old), None);
        assert_eq!(dsv41_gate(false, "sglang", None), None);
        // vLLM: the probe decides, whatever its version reads as.
        assert_eq!(dsv41_gate(true, "vllm", old), None);
        assert_eq!(dsv41_gate(true, "vllm", None), None);
        assert_eq!(
            dsv41_gate(true, "vllm", Some("0.35.0rc1.dev928+g44d15cc43")),
            None
        );
        // Every V4.1 probe body is a chat body the router hashes.
        let bodies = super::probe_bodies(true);
        assert!(bodies.iter().all(|(_, b)| b.get("messages").is_some()));
    }

    /// A worker's default effort must not override (or decline) the probe's
    /// explicit one: the engine keeps the client's (`dsv41_recipe` goldens).
    #[test]
    fn dsv41_probe_bodies_render_under_a_worker_default_effort() {
        use crate::encoding_dsv41::{normalize_request, render_chat};
        let kwargs = serde_json::json!({"reasoning_effort": "high"});
        let v =
            crate::render_variant::RenderVariant::from_default_chat_template_kwargs(Some(&kwargs));
        for (name, body) in super::probe_bodies(true) {
            let b = v.apply(&normalize_request(&body).unwrap()).into_owned();
            let r = render_chat(&b, &Default::default()).expect(name);
            let low = name == "effort";
            assert_eq!(r.prompt.text().contains("Effort: 50 "), low, "{name}");
        }
    }

    #[test]
    fn dsv41_recipe_path_starts_with_e22a530859() {
        for (v, want) in [
            ("0.5.22.dev20261018+g8dee3f6bdb", false), // Infera's default image
            ("0.5.22", false),
            ("0.5.21", false),
            ("0.5.22.dev20261024+gabc", false), // either side of the merge
            ("0.5.22.dev20261025+gabc", true),
            ("0.5.23.dev20261111+g6be0d75ae0", true),
            ("0.5.23", true),
            ("v0.5.23", true),
            ("1.0.0", true),
            ("1.0.1.dev20261205+g1234", true),
            ("0.5.24.dev7+g1234", true),
            ("0.5.23.dev12+g703e763d", false), // scm build before the v0.5.23 tag
            ("0.5.23rc1", false),
            ("0.5", false),
            ("", false),
        ] {
            assert_eq!(dsv41_recipe_path(v), want, "{v}");
        }
    }

    #[test]
    fn chat_input_ids_start_at_0_5_13() {
        for (v, want) in [
            ("0.5.22", Some(true)),
            ("0.5.23.dev12+g703e763d", Some(true)),
            ("0.5.13", Some(true)),
            ("0.5.13rc1", Some(true)),
            ("v0.6.0", Some(true)),
            ("0.5.12", Some(false)),
            ("0.4.99", Some(false)),
            ("0.5", None),
            ("unknown", None),
            ("", None),
        ] {
            assert_eq!(accepts_chat_input_ids(v), want, "{v}");
        }
    }
}

#[cfg(test)]
mod engine_version_tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde_json::{json, Value};

    use super::{engine_version, spawn_probes, Parity, ParityRegistry};
    use crate::block_hasher::BlockHasher;
    use crate::render_variant::VariantRegistry;

    async fn serve(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    fn answers(body: Value) -> axum::routing::MethodRouter {
        get(move || async move { Json(body) })
    }

    #[tokio::test]
    async fn a_vllm_worker_reports_its_version() {
        let client = reqwest::Client::new();
        let plain = Router::new().route("/version", answers(json!({"version": "0.11.1"})));
        let url = serve(plain).await;
        assert_eq!(
            engine_version(&client, &url).await.as_deref(),
            Some("0.11.1")
        );
        // Dev mode: `/server_info` answers, without a `version`.
        let dev = Router::new()
            .route("/server_info", answers(json!({"vllm_config": "..."})))
            .route("/version", answers(json!({"version": "0.11.1"})));
        let url = serve(dev).await;
        assert_eq!(
            engine_version(&client, &url).await.as_deref(),
            Some("0.11.1")
        );
    }

    #[tokio::test]
    async fn sglang_server_info_still_wins_and_other_json_is_no_version() {
        let client = reqwest::Client::new();
        let both = Router::new()
            .route("/server_info", answers(json!({"version": "0.5.23"})))
            .route("/version", answers(json!({"version": "other"})));
        let url = serve(both).await;
        assert_eq!(
            engine_version(&client, &url).await.as_deref(),
            Some("0.5.23")
        );
        let other = Router::new().route("/version", answers(json!({"build": "x"})));
        assert_eq!(engine_version(&client, &serve(other).await).await, None);
        assert_eq!(
            engine_version(&client, &serve(Router::new()).await).await,
            None
        );
    }

    /// A vLLM engine upgraded in place under the same registration: its version
    /// moving is what re-probes it, so a render that changed with it is caught
    /// instead of keeping the old engine's verdict.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_vllm_worker_upgraded_in_place_is_re_probed() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chatml_tiny");
        let hasher = Arc::new(BlockHasher::load(dir));
        let version = Arc::new(Mutex::new("0.11.0"));
        let (h, v, v2) = (
            Arc::clone(&hasher),
            Arc::clone(&version),
            Arc::clone(&version),
        );
        let app = Router::new()
            .route(
                "/tokenize",
                post(move |Json(b): Json<Value>| async move {
                    let mut ids = h.token_ids_for(&b).unwrap_or_default();
                    // The upgraded engine renders one token more.
                    let upgraded = *v.lock().unwrap() != "0.11.0";
                    if upgraded {
                        ids.push(0);
                    }
                    Json(json!({"tokens": ids}))
                }),
            )
            .route(
                "/version",
                get(move || async move { Json(json!({"version": *v2.lock().unwrap()})) }),
            );
        let url = serve(app).await;
        let w = json!({"worker_id": "w", "url": url, "model_name": "m", "engine": "vllm"});
        let w: Arc<crate::pool::Worker> = Arc::new(serde_json::from_value(w).unwrap());
        let parity = Arc::new(ParityRegistry::default());
        let variants = Arc::new(VariantRegistry::default());
        for (now, want) in [("0.11.0", Parity::Confirmed), ("0.11.1", Parity::Diverged)] {
            *version.lock().unwrap() = now;
            let (h, p, v) = (
                Arc::clone(&hasher),
                Arc::clone(&parity),
                Arc::clone(&variants),
            );
            spawn_probes(h, p, v, std::slice::from_ref(&w));
            tokio::time::timeout(Duration::from_secs(10), async {
                while parity.verdict("w") != Some(want) {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{now}: still {:?}", parity.verdict("w")));
        }
    }
}
