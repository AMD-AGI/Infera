///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////
//! Router-side tokenization (`--router-tokenize`).
//!
//! The router already renders and tokenizes prompts for kv-aware block hashing
//! (`crate::block_hasher`, cached by `crate::token_cache`), and until now threw
//! the ids away. This module runs that tokenization off the async runtime,
//! does it once per request before any pick, and -- where it is known safe --
//! forwards the ids to SGLang so the
//! engine skips its own chat-template render and tokenization
//! (`ChatCompletionRequest.input_ids`, `/v1/completions` token prompts). In
//! PD, both legs receive the same ids: the decode sizes its KV from them.
//!
//! The render probe (`crate::render_probe`) is what makes forwarding
//! defensible. It compares this router's ids with the engine's `/v1/tokenize`
//! per worker; in `on` mode ids are forwarded only to a prefill (or mixed)
//! worker the probe has CONFIRMED. A worker it has not confirmed gets the body
//! unchanged, exactly as with the feature off.

pub mod forward;

use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use tokio::sync::Semaphore;

use crate::block_hasher::{BlockHasher, ToolDump};
use crate::policy::RequestTokens;
use crate::pool::Worker;
use crate::render_probe::ParityRegistry;
use crate::render_variant::{RenderVariant, VariantRegistry};

/// `--router-tokenize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    /// Today's behaviour: bodies are forwarded unchanged, kv-aware tokenizes
    /// inline as before.
    Off,
    /// Tokenize once per request off the async runtime (cached), and forward
    /// the ids to SGLang workers whose render the probe has confirmed.
    On,
    /// As `on`, but also forward to workers the probe could not judge
    /// (`Unknown`), and through the native encoders and content-part messages
    /// `on` leaves alone. Never to a worker the probe found DIVERGED.
    Force,
}

#[derive(Clone, Copy, Debug)]
pub struct ServiceConfig {
    pub mode: Mode,
    /// Concurrent tokenizations on the blocking pool.
    pub threads: usize,
    /// Request bodies up to this size are tokenized inline on the runtime
    /// worker; larger ones go to the blocking pool.
    pub inline_max_bytes: usize,
    /// The routing policy hashes the ids (kv-aware), so every request is
    /// tokenized; otherwise only requests that could be forwarded are.
    pub routing_uses_tokens: bool,
}

pub struct TokenService {
    hasher: Arc<BlockHasher>,
    parity: Arc<ParityRegistry>,
    variants: Arc<VariantRegistry>,
    mode: Mode,
    permits: Arc<Semaphore>,
    threads: usize,
    inline_max_bytes: usize,
    routing_uses_tokens: bool,
    /// The HF tokenizer adds nothing for `add_special_tokens=True`, so the
    /// router's plain encode of a completion prompt is the engine's encode
    /// (SGLang tokenizes completion text with the tokenizer default).
    completion_ids_exact: bool,
    /// Encodes in flight and the most seen at once (tests of the bound).
    #[cfg(test)]
    pub(crate) running: tests::Gauge,
}

impl TokenService {
    pub fn new(hasher: BlockHasher, variants: VariantRegistry, cfg: ServiceConfig) -> Arc<Self> {
        let threads = if cfg.threads == 0 {
            std::thread::available_parallelism().map_or(4, |n| n.get())
        } else {
            cfg.threads
        }
        .max(1);
        let completion_ids_exact = hasher.hf_tokenizer().is_some_and(|tok| {
            ["ab", " x", "1 2", "\u{e9}t\u{e9}"].iter().all(|p| {
                let ids = |special| tok.encode(*p, special).ok().map(|e| e.get_ids().to_vec());
                ids(true).is_some() && ids(true) == ids(false)
            })
        });
        Arc::new(TokenService {
            hasher: Arc::new(hasher),
            parity: Arc::new(ParityRegistry::default()),
            variants: Arc::new(variants),
            mode: cfg.mode,
            permits: Arc::new(Semaphore::new(threads)),
            threads,
            inline_max_bytes: cfg.inline_max_bytes,
            routing_uses_tokens: cfg.routing_uses_tokens,
            completion_ids_exact,
            #[cfg(test)]
            running: Default::default(),
        })
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn is_enabled(&self) -> bool {
        self.hasher.is_enabled()
    }

    pub fn hasher(&self) -> Arc<BlockHasher> {
        Arc::clone(&self.hasher)
    }

    pub fn parity(&self) -> Arc<ParityRegistry> {
        Arc::clone(&self.parity)
    }

    pub fn variants(&self) -> Arc<VariantRegistry> {
        Arc::clone(&self.variants)
    }

    /// `BlockHasher::token_ids_with`, which encodes through the hasher's token
    /// prefix cache when one is configured. Synchronous: callers on the
    /// runtime go through [`Self::pretokenize`].
    pub fn token_ids(&self, body: &Value, tools: ToolDump) -> Option<Arc<[u32]>> {
        self.hasher.token_ids_with(body, tools).map(Arc::from)
    }

    /// Input tokens of `request` for the Anthropic `message_start` usage,
    /// rendered with the fleet's variant (the worker is not picked yet).
    pub fn count_input_tokens(&self, request: &Value) -> Option<usize> {
        let v = self.variants.fleet();
        let base = crate::responses_input::normalised(request);
        self.token_ids(&v.apply(&base), v.tool_dump())
            .map(|ids| ids.len())
    }

    /// Tokenize `request` once per distinct render variant among `workers`,
    /// into `tokens`, before any pick reads it.
    ///
    /// The key and the body are exactly what `KvEventAwarePolicy` would
    /// tokenize for the same variant (`responses_input::normalised`, then the
    /// variant), so the policy finds every entry filled and hashes without
    /// tokenizing. When the policy does not hash, a request that could not be
    /// forwarded anyway is not tokenized at all. Bodies up to
    /// `inline_max_bytes` run inline; larger ones leave the async scheduler
    /// with `block_in_place` (no copy of the body), bounded by
    /// `--tokenizer-threads`, distinct variants in parallel.
    pub async fn pretokenize<'a>(
        self: &Arc<Self>,
        path: &str,
        request: &Value,
        request_bytes: usize,
        workers: impl IntoIterator<Item = &'a Arc<Worker>>,
        tokens: &RequestTokens,
    ) {
        if !self.is_enabled() {
            return;
        }
        let workers: Vec<&Arc<Worker>> = workers.into_iter().collect();
        if !self.routing_uses_tokens
            && (self.body_checks(path, request).is_err()
                || !workers.iter().any(|w| forward::is_sglang(w)))
        {
            return;
        }
        let mut wanted: Vec<Arc<RenderVariant>> = Vec::new();
        for w in workers {
            let v = self.variants.for_worker(&w.worker_id);
            if !wanted.iter().any(|x| x.id() == v.id()) && !tokens.contains(v.id()) {
                wanted.push(v);
            }
        }
        if wanted.is_empty() {
            return;
        }
        let base = crate::responses_input::normalised(request);
        let one = |v: &RenderVariant| {
            #[cfg(test)]
            let _running = self.running.enter();
            self.token_ids(&v.apply(&base), v.tool_dump())
        };
        // `block_in_place` needs the multi-thread runtime; anywhere else the
        // work stays inline.
        let pool = request_bytes > self.inline_max_bytes
            && tokio::runtime::Handle::try_current()
                .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
        let started = Instant::now();
        let results: Vec<Option<Arc<[u32]>>> = if pool {
            // At most as many encodes at once as permits held: the variants
            // run in batches of that size, each one on its own permit.
            let n = wanted.len().min(self.threads);
            let Ok(_permits) = self.permits.acquire_many(n as u32).await else {
                return;
            };
            tokio::task::block_in_place(|| {
                let mut out = Vec::with_capacity(wanted.len());
                for batch in wanted.chunks(n) {
                    if batch.len() == 1 {
                        out.push(one(&batch[0]));
                        continue;
                    }
                    std::thread::scope(|s| {
                        let handles: Vec<_> = batch.iter().map(|v| s.spawn(|| one(v))).collect();
                        out.extend(handles.into_iter().map(|h| h.join().ok().flatten()));
                    });
                }
                out
            })
        } else {
            wanted.iter().map(|v| one(v)).collect()
        };
        crate::metrics::record_tokenize_seconds(
            if pool { "pool" } else { "inline" },
            started.elapsed().as_secs_f64(),
        );
        for (variant, ids) in wanted.iter().zip(results) {
            tokens.insert(variant.id(), ids);
        }
    }

    /// Start render probes for workers not yet judged, and forget workers that
    /// left. Called on every discovery snapshot when no kv-aware policy does it.
    pub fn sync_workers(&self, active: &[Arc<Worker>]) {
        crate::render_probe::spawn_probes(
            Arc::clone(&self.hasher),
            Arc::clone(&self.parity),
            Arc::clone(&self.variants),
            active,
        );
        let ids: std::collections::HashSet<&str> =
            active.iter().map(|w| w.worker_id.as_str()).collect();
        self.parity.retain(|wid| ids.contains(wid));
        self.variants.retain(|wid| ids.contains(wid));
    }
}

#[cfg(test)]
mod tests;
