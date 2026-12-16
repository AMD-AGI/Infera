///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////
//! Router-side tokenization (`--router-tokenize`).
//!
//! The router already renders and tokenizes chat prompts for kv-aware block
//! hashing (`crate::block_hasher`, cached by `crate::token_cache`). This module
//! does that once per request, off the async runtime and before any pick, and
//! -- where it is known safe -- forwards the ids to SGLang as
//! `ChatCompletionRequest.input_ids`, so the engine skips its own template
//! render and tokenization. In PD both legs receive the same ids: the decode
//! sizes its KV from them.
//!
//! Forwarding rests on the render probe (`crate::render_probe`), which compares
//! the router's ids with the engine's `/v1/tokenize` per worker: ids go only to
//! workers it CONFIRMED. Any other request keeps its body, as with the feature
//! off.

pub mod forward;

use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use tokio::sync::Semaphore;

use crate::block_hasher::{BlockHasher, ToolDump};
use crate::policy::RequestTokens;
use crate::pool::{DisaggMode, Worker};
use crate::render_probe::ParityRegistry;
use crate::render_variant::{RenderVariant, VariantRegistry};

/// `--router-tokenize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    /// Bodies are forwarded unchanged; kv-aware still tokenizes once per
    /// request, ahead of the pick and off the async runtime for a large body.
    Off,
    /// Tokenize once per request off the async runtime and forward the ids to
    /// SGLang workers whose render the probe confirmed.
    On,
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
    /// The policy also reads ids for decode workers it cannot hash for
    /// (`--decode-input-demand`), so those are tokenized for too.
    pub demand_uses_tokens: bool,
}

pub struct TokenService {
    hasher: Arc<BlockHasher>,
    parity: Arc<ParityRegistry>,
    variants: Arc<VariantRegistry>,
    mode: Mode,
    permits: Arc<Semaphore>,
    inline_max_bytes: usize,
    routing_uses_tokens: bool,
    demand_uses_tokens: bool,
}

impl TokenService {
    pub fn new(hasher: BlockHasher, variants: VariantRegistry, cfg: ServiceConfig) -> Arc<Self> {
        let threads = match cfg.threads {
            0 => std::thread::available_parallelism().map_or(4, |n| n.get()),
            n => n,
        };
        Arc::new(TokenService {
            hasher: Arc::new(hasher),
            parity: Arc::new(ParityRegistry::default()),
            variants: Arc::new(variants),
            mode: cfg.mode,
            permits: Arc::new(Semaphore::new(threads)),
            inline_max_bytes: cfg.inline_max_bytes,
            routing_uses_tokens: cfg.routing_uses_tokens,
            demand_uses_tokens: cfg.demand_uses_tokens,
        })
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Whether ids may be forwarded to engines (`--router-tokenize on`). Off,
    /// the service only tokenizes ahead of the pick for the routing policy.
    pub fn forwards(&self) -> bool {
        self.mode != Mode::Off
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

    /// Synchronous; callers on the runtime go through [`Self::pretokenize`].
    pub fn token_ids(&self, body: &Value, tools: ToolDump) -> Option<Arc<[u32]>> {
        self.hasher.token_ids_with(body, tools).map(Arc::from)
    }

    /// Tokenize `request` once per distinct render variant among `workers`,
    /// into `tokens`, before any pick reads it.
    ///
    /// The key and the body are what `KvEventAwarePolicy` would tokenize for
    /// the same variant (`responses_input::normalised`, then the variant), so
    /// the policy hashes without tokenizing again. When the policy does not
    /// hash, a request that could not be forwarded is not tokenized at all.
    /// Large bodies leave the async scheduler with `block_in_place` (no copy
    /// of the body), one permit of `--tokenizer-threads` per request.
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
        let mut workers: Vec<&Arc<Worker>> = workers.into_iter().collect();
        // With forwarding off only the policy reads the ids, and it asks for
        // them per worker: one whose blocks it can hash, or a decode worker
        // when the demand ledger counts tokens. Nothing else is tokenized for,
        // as when the policy tokenized inside the pick.
        if !self.forwards() {
            workers.retain(|w| {
                w.kv_block_size.is_some_and(|bs| bs > 0)
                    || (self.demand_uses_tokens && w.disagg_mode == DisaggMode::Decode)
            });
        }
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
        let chat = crate::responses_input::normalised(request);
        let base = self.hasher.normalise_request(request, &chat);
        let encode_all = || -> Vec<Option<Arc<[u32]>>> {
            wanted
                .iter()
                .map(|v| self.token_ids(&v.apply(base.as_deref()?), v.tool_dump()))
                .collect()
        };
        // `block_in_place` needs the multi-thread runtime.
        let pool = request_bytes > self.inline_max_bytes
            && tokio::runtime::Handle::try_current()
                .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
        let started = Instant::now();
        let results = if pool {
            let Ok(_permit) = self.permits.acquire().await else {
                return;
            };
            tokio::task::block_in_place(encode_all)
        } else {
            encode_all()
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
