///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////
//! Token-id prefix cache for the kv-aware hasher.
//!
//! A multi-turn request repeats the whole conversation, so the rendered prompt
//! of turn N+1 starts with the rendered prompt of turn N. Tokenizing it from
//! scratch costs about 1.5 µs per token on one core: 0.7 s for a 500k-token
//! agentic prompt, on the request path, before the router can pick a worker.
//! This cache keeps the token ids of recent prompts and encodes only the text
//! after the longest cached prefix.
//!
//! The ids must equal what a full encode returns, or every block hash after
//! the splice point diverges from the engine's and cache locality is lost
//! without an error. Three things keep that true:
//!
//! * A prefix is only ever cut right before a *marker*: a special added token
//!   (`<|user|>`, `<|assistant|>`, ...) that the tokenizer extracts before it
//!   normalizes, pre-tokenizes or runs the model, so the text on either side
//!   is encoded independently. Markers are the special tokens that appear
//!   literally in the chat template, are not normalized, do not strip or
//!   require word boundaries, and cannot overlap another added token.
//! * A cut is only registered where the encoding really put that marker's id
//!   at that byte offset, and is only used if the tail's first token is that
//!   marker again.
//! * The first hits and every `verify_every`-th hit after them are checked
//!   against a full encode, on another thread so the request does not wait
//!   for it. One mismatch turns the cache off for the process.
//!
//! The cache is global rather than per session: the key is a chained hash of
//! the rendered text up to each marker, so any request sharing a prefix can
//! reuse it. An entry holds one prompt's ids. A follow-up turn replaces the
//! ids of the entry it extends; a prompt that branches off gets its own entry
//! and takes over the prefixes it shares, and an entry with no prefix left is
//! dropped. That leaves about one entry per live conversation.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tokenizers::Tokenizer;
use xxhash_rust::xxh3::Xxh3;

/// Hits that are checked against a full encode before sampling starts.
const VERIFY_FIRST: u64 = 8;
/// Only the last this-many markers of a prompt are looked up and registered.
const MAX_BOUNDARIES: usize = 1 << 16;
/// Bookkeeping bytes charged per registered prefix (slot + key copies).
const BYTES_PER_KEY: usize = 96;

/// Hasher for maps whose keys are already hashes (prefix keys) or counters
/// (entry ids): hashing them again with SipHash is time spent under the lock.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(*b);
        }
    }
    fn write_u64(&mut self, n: u64) {
        // Entry ids are sequential; spread them over the high bits too.
        self.0 = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn write_u128(&mut self, n: u128) {
        self.0 = n as u64;
    }
}

type KeyMap<K, V> = HashMap<K, V, BuildHasherDefault<KeyHasher>>;

struct Marker {
    text: String,
    id: u32,
}

/// Where a cached prefix ends: `tokens` ids of `entry` cover the first
/// `bytes` bytes of the text.
struct Slot {
    entry: u64,
    tokens: usize,
    bytes: usize,
}

struct Entry {
    ids: Arc<Vec<u32>>,
    /// Every key this entry was ever given; a slot may since point elsewhere.
    keys: Vec<u128>,
    /// Slots that still point here. Zero means nothing can reach the ids.
    live: usize,
    /// No slot of this entry ends past this many ids, so the ids after it can
    /// be replaced without breaking a registered prefix.
    max_tokens: usize,
    bytes: usize,
    last_used: u64,
}

#[derive(Default)]
struct Inner {
    slots: KeyMap<u128, Slot>,
    entries: KeyMap<u64, Entry>,
    /// `last_used` tick -> entry, so the least recently used one is the first.
    order: BTreeMap<u64, u64>,
    used: usize,
    next_id: u64,
    tick: u64,
}

/// What a background check needs to reach after the request has returned.
struct Shared {
    disabled: AtomicBool,
    /// A check is running; at most one runs at a time.
    verifying: AtomicBool,
    /// Checks that finished.
    verified: AtomicU64,
    inner: Mutex<Inner>,
}

pub struct TokenPrefixCache {
    markers: Vec<Marker>,
    max_bytes: usize,
    verify_every: u64,
    /// Per-process seed of the prefix hash, so a client cannot prepare two
    /// texts whose prefixes collide.
    seed: u64,
    hits: AtomicU64,
    /// Own copy of the tokenizer for the checks that run off the request path.
    verifier: Arc<Tokenizer>,
    shared: Arc<Shared>,
}

/// A marker occurrence in the text and the chained hash of everything before it.
struct Boundary {
    pos: usize,
    marker: usize,
    key: u128,
}

struct Hit {
    boundary: usize,
    tokens: usize,
    entry: u64,
    ids: Arc<Vec<u32>>,
}

impl TokenPrefixCache {
    /// Build a cache for `tokenizer`, or `None` when it cannot be used safely:
    /// no budget, a tokenizer that truncates, pads or samples (BPE dropout),
    /// or no usable marker in `chat_template`.
    pub fn new(
        tokenizer: &Tokenizer,
        chat_template: Option<&str>,
        max_bytes: usize,
        verify_every: u64,
    ) -> Option<Self> {
        if max_bytes == 0 {
            return None;
        }
        if tokenizer.get_truncation().is_some() || tokenizer.get_padding().is_some() {
            tracing::warn!(
                "kv-aware: token prefix cache disabled, the tokenizer truncates or pads"
            );
            return None;
        }
        if tokenizer.get_added_vocabulary().get_encode_special_tokens() {
            // Special tokens are then encoded as plain text: nothing to cut at.
            return None;
        }
        if let tokenizers::ModelWrapper::BPE(bpe) = tokenizer.get_model() {
            if bpe.dropout.is_some_and(|p| p > 0.0) {
                tracing::warn!("kv-aware: token prefix cache disabled, the tokenizer uses dropout");
                return None;
            }
        }
        let template = chat_template?;
        let added = tokenizer.get_added_tokens_decoder();
        let mut markers: Vec<Marker> = added
            .iter()
            .filter(|(_, t)| {
                t.special
                    && !t.normalized
                    && !t.lstrip
                    && !t.rstrip
                    && !t.single_word
                    && !t.content.is_empty()
                    && template.contains(t.content.as_str())
                    && added
                        .values()
                        .all(|other| !overlaps(&t.content, &other.content))
            })
            .map(|(id, t)| Marker {
                text: t.content.clone(),
                id: *id,
            })
            .collect();
        if markers.is_empty() {
            tracing::warn!(
                "kv-aware: token prefix cache disabled, the chat template has no special \
                 token to cut at"
            );
            return None;
        }
        markers.sort_by_key(|a| a.id);
        tracing::info!(
            markers = ?markers.iter().map(|m| m.text.as_str()).collect::<Vec<_>>(),
            max_mb = max_bytes >> 20,
            verify_every,
            "kv-aware: token prefix cache enabled"
        );
        Some(Self {
            markers,
            max_bytes,
            verify_every,
            seed: rand::random(),
            hits: AtomicU64::new(0),
            verifier: Arc::new(tokenizer.clone()),
            shared: Arc::new(Shared {
                disabled: AtomicBool::new(false),
                verifying: AtomicBool::new(false),
                verified: AtomicU64::new(0),
                inner: Mutex::new(Inner::default()),
            }),
        })
    }

    /// Whether a background check found a wrong hit and turned the cache off.
    /// Hits returned before the check ran may already have been wrong.
    pub fn tripped(&self) -> bool {
        self.shared.disabled.load(Ordering::Acquire)
    }

    /// Turn the cache off as a failed check does, for tests of what follows.
    #[cfg(test)]
    pub(crate) fn trip(&self) {
        self.shared.disabled.store(true, Ordering::Release);
    }

    /// Token ids of `text`, encoded without special-token post-processing.
    /// Equal to `tokenizer.encode(text, false)`.
    pub fn encode(&self, tokenizer: &Tokenizer, text: &str) -> tokenizers::Result<Vec<u32>> {
        if self.shared.disabled.load(Ordering::Acquire) {
            crate::metrics::record_token_cache("bypass", 0, 0);
            return full(tokenizer, text);
        }
        let boundaries = self.boundaries(text);
        if boundaries.is_empty() {
            crate::metrics::record_token_cache("bypass", 0, 0);
            return full(tokenizer, text);
        }

        let hit = self.lookup(&boundaries);
        let (cut, head_tokens) = hit
            .as_ref()
            .map_or((0, 0), |h| (boundaries[h.boundary].pos, h.tokens));
        let tail = tokenizer.encode(&text[cut..], false)?;
        let hit = hit.filter(|h| {
            // The cut is only sound if the tail starts with the marker the
            // prefix was registered under.
            let marker = &self.markers[boundaries[h.boundary].marker];
            tail.get_ids().first() == Some(&marker.id)
                && tail.get_offsets().first() == Some(&(0, marker.text.len()))
        });
        let Some(hit) = hit else {
            // No prefix, or a cut the tail does not confirm: cache a full encode.
            let (enc, wasted) = if cut == 0 {
                (tail, 0)
            } else {
                (tokenizer.encode(text, false)?, tail.get_ids().len())
            };
            let ids = enc.get_ids().to_vec();
            crate::metrics::record_token_cache("miss", 0, ids.len() + wasted);
            self.insert(&boundaries, None, Arc::new(ids.clone()), enc.get_offsets());
            return Ok(ids);
        };

        let mut ids = Vec::with_capacity(head_tokens + tail.get_ids().len());
        ids.extend_from_slice(&hit.ids[..head_tokens]);
        ids.extend_from_slice(tail.get_ids());

        let n = self.hits.fetch_add(1, Ordering::Relaxed);
        if self.shared.verified.load(Ordering::Relaxed) < VERIFY_FIRST
            || (self.verify_every > 0 && n.is_multiple_of(self.verify_every))
        {
            self.verify_in_background(text, &ids);
        }

        crate::metrics::record_token_cache("hit", head_tokens, tail.get_ids().len());
        self.insert(
            &boundaries,
            Some(&hit),
            Arc::new(ids.clone()),
            tail.get_offsets(),
        );
        Ok(ids)
    }

    /// Compare `ids` with a full encode of `text` on another thread, so the
    /// request does not wait for the encode the cache just saved it. Skipped
    /// when a check is already running.
    fn verify_in_background(&self, text: &str, ids: &[u32]) {
        if self.shared.verifying.swap(true, Ordering::AcqRel) {
            return;
        }
        /// Clears `verifying` when the check ends, however it ends.
        struct Running(Arc<Shared>);
        impl Drop for Running {
            fn drop(&mut self) {
                self.0.verifying.store(false, Ordering::Release);
            }
        }
        let running = Running(Arc::clone(&self.shared));
        let tokenizer = Arc::clone(&self.verifier);
        let (text, ids) = (text.to_owned(), ids.to_vec());
        let spawned = std::thread::Builder::new()
            .name("token-cache-verify".into())
            .spawn(move || {
                running.0.check(&tokenizer, &text, &ids);
            });
        if let Err(e) = spawned {
            tracing::warn!(err = %e, "kv-aware: could not start a token prefix cache check");
        }
    }

    /// Marker occurrences after byte 0, in text order, with the hash of the
    /// text before each (at most the last `MAX_BOUNDARIES` of them).
    fn boundaries(&self, text: &str) -> Vec<Boundary> {
        let mut found: Vec<(usize, usize)> = Vec::new();
        for (i, marker) in self.markers.iter().enumerate() {
            found.extend(
                text.match_indices(marker.text.as_str())
                    .filter(|(pos, _)| *pos > 0)
                    .map(|(pos, _)| (pos, i)),
            );
        }
        found.sort_unstable();
        let skip = found.len().saturating_sub(MAX_BOUNDARIES);
        // Markers cannot overlap each other, so positions are already unique.
        let mut hasher = Xxh3::with_seed(self.seed);
        let mut last = 0;
        let mut out = Vec::with_capacity(found.len() - skip);
        for (n, (pos, marker)) in found.into_iter().enumerate() {
            hasher.update(&text.as_bytes()[last..pos]);
            last = pos;
            if n >= skip {
                // The same text followed by a different marker is a different
                // prefix: its ids are only usable when the tail starts with
                // that marker.
                let salt = u128::from(self.markers[marker].id) + 1;
                out.push(Boundary {
                    pos,
                    marker,
                    key: hasher.digest128()
                        ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835),
                });
            }
        }
        out
    }

    /// The longest cached prefix that ends at one of `boundaries`.
    fn lookup(&self, boundaries: &[Boundary]) -> Option<Hit> {
        let mut inner = self.shared.lock();
        for (i, b) in boundaries.iter().enumerate().rev() {
            let Some(slot) = inner.slots.get(&b.key) else {
                continue;
            };
            if slot.bytes != b.pos {
                continue;
            }
            let (id, tokens) = (slot.entry, slot.tokens);
            let Some(entry) = inner.entries.get(&id) else {
                continue;
            };
            if tokens > entry.ids.len() {
                continue;
            }
            let ids = Arc::clone(&entry.ids);
            inner.touch(id);
            return Some(Hit {
                boundary: i,
                tokens,
                entry: id,
                ids,
            });
        }
        None
    }

    /// Cache `ids`, the ids of a whole prompt. With a `hit`, the ids before
    /// its cut came from the cache and `tail_offsets` are the byte offsets of
    /// the rest, relative to the cut; without one they cover the whole text.
    fn insert(
        &self,
        boundaries: &[Boundary],
        hit: Option<&Hit>,
        ids: Arc<Vec<u32>>,
        tail_offsets: &[(usize, usize)],
    ) {
        let (cut, head_tokens) = hit.map_or((0, 0), |h| (boundaries[h.boundary].pos, h.tokens));
        // Token index of each boundary inside the tail: the token must start
        // exactly there and be that marker.
        let mut fresh: Vec<(usize, usize)> = Vec::new(); // (boundary index, token index)
        let mut j = 0;
        for (i, b) in boundaries.iter().enumerate() {
            if b.pos < cut {
                continue;
            }
            let rel = b.pos - cut;
            while j < tail_offsets.len() && tail_offsets[j].0 < rel {
                j += 1;
            }
            // A post-processor that trims offsets (ByteLevel) moves a space
            // token before the marker to an empty span at `rel`; step over
            // those to the token that covers the marker's own bytes.
            let marker = &self.markers[b.marker];
            let at = (j..tail_offsets.len())
                .take_while(|k| tail_offsets[*k].0 == rel)
                .find(|k| tail_offsets[*k].1 == rel + marker.text.len());
            if let Some(k) = at {
                if ids.get(head_tokens + k) == Some(&marker.id) {
                    fresh.push((i, head_tokens + k));
                }
            }
        }

        // Entries this insert makes unreachable are freed after the lock.
        let mut dropped: Vec<Entry> = Vec::new();
        let mut guard = self.shared.lock();
        let inner = &mut *guard;
        if self.shared.disabled.load(Ordering::Acquire) {
            return;
        }

        // A conversation that grew: the entry the head came from has no prefix
        // past the cut, so it takes the new ids and only the new prefixes are
        // registered. This keeps the work under the lock proportional to the
        // new text, not to the conversation.
        let grown = hit.filter(|h| {
            inner
                .entries
                .get(&h.entry)
                .is_some_and(|e| Arc::ptr_eq(&e.ids, &h.ids) && e.max_tokens <= head_tokens)
        });
        // Otherwise a new entry takes over the prefixes before the cut that
        // are still cached and lie inside the reused head, in order.
        let (id, carried) = match grown {
            Some(h) => (h.entry, Vec::new()),
            None => {
                let mut after = 0;
                let carried: Vec<(usize, usize)> = boundaries
                    .iter()
                    .enumerate()
                    .take_while(|(_, b)| b.pos < cut)
                    .filter_map(|(i, b)| {
                        let slot = inner.slots.get(&b.key)?;
                        let ok = slot.bytes == b.pos
                            && slot.tokens >= after
                            && slot.tokens < head_tokens;
                        ok.then(|| {
                            after = slot.tokens + 1;
                            (i, slot.tokens)
                        })
                    })
                    .collect();
                let id = inner.next_id;
                inner.next_id += 1;
                (id, carried)
            }
        };
        let kept = inner.entries.get(&id).map_or(0, |e| e.keys.len());
        let n_keys = kept + carried.len() + fresh.len();
        if n_keys == 0 || ids.len() * 4 + n_keys * BYTES_PER_KEY > self.max_bytes {
            return;
        }

        let mut keys = Vec::with_capacity(carried.len() + fresh.len());
        let mut max_tokens = 0;
        for (i, tokens) in carried.into_iter().chain(fresh) {
            let b = &boundaries[i];
            let slot = Slot {
                entry: id,
                tokens,
                bytes: b.pos,
            };
            max_tokens = max_tokens.max(tokens);
            match inner.slots.insert(b.key, slot) {
                // Already this entry's prefix (the cut itself, when it grew).
                Some(old) if old.entry == id => {}
                Some(old) => {
                    dropped.extend(inner.release(old.entry));
                    keys.push(b.key);
                }
                None => keys.push(b.key),
            }
        }
        inner.tick += 1;
        let tick = inner.tick;
        match inner.entries.get_mut(&id) {
            Some(e) => {
                inner.order.remove(&e.last_used);
                inner.used -= e.bytes;
                e.ids = ids;
                e.live += keys.len();
                e.keys.extend(keys);
                e.max_tokens = e.max_tokens.max(max_tokens);
                e.bytes = e.ids.len() * 4 + e.keys.len() * BYTES_PER_KEY;
                e.last_used = tick;
                inner.used += e.bytes;
            }
            None => {
                let bytes = ids.len() * 4 + keys.len() * BYTES_PER_KEY;
                inner.entries.insert(
                    id,
                    Entry {
                        ids,
                        live: keys.len(),
                        keys,
                        max_tokens,
                        bytes,
                        last_used: tick,
                    },
                );
                inner.used += bytes;
            }
        }
        inner.order.insert(tick, id);
        while inner.used > self.max_bytes {
            match inner.order.first_key_value() {
                Some((_, oldest)) if *oldest != id => {
                    let oldest = *oldest;
                    dropped.extend(inner.evict(oldest));
                }
                _ => break,
            }
        }
        crate::metrics::set_token_cache_bytes(inner.used);
        drop(guard);
        drop(dropped);
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, usize, usize) {
        let inner = self.shared.lock();
        (inner.entries.len(), inner.slots.len(), inner.used)
    }

    #[cfg(test)]
    pub(crate) fn hit_count(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Wait for the running background check, then report whether the cache
    /// is still on.
    #[cfg(test)]
    pub(crate) fn settled_and_enabled(&self) -> bool {
        while self.shared.verifying.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        !self.shared.disabled.load(Ordering::Acquire)
    }

    /// The bookkeeping invariants: the budget counts exactly the entries, the
    /// LRU order lists exactly the entries, every slot points at an entry and
    /// inside its ids, and `live` counts the slots.
    #[cfg(test)]
    fn assert_consistent(&self) {
        let inner = self.shared.lock();
        assert_eq!(
            inner.used,
            inner.entries.values().map(|e| e.bytes).sum::<usize>()
        );
        assert_eq!(inner.order.len(), inner.entries.len());
        for (tick, id) in &inner.order {
            assert_eq!(inner.entries[id].last_used, *tick);
        }
        let mut live: HashMap<u64, usize> = HashMap::new();
        for slot in inner.slots.values() {
            assert!(slot.tokens < inner.entries[&slot.entry].ids.len());
            assert!(slot.tokens <= inner.entries[&slot.entry].max_tokens);
            *live.entry(slot.entry).or_default() += 1;
        }
        for (id, e) in &inner.entries {
            assert_eq!(live.get(id).copied().unwrap_or(0), e.live, "entry {id}");
            assert!(e.live > 0);
        }
    }
}

impl Shared {
    /// A panic while the lock was held cannot leave the maps half-updated in
    /// a way that matters more than losing the cache, so keep serving.
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Compare spliced `ids` with a full encode of `text`; turn the cache off
    /// for the process if they differ.
    fn check(&self, tokenizer: &Tokenizer, text: &str, ids: &[u32]) {
        let reference = match full(tokenizer, text) {
            Ok(reference) => reference,
            Err(e) => {
                tracing::warn!(err = %e, "kv-aware: token prefix cache check could not encode");
                return;
            }
        };
        self.verified.fetch_add(1, Ordering::Relaxed);
        if reference == ids {
            crate::metrics::record_token_cache_verify(true);
            return;
        }
        let at = reference
            .iter()
            .zip(ids)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| reference.len().min(ids.len()));
        tracing::error!(
            first_diff = at,
            full = reference.len(),
            cached = ids.len(),
            "kv-aware: token prefix cache disagreed with a full encode; \
             turning the cache off for this process"
        );
        // Under the lock, so an insert that is already running either lands
        // before the clear or sees the flag.
        let old = {
            let mut inner = self.lock();
            self.disabled.store(true, Ordering::Release);
            std::mem::take(&mut *inner)
        };
        drop(old);
        crate::metrics::record_token_cache_verify(false);
        crate::metrics::set_token_cache_bytes(0);
    }
}

impl Inner {
    /// Mark `entry` as the most recently used.
    fn touch(&mut self, entry: u64) {
        self.tick += 1;
        let tick = self.tick;
        if let Some(e) = self.entries.get_mut(&entry) {
            self.order.remove(&e.last_used);
            e.last_used = tick;
            self.order.insert(tick, entry);
        }
    }

    /// One slot stopped pointing at `entry`; remove the entry once none do.
    fn release(&mut self, entry: u64) -> Option<Entry> {
        let e = self.entries.get_mut(&entry)?;
        e.live = e.live.saturating_sub(1);
        if e.live > 0 {
            return None;
        }
        let e = self.entries.remove(&entry)?;
        self.order.remove(&e.last_used);
        self.used -= e.bytes;
        Some(e)
    }

    /// Remove `entry` and every slot that still points at it.
    fn evict(&mut self, entry: u64) -> Option<Entry> {
        let e = self.entries.remove(&entry)?;
        self.order.remove(&e.last_used);
        self.used -= e.bytes;
        for key in &e.keys {
            if self.slots.get(key).is_some_and(|s| s.entry == entry) {
                self.slots.remove(key);
            }
        }
        Some(e)
    }
}

fn full(tokenizer: &Tokenizer, text: &str) -> tokenizers::Result<Vec<u32>> {
    Ok(tokenizer.encode(text, false)?.get_ids().to_vec())
}

/// Whether added token `other` could match across an edge of `marker`: it
/// contains the marker, or it ends with a proper prefix of it, or it starts
/// with a proper suffix of it. Either would let the tokenizer's
/// leftmost-longest match consume text on both sides of a cut.
fn overlaps(marker: &str, other: &str) -> bool {
    if marker == other {
        return false;
    }
    if other.contains(marker) {
        return true;
    }
    (1..marker.len())
        .filter(|i| marker.is_char_boundary(*i))
        .any(|i| other.ends_with(&marker[..i]) || other.starts_with(&marker[i..]))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::AddedToken;

    const TEMPLATE: &str =
        "{% for m in messages %}<|user|>{{ m.content }}<|assistant|>{% endfor %}";

    /// Byte-level BPE with a few merges, so splitting text in the wrong place
    /// changes the ids, plus two special markers and one plain added token.
    pub(crate) fn tokenizer() -> Tokenizer {
        tokenizer_with(None)
    }

    fn tokenizer_with(dropout: Option<f32>) -> Tokenizer {
        let mut chars: Vec<String> = ByteLevel::alphabet()
            .into_iter()
            .map(|c| c.to_string())
            .collect();
        chars.sort();
        let mut vocab: HashMap<String, u32> = chars
            .into_iter()
            .enumerate()
            .map(|(i, c)| (c, i as u32))
            .collect();
        let merges = [
            ("h", "e"),
            ("l", "l"),
            ("he", "ll"),
            ("hell", "o"),
            ("Ġ", "w"),
        ];
        for (a, b) in merges {
            vocab.insert(format!("{a}{b}"), vocab.len() as u32);
        }
        let mut builder = BPE::builder();
        if let Some(p) = dropout {
            builder = builder.dropout(p);
        }
        let bpe = builder
            .vocab_and_merges(
                vocab,
                merges
                    .iter()
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .collect(),
            )
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, false, true)));
        tok.add_special_tokens(&[
            AddedToken::from("<|user|>", true),
            AddedToken::from("<|assistant|>", true),
        ]);
        tok.add_tokens(&[AddedToken::from("<think>", false)]);
        tok
    }

    fn cache(tok: &Tokenizer, mb: usize) -> TokenPrefixCache {
        TokenPrefixCache::new(tok, Some(TEMPLATE), mb << 20, 1).expect("markers found")
    }

    fn turn(i: usize) -> String {
        format!("<|user|>hello world {i} <think>é日本 hello<|assistant|>hello hello {i}\n")
    }

    #[test]
    fn markers_are_the_special_tokens_in_the_template() {
        let tok = tokenizer();
        let c = cache(&tok, 1);
        let names: Vec<&str> = c.markers.iter().map(|m| m.text.as_str()).collect();
        assert_eq!(names, ["<|user|>", "<|assistant|>"]);
        // No template, no budget, or a truncating tokenizer: no cache.
        assert!(TokenPrefixCache::new(&tok, None, 1 << 20, 1).is_none());
        assert!(TokenPrefixCache::new(&tok, Some(TEMPLATE), 0, 1).is_none());
        assert!(TokenPrefixCache::new(&tok, Some("{{ messages }}"), 1 << 20, 1).is_none());
        let mut truncating = tokenizer();
        truncating
            .with_truncation(Some(tokenizers::TruncationParams::default()))
            .unwrap();
        assert!(TokenPrefixCache::new(&truncating, Some(TEMPLATE), 1 << 20, 1).is_none());
    }

    #[test]
    fn growing_conversation_matches_full_encode() {
        let tok = tokenizer();
        let c = cache(&tok, 16);
        let mut text = String::from("preamble ");
        for i in 0..40 {
            text.push_str(&turn(i));
            let want = full(&tok, &text).unwrap();
            assert_eq!(c.encode(&tok, &text).unwrap(), want, "turn {i}");
        }
        // Each turn takes over the previous turn's prefixes: one entry left.
        let (entries, slots, _) = c.stats();
        assert_eq!(entries, 1);
        assert_eq!(slots, 80);
        assert!(c.hit_count() >= 39);
        assert!(c.settled_and_enabled());
        assert!(c.shared.verified.load(Ordering::Relaxed) >= 1);
        c.assert_consistent();
    }

    #[test]
    fn branches_and_rewrites_match_full_encode() {
        let tok = tokenizer();
        let c = cache(&tok, 16);
        let base: String = (0..6).map(turn).collect();
        let a = format!("{base}{}", turn(100));
        let b = format!("{base}{}", turn(200));
        // A context reset: a shorter history with a different middle.
        let reset = format!("{}{}{}", turn(0), turn(999), turn(5));
        for text in [&base, &a, &b, &base, &reset, &a, &b] {
            assert_eq!(c.encode(&tok, text).unwrap(), full(&tok, text).unwrap());
        }
        // Repeating a prompt does not grow the cache.
        let before = c.stats();
        assert_eq!(c.encode(&tok, &b).unwrap(), full(&tok, &b).unwrap());
        assert_eq!(c.stats(), before);
        c.assert_consistent();
    }

    #[test]
    fn unsafe_tokenizers_and_markers_are_refused() {
        // A sampling tokenizer has no single right answer to splice towards.
        let dropout = tokenizer_with(Some(0.5));
        assert!(TokenPrefixCache::new(&dropout, Some(TEMPLATE), 1 << 20, 1).is_none());

        // A marker that strips, needs word boundaries or is normalized can
        // take text from across the cut; one inside a longer added token can
        // be swallowed by it. None of them is a marker.
        let variants: [fn(AddedToken) -> AddedToken; 4] = [
            |t| t.lstrip(true),
            |t| t.rstrip(true),
            |t| t.single_word(true),
            |t| t.normalized(true),
        ];
        for make in variants {
            let mut tok = tokenizer();
            tok.add_special_tokens(&[make(AddedToken::from("<|tool|>", true))]);
            let c = TokenPrefixCache::new(&tok, Some("<|tool|><|user|>"), 1 << 20, 1).unwrap();
            let names: Vec<&str> = c.markers.iter().map(|m| m.text.as_str()).collect();
            assert_eq!(names, ["<|user|>"]);
        }
        let mut tok = tokenizer();
        tok.add_tokens(&[AddedToken::from("<|user|>x", false)]);
        let c = cache(&tok, 1);
        let names: Vec<&str> = c.markers.iter().map(|m| m.text.as_str()).collect();
        assert_eq!(names, ["<|assistant|>"]);
    }

    #[test]
    fn marker_text_in_content_and_marker_changes_match_full_encode() {
        let tok = tokenizer();
        let c = cache(&tok, 16);
        let base: String = (0..4).map(turn).collect();
        let texts = [
            // The same text followed by each marker, and by no marker.
            format!("{base}<|user|>hello"),
            format!("{base}<|assistant|>hello"),
            format!("{base}hello"),
            // A user message that spells out markers, also back to back.
            format!("{base}<|user|>say <|assistant|><|user|><|assistant|> hello<|assistant|>"),
            format!(
                "{base}<|user|>say <|assistant|><|user|><|assistant|> hello<|assistant|>ok<|user|>"
            ),
            // A marker at byte 0 and at the very end.
            String::from("<|user|>"),
            String::from("<|user|><|user|>"),
        ];
        for round in 0..2 {
            for text in &texts {
                let want = full(&tok, text).unwrap();
                assert_eq!(c.encode(&tok, text).unwrap(), want, "{round}: {text}");
            }
        }
        assert!(c.settled_and_enabled());
        c.assert_consistent();
    }

    #[test]
    fn mismatch_turns_the_cache_off_and_keeps_it_empty() {
        let tok = tokenizer();
        let c = cache(&tok, 16);
        let base: String = (0..4).map(turn).collect();
        let longer = format!("{base}{}", turn(4));
        c.encode(&tok, &base).unwrap();
        assert!(c.settled_and_enabled());
        assert!(c.stats().0 > 0);

        // What a wrong splice would look like to the background check.
        let mut wrong = full(&tok, &longer).unwrap();
        wrong[3] ^= 1;
        c.shared.check(&tok, &longer, &wrong);
        assert!(!c.settled_and_enabled());
        assert_eq!(c.stats(), (0, 0, 0));

        // A request that was past the flag check when it flipped must not
        // leave anything behind, and later requests are plain full encodes.
        let enc = tok.encode(longer.as_str(), false).unwrap();
        let boundaries = c.boundaries(&longer);
        c.insert(
            &boundaries,
            None,
            Arc::new(enc.get_ids().to_vec()),
            enc.get_offsets(),
        );
        assert_eq!(c.stats(), (0, 0, 0));
        let hits = c.hit_count();
        assert_eq!(
            c.encode(&tok, &longer).unwrap(),
            full(&tok, &longer).unwrap()
        );
        assert_eq!(
            c.encode(&tok, &longer).unwrap(),
            full(&tok, &longer).unwrap()
        );
        assert_eq!(c.hit_count(), hits);
        assert_eq!(c.stats(), (0, 0, 0));
    }

    #[test]
    fn only_the_last_boundaries_of_a_huge_prompt_are_used() {
        let tok = tokenizer();
        let c = cache(&tok, 64);
        let mut text = "<|user|>a".repeat(MAX_BOUNDARIES + 10);
        assert_eq!(c.boundaries(&text).len(), MAX_BOUNDARIES);
        assert_eq!(c.encode(&tok, &text).unwrap(), full(&tok, &text).unwrap());
        text.push_str("<|assistant|>hello<|user|>");
        assert_eq!(c.encode(&tok, &text).unwrap(), full(&tok, &text).unwrap());
        assert_eq!(c.hit_count(), 1);
        assert!(c.settled_and_enabled());
        c.assert_consistent();
    }

    /// A ByteLevel post-processor with `trim_offsets` reports a space token
    /// that precedes a marker as an empty span at the marker's own offset.
    /// The marker must still be found there, or such a tokenizer never hits.
    #[test]
    fn markers_after_trimmed_spaces_are_still_cut_points() {
        let mut tok = tokenizer();
        tok.with_post_processor(Some(ByteLevel::new(false, true, true)));
        let c = cache(&tok, 16);
        let mut text = String::new();
        for i in 0..20 {
            text.push_str(&format!("<|user|>hello {i} <|assistant|> world {i}  "));
            assert_eq!(c.encode(&tok, &text).unwrap(), full(&tok, &text).unwrap());
        }
        assert_eq!(c.hit_count(), 19);
        assert_eq!(c.stats().0, 1);
        assert!(c.settled_and_enabled());
        c.assert_consistent();
    }

    #[test]
    fn verify_every_zero_stops_after_the_first_checks() {
        let tok = tokenizer();
        let c = TokenPrefixCache::new(&tok, Some(TEMPLATE), 16 << 20, 0).unwrap();
        let mut text = String::new();
        for i in 0..40 {
            text.push_str(&turn(i));
            assert_eq!(c.encode(&tok, &text).unwrap(), full(&tok, &text).unwrap());
            // One check at a time: let each finish so none is skipped.
            assert!(c.settled_and_enabled());
        }
        assert_eq!(c.hit_count(), 39);
        assert_eq!(c.shared.verified.load(Ordering::Relaxed), VERIFY_FIRST);
    }

    #[test]
    fn sampled_checks_follow_verify_every() {
        let tok = tokenizer();
        let c = TokenPrefixCache::new(&tok, Some(TEMPLATE), 16 << 20, 10).unwrap();
        let mut text = String::new();
        for i in 0..61 {
            text.push_str(&turn(i));
            c.encode(&tok, &text).unwrap();
            assert!(c.settled_and_enabled());
        }
        // 60 hits: the first 8, then hits 10, 20, 30, 40 and 50.
        assert_eq!(c.hit_count(), 60);
        assert_eq!(c.shared.verified.load(Ordering::Relaxed), VERIFY_FIRST + 5);
    }

    #[test]
    fn a_branch_gets_its_own_entry_and_both_keep_growing() {
        let tok = tokenizer();
        let c = cache(&tok, 16);
        let base: String = (0..6).map(turn).collect();
        assert_eq!(c.encode(&tok, &base).unwrap(), full(&tok, &base).unwrap());
        let (mut a, mut b) = (base.clone(), base.clone());
        for i in 0..8 {
            a.push_str(&turn(100 + i));
            b.push_str(&turn(200 + i));
            assert_eq!(c.encode(&tok, &a).unwrap(), full(&tok, &a).unwrap());
            assert_eq!(c.encode(&tok, &b).unwrap(), full(&tok, &b).unwrap());
            // The first follow-up grows the base entry, the second branches
            // off it; after that each branch grows its own entry.
            assert_eq!(c.stats().0, 2, "round {i}");
            c.assert_consistent();
        }
        // Every request after the first reused a prefix.
        assert_eq!(c.hit_count(), 16);
        // Each prefix is registered once. Shared: the 11 markers inside the
        // base after byte 0, and the one right after it that opens both
        // branches' first new turn. Then 15 more per branch.
        assert_eq!(c.stats().1, 12 + 15 + 15);
        assert!(c.settled_and_enabled());
    }

    #[test]
    fn a_prompt_over_the_budget_is_served_but_not_cached() {
        let tok = tokenizer();
        let c = TokenPrefixCache::new(&tok, Some(TEMPLATE), 64, 1).unwrap();
        let mut text = String::new();
        for i in 0..5 {
            text.push_str(&turn(i));
            assert_eq!(c.encode(&tok, &text).unwrap(), full(&tok, &text).unwrap());
        }
        assert_eq!(c.stats(), (0, 0, 0));
        assert_eq!(c.hit_count(), 0);
    }

    #[test]
    fn each_cache_hashes_with_its_own_seed() {
        let tok = tokenizer();
        let (a, b) = (cache(&tok, 1), cache(&tok, 1));
        let text = turn(0);
        let keys = |c: &TokenPrefixCache| -> Vec<u128> {
            c.boundaries(&text).iter().map(|b| b.key).collect()
        };
        assert_eq!(keys(&a), keys(&a));
        assert_ne!(keys(&a), keys(&b));
        // The same text before a different marker is a different prefix.
        let user = a.boundaries("hello<|user|>")[0].key;
        let assistant = a.boundaries("hello<|assistant|>")[0].key;
        assert_ne!(user, assistant);
    }

    /// Random prompts built from markers, other added tokens, fragments of
    /// both and plain text, extended or cut from earlier prompts, against a
    /// cache small enough to evict: every answer is a full encode.
    #[test]
    fn random_prompts_match_full_encode() {
        let mut neighbours = tokenizer();
        // Added tokens that eat whitespace next to a marker.
        neighbours.add_tokens(&[
            AddedToken::from("<sep>", false).lstrip(true).rstrip(true),
            AddedToken::from("word", false).single_word(true),
        ]);
        let pieces = [
            "<|user|>",
            "<|assistant|>",
            "<think>",
            "<sep>",
            "word",
            "<|us",
            "er|>",
            "<|",
            "|>",
            " ",
            "  ",
            "\n",
            "hello",
            " world",
            "hell",
            "é",
            "日本",
            "🙂",
            "<",
            ">",
            "|",
        ];
        for (name, tok) in [("plain", tokenizer()), ("neighbours", neighbours)] {
            let c = TokenPrefixCache::new(&tok, Some(TEMPLATE), 6 << 10, 3).unwrap();
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            let mut below = move |n: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % n as u64) as usize
            };
            let mut pool: Vec<String> = vec![String::new()];
            for it in 0..3000 {
                let base = &pool[below(pool.len())];
                let mut keep = if below(3) == 0 {
                    below(base.len() + 1)
                } else {
                    base.len()
                };
                while !base.is_char_boundary(keep) {
                    keep -= 1;
                }
                let mut text = base[..keep].to_string();
                for _ in 0..1 + below(10) {
                    text.push_str(pieces[below(pieces.len())]);
                }
                let want = full(&tok, &text).unwrap();
                assert_eq!(
                    c.encode(&tok, &text).unwrap(),
                    want,
                    "{name} {it}: {text:?}"
                );
                if pool.len() < 200 {
                    pool.push(text);
                } else {
                    let k = below(pool.len());
                    pool[k] = text;
                }
            }
            assert!(c.hit_count() > 1000, "{name}: {} hits", c.hit_count());
            assert!(c.settled_and_enabled(), "{name}");
            assert!(c.stats().2 <= 6 << 10);
            c.assert_consistent();
        }
    }

    /// Conversations that share prefixes, grow on many threads at once and do
    /// not fit the budget together: every result is still a full encode.
    #[test]
    fn concurrent_growth_under_eviction_matches_full_encode() {
        let tok = tokenizer();
        let shared: String = (0..20).map(turn).collect();
        let size = full(&tok, &shared).unwrap().len() * 4;
        let c = TokenPrefixCache::new(&tok, Some(TEMPLATE), size * 6, 4).unwrap();
        std::thread::scope(|scope| {
            for t in 0..8 {
                let (tok, c, shared) = (&tok, &c, &shared);
                scope.spawn(move || {
                    for round in 0..3 {
                        let mut text = if t % 2 == 0 {
                            shared.clone()
                        } else {
                            format!("thread {t} ")
                        };
                        for i in 0..25 {
                            text.push_str(&turn(1000 * t + 100 * round + i));
                            let want = full(tok, &text).unwrap();
                            assert_eq!(c.encode(tok, &text).unwrap(), want);
                        }
                    }
                });
            }
        });
        assert!(c.hit_count() > 0);
        assert!(c.settled_and_enabled());
        let (_, _, used) = c.stats();
        assert!(used <= size * 6);
        c.assert_consistent();
    }

    #[test]
    fn text_without_markers_is_encoded_in_full() {
        let tok = tokenizer();
        let c = cache(&tok, 1);
        let text = "hello world hello";
        assert_eq!(c.encode(&tok, text).unwrap(), full(&tok, text).unwrap());
        assert_eq!(c.stats().0, 0);
    }

    #[test]
    fn budget_evicts_least_recently_used() {
        let tok = tokenizer();
        // Room for roughly two of the three conversations below.
        let one: String = (0..200).map(turn).collect();
        let size = full(&tok, &one).unwrap().len() * 4 + 400 * BYTES_PER_KEY;
        let c = TokenPrefixCache::new(&tok, Some(TEMPLATE), size * 5 / 2, 1).unwrap();
        let convs: Vec<String> = (0..3).map(|k| format!("conv {k} {one}")).collect();
        for text in &convs {
            assert_eq!(c.encode(&tok, text).unwrap(), full(&tok, text).unwrap());
        }
        let (entries, _, used) = c.stats();
        assert_eq!(entries, 2);
        assert!(used <= size * 5 / 2);
        // The evicted conversation is simply a miss, and still correct.
        assert_eq!(
            c.encode(&tok, &convs[0]).unwrap(),
            full(&tok, &convs[0]).unwrap()
        );
    }

    #[test]
    fn overlap_detection() {
        assert!(!overlaps("<|user|>", "<|user|>"));
        assert!(!overlaps("<|user|>", "<|assistant|>"));
        assert!(overlaps("<|user|>", "x<|user|>y"));
        assert!(overlaps("<|user|>", "foo<|"));
        assert!(overlaps("<|user|>", "|>bar"));
    }

    /// The real thing: GLM-5.2's tokenizer and template, a long conversation.
    #[test]
    fn glm_conversation_matches_full_encode() {
        let Ok(dir) = std::env::var("INFERA_TEST_GLM_DIR") else {
            eprintln!("skip: set INFERA_TEST_GLM_DIR to a GLM model dir to run this test");
            return;
        };
        let tok = Tokenizer::from_file(std::path::Path::new(&dir).join("tokenizer.json")).unwrap();
        let template =
            std::fs::read_to_string(std::path::Path::new(&dir).join("chat_template.jinja"))
                .unwrap();
        let c = TokenPrefixCache::new(&tok, Some(&template), 64 << 20, 1).unwrap();
        let mut text = String::from("[gMASK]<sop><|system|>Reasoning Effort: Max");
        for i in 0..60 {
            text.push_str(&format!(
                "<|user|>fn main() {{ println!(\"{i} héllo 日本語\"); }}\n<|assistant|><think></think>ok {i}<tool_call>ls</tool_call>"
            ));
            assert_eq!(
                c.encode(&tok, &text).unwrap(),
                full(&tok, &text).unwrap(),
                "turn {i}"
            );
        }
        assert_eq!(c.stats().0, 1);
        assert!(c.settled_and_enabled());
    }
}
