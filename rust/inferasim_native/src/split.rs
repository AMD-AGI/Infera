///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! The event loop of `des.simulate_disaggregated`.
//!
//! A prefill pool and a decode pool, each a set of replicas with its own
//! clock and queue, joined by a KV handoff. This is the Python loop statement
//! for statement -- `_release_arrivals`, `_deliver_handoffs`, `_step_prefill`,
//! `_step_decode`, `_reissue` and the loop that picks the station furthest
//! behind -- for runs without storage tiers, the idle cap or the per-step
//! uncached-token charge, which the Python caller keeps for itself.
//!
//! As in `des.rs`, the loop works on a copy of the requests and gives up
//! (`None`) rather than guess, and every time carries the Python type it
//! would have. Where Python picks one of several objects with `min` or `max`
//! the same one is picked here, because two equal times can differ in type.

use crate::des::{int_div, sample_accepted_with, Due, Status, EXACT, T};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// What the loop asks of the outside world. `None`: cannot be reproduced.
pub trait Host {
    /// `p_kernel.mixed_step_ms(0, prefill_tokens, ctx, prefill_kv, prefill_reqs, prefill_seqs=None)`
    fn prefill_step(
        &mut self,
        prefill_tokens: i64,
        ctx: i64,
        prefill_kv: i64,
        prefill_reqs: i64,
    ) -> Option<T>;
    /// `d_kernel.decode_step_ms(batch, ctx, kvs=None)`
    fn decode_step(&mut self, batch: i64, ctx: i64) -> Option<T>;
    /// `rng.random()`
    fn random(&mut self) -> Option<f64>;
    /// `projector.kv_handoff_ms(decode_proj, prompt_len)`
    fn handoff(&mut self, prompt_len: i64) -> Option<T>;
}

/// The fields of `des._Req` the loop reads or writes.
#[derive(Clone, Debug)]
pub struct Req {
    pub arrival_ms: T,
    pub kv_load_ms: f64,
    pub prompt_len: i64,
    pub output_len: i64,
    pub num_computed: i64,
    pub generated: i64,
    pub prefill_done: bool,
    pub status: Status,
    pub admit_ms: T,
    pub first_token_ms: T,
    pub finish_ms: T,
    pub decode_ready_ms: T,
    pub decode_seen: bool,
    /// `_Req.reserved_kv`, which does not change during a run.
    pub reserved_kv: i64,
    pub pool_inst: i64,
    pub think_ms: Option<f64>,
    /// Values appended to `itls`, as indices into [`Outcome::pool`].
    pub itls: Vec<u32>,
}

impl Req {
    /// `_Req.kv_len`
    #[inline]
    fn kv_len(&self) -> i64 {
        if self.prefill_done {
            self.prompt_len + self.generated
        } else {
            self.num_computed
        }
    }

    /// The nested `_ready_ms(r)`: `r.arrival_ms + r.kv_load_ms`.
    #[inline]
    fn ready_ms(&self) -> T {
        self.arrival_ms.add(T::float(self.kv_load_ms))
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub clients: i64,
    pub closed_loop: bool,
    pub think_ms: f64,
    pub p_max_running: i64,
    pub d_max_running: i64,
    pub token_budget: i64,
    /// One attention-DP rank's share of the step budget, or infinity.
    pub rank_budget: f64,
    pub long_prefill: i64,
    pub max_model_len: i64,
    pub spec_k: i64,
    pub accept: f64,
    pub spec_rates: Option<Vec<f64>>,
    pub q_len: i64,
    pub input_len: i64,
    pub p_replicas: usize,
    pub replicas: usize,
    pub p_pool: i64,
    pub d_pool: i64,
    pub ttft_at_decode: bool,
    pub ttft_at_admit: bool,
    pub horizon: f64,
    pub bound: i64,
}

/// The locals of `simulate_disaggregated` the code after the loop reads.
#[derive(Debug, Default)]
pub struct Outcome {
    /// Every value that ends up in an `itls` list: one entry per Python object.
    pub pool: Vec<T>,
    pub done: Vec<usize>,
    /// The requests handed off, in the order `Host::handoff` was called.
    pub handoffs: Vec<usize>,
    pub now_p: Vec<T>,
    pub now_d: Vec<T>,
    pub p_busy: Vec<T>,
    pub d_busy: Vec<T>,
    pub p_steps: i64,
    pub d_steps: i64,
    pub pk_p_batch: i128,
    pub pk_d_batch: i128,
    pub pk_q_tokens: i128,
    pub pk_maxbatch: i64,
    pub pk_kv_peak: i64,
}

impl Outcome {
    #[inline]
    fn keep(&mut self, t: T) -> Option<u32> {
        let id = u32::try_from(self.pool.len()).ok()?;
        self.pool.push(t);
        Some(id)
    }
}

/// A KV handoff in flight: when it lands, and whose it is.
type Flight = (T, usize);

/// Python `max(a, b)`: the first argument unless the second is greater.
#[inline]
fn py_max(a: T, b: T) -> T {
    if b.v > a.v {
        b
    } else {
        a
    }
}

/// Python `min(a, b)`: the first argument unless the second is smaller.
#[inline]
fn py_min(a: T, b: T) -> T {
    if b.v < a.v {
        b
    } else {
        a
    }
}

/// The nested `_prefill_tokens(r, budget)`.
#[inline]
fn prefill_tokens(r: &Req, budget: f64, p: &Params) -> i64 {
    let mut need = r.prompt_len - r.num_computed;
    if need <= 0 {
        return 0;
    }
    if p.long_prefill > 0 {
        need = need.min(p.long_prefill);
    }
    let mut need = (need as f64).min(budget);
    need = need.min((p.max_model_len - 1 - r.num_computed) as f64);
    need.max(0.0) as i64
}

struct State<'a> {
    reqs: &'a mut [Req],
    p: &'a Params,
    out: Outcome,
    p_waiting: Vec<VecDeque<usize>>,
    p_running: Vec<Vec<usize>>,
    p_kv: Vec<i64>,
    now_p: Vec<T>,
    p_busy: Vec<T>,
    /// `(ready_ms, request)` in flight over the link, in the order sent.
    xfer: Vec<Flight>,
    d_waiting: Vec<VecDeque<usize>>,
    d_running: Vec<Vec<usize>>,
    d_kv: Vec<i64>,
    now_d: Vec<T>,
    d_busy: Vec<T>,
    next_arrival: usize,
    next_unissued: usize,
    arrivals_heap: BinaryHeap<Reverse<Due>>,
}

impl State<'_> {
    /// The nested `_route(r)` of `_release_arrivals`, without storage tiers.
    fn route(&mut self, ri: usize) {
        let inst = self.reqs[ri].pool_inst;
        let j = if 0 <= inst && (inst as u64) < self.p.p_replicas as u64 {
            inst as usize
        } else {
            // min(range(p_replicas), key=lambda i: (load, i))
            let mut best = 0;
            let mut best_load = usize::MAX;
            for i in 0..self.p.p_replicas {
                let load = self.p_running[i].len() + self.p_waiting[i].len();
                if load < best_load {
                    best = i;
                    best_load = load;
                }
            }
            best
        };
        self.p_waiting[j].push_back(ri);
    }

    /// `_release_arrivals(t)`
    fn release_arrivals(&mut self, t: f64) -> usize {
        let n = self.reqs.len();
        let mut got = 0;
        while self.next_arrival < n && self.reqs[self.next_arrival].arrival_ms.v <= t {
            self.route(self.next_arrival);
            self.next_arrival += 1;
            got += 1;
        }
        while let Some(Reverse(Due(a, i))) = self.arrivals_heap.peek().copied() {
            if !(a <= t) {
                break;
            }
            self.arrivals_heap.pop();
            self.route(i);
            got += 1;
        }
        got
    }

    /// `_deliver_handoffs(t)`
    fn deliver_handoffs(&mut self, t: f64) -> usize {
        if !self.xfer.iter().any(|(ts, _)| ts.v <= t) {
            return 0;
        }
        let (mut ready, rest): (Vec<Flight>, Vec<Flight>) =
            self.xfer.iter().copied().partition(|(ts, _)| ts.v <= t);
        self.xfer = rest;
        // sorted(ready, key=lambda x: x[0]) -- stable, and no time is NaN.
        ready.sort_by(|a, b| {
            a.0.v
                .partial_cmp(&b.0.v)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for &(ts, ri) in &ready {
            let mut k = 0;
            let mut k_load = usize::MAX;
            for i in 0..self.p.replicas {
                let load = self.d_running[i].len() + self.d_waiting[i].len();
                if load < k_load {
                    k = i;
                    k_load = load;
                }
            }
            self.reqs[ri].decode_ready_ms = ts;
            self.d_waiting[k].push_back(ri);
        }
        ready.len()
    }

    /// `_reissue(t)`
    fn reissue(&mut self, t: T) -> Option<()> {
        if self.next_unissued < self.reqs.len() {
            let nxt = &mut self.reqs[self.next_unissued];
            // A think time is a plain number: the sum takes the clock's type.
            nxt.arrival_ms = t.add(T::float(nxt.think_ms.unwrap_or(self.p.think_ms)));
            if nxt.arrival_ms.v.is_nan() {
                return None;
            }
            self.arrivals_heap
                .push(Reverse(Due(nxt.arrival_ms.v, self.next_unissued)));
            self.next_unissued += 1;
        }
        Some(())
    }

    /// `_step_prefill(j)`
    fn step_prefill<H: Host>(&mut self, j: usize, host: &mut H) -> Option<bool> {
        let p = self.p;
        if self.p_running[j].is_empty() {
            if let Some(&head) = self.p_waiting[j].front() {
                self.now_p[j] = py_max(self.now_p[j], self.reqs[head].ready_ms());
            }
        }
        let mut budget = if p.token_budget > 0 {
            p.token_budget as f64
        } else {
            f64::INFINITY
        };
        // (request, q, KV already computed)
        let mut scheduled: Vec<(usize, i64, i64)> = Vec::new();
        for &ri in &self.p_running[j] {
            if budget < 1.0 {
                break;
            }
            let r = &self.reqs[ri];
            let q = prefill_tokens(r, budget.min(p.rank_budget), p);
            if q > 0 {
                scheduled.push((ri, q, r.num_computed));
                budget -= q as f64;
            }
        }
        while budget >= 1.0 && (self.p_running[j].len() as i64) < p.p_max_running {
            let Some(&hi) = self.p_waiting[j].front() else {
                break;
            };
            let head = &self.reqs[hi];
            if head.ready_ms().v > self.now_p[j].v {
                break;
            }
            let need_kv = head.prompt_len;
            if p.p_pool > 0 && self.p_kv[j] + need_kv > p.p_pool {
                break;
            }
            let q = prefill_tokens(head, budget.min(p.rank_budget), p);
            if q <= 0 {
                break;
            }
            self.p_waiting[j].pop_front();
            let head = &mut self.reqs[hi];
            head.status = Status::Running;
            head.admit_ms = self.now_p[j];
            self.p_running[j].push(hi);
            self.p_kv[j] += need_kv;
            self.out.pk_kv_peak = self.out.pk_kv_peak.max(self.p_kv[j]);
            scheduled.push((hi, q, head.num_computed));
            budget -= q as f64;
        }
        if scheduled.is_empty() {
            return Some(false);
        }
        let mut prefill_q: i64 = 0;
        let mut kv_sum: i64 = 0;
        for &(_, q, kv) in &scheduled {
            prefill_q += q;
            kv_sum += kv + q;
            if prefill_q >= EXACT || kv_sum >= EXACT {
                return None;
            }
        }
        let batch = scheduled.len() as i64;
        let avg_kv = int_div(kv_sum, batch)?;
        let dt = host.prefill_step(prefill_q, p.input_len, avg_kv, batch)?;
        self.now_p[j] = self.now_p[j].add(dt);
        self.p_busy[j] = self.p_busy[j].add(dt);
        if !self.now_p[j].v.is_finite() || !self.p_busy[j].v.is_finite() {
            return None;
        }
        self.out.p_steps += 1;
        self.out.pk_p_batch += batch as i128;
        self.out.pk_q_tokens += prefill_q as i128;
        self.out.pk_maxbatch = self.out.pk_maxbatch.max(batch);
        let now = self.now_p[j];
        let mut finished: Vec<usize> = Vec::new();
        // ``dt`` is one object however many requests finish on this step.
        let mut dt_id: Option<u32> = None;
        for &(ri, q, _) in &scheduled {
            let r = &mut self.reqs[ri];
            r.num_computed += q;
            if r.num_computed >= r.prompt_len {
                r.prefill_done = true;
                r.first_token_ms = now; // the last prefill chunk emits token 1
                r.generated = 1;
                let id = match dt_id {
                    Some(id) => id,
                    None => {
                        let id = self.out.keep(dt)?;
                        dt_id = Some(id);
                        id
                    }
                };
                self.reqs[ri].itls.push(id);
                finished.push(ri);
            }
        }
        for &ri in &finished {
            // p_running[j].remove(r): requests compare field by field, and one
            // ahead of ``r`` in the list has not finished its prefill (those
            // that have were removed before it), so the first equal one is
            // ``r`` itself.
            let at = self.p_running[j].iter().position(|&x| x == ri)?;
            self.p_running[j].remove(at);
            self.p_kv[j] -= self.reqs[ri].prompt_len;
            if self.reqs[ri].generated >= self.reqs[ri].output_len {
                // A one-token request never reaches the decode pool.
                let r = &mut self.reqs[ri];
                r.status = Status::Finished;
                r.finish_ms = now;
                self.out.done.push(ri);
                if p.closed_loop {
                    self.reissue(now)?;
                }
                continue;
            }
            let ms = host.handoff(self.reqs[ri].prompt_len)?;
            self.out.handoffs.push(ri);
            let lands = now.add(ms);
            if !lands.v.is_finite() {
                return None;
            }
            self.xfer.push((lands, ri));
        }
        Some(true)
    }

    /// `_step_decode(k)`
    fn step_decode<H: Host>(&mut self, k: usize, host: &mut H) -> Option<bool> {
        let p = self.p;
        if self.d_running[k].is_empty() && !self.d_waiting[k].is_empty() {
            // min(r.decode_ready_ms for r in d_waiting[k]): the first smallest.
            let mut first: Option<T> = None;
            for &ri in &self.d_waiting[k] {
                let t = self.reqs[ri].decode_ready_ms;
                first = Some(match first {
                    Some(m) => py_min(m, t),
                    None => t,
                });
            }
            self.now_d[k] = py_max(self.now_d[k], first?);
        }
        while (self.d_running[k].len() as i64) < p.d_max_running {
            let Some(&hi) = self.d_waiting[k].front() else {
                break;
            };
            let head = &self.reqs[hi];
            if head.decode_ready_ms.v > self.now_d[k].v {
                break;
            }
            let need_kv = head.reserved_kv;
            if p.d_pool > 0 && self.d_kv[k] + need_kv > p.d_pool {
                break;
            }
            self.d_waiting[k].pop_front();
            let head = &mut self.reqs[hi];
            head.status = Status::Running;
            if p.ttft_at_admit {
                head.first_token_ms = self.now_d[k];
            }
            self.d_running[k].push(hi);
            self.d_kv[k] += need_kv;
            self.out.pk_kv_peak = self.out.pk_kv_peak.max(self.d_kv[k]);
        }
        if self.d_running[k].is_empty() {
            return Some(false);
        }
        let batch = self.d_running[k].len() as i64;
        let mut kv_sum: i64 = 0;
        for &ri in &self.d_running[k] {
            kv_sum += self.reqs[ri].kv_len();
            if kv_sum >= EXACT {
                return None;
            }
        }
        let ctx = int_div(kv_sum, batch)?;
        let dt = host.decode_step(batch, ctx)?;
        self.now_d[k] = self.now_d[k].add(dt);
        self.d_busy[k] = self.d_busy[k].add(dt);
        if !self.now_d[k].v.is_finite() || !self.d_busy[k].v.is_finite() {
            return None;
        }
        self.out.d_steps += 1;
        self.out.pk_d_batch += batch as i128;
        self.out.pk_q_tokens += (batch as i128) * (p.q_len as i128);
        self.out.pk_maxbatch = self.out.pk_maxbatch.max(batch);
        let now = self.now_d[k];
        let batch_reqs = std::mem::take(&mut self.d_running[k]);
        let mut still: Vec<usize> = Vec::with_capacity(batch_reqs.len());
        for &ri in &batch_reqs {
            let r = &mut self.reqs[ri];
            if p.ttft_at_decode && !r.decode_seen {
                r.decode_seen = true;
                r.first_token_ms = now;
            }
            let cap = r.output_len - r.generated;
            if cap > 0 {
                let acc = sample_accepted_with(
                    || host.random(),
                    p.spec_k,
                    p.accept,
                    p.spec_rates.as_deref(),
                    cap,
                )?;
                r.generated += acc;
                let per_tok = self.out.keep(dt.div_int(acc))?;
                self.reqs[ri]
                    .itls
                    .extend(std::iter::repeat_n(per_tok, acc as usize));
            }
            let r = &mut self.reqs[ri];
            if r.generated >= r.output_len {
                r.status = Status::Finished;
                r.finish_ms = now;
                self.d_kv[k] -= r.reserved_kv;
                self.out.done.push(ri);
                if p.closed_loop {
                    self.reissue(now)?;
                }
            } else {
                still.push(ri);
            }
        }
        self.d_running[k] = still;
        Some(true)
    }
}

/// Run the loop over `reqs` (the `pending` list as the Python loop finds
/// it). `None` when it has to be left to Python; `reqs` is then in an
/// unspecified state.
pub fn run<H: Host>(reqs: &mut [Req], p: &Params, host: &mut H) -> Option<Outcome> {
    let n = reqs.len();
    if p.p_replicas == 0 || p.replicas == 0 {
        return None;
    }
    let mut arrivals_heap: BinaryHeap<Reverse<Due>> = BinaryHeap::new();
    if p.closed_loop {
        for (i, r) in reqs.iter().enumerate().take(p.clients as usize) {
            arrivals_heap.push(Reverse(Due(r.arrival_ms.v, i)));
        }
    }
    let zero = T::float(0.0);
    let mut s = State {
        p,
        out: Outcome::default(),
        p_waiting: vec![VecDeque::new(); p.p_replicas],
        p_running: vec![Vec::new(); p.p_replicas],
        p_kv: vec![0; p.p_replicas],
        now_p: vec![zero; p.p_replicas],
        p_busy: vec![zero; p.p_replicas],
        xfer: Vec::new(),
        d_waiting: vec![VecDeque::new(); p.replicas],
        d_running: vec![Vec::new(); p.replicas],
        d_kv: vec![0; p.replicas],
        now_d: vec![zero; p.replicas],
        d_busy: vec![zero; p.replicas],
        next_arrival: if p.closed_loop { n } else { 0 },
        next_unissued: if p.closed_loop { p.clients as usize } else { n },
        arrivals_heap,
        reqs,
    };
    // A station that cannot move is held out until something changes.
    let mut stalled_p = vec![false; p.p_replicas];
    let mut stalled_d = vec![false; p.replicas];

    let mut guard: i64 = 0;
    while guard < p.bound {
        guard += 1;
        // max([*now_p, *now_d]); only its value is used.
        let now_any = s
            .now_p
            .iter()
            .chain(&s.now_d)
            .fold(f64::NEG_INFINITY, |m, t| if t.v > m { t.v } else { m });
        if now_any >= p.horizon {
            break;
        }
        let moved = s.release_arrivals(now_any) + s.deliver_handoffs(now_any);
        if moved > 0 {
            stalled_p.fill(false);
            stalled_d.fill(false);
        }

        // min(runnable) over (clock, id): prefill replica j is -1 - j, decode
        // replica k is k. The ids are distinct, so the order is total.
        let mut pick: Option<(f64, i64)> = None;
        let mut offer = |clock: f64, who: i64| {
            let better = match pick {
                None => true,
                Some((c, w)) => clock < c || (clock == c && who < w),
            };
            if better {
                pick = Some((clock, who));
            }
        };
        for j in 0..p.p_replicas {
            if (!s.p_running[j].is_empty() || !s.p_waiting[j].is_empty()) && !stalled_p[j] {
                offer(s.now_p[j].v, -1 - j as i64);
            }
        }
        for k in 0..p.replicas {
            if (!s.d_running[k].is_empty() || !s.d_waiting[k].is_empty()) && !stalled_d[k] {
                offer(s.now_d[k].v, k as i64);
            }
        }
        let Some((_, who)) = pick else {
            // Nothing resident anywhere: jump to the next thing that can
            // happen. ``min(nxt)`` is the first smallest of, in this order,
            // the next open arrival, the earliest issued one, and the
            // earliest handoff in flight (itself the first smallest).
            let mut nxt: Option<T> = None;
            let mut consider = |t: T| {
                if t.v < f64::INFINITY {
                    nxt = Some(match nxt {
                        Some(m) => py_min(m, t),
                        None => t,
                    });
                }
            };
            if s.next_arrival < n {
                consider(s.reqs[s.next_arrival].arrival_ms);
            }
            if let Some(Reverse(Due(_, i))) = s.arrivals_heap.peek() {
                // The heap holds each request's own arrival object.
                consider(s.reqs[*i].arrival_ms);
            }
            let mut landing: Option<T> = None;
            for &(ts, _) in &s.xfer {
                landing = Some(match landing {
                    Some(m) => py_min(m, ts),
                    None => ts,
                });
            }
            if let Some(ts) = landing {
                consider(ts);
            }
            let Some(t) = nxt else {
                break;
            };
            for now in s.now_p.iter_mut().chain(s.now_d.iter_mut()) {
                *now = py_max(*now, t);
            }
            continue;
        };
        let did = if who < 0 {
            s.step_prefill((-1 - who) as usize, host)?
        } else {
            s.step_decode(who as usize, host)?
        };
        if did {
            // Any progress can unblock the other station.
            stalled_p.fill(false);
            stalled_d.fill(false);
        } else if who < 0 {
            stalled_p[(-1 - who) as usize] = true;
        } else {
            stalled_d[who as usize] = true;
        }
    }

    let mut out = s.out;
    out.now_p = s.now_p;
    out.now_d = s.now_d;
    out.p_busy = s.p_busy;
    out.d_busy = s.d_busy;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cost model with no Python behind it.
    struct Flat {
        handoff_ms: f64,
    }

    impl Host for Flat {
        fn prefill_step(&mut self, tok: i64, _c: i64, _k: i64, reqs: i64) -> Option<T> {
            Some(T::float(tok as f64 * 1e-2 + reqs as f64))
        }
        fn decode_step(&mut self, batch: i64, _ctx: i64) -> Option<T> {
            Some(T {
                v: 1.0 + batch as f64 * 0.25,
                np: true,
            })
        }
        fn random(&mut self) -> Option<f64> {
            Some(0.25)
        }
        fn handoff(&mut self, prompt_len: i64) -> Option<T> {
            Some(T::float(self.handoff_ms + prompt_len as f64 * 1e-3))
        }
    }

    fn req(arrival_ms: f64, prompt_len: i64, output_len: i64) -> Req {
        Req {
            arrival_ms: T::float(arrival_ms),
            kv_load_ms: 0.0,
            prompt_len,
            output_len,
            num_computed: 0,
            generated: 0,
            prefill_done: false,
            status: Status::Waiting,
            admit_ms: T::float(-1.0),
            first_token_ms: T::float(-1.0),
            finish_ms: T::float(-1.0),
            decode_ready_ms: T::float(-1.0),
            decode_seen: false,
            reserved_kv: prompt_len + output_len,
            pool_inst: -1,
            think_ms: None,
            itls: Vec::new(),
        }
    }

    fn params(n: usize) -> Params {
        Params {
            clients: 0,
            closed_loop: false,
            think_ms: 0.0,
            p_max_running: 4,
            d_max_running: 4,
            token_budget: 0,
            rank_budget: f64::INFINITY,
            long_prefill: 0,
            max_model_len: 1 << 20,
            spec_k: 0,
            accept: 0.0,
            spec_rates: None,
            q_len: 1,
            input_len: 128,
            p_replicas: 1,
            replicas: 2,
            p_pool: 0,
            d_pool: 0,
            ttft_at_decode: false,
            ttft_at_admit: true,
            horizon: f64::INFINITY,
            bound: 4000 * n as i64,
        }
    }

    #[test]
    fn every_request_crosses_both_pools() {
        let mut reqs: Vec<Req> = (0..12).map(|i| req(i as f64 * 2.0, 100, 8 + i)).collect();
        let p = params(reqs.len());
        let out = run(&mut reqs, &p, &mut Flat { handoff_ms: 0.5 }).unwrap();
        assert_eq!(out.done.len(), 12);
        assert_eq!(out.handoffs.len(), 12);
        for r in &reqs {
            assert_eq!(r.status, Status::Finished);
            assert_eq!(r.generated, r.output_len);
            // One gap from the prefill step, one per decoded token.
            assert_eq!(r.itls.len() as i64, r.output_len);
            assert!(r.decode_ready_ms.v > r.admit_ms.v);
            // Stamped when a decode replica admits it, after the KV lands.
            assert!(r.first_token_ms.v >= r.decode_ready_ms.v);
            assert!(r.finish_ms.np, "decode costs are numpy values here");
            assert!(!r.admit_ms.np, "prefill costs are plain floats here");
        }
    }

    #[test]
    fn a_one_token_request_never_reaches_decode() {
        let mut reqs = vec![req(0.0, 50, 1), req(0.0, 50, 4)];
        let p = params(2);
        let out = run(&mut reqs, &p, &mut Flat { handoff_ms: 1.0 }).unwrap();
        assert_eq!(out.done, vec![0, 1]);
        assert_eq!(out.handoffs, vec![1]);
        assert_eq!(reqs[0].decode_ready_ms.v, -1.0);
        assert_eq!(reqs[0].finish_ms, reqs[0].first_token_ms);
    }

    #[test]
    fn a_closed_loop_reissues_on_decode_retirement() {
        let mut reqs: Vec<Req> = (0..9)
            .map(|i| req(if i < 3 { 0.0 } else { f64::INFINITY }, 64, 6))
            .collect();
        let mut p = params(9);
        p.closed_loop = true;
        p.clients = 3;
        p.think_ms = 2.0;
        let out = run(&mut reqs, &p, &mut Flat { handoff_ms: 0.25 }).unwrap();
        assert_eq!(out.done.len(), 9);
        for r in &reqs[3..] {
            // Issued a think time after some request retired from decode.
            assert!(r.arrival_ms.v.is_finite() && r.arrival_ms.np);
            assert!(reqs
                .iter()
                .any(|q| (q.finish_ms.v + 2.0).to_bits() == r.arrival_ms.v.to_bits()));
        }
    }

    #[test]
    fn a_request_that_fits_no_pool_stalls_instead_of_spinning() {
        let mut reqs = vec![req(0.0, 100, 8), req(0.0, 100, 8)];
        let mut p = params(2);
        p.d_pool = 50; // smaller than one reservation
        let out = run(&mut reqs, &p, &mut Flat { handoff_ms: 0.5 }).unwrap();
        assert!(out.done.is_empty());
        assert_eq!(out.handoffs.len(), 2);
        assert_eq!(out.d_steps, 0);
    }

    #[test]
    fn equal_times_keep_the_type_python_would_pick() {
        assert!(!py_max(T::float(1.0), T { v: 1.0, np: true }).np);
        assert!(py_max(T::float(1.0), T { v: 2.0, np: true }).np);
        assert!(py_min(T { v: 1.0, np: true }, T::float(1.0)).np);
        assert!(!py_min(T { v: 1.0, np: true }, T::float(0.5)).np);
    }

    #[test]
    fn gives_up_when_the_cost_model_does() {
        struct Broken;
        impl Host for Broken {
            fn prefill_step(&mut self, _: i64, _: i64, _: i64, _: i64) -> Option<T> {
                Some(T::float(1.0))
            }
            fn decode_step(&mut self, _: i64, _: i64) -> Option<T> {
                None
            }
            fn random(&mut self) -> Option<f64> {
                None
            }
            fn handoff(&mut self, _: i64) -> Option<T> {
                Some(T::float(0.0))
            }
        }
        let mut reqs = vec![req(0.0, 8, 8)];
        assert!(run(&mut reqs, &params(1), &mut Broken).is_none());
    }
}
