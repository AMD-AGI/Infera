///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! The scheduling loop of `des.simulate_once`.
//!
//! This is the loop body of the Python function, statement for statement, for
//! the modes that cover ordinary runs: an open arrival stream or a closed
//! loop of clients, with or without a KV pool, chunked or exclusive prefill,
//! speculative decoding, and a horizon. The rarer modes (session replay,
//! storage tiers, the serial front end, the prefill delayer, the idle cap,
//! per-step records and shape traces) are not handled here; the Python caller
//! does not ask for them.
//!
//! The loop works on its own copy of the requests and touches nothing in
//! Python until it has finished, so it can give up at any point -- a step
//! cost that is not a plain finite `float`, a count too large to be exact in
//! a double -- and the Python loop then runs from the same starting state.
//! Step costs and random draws come from the same Python objects the Python
//! loop would call, in the same order.
//!
//! Times carry the Python type they would have ([`T`]). The cost kernel
//! usually returns `numpy.float64`, and from the first such step on the clock
//! and everything derived from it is a `numpy.float64` too -- until the clock
//! is set from an arrival time, which is a plain `float` again. The values
//! are the same doubles either way, but what Python later does with them is
//! not (the built-in `sum` compensates rounding only for plain floats), so
//! the type of every time handed back has to be the one Python would hold.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, VecDeque};

/// Largest integer every count is kept below, so `int / int` and
/// `int -> float` are exact in a double as they are in Python.
pub(crate) const EXACT: i64 = 1 << 53;

/// A time in milliseconds and whether Python would hold it as a
/// `numpy.float64` (`np`) or a plain `float`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T {
    pub v: f64,
    pub np: bool,
}

impl T {
    pub const fn float(v: f64) -> T {
        T { v, np: false }
    }
    #[inline]
    pub(crate) fn add(self, o: T) -> T {
        T {
            v: self.v + o.v,
            np: self.np || o.np,
        }
    }
    #[inline]
    pub(crate) fn sub(self, o: T) -> T {
        T {
            v: self.v - o.v,
            np: self.np || o.np,
        }
    }
    /// `self / n` for a Python int `n >= 1`.
    #[inline]
    pub(crate) fn div_int(self, n: i64) -> T {
        T {
            v: self.v / n as f64,
            np: self.np,
        }
    }
}

/// What the loop asks of the outside world. `None` means "cannot be
/// reproduced here": the loop stops and reports nothing.
pub trait Host {
    /// `kernel.decode_step_ms(batch, ctx, kvs=None)`
    fn decode_step(&mut self, batch: i64, ctx: i64) -> Option<T>;
    /// `kernel.mixed_step_ms(num_decode, prefill_tokens, ctx, prefill_kv, prefill_reqs)`
    fn mixed_step(
        &mut self,
        num_decode: i64,
        prefill_tokens: i64,
        ctx: i64,
        prefill_kv: i64,
        prefill_reqs: i64,
    ) -> Option<T>;
    /// `rng.random()`
    fn random(&mut self) -> Option<f64>;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    Waiting,
    Running,
    Finished,
}

/// The fields of `des._Req` the loop reads or writes.
#[derive(Clone, Debug)]
pub struct Req {
    pub arrival_ms: T,
    pub prompt_len: i64,
    pub output_len: i64,
    pub num_computed: i64,
    pub generated: i64,
    pub prefill_done: bool,
    pub status: Status,
    pub admit_ms: T,
    pub first_token_ms: T,
    pub finish_ms: T,
    pub last_emit_ms: T,
    /// `_Req.reserved_kv`, which does not change during a run.
    pub reserved_kv: i64,
    /// The request's own `think_ms`, if it has one.
    pub think_ms: Option<f64>,
    /// Values appended to `itls` during the run, as indices into
    /// [`Outcome::pool`]. Python appends one object to many lists (a decode
    /// stretch's gaps go to every sequence in the batch); so does this.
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
}

#[derive(Clone, Debug)]
pub struct Params {
    pub clients: i64,
    pub closed_loop: bool,
    pub think_ms: f64,
    pub max_running: i64,
    pub token_budget: i64,
    pub long_prefill: i64,
    pub max_model_len: i64,
    pub spec_k: i64,
    pub accept: f64,
    pub spec_rates: Option<Vec<f64>>,
    pub q_len: i64,
    pub kv_pool: i64,
    pub input_len: i64,
    pub horizon: f64,
    pub max_steps: i64,
    pub prefill_exclusive: bool,
    pub new_seqs_per_step: i64,
    pub fast_decode: bool,
}

/// The locals of `simulate_once` the code after the loop goes on to use.
#[derive(Debug)]
pub struct Outcome {
    pub now: T,
    pub busy_ms: T,
    pub steps: i64,
    pub stalled: i64,
    pub kv_used: i64,
    /// Every time value that ends up in a list: one entry per Python object.
    pub pool: Vec<T>,
    /// `(index into pool, waiting depth)`
    pub backlog: Vec<(u32, i64)>,
    pub pk_steps: i128,
    pub pk_batch: i128,
    pub pk_maxbatch: i64,
    pub pk_prefill_reqs: i128,
    pub pk_decode_reqs: i128,
    pub pk_qtokens: i128,
    pub pk_prefill_steps: i128,
    pub pk_kv_peak: i64,
    pub pk_kv_sum: i128,
    pub done: Vec<usize>,
    pub running: Vec<usize>,
    pub waiting: Vec<usize>,
}

impl Outcome {
    fn new() -> Outcome {
        Outcome {
            now: T::float(0.0),
            busy_ms: T::float(0.0),
            steps: 0,
            stalled: 0,
            kv_used: 0,
            pool: Vec::new(),
            backlog: Vec::new(),
            pk_steps: 0,
            pk_batch: 0,
            pk_maxbatch: 0,
            pk_prefill_reqs: 0,
            pk_decode_reqs: 0,
            pk_qtokens: 0,
            pk_prefill_steps: 0,
            pk_kv_peak: 0,
            pk_kv_sum: 0,
            done: Vec::new(),
            running: Vec::new(),
            waiting: Vec::new(),
        }
    }

    /// Record one more Python object and return its index.
    #[inline]
    fn keep(&mut self, t: T) -> Option<u32> {
        let id = u32::try_from(self.pool.len()).ok()?;
        self.pool.push(t);
        Some(id)
    }
}

/// `(arrival, position)` ordered the way `heapq` orders the Python tuples.
/// Positions are unique, so the order is total and any heap pops the same
/// sequence.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Due(pub(crate) f64, pub(crate) usize);

impl Eq for Due {}

impl PartialOrd for Due {
    fn partial_cmp(&self, o: &Due) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Due {
    fn cmp(&self, o: &Due) -> Ordering {
        // Arrivals are never NaN (checked where they are produced).
        self.0
            .partial_cmp(&o.0)
            .unwrap_or(Ordering::Equal)
            .then(self.1.cmp(&o.1))
    }
}

/// Python `int(a / b)` for two non-negative ints with `b > 0`.
#[inline]
pub(crate) fn int_div(a: i64, b: i64) -> Option<i64> {
    if !(0..EXACT).contains(&a) || b <= 0 || b >= EXACT {
        return None;
    }
    Some((a as f64 / b as f64) as i64)
}

/// `des._sample_accepted(rng, k, accept, cap, rates)`, with `random` standing
/// for `rng.random`.
pub(crate) fn sample_accepted_with(
    mut random: impl FnMut() -> Option<f64>,
    k: i64,
    accept: f64,
    rates: Option<&[f64]>,
    cap: i64,
) -> Option<i64> {
    if k <= 0 {
        return Some(if cap > 0 { cap.min(1) } else { 1 });
    }
    let mut accepted: i64 = 1;
    if let Some(rates) = rates {
        for r in rates.iter().take(k as usize) {
            if random()? < *r {
                accepted += 1;
            } else {
                break;
            }
        }
    } else if accept >= 1.0 {
        accepted = k + 1;
    } else {
        for _ in 0..k {
            if random()? < accept {
                accepted += 1;
            } else {
                break;
            }
        }
    }
    Some(accepted.min(if cap > 0 { cap } else { accepted }).max(1))
}

fn sample_accepted<H: Host>(host: &mut H, p: &Params, cap: i64) -> Option<i64> {
    sample_accepted_with(
        || host.random(),
        p.spec_k,
        p.accept,
        p.spec_rates.as_deref(),
        cap,
    )
}

/// The nested `_schedule_tokens(r, budget)`.
#[inline]
fn schedule_tokens(r: &Req, budget: f64, p: &Params) -> i64 {
    if r.prefill_done {
        // decode: compute q_len speculative tokens (>=1) if not finished
        if r.generated >= r.output_len {
            return 0;
        }
        return if budget >= 1.0 {
            (p.q_len as f64).min(budget) as i64
        } else {
            0
        };
    }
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

/// Run the loop over `reqs` (the sorted `pending` list). `None` when it has
/// to be left to Python; `reqs` is then in an unspecified state.
pub fn run<H: Host>(reqs: &mut [Req], p: &Params, host: &mut H) -> Option<Outcome> {
    let n = reqs.len();
    let inf = f64::INFINITY;
    let mut out = Outcome::new();

    let mut next_arrival = if p.closed_loop { n } else { 0 };
    let mut next_unissued = if p.closed_loop { p.clients as usize } else { n };
    let mut arrivals_heap: BinaryHeap<Reverse<Due>> = BinaryHeap::new();
    if p.closed_loop {
        for (i, r) in reqs.iter().enumerate().take(p.clients as usize) {
            arrivals_heap.push(Reverse(Due(r.arrival_ms.v, i)));
        }
    }
    let mut waiting: VecDeque<usize> = VecDeque::new();
    let mut running: Vec<usize> = Vec::new();
    let mut kv_used: i64 = 0;
    let mut now = T::float(0.0);
    let mut busy_ms = T::float(0.0);
    let mut steps: i64 = 0;
    let mut fast_wait: i64 = 0;
    let mut fast_miss: i64 = 0;
    let mut scheduled: Vec<(usize, i64, bool, i64)> = Vec::new();
    let q_len = p.q_len;
    let max_running = p.max_running;

    while out.done.len() < n && steps < p.max_steps && now.v < p.horizon {
        steps += 1;
        // 1) Ingest arrivals due by ``now`` into the FCFS waiting queue.
        while next_arrival < n && reqs[next_arrival].arrival_ms.v <= now.v + 1e-9 {
            waiting.push_back(next_arrival);
            next_arrival += 1;
        }
        while let Some(Reverse(Due(t, i))) = arrivals_heap.peek().copied() {
            if !(t <= now.v + 1e-9) {
                break;
            }
            arrivals_heap.pop();
            waiting.push_back(i);
        }

        // 2) Nothing resident and nothing waiting -> jump to the next arrival.
        if running.is_empty() && waiting.is_empty() {
            // The heap holds each request's own arrival object.
            let mut nxt: Option<T> = arrivals_heap.peek().map(|d| reqs[d.0 .1].arrival_ms);
            if next_arrival < n && reqs[next_arrival].arrival_ms.v.is_finite() {
                let a = reqs[next_arrival].arrival_ms;
                nxt = Some(match nxt {
                    Some(t) if !(a.v < t.v) => t,
                    _ => a,
                });
            }
            if let Some(t) = nxt {
                if t.v > now.v {
                    now = t;
                }
                continue;
            }
            break;
        }

        // 2b) A stretch of decode-only steps over an unchanged batch.
        if fast_wait > 0 {
            fast_wait -= 1;
        } else if p.fast_decode
            && !running.is_empty()
            && reqs[*running.last()?].prefill_done
            && (waiting.is_empty() || running.len() as i64 >= max_running)
        {
            let nb = running.len() as i64;
            let mut room = 0.0f64;
            let mut ctx_sum: i64 = 0;
            if p.token_budget <= 0 || p.token_budget >= nb * q_len {
                room = inf;
                for &ri in &running {
                    let r = &reqs[ri];
                    if !r.prefill_done {
                        room = 0.0;
                        break;
                    }
                    let left = (r.output_len - r.generated) as f64;
                    if left < room {
                        room = left;
                    }
                    ctx_sum += r.prompt_len + r.generated;
                }
            }
            if room <= q_len as f64 {
                fast_miss += 1;
                fast_wait = (fast_miss - 1).min(16);
            } else {
                fast_miss = 0;
                let mut t_evt = if next_arrival < n {
                    reqs[next_arrival].arrival_ms.v
                } else {
                    inf
                };
                if let Some(Reverse(Due(t, _))) = arrivals_heap.peek() {
                    if *t < t_evt {
                        t_evt = *t;
                    }
                }
                let nwait = waiting.len() as i64;
                let mut took: i64 = 0;
                if p.spec_k <= 0 {
                    let mut gaps: Vec<u32> = Vec::new();
                    let mut first_dt = T::float(0.0);
                    let mut first_now = T::float(0.0);
                    loop {
                        let step_dt = host.decode_step(nb, int_div(ctx_sum, nb)?)?;
                        let before = now;
                        now = now.add(step_dt);
                        busy_ms = busy_ms.add(step_dt);
                        if took == 0 {
                            first_dt = step_dt;
                            first_now = now;
                        } else {
                            gaps.push(out.keep(now.sub(before))?);
                        }
                        took += 1;
                        ctx_sum += nb;
                        room -= 1.0;
                        let stamp = out.keep(now)?;
                        out.backlog.push((stamp, nwait));
                        out.pk_kv_sum += kv_used as i128;
                        if room <= q_len as f64
                            || steps >= p.max_steps
                            || !(now.v < p.horizon)
                            || t_evt <= now.v + 1e-9
                        {
                            break;
                        }
                        steps += 1;
                    }
                    // ``first_dt`` is one object however many sequences get it.
                    let mut first_dt_id: Option<u32> = None;
                    for &ri in &running {
                        let last = reqs[ri].last_emit_ms;
                        let first = if last.v >= 0.0 {
                            out.keep(first_now.sub(last))?
                        } else {
                            match first_dt_id {
                                Some(id) => id,
                                None => {
                                    let id = out.keep(first_dt)?;
                                    first_dt_id = Some(id);
                                    id
                                }
                            }
                        };
                        let r = &mut reqs[ri];
                        r.itls.push(first);
                        r.itls.extend_from_slice(&gaps);
                        r.generated += took;
                        r.last_emit_ms = now;
                    }
                } else {
                    loop {
                        let step_dt = host.decode_step(nb, int_div(ctx_sum, nb)?)?;
                        now = now.add(step_dt);
                        busy_ms = busy_ms.add(step_dt);
                        room = inf;
                        for &ri in &running {
                            let mut left = reqs[ri].output_len - reqs[ri].generated;
                            let acc = sample_accepted(host, p, left)?;
                            let r = &mut reqs[ri];
                            r.generated += acc;
                            let gap = if r.last_emit_ms.v >= 0.0 {
                                now.sub(r.last_emit_ms)
                            } else {
                                step_dt
                            };
                            r.last_emit_ms = now;
                            let per_tok = out.keep(gap.div_int(acc))?;
                            r.itls.extend(std::iter::repeat_n(per_tok, acc as usize));
                            ctx_sum += acc;
                            left -= acc;
                            if (left as f64) < room {
                                room = left as f64;
                            }
                        }
                        took += 1;
                        let stamp = out.keep(now)?;
                        out.backlog.push((stamp, nwait));
                        out.pk_kv_sum += kv_used as i128;
                        if room <= q_len as f64
                            || steps >= p.max_steps
                            || !(now.v < p.horizon)
                            || t_evt <= now.v + 1e-9
                        {
                            break;
                        }
                        steps += 1;
                    }
                }
                out.pk_steps += took as i128;
                out.pk_batch += (nb as i128) * (took as i128);
                out.pk_maxbatch = out.pk_maxbatch.max(nb);
                out.pk_decode_reqs += (nb as i128) * (took as i128);
                out.pk_qtokens += (nb as i128) * (q_len as i128) * (took as i128);
                out.pk_kv_peak = out.pk_kv_peak.max(kv_used);
                continue;
            }
        }

        // 3) Build the step: Phase 1 (running) then Phase 2 (admit), sharing the
        //    per-step token budget. ``scheduled`` = (req, q, is_prefill, kv_start).
        let mut budget = if p.token_budget > 0 {
            p.token_budget as f64
        } else {
            inf
        };
        scheduled.clear();
        let admit_cap: i64 = if p.new_seqs_per_step > 0 {
            p.new_seqs_per_step
        } else {
            1 << 30
        };
        let mut admitted: i64 = 0;

        // Phase 0 -- exclusive prefill.
        let mut prefill_step = false;
        if p.prefill_exclusive {
            for &ri in &running {
                let r = &reqs[ri];
                if r.prefill_done || budget < 1.0 {
                    continue;
                }
                let q = schedule_tokens(r, budget, p);
                if q > 0 {
                    scheduled.push((ri, q, true, r.kv_len()));
                    budget -= q as f64;
                    prefill_step = true;
                }
            }
            while !waiting.is_empty()
                && (running.len() as i64) < max_running
                && budget >= 1.0
                && admitted < admit_cap
            {
                let hi = *waiting.front()?;
                let head = &mut reqs[hi];
                if p.kv_pool > 0 && kv_used + head.reserved_kv > p.kv_pool {
                    break;
                }
                let q = schedule_tokens(head, budget, p);
                if q <= 0 {
                    break;
                }
                waiting.pop_front();
                head.status = Status::Running;
                head.admit_ms = now;
                running.push(hi);
                kv_used += head.reserved_kv;
                scheduled.push((hi, q, true, head.kv_len()));
                budget -= q as f64;
                admitted += 1;
                prefill_step = true;
            }
        }

        // Phase 1 -- already-running requests.
        if !prefill_step {
            for &ri in &running {
                let r = &reqs[ri];
                let q = schedule_tokens(r, budget, p);
                if q <= 0 {
                    continue;
                }
                scheduled.push((ri, q, !r.prefill_done, r.kv_len()));
                budget -= q as f64;
            }
        }

        // Phase 2 -- admit new waiting requests (full-ISL KV reservation gate).
        while !p.prefill_exclusive
            && !waiting.is_empty()
            && (running.len() as i64) < max_running
            && budget >= 1.0
            && admitted < admit_cap
        {
            let ci = *waiting.front()?;
            let cand = &mut reqs[ci];
            if p.kv_pool > 0 && kv_used + cand.reserved_kv > p.kv_pool {
                break; // head-of-line block until KV frees up
            }
            let q = schedule_tokens(cand, budget, p);
            if q <= 0 {
                break;
            }
            waiting.pop_front();
            cand.status = Status::Running;
            cand.admit_ms = now;
            running.push(ci);
            kv_used += cand.reserved_kv;
            scheduled.push((ci, q, true, cand.kv_len()));
            budget -= q as f64;
            admitted += 1;
        }

        if scheduled.is_empty() {
            // Budget/KV starved this step with nothing runnable; advance to the
            // next arrival if possible, else we are stuck (bound will trip).
            if let Some(Reverse(Due(_, i))) = arrivals_heap.peek() {
                now = reqs[*i].arrival_ms;
                continue;
            }
            if next_arrival < n {
                now = reqs[next_arrival].arrival_ms;
                continue;
            }
            out.stalled = (running.len() + waiting.len()) as i64;
            break;
        }

        // 4) Step duration from the cost kernel (composition -> time).
        let mut num_pref: i64 = 0;
        let mut num_decode: i64 = 0;
        let mut prefill_q: i64 = 0;
        let mut pref_kv_sum: i64 = 0;
        let mut dec_kv_sum: i64 = 0;
        for &(_, q, is_prefill, kv) in &scheduled {
            if is_prefill {
                num_pref += 1;
                prefill_q += q;
                pref_kv_sum += kv + q;
            } else {
                num_decode += 1;
                dec_kv_sum += kv;
            }
            if prefill_q >= EXACT || pref_kv_sum >= EXACT || dec_kv_sum >= EXACT {
                return None;
            }
        }
        let decode_ctx = if num_decode > 0 {
            int_div(dec_kv_sum, num_decode)?
        } else {
            p.input_len
        };
        let step_dt = if prefill_q > 0 {
            let prefill_kv = int_div(pref_kv_sum, num_pref)?;
            host.mixed_step(num_decode, prefill_q, decode_ctx, prefill_kv, num_pref)?
        } else {
            host.decode_step(num_decode, decode_ctx)?
        };

        // 5) Advance the clock.
        now = now.add(step_dt);
        busy_ms = busy_ms.add(step_dt);

        // 6) Apply the forward pass (prefill progress; decode commits w/ spec).
        for &(ri, q, _is_prefill, _kv) in &scheduled {
            if !reqs[ri].prefill_done {
                let r = &mut reqs[ri];
                r.num_computed += q;
                if r.num_computed >= r.prompt_len {
                    r.prefill_done = true;
                    r.first_token_ms = now;
                    r.generated = 1; // last prefill chunk emits token 1
                    r.last_emit_ms = now;
                    if r.generated >= r.output_len {
                        r.status = Status::Finished;
                        r.finish_ms = now;
                    }
                }
            } else {
                let cap = reqs[ri].output_len - reqs[ri].generated;
                if cap <= 0 {
                    continue;
                }
                let acc = sample_accepted(host, p, cap)?;
                let r = &mut reqs[ri];
                r.generated += acc;
                let gap = if r.last_emit_ms.v >= 0.0 {
                    now.sub(r.last_emit_ms)
                } else {
                    step_dt
                };
                r.last_emit_ms = now;
                let per_tok = out.keep(gap.div_int(acc))?;
                r.itls.extend(std::iter::repeat_n(per_tok, acc as usize));
                if r.generated >= r.output_len {
                    r.status = Status::Finished;
                    r.finish_ms = now;
                }
            }
        }

        // 7) Retire finished requests, free their KV reservation. Under a closed
        //    load the freed client slot immediately submits its next request.
        let mut still: Vec<usize> = Vec::with_capacity(running.len());
        for &ri in &running {
            if reqs[ri].status == Status::Finished {
                kv_used -= reqs[ri].reserved_kv;
                out.done.push(ri);
                if p.closed_loop && next_unissued < n {
                    let nxt = &mut reqs[next_unissued];
                    // A think time is a plain number: the sum takes the clock's type.
                    nxt.arrival_ms = now.add(T::float(nxt.think_ms.unwrap_or(p.think_ms)));
                    if nxt.arrival_ms.v.is_nan() {
                        return None;
                    }
                    arrivals_heap.push(Reverse(Due(nxt.arrival_ms.v, next_unissued)));
                    next_unissued += 1;
                }
            } else {
                still.push(ri);
            }
        }
        running = still;

        // 8) Bookkeeping: waiting depth + packing stats.
        let stamp = out.keep(now)?;
        out.backlog.push((stamp, waiting.len() as i64));
        let bs = scheduled.len() as i64;
        out.pk_steps += 1;
        out.pk_batch += bs as i128;
        out.pk_maxbatch = out.pk_maxbatch.max(bs);
        out.pk_prefill_reqs += num_pref as i128;
        out.pk_decode_reqs += num_decode as i128;
        out.pk_qtokens += prefill_q as i128 + (num_decode as i128) * (q_len as i128);
        out.pk_prefill_steps += (num_pref > 0) as i128;
        out.pk_kv_peak = out.pk_kv_peak.max(kv_used);
        out.pk_kv_sum += kv_used as i128;
    }

    out.now = now;
    out.busy_ms = busy_ms;
    out.steps = steps;
    out.kv_used = kv_used;
    out.running = running;
    out.waiting = waiting.into_iter().collect();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cost model with no Python behind it: a step costs a millisecond per
    /// decode plus a microsecond per prefill token.
    struct Flat {
        calls: u64,
    }

    impl Host for Flat {
        fn decode_step(&mut self, batch: i64, _ctx: i64) -> Option<T> {
            self.calls += 1;
            Some(T {
                v: batch as f64,
                np: true,
            })
        }
        fn mixed_step(&mut self, d: i64, tok: i64, _c: i64, _k: i64, _r: i64) -> Option<T> {
            self.calls += 1;
            Some(T::float(d as f64 + tok as f64 * 1e-3))
        }
        fn random(&mut self) -> Option<f64> {
            Some(0.25)
        }
    }

    fn req(arrival_ms: f64, prompt_len: i64, output_len: i64) -> Req {
        Req {
            arrival_ms: T::float(arrival_ms),
            prompt_len,
            output_len,
            num_computed: 0,
            generated: 0,
            prefill_done: false,
            status: Status::Waiting,
            admit_ms: T::float(-1.0),
            first_token_ms: T::float(-1.0),
            finish_ms: T::float(-1.0),
            last_emit_ms: T::float(-1.0),
            reserved_kv: prompt_len + output_len,
            think_ms: None,
            itls: Vec::new(),
        }
    }

    fn params(n: usize) -> Params {
        Params {
            clients: 0,
            closed_loop: false,
            think_ms: 0.0,
            max_running: 4,
            token_budget: 0,
            long_prefill: 0,
            max_model_len: 1 << 20,
            spec_k: 0,
            accept: 0.0,
            spec_rates: None,
            q_len: 1,
            kv_pool: 0,
            input_len: 128,
            horizon: f64::INFINITY,
            max_steps: (n as i64) * 4096,
            prefill_exclusive: false,
            new_seqs_per_step: 0,
            fast_decode: true,
        }
    }

    #[test]
    fn every_request_finishes_with_all_its_tokens() {
        let mut reqs: Vec<Req> = (0..10).map(|i| req(i as f64 * 3.0, 128, 16 + i)).collect();
        let p = params(reqs.len());
        let out = run(&mut reqs, &p, &mut Flat { calls: 0 }).unwrap();
        assert_eq!(out.done.len(), 10);
        assert!(out.running.is_empty() && out.waiting.is_empty());
        assert_eq!(out.kv_used, 0);
        for r in &reqs {
            assert_eq!(r.status, Status::Finished);
            assert_eq!(r.generated, r.output_len);
            // Token 1 comes with the last prefill chunk; each later one has a gap.
            assert_eq!(r.itls.len() as i64, r.output_len - 1);
            assert!(r.finish_ms.v >= r.first_token_ms.v && r.first_token_ms.v >= r.admit_ms.v);
        }
        // Every list entry refers to a recorded object.
        let most = reqs.iter().flat_map(|r| r.itls.iter()).max().unwrap();
        assert!((*most as usize) < out.pool.len());
    }

    #[test]
    fn fast_decode_stretch_changes_nothing() {
        for closed in [false, true] {
            let build = || -> Vec<Req> {
                (0..24)
                    .map(|i| {
                        let arrival = if closed {
                            if i < 6 {
                                0.0
                            } else {
                                f64::INFINITY
                            }
                        } else {
                            i as f64 * 40.0
                        };
                        req(arrival, 64 + 8 * i, 40 + (i * 7) % 23)
                    })
                    .collect()
            };
            let mut p = params(24);
            p.closed_loop = closed;
            p.clients = if closed { 6 } else { 0 };
            p.max_running = 6;
            let mut slow = build();
            let mut fast = build();
            p.fast_decode = false;
            let a = run(&mut slow, &p, &mut Flat { calls: 0 }).unwrap();
            p.fast_decode = true;
            let b = run(&mut fast, &p, &mut Flat { calls: 0 }).unwrap();
            assert_eq!(a.done, b.done);
            assert_eq!(a.now.v.to_bits(), b.now.v.to_bits());
            assert_eq!(a.now.np, b.now.np);
            assert_eq!(a.busy_ms.v.to_bits(), b.busy_ms.v.to_bits());
            assert_eq!(a.pk_steps, b.pk_steps);
            assert_eq!(a.pk_qtokens, b.pk_qtokens);
            for (x, y) in slow.iter().zip(&fast) {
                assert_eq!(x.finish_ms.v.to_bits(), y.finish_ms.v.to_bits());
                assert_eq!(x.finish_ms.np, y.finish_ms.np);
                let values = |r: &Req, o: &Outcome| -> Vec<(u64, bool)> {
                    r.itls
                        .iter()
                        .map(|&i| (o.pool[i as usize].v.to_bits(), o.pool[i as usize].np))
                        .collect()
                };
                assert_eq!(values(x, &a), values(y, &b));
            }
        }
    }

    #[test]
    fn kv_pool_blocks_the_head_of_the_queue() {
        let mut reqs: Vec<Req> = (0..6).map(|_| req(0.0, 100, 10)).collect();
        let mut p = params(6);
        p.kv_pool = 250; // two requests' reservations fit, three do not
        let out = run(&mut reqs, &p, &mut Flat { calls: 0 }).unwrap();
        assert_eq!(out.done.len(), 6);
        assert_eq!(out.pk_kv_peak, 220);
        assert!(out.pk_maxbatch <= 2);
    }

    #[test]
    fn gives_up_when_the_cost_model_does() {
        struct Broken;
        impl Host for Broken {
            fn decode_step(&mut self, _: i64, _: i64) -> Option<T> {
                None
            }
            fn mixed_step(&mut self, _: i64, _: i64, _: i64, _: i64, _: i64) -> Option<T> {
                Some(T::float(1.0))
            }
            fn random(&mut self) -> Option<f64> {
                None
            }
        }
        let mut reqs = vec![req(0.0, 8, 8)];
        assert!(run(&mut reqs, &params(1), &mut Broken).is_none());
    }

    #[test]
    fn int_div_matches_python_truncation() {
        assert_eq!(int_div(7, 2), Some(3));
        assert_eq!(int_div(0, 5), Some(0));
        assert_eq!(
            int_div(9_007_199_254_740_991, 1),
            Some(9_007_199_254_740_991)
        );
        assert_eq!(int_div(EXACT, 1), None);
        assert_eq!(int_div(5, 0), None);
        assert_eq!(int_div(-1, 2), None);
    }
}
