///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Port of `moe_mlp._sample_busiest_rank_load`: a Monte-Carlo top-k router.
//!
//! The Python draws, per trial, a `(tokens, num_experts)` matrix of uniforms
//! from `numpy.random.default_rng(1234 + 31 * tokens + ep)`, turns them into
//! Gumbel-perturbed scores `g = logw - log(-log(u))`, takes each row's `topk`
//! largest scores with `argpartition`, and histograms the chosen experts per
//! EP rank. Only the *set* of chosen experts per row reaches the result, and
//! every later step is integer counting followed by a handful of exact
//! divisions, so the port is bit-identical provided each row's top-k set is.
//!
//! The uniforms are regenerated exactly (see `pcg64.rs`). The set is decided
//! without relying on any logarithm's last bits:
//!
//! * with no skew, `g` is a strictly increasing function of `u`, so the top-k
//!   set by `g` is the top-k set by `u` -- decided on the raw 53-bit integers;
//! * with skew, `g` is computed here in doubles.
//!
//! In both cases the call is declined (Python runs instead) unless the k-th
//! and (k+1)-th candidates are separated by far more than any rounding error
//! either implementation can have: a gap of 2^-36 in `u` (at least
//! e * 2^-36 > 3e-11 in `g`, because dg/du = 1 / (u * -ln u) >= e), or 1e-10
//! in `g`. The rounding error of `g` is below 1e-13 for any logarithm good to
//! a thousand ulps. A near-tie at the boundary would make the answer depend
//! on numpy's introselect internals; that is exactly what is declined. A
//! uniform of exactly 0 (numpy would warn on `log(0)`) is declined too.

use crate::pcg64::Pcg64;

/// Largest `num_experts` handled: the expert index is packed into the low 11
/// bits of the 64-bit sort key next to the 53 random bits.
const MAX_EXPERTS: usize = 1 << 11;
const IDX_MASK: u64 = (1 << 11) - 1;
/// Minimum separation of the k-th and (k+1)-th uniforms, in units of 2^-53.
const MIN_GAP_53: u64 = 1 << 17;
/// Minimum separation of the k-th and (k+1)-th scores when skew is on.
const MIN_GAP_G: f64 = 1.0e-10;
/// Above this many kept candidates, select with a partition instead of an
/// insertion buffer.
const SMALL_TOP: usize = 24;

/// One trial's integer summary.
#[derive(Clone, Copy, Default)]
struct Trial {
    n_max: u64,
    d_max: u64,
    d_sum: u64,
}

struct Shape {
    num_experts: usize,
    topk: usize,
    ep: usize,
    tokens: usize,
}

/// Rows generated side by side. PCG64's state update is one long dependency
/// chain; running several rows' generators interleaved (each jumped to its
/// row's position in the single numpy stream) lets the CPU overlap them.
const LANES: usize = 4;

/// Keep the `top.len()` largest of `keys`, ascending, in `top`.
#[inline]
fn largest(keys: &[u64], top: &mut [u64]) {
    let keep = top.len();
    let mut filled = 0usize;
    for &key in keys {
        if filled < keep {
            let mut pos = filled;
            while pos > 0 && top[pos - 1] > key {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = key;
            filled += 1;
        } else if key > top[0] {
            let mut pos = 0;
            while pos + 1 < keep && top[pos + 1] < key {
                top[pos] = top[pos + 1];
                pos += 1;
            }
            top[pos] = key;
        }
    }
}

/// Scratch space for one worker.
struct Scratch {
    /// `LANES` rows of sort keys: 53 random bits, then the expert index.
    keys: Vec<u64>,
    /// Keys above the pre-filter threshold.
    candidates: Vec<u64>,
    top: Vec<u64>,
    counts: Vec<u32>,
}

/// Count one row's top-k experts into `scratch.counts`, uniform router.
/// Returns `false` to decline (near-tie at the top-k boundary).
#[inline]
fn count_row(shape: &Shape, row: usize, threshold: u64, scratch: &mut Scratch) -> bool {
    let n = shape.num_experts;
    let k = shape.topk;
    let keys = &mut scratch.keys[row * n..(row + 1) * n];
    let keep = scratch.top.len();
    if keep <= SMALL_TOP {
        // Pre-filter: the `keep` largest are all above `threshold` whenever
        // at least `keep` keys are, which is the usual case; selecting among
        // those few is then exact and much cheaper than scanning the row.
        let top = &mut scratch.top[..];
        let mut found = 0usize;
        if threshold != 0 {
            let candidates = &mut scratch.candidates[..];
            for &key in keys.iter() {
                candidates[found] = key;
                found += (key >= threshold) as usize;
            }
        }
        if found >= keep {
            largest(&scratch.candidates[..found], top);
        } else {
            largest(keys, top);
        }
        let chosen = if k < n {
            // top[0] is the (k+1)-th largest, top[1] the k-th.
            if (top[1] >> 11) - (top[0] >> 11) <= MIN_GAP_53 {
                return false;
            }
            &top[1..]
        } else {
            &top[..]
        };
        for key in chosen {
            scratch.counts[(key & IDX_MASK) as usize] += 1;
        }
    } else {
        if k < n {
            // Descending: the k largest end up in keys[..k].
            keys.select_nth_unstable_by(k - 1, |a, b| b.cmp(a));
            let kth = keys[k - 1] >> 11;
            let next = keys[k..].iter().copied().max().unwrap_or(0) >> 11;
            if kth - next <= MIN_GAP_53 {
                return false;
            }
        }
        for key in &keys[..k] {
            scratch.counts[(key & IDX_MASK) as usize] += 1;
        }
    }
    true
}

/// Run trials `[first, first + out.len())`. Returns `false` to decline.
fn run_trials(
    shape: &Shape,
    logw: Option<&[f64]>,
    mut rng: Pcg64,
    first: usize,
    out: &mut [Trial],
) -> bool {
    let n = shape.num_experts;
    let k = shape.topk;
    let local = n / shape.ep;
    rng.advance((first as u128) * (shape.tokens as u128) * (n as u128));

    let keep = (k + 1).min(n);
    let mut scratch = Scratch {
        keys: vec![0u64; n * LANES],
        candidates: vec![0u64; n + 1],
        top: vec![0u64; keep],
        counts: vec![0u32; n],
    };
    let mut scores: Vec<(f64, u32)> = Vec::new();
    if logw.is_some() {
        scores.resize(n, (0.0, 0));
    }
    // Expect about 3 * keep keys above the threshold; no pre-filter when that
    // would be most of the row anyway.
    let threshold: u64 = if 4 * keep < n {
        let above = (3 * keep) as u128;
        let cut = (1u128 << 53) - ((above << 53) / n as u128);
        (cut as u64) << 11
    } else {
        0
    };
    let row_jump = rng.jump_coefficients(n as u128);

    for trial in out.iter_mut() {
        scratch.counts.iter_mut().for_each(|c| *c = 0);
        match logw {
            None => {
                let mut done = 0usize;
                while done < shape.tokens {
                    let lanes = LANES.min(shape.tokens - done);
                    let mut zero = false;
                    if lanes == LANES {
                        let mut g0 = rng;
                        let mut g1 = g0.jumped(row_jump);
                        let mut g2 = g1.jumped(row_jump);
                        let mut g3 = g2.jumped(row_jump);
                        let (r0, rest) = scratch.keys.split_at_mut(n);
                        let (r1, rest) = rest.split_at_mut(n);
                        let (r2, r3) = rest.split_at_mut(n);
                        for j in 0..n {
                            let (v0, v1, v2, v3) =
                                (g0.next_53(), g1.next_53(), g2.next_53(), g3.next_53());
                            zero |= (v0 == 0) | (v1 == 0) | (v2 == 0) | (v3 == 0);
                            r0[j] = (v0 << 11) | j as u64;
                            r1[j] = (v1 << 11) | j as u64;
                            r2[j] = (v2 << 11) | j as u64;
                            r3[j] = (v3 << 11) | j as u64;
                        }
                        rng = g3; // now at the start of the next block
                    } else {
                        for row in 0..lanes {
                            for (j, slot) in
                                scratch.keys[row * n..(row + 1) * n].iter_mut().enumerate()
                            {
                                let v = rng.next_53();
                                zero |= v == 0;
                                *slot = (v << 11) | j as u64;
                            }
                        }
                    }
                    if zero {
                        return false; // log(0): numpy warns
                    }
                    for row in 0..lanes {
                        if !count_row(shape, row, threshold, &mut scratch) {
                            return false;
                        }
                    }
                    done += lanes;
                }
            }
            Some(logw) => {
                for _ in 0..shape.tokens {
                    let mut zero = false;
                    for (j, slot) in scores.iter_mut().enumerate() {
                        let u = rng.next_double();
                        zero |= u == 0.0;
                        *slot = (logw[j] - (-u.ln()).ln(), j as u32);
                    }
                    if zero || scores.iter().any(|s| !s.0.is_finite()) {
                        return false;
                    }
                    if k < n {
                        scores.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
                        let kth = scores[k - 1].0;
                        let next = scores[k..]
                            .iter()
                            .map(|s| s.0)
                            .fold(f64::NEG_INFINITY, f64::max);
                        if !(kth - next > MIN_GAP_G) {
                            return false;
                        }
                    }
                    for s in &scores[..k] {
                        scratch.counts[s.1 as usize] += 1;
                    }
                }
            }
        }
        let mut t = Trial::default();
        for rank in scratch.counts.chunks_exact(local) {
            let routed: u64 = rank.iter().map(|&c| c as u64).sum();
            let distinct = rank.iter().filter(|&&c| c > 0).count() as u64;
            t.n_max = t.n_max.max(routed);
            t.d_max = t.d_max.max(distinct);
            t.d_sum += distinct;
        }
        *trial = t;
    }
    true
}

/// `_sample_busiest_rank_load(num_experts, topk, ep, tokens, skew)`.
///
/// Returns `(rows, experts)` as doubles (both `numpy.float64` in Python), or
/// `None` to decline.
pub fn sample(
    num_experts: i64,
    topk: i64,
    ep: i64,
    tokens: i64,
    skew: f64,
    threads: usize,
) -> Option<(f64, f64)> {
    if !(1..=MAX_EXPERTS as i64).contains(&num_experts)
        || !(1..=num_experts).contains(&topk)
        || ep < 1
        || num_experts % ep != 0
        || !(1..=(1 << 24)).contains(&tokens)
        || !skew.is_finite()
    {
        return None;
    }
    // rng = np.random.default_rng(1234 + 31 * tokens + ep)
    let seed = 1234u64
        .checked_add(31u64.checked_mul(tokens as u64)?)?
        .checked_add(ep as u64)?;
    // trials = max(8, min(256, 32768 // max(1, tokens)))
    let trials = 8.max(256.min(32768 / tokens.max(1))) as usize;
    let shape = Shape {
        num_experts: num_experts as usize,
        topk: topk as usize,
        ep: ep as usize,
        tokens: tokens as usize,
    };
    // logw = -skew * np.log(np.arange(1, E + 1)) if skew > 0 else zeros
    let logw: Option<Vec<f64>> = if skew > 0.0 {
        Some(
            (1..=shape.num_experts)
                .map(|i| -skew * (i as f64).ln())
                .collect(),
        )
    } else {
        None
    };
    let rng = Pcg64::from_seed(seed);
    let mut results = vec![Trial::default(); trials];

    let rows_total = trials * shape.tokens;
    let workers = threads
        .clamp(1, trials)
        .min(if rows_total >= 4096 { usize::MAX } else { 1 });
    let ok = if workers <= 1 {
        run_trials(&shape, logw.as_deref(), rng, 0, &mut results)
    } else {
        let per = trials.div_ceil(workers);
        let shape = &shape;
        let logw = logw.as_deref();
        std::thread::scope(|scope| {
            let handles: Vec<_> = results
                .chunks_mut(per)
                .enumerate()
                .map(|(c, chunk)| scope.spawn(move || run_trials(shape, logw, rng, c * per, chunk)))
                .collect();
            // Join every worker before deciding: no short-circuit.
            let finished: Vec<bool> = handles
                .into_iter()
                .map(|h| h.join().unwrap_or(false))
                .collect();
            finished.iter().all(|&ok| ok)
        })
    };
    if !ok {
        return None;
    }

    // rows += n.max() / max(1e-9, n.mean()); experts likewise with d.
    // n.sum() is tokens * topk in every trial (each row picks topk experts);
    // numpy's mean is float64(sum) / count.
    let ep_f = shape.ep as f64;
    let n_mean = (shape.tokens * shape.topk) as f64 / ep_f;
    let n_den = if n_mean > 1.0e-9 { n_mean } else { 1.0e-9 };
    let mut rows = 0.0f64;
    let mut experts = 0.0f64;
    for t in &results {
        rows += t.n_max as f64 / n_den;
        let d_mean = t.d_sum as f64 / ep_f;
        let d_den = if d_mean > 1.0e-9 { d_mean } else { 1.0e-9 };
        experts += t.d_max as f64 / d_den;
    }
    let trials_f = trials as f64;
    Some((rows / trials_f, experts / trials_f))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_do_not_change_the_answer() {
        for &(e, k, ep, tokens, skew) in &[
            (256i64, 8i64, 8i64, 64i64, 0.0f64),
            (128, 4, 4, 512, 0.0),
            (32, 4, 8, 4096, 0.0),
            (64, 6, 8, 128, 0.5),
            (32, 20, 4, 256, 0.0),
        ] {
            let one = sample(e, k, ep, tokens, skew, 1);
            for threads in [2, 3, 8, 64] {
                assert_eq!(one, sample(e, k, ep, tokens, skew, threads));
            }
            assert!(one.is_some());
        }
    }

    #[test]
    fn selection_paths_agree() {
        // keep = topk + 1 on either side of SMALL_TOP must describe the same
        // model; cross-check the streaming path against the partition path by
        // comparing each with an independent brute-force count.
        fn brute(e: usize, k: usize, ep: usize, tokens: usize) -> (f64, f64) {
            let seed = 1234 + 31 * tokens as u64 + ep as u64;
            let trials = 8.max(256.min(32768 / tokens));
            let mut rng = Pcg64::from_seed(seed);
            let (mut rows, mut experts) = (0.0, 0.0);
            for _ in 0..trials {
                let mut counts = vec![0u64; e];
                for _ in 0..tokens {
                    let mut row: Vec<(u64, usize)> = (0..e).map(|j| (rng.next_53(), j)).collect();
                    row.sort_by_key(|item| std::cmp::Reverse(item.0));
                    for item in &row[..k] {
                        counts[item.1] += 1;
                    }
                }
                let local = e / ep;
                let n: Vec<u64> = counts.chunks(local).map(|c| c.iter().sum()).collect();
                let d: Vec<u64> = counts
                    .chunks(local)
                    .map(|c| c.iter().filter(|&&x| x > 0).count() as u64)
                    .collect();
                let n_mean = n.iter().sum::<u64>() as f64 / ep as f64;
                let d_mean = d.iter().sum::<u64>() as f64 / ep as f64;
                rows += *n.iter().max().unwrap() as f64 / n_mean;
                experts += *d.iter().max().unwrap() as f64 / d_mean;
            }
            (rows / trials as f64, experts / trials as f64)
        }
        for &(e, k, ep, tokens) in &[
            (256usize, 8usize, 8usize, 16usize),
            (64, 30, 8, 32),
            (64, 23, 4, 8),
            (64, 24, 4, 8),
            (16, 16, 4, 4),
            (8, 1, 2, 1),
        ] {
            let got = sample(e as i64, k as i64, ep as i64, tokens as i64, 0.0, 1);
            assert_eq!(got, Some(brute(e, k, ep, tokens)), "{e} {k} {ep} {tokens}");
        }
    }

    #[test]
    fn near_ties_at_the_boundary_are_declined() {
        let shape = Shape {
            num_experts: 8,
            topk: 2,
            ep: 2,
            tokens: 1,
        };
        let row = |values: [u64; 8]| -> (bool, Vec<u32>) {
            let mut scratch = Scratch {
                keys: vec![0; 8 * LANES],
                candidates: vec![0; 9],
                top: vec![0; 3],
                counts: vec![0; 8],
            };
            for (j, v) in values.iter().enumerate() {
                scratch.keys[j] = (v << 11) | j as u64;
            }
            let ok = count_row(&shape, 0, 0, &mut scratch);
            (ok, scratch.counts)
        };
        let big = 1u64 << 52;
        // Clear winner set {1, 4}.
        let (ok, counts) = row([5, big + 900_000, 7, 9, big, 11, 13, 1 << 30]);
        assert!(ok);
        assert_eq!(counts, vec![0, 1, 0, 0, 1, 0, 0, 0]);
        // Second and third differ by less than the guard gap: not ours to call.
        let (ok, _) = row([5, big + 900_000, 7, 9, big, 11, 13, big - 1000]);
        assert!(!ok);
        // Exactly at the guard gap is still declined; one past it is accepted.
        let (ok, _) = row([5, big + 900_000, 7, 9, big, 11, 13, big - MIN_GAP_53]);
        assert!(!ok);
        let (ok, _) = row([5, big + 900_000, 7, 9, big, 11, 13, big - MIN_GAP_53 - 1]);
        assert!(ok);
    }

    #[test]
    fn unsupported_shapes_are_declined() {
        assert_eq!(sample(0, 1, 1, 1, 0.0, 1), None);
        assert_eq!(sample(16, 0, 4, 8, 0.0, 1), None);
        assert_eq!(sample(16, 17, 4, 8, 0.0, 1), None);
        assert_eq!(sample(16, 2, 3, 8, 0.0, 1), None);
        assert_eq!(sample(16, 2, 4, 0, 0.0, 1), None);
        assert_eq!(sample(4096, 2, 4, 8, 0.0, 1), None);
        assert_eq!(sample(16, 2, 4, 8, f64::NAN, 1), None);
    }
}
