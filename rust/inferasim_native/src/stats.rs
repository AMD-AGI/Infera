///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! The latency statistics of `des.py`: `_dist` (mean, four percentiles and
//! the band around the 90th of one sample) and `_slope` (least-squares slope
//! of the backlog).
//!
//! A sample is a Python list whose items are `float` or `numpy.float64`,
//! often both: the clock is a `numpy.float64` until an arrival sets it. The
//! two types add differently inside the built-in `sum()` -- from CPython
//! 3.12 on, consecutive `float`s go through compensated (Neumaier) summation,
//! and from the first `numpy.float64` on it is plain left-to-right addition;
//! before 3.12 it is plain addition throughout -- and every result carries
//! the type Python arithmetic would have given it. `Sum` and the functions
//! below reproduce both, under the `Rule` of the interpreter they run in;
//! anything non-finite is left to Python, which would also have warned
//! about it.

use crate::des::T;
use std::hint::black_box;

extern "C" {
    /// libm `pow`, which both `float.__pow__` and numpy's scalar power call.
    fn pow(x: f64, y: f64) -> f64;
}

/// How the interpreter's built-in `sum()` adds consecutive `float`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// CPython 3.12 and later: Neumaier compensation.
    Compensated,
    /// CPython 3.11 and earlier: one addition per item.
    Plain,
}

/// The built-in `sum(iterable)` (start `0`) over `float` / `numpy.float64`
/// items, as CPython computes it under the given `Rule`.
#[derive(Clone, Copy)]
pub enum Sum {
    /// Nothing added yet: the running total is the int `0`.
    Start,
    /// Only `float`s so far: the total and its compensation term.
    Float { total: f64, comp: f64 },
    /// A `numpy.float64` has been added: plain addition from there on.
    Np(f64),
}

impl Sum {
    #[inline]
    pub fn add(&mut self, x: T, rule: Rule) {
        *self = match *self {
            // ``0 + x``: an int plus a float is that float (and -0.0 turns +0.0).
            Sum::Start if x.np => Sum::Np(0.0 + x.v),
            Sum::Start => Sum::Float {
                total: 0.0 + x.v,
                comp: 0.0,
            },
            Sum::Float { total, .. } if !x.np && rule == Rule::Plain => Sum::Float {
                total: total + x.v,
                comp: 0.0,
            },
            Sum::Float { total, comp } if !x.np => {
                let t = total + x.v;
                let comp = if total.abs() >= x.v.abs() {
                    comp + ((total - t) + x.v)
                } else {
                    comp + ((x.v - t) + total)
                };
                Sum::Float { total: t, comp }
            }
            Sum::Float { mut total, comp } => {
                // Leaving the float loop folds the compensation in first.
                if comp != 0.0 && comp.is_finite() {
                    total += comp;
                }
                Sum::Np(total + x.v)
            }
            Sum::Np(total) => Sum::Np(total + x.v),
        };
    }

    /// The sum, or `None` for no items (the int `0`) and non-finite totals.
    pub fn finish(self) -> Option<T> {
        let t = match self {
            Sum::Start => return None,
            Sum::Float { mut total, comp } => {
                if comp != 0.0 && comp.is_finite() {
                    total += comp;
                }
                T::float(total)
            }
            Sum::Np(total) => T { v: total, np: true },
        };
        t.v.is_finite().then_some(t)
    }
}

pub fn sum(items: &[T], rule: Rule) -> Option<T> {
    let mut s = Sum::Start;
    for x in items {
        s.add(*x, rule);
    }
    s.finish()
}

/// One of `_pct_sorted`'s results.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pct {
    /// The literal `0.0` of an empty sample.
    Zero,
    /// An element of the sample itself, by its index in the unsorted list.
    Item(usize),
    /// An interpolated value.
    Value(T),
}

/// `_dist`'s numbers: the mean, the 50th, 75th, 90th and 99th percentiles,
/// and the mean of the sorted values from rank 0.85 to rank 0.95. The mean
/// and the band are `None` for an empty sample, where they are the literal
/// `0.0`.
pub struct Dist {
    pub mean: Option<T>,
    pub pcts: [Pct; 4],
    pub band: Option<T>,
}

/// `_dist(xs)`; `None` when a result is not finite.
pub fn dist(xs: &[T], rule: Rule) -> Option<Dist> {
    // ``sorted(xs)``: a stable sort, so equal values (0.0 and -0.0 among
    // them) keep their order and each rank names one particular element.
    let mut order: Vec<(f64, u32)> = xs
        .iter()
        .enumerate()
        .map(|(i, x)| (x.v, i as u32))
        .collect();
    order.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite values"));
    let mean = if xs.is_empty() {
        None
    } else {
        let s = sum(xs, rule)?;
        let m = s.v / xs.len() as f64;
        if !m.is_finite() {
            return None;
        }
        Some(T { v: m, np: s.np })
    };
    let mut pcts = [Pct::Zero; 4];
    for (slot, p) in pcts.iter_mut().zip([0.50, 0.75, 0.90, 0.99]) {
        *slot = pct_sorted(xs, &order, p)?;
    }
    let band = if xs.is_empty() {
        None
    } else {
        Some(band_sorted(xs, &order, 0.85, 0.95, rule)?)
    };
    Some(Dist { mean, pcts, band })
}

/// `_band_sorted(s, lo, hi)` for a sample that is not empty, where `s` is
/// `xs` in the order `order` gives; `None` when the result is not finite.
fn band_sorted(xs: &[T], order: &[(f64, u32)], lo: f64, hi: f64, rule: Rule) -> Option<T> {
    let n = order.len();
    // a = int(len(s) * lo); b = max(a + 1, int(len(s) * hi))
    let a = (n as f64 * lo) as usize;
    let b = (a + 1).max((n as f64 * hi) as usize);
    // part = s[a:b] or s[-1:]
    let (a, b) = (a.min(n), b.min(n));
    let part = if a < b { &order[a..b] } else { &order[n - 1..] };
    // sum(part) / len(part)
    let mut total = Sum::Start;
    for (_, i) in part {
        total.add(xs[*i as usize], rule);
    }
    let total = total.finish()?;
    let v = total.v / part.len() as f64;
    v.is_finite().then_some(T { v, np: total.np })
}

/// `_pct_sorted(s, p)` where `s` is `xs` in the order `order` gives.
fn pct_sorted(xs: &[T], order: &[(f64, u32)], p: f64) -> Option<Pct> {
    let n = order.len();
    if n == 0 {
        return Some(Pct::Zero);
    }
    if n == 1 {
        return Some(Pct::Item(order[0].1 as usize));
    }
    let k = (n - 1) as f64 * p;
    let (lo, hi) = (k.floor(), k.ceil());
    if lo == hi {
        return Some(Pct::Item(order[k as usize].1 as usize));
    }
    let a = xs[order[lo as usize].1 as usize];
    let b = xs[order[hi as usize].1 as usize];
    // s[f] * (c - k) + s[c] * (k - f)
    let v = a.v * (hi - k) + b.v * (k - lo);
    v.is_finite().then_some(Pct::Value(T {
        v,
        np: a.np || b.np,
    }))
}

/// `_slope(xs, ys)` for lists of the same length; `None` when a result is
/// not finite.
pub fn slope(xs: &[T], ys: &[T], rule: Rule) -> Option<T> {
    let n = xs.len();
    if n < 2 {
        return Some(T::float(0.0));
    }
    let mean = |items: &[T]| -> Option<T> {
        let s = sum(items, rule)?;
        let m = s.v / n as f64;
        m.is_finite().then_some(T { v: m, np: s.np })
    };
    let mx = mean(xs)?;
    let my = mean(ys)?;
    // sxx = sum((x - mx) ** 2 for x in xs)
    let mut sxx = Sum::Start;
    for x in xs {
        // `black_box` keeps LLVM from rewriting pow(d, 2.0) as d * d, which
        // is not guaranteed to round the way libm's pow does.
        let d = x.v - mx.v;
        let sq = unsafe { pow(black_box(d), black_box(2.0)) };
        sxx.add(
            T {
                v: sq,
                np: x.np || mx.np,
            },
            rule,
        );
    }
    let sxx = sxx.finish()?;
    if sxx.v <= 0.0 {
        return Some(T::float(0.0));
    }
    // sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    let mut sxy = Sum::Start;
    for (x, y) in xs.iter().zip(ys) {
        sxy.add(
            T {
                v: (x.v - mx.v) * (y.v - my.v),
                np: x.np || mx.np || y.np || my.np,
            },
            rule,
        );
    }
    let sxy = sxy.finish()?;
    let v = sxy.v / sxx.v;
    v.is_finite().then_some(T {
        v,
        np: sxy.np || sxx.np,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum_c(items: &[T]) -> Option<T> {
        sum(items, Rule::Compensated)
    }
    fn dist_c(xs: &[T]) -> Option<Dist> {
        dist(xs, Rule::Compensated)
    }
    fn slope_c(xs: &[T], ys: &[T]) -> Option<T> {
        slope(xs, ys, Rule::Compensated)
    }

    fn fl(v: f64) -> T {
        T::float(v)
    }
    fn np(v: f64) -> T {
        T { v, np: true }
    }

    #[test]
    fn floats_are_summed_with_compensation_and_numpy_values_are_not() {
        // 1e16 + 1 + 1 - 1e16: plain addition loses both ones.
        let floats = [fl(1e16), fl(1.0), fl(1.0), fl(-1e16)];
        assert_eq!(sum_c(&floats).unwrap().v, 2.0);
        assert!(!sum_c(&floats).unwrap().np);
        let numpy = [np(1e16), np(1.0), np(1.0), np(-1e16)];
        assert_eq!(sum_c(&numpy).unwrap().v, 0.0);
        assert!(sum_c(&numpy).unwrap().np);
    }

    #[test]
    fn the_first_numpy_value_ends_the_compensation() {
        // The compensation gathered over the floats is folded in when the
        // numpy value arrives; after it the additions are plain.
        let mixed = [
            fl(1e16),
            fl(1.0),
            fl(1.0),
            np(-1e16),
            fl(1.0),
            fl(1e16),
            fl(1.0),
            fl(-1e16),
        ];
        let got = sum_c(&mixed).unwrap();
        assert!(got.np);
        let mut want = (1e16_f64 + 2.0) + -1e16;
        for x in [1.0, 1e16, 1.0, -1e16] {
            want += x;
        }
        assert_eq!(got.v, want);
    }

    #[test]
    fn an_empty_sum_and_an_overflow_are_not_answered() {
        assert!(sum_c(&[]).is_none());
        assert!(sum_c(&[fl(1e308), fl(1e308)]).is_none());
        assert!(sum_c(&[np(1e308), np(1e308)]).is_none());
    }

    #[test]
    fn negative_zero_becomes_zero_as_in_python() {
        assert!(sum_c(&[fl(-0.0)]).unwrap().v.is_sign_positive());
        assert!(sum_c(&[np(-0.0)]).unwrap().v.is_sign_positive());
    }

    #[test]
    fn percentiles_pick_elements_or_interpolate() {
        let xs = [fl(30.0), np(10.0), fl(20.0), fl(40.0), fl(50.0)];
        let d = dist_c(&xs).unwrap();
        assert_eq!(d.mean.unwrap().v, 30.0);
        assert!(d.mean.unwrap().np);
        // k = 4 * 0.5 = 2.0: the third smallest, which is xs[0].
        assert_eq!(d.pcts[0], Pct::Item(0));
        // k = 4 * 0.75 = 3.0: the fourth smallest, which is xs[3].
        assert_eq!(d.pcts[1], Pct::Item(3));
        // k = 3.6: between 40 and 50.
        match d.pcts[2] {
            Pct::Value(t) => {
                assert_eq!(t.v, 40.0 * (4.0 - 3.6) + 50.0 * (3.6 - 3.0));
                assert!(!t.np);
            }
            other => panic!("{other:?}"),
        }
        let d = dist_c(&[]).unwrap();
        assert!(d.mean.is_none() && d.band.is_none() && d.pcts == [Pct::Zero; 4]);
        let d = dist_c(&[np(7.0)]).unwrap();
        assert_eq!(d.pcts, [Pct::Item(0); 4]);
        assert!(d.band.unwrap().v == 7.0 && d.band.unwrap().np);
    }

    #[test]
    fn the_band_is_the_mean_of_the_ranks_around_the_ninetieth() {
        // 0..100 shuffled by a fixed stride: ranks 85..95 hold 85..=94.
        let xs: Vec<T> = (0..100).map(|i| fl(((i * 37) % 100) as f64)).collect();
        let d = dist_c(&xs).unwrap();
        assert_eq!(d.band.unwrap().v, (85..95).sum::<i32>() as f64 / 10.0);
        assert!(!d.band.unwrap().np);
        // Fewer than seven values leave one rank: a = int(n * 0.85), b = a + 1.
        let xs = [fl(3.0), np(9.0), fl(1.0)];
        let d = dist_c(&xs).unwrap();
        assert!(d.band.unwrap().v == 9.0 && d.band.unwrap().np);
        // The band is summed in sorted order, with the interpreter's rule:
        // the type is numpy's from the first numpy value in that order on.
        let mut xs: Vec<T> = (0..20).map(|i| fl(i as f64)).collect();
        xs[18] = np(18.0);
        let d = dist_c(&xs).unwrap();
        // ranks 17 and 18
        assert!(d.band.unwrap().v == 17.5 && d.band.unwrap().np);
        xs[18] = fl(18.0);
        xs[3] = np(3.0);
        assert!(!dist_c(&xs).unwrap().band.unwrap().np);
        assert!(dist_c(&[fl(1e308), fl(1e308), fl(1e308)]).is_none());
    }

    #[test]
    fn equal_values_keep_their_order() {
        // 0.0 and -0.0 compare equal; the stable sort leaves them as given.
        let xs = [fl(0.0), np(-0.0), fl(1.0)];
        let d = dist_c(&xs).unwrap();
        assert_eq!(d.pcts[0], Pct::Item(1));
        let xs = [np(-0.0), fl(0.0), fl(1.0)];
        assert_eq!(dist_c(&xs).unwrap().pcts[0], Pct::Item(1));
    }

    #[test]
    fn slope_of_a_line_and_of_degenerate_input() {
        let xs: Vec<T> = (0..10).map(|i| fl(i as f64)).collect();
        let ys: Vec<T> = (0..10).map(|i| fl(3.0 * i as f64 + 1.0)).collect();
        assert_eq!(slope_c(&xs, &ys).unwrap().v, 3.0);
        assert_eq!(slope_c(&xs[..1], &ys[..1]).unwrap().v, 0.0);
        let flat = vec![fl(2.0); 5];
        let got = slope_c(&flat, &ys[..5]).unwrap();
        assert!(got.v == 0.0 && !got.np);
        let np_xs: Vec<T> = (0..10).map(|i| np(i as f64)).collect();
        assert!(slope_c(&np_xs, &ys).unwrap().np);
    }

    #[test]
    fn before_3_12_floats_are_added_one_by_one() {
        // 1e16 + 1 + 1 - 1e16 with one addition per item loses both ones.
        let floats = [fl(1e16), fl(1.0), fl(1.0), fl(-1e16)];
        let got = sum(&floats, Rule::Plain).unwrap();
        assert!(got.v == 0.0 && !got.np);
        // Nothing is carried over to the first numpy value either.
        let mixed = [fl(1e16), fl(1.0), fl(1.0), np(-1e16), fl(1.0)];
        let got = sum(&mixed, Rule::Plain).unwrap();
        assert!(got.v == 1.0 && got.np);
        assert_eq!(sum_c(&mixed).unwrap().v, 3.0);
        // The mean follows the rule it is given, and so do the slope's sums:
        // ten times 0.1 is 0.9999999999999999 one by one and 1.0 compensated.
        assert_eq!(dist(&floats, Rule::Plain).unwrap().mean.unwrap().v, 0.0);
        assert_eq!(dist_c(&floats).unwrap().mean.unwrap().v, 0.5);
        let tenths = [fl(0.1); 10];
        assert_eq!(sum(&tenths, Rule::Plain).unwrap().v, 0.9999999999999999);
        assert_eq!(sum_c(&tenths).unwrap().v, 1.0);
        let xs: Vec<T> = (0..10).map(|i| fl(i as f64)).collect();
        let ys: Vec<T> = (0..10).map(|i| fl(3.0 * i as f64 + 1.0)).collect();
        assert_eq!(slope(&xs, &ys, Rule::Plain).unwrap().v, 3.0);
        // A sample of numpy values only never used the compensation.
        let numpy = [np(1e16), np(1.0), np(1.0), np(-1e16)];
        assert_eq!(sum(&numpy, Rule::Plain), sum_c(&numpy));
    }
}
