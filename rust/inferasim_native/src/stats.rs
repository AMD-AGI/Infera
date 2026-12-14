///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! The latency statistics of `des.py`: `_dist` (mean and three percentiles
//! of one sample) and `_slope` (least-squares slope of the backlog).
//!
//! A sample is a Python list whose items are `float` or `numpy.float64`,
//! often both: the clock is a `numpy.float64` until an arrival sets it. The
//! two types add differently inside the built-in `sum()` -- consecutive
//! `float`s go through compensated (Neumaier) summation, and from the first
//! `numpy.float64` on it is plain left-to-right addition -- and every result
//! carries the type Python arithmetic would have given it. `Sum` and the
//! functions below reproduce both; anything non-finite is left to Python,
//! which would also have warned about it.

use crate::des::T;
use std::hint::black_box;

extern "C" {
    /// libm `pow`, which both `float.__pow__` and numpy's scalar power call.
    fn pow(x: f64, y: f64) -> f64;
}

/// The built-in `sum(iterable)` (start `0`) over `float` / `numpy.float64`
/// items, as CPython 3.12 computes it.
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
    pub fn add(&mut self, x: T) {
        *self = match *self {
            // ``0 + x``: an int plus a float is that float (and -0.0 turns +0.0).
            Sum::Start if x.np => Sum::Np(0.0 + x.v),
            Sum::Start => Sum::Float {
                total: 0.0 + x.v,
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

pub fn sum(items: &[T]) -> Option<T> {
    let mut s = Sum::Start;
    for x in items {
        s.add(*x);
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

/// `_dist`'s numbers: the mean (`None` for an empty sample, where it is the
/// literal `0.0`) and the 50th, 90th and 99th percentiles.
pub struct Dist {
    pub mean: Option<T>,
    pub pcts: [Pct; 3],
}

/// `_dist(xs)`; `None` when a result is not finite.
pub fn dist(xs: &[T]) -> Option<Dist> {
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
        let s = sum(xs)?;
        let m = s.v / xs.len() as f64;
        if !m.is_finite() {
            return None;
        }
        Some(T { v: m, np: s.np })
    };
    let mut pcts = [Pct::Zero; 3];
    for (slot, p) in pcts.iter_mut().zip([0.50, 0.90, 0.99]) {
        *slot = pct_sorted(xs, &order, p)?;
    }
    Some(Dist { mean, pcts })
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
pub fn slope(xs: &[T], ys: &[T]) -> Option<T> {
    let n = xs.len();
    if n < 2 {
        return Some(T::float(0.0));
    }
    let mean = |items: &[T]| -> Option<T> {
        let s = sum(items)?;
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
        sxx.add(T {
            v: sq,
            np: x.np || mx.np,
        });
    }
    let sxx = sxx.finish()?;
    if sxx.v <= 0.0 {
        return Some(T::float(0.0));
    }
    // sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    let mut sxy = Sum::Start;
    for (x, y) in xs.iter().zip(ys) {
        sxy.add(T {
            v: (x.v - mx.v) * (y.v - my.v),
            np: x.np || mx.np || y.np || my.np,
        });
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
        assert_eq!(sum(&floats).unwrap().v, 2.0);
        assert!(!sum(&floats).unwrap().np);
        let numpy = [np(1e16), np(1.0), np(1.0), np(-1e16)];
        assert_eq!(sum(&numpy).unwrap().v, 0.0);
        assert!(sum(&numpy).unwrap().np);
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
        let got = sum(&mixed).unwrap();
        assert!(got.np);
        let mut want = (1e16_f64 + 2.0) + -1e16;
        for x in [1.0, 1e16, 1.0, -1e16] {
            want += x;
        }
        assert_eq!(got.v, want);
    }

    #[test]
    fn an_empty_sum_and_an_overflow_are_not_answered() {
        assert!(sum(&[]).is_none());
        assert!(sum(&[fl(1e308), fl(1e308)]).is_none());
        assert!(sum(&[np(1e308), np(1e308)]).is_none());
    }

    #[test]
    fn negative_zero_becomes_zero_as_in_python() {
        assert!(sum(&[fl(-0.0)]).unwrap().v.is_sign_positive());
        assert!(sum(&[np(-0.0)]).unwrap().v.is_sign_positive());
    }

    #[test]
    fn percentiles_pick_elements_or_interpolate() {
        let xs = [fl(30.0), np(10.0), fl(20.0), fl(40.0), fl(50.0)];
        let d = dist(&xs).unwrap();
        assert_eq!(d.mean.unwrap().v, 30.0);
        assert!(d.mean.unwrap().np);
        // k = 4 * 0.5 = 2.0: the third smallest, which is xs[0].
        assert_eq!(d.pcts[0], Pct::Item(0));
        // k = 3.6: between 40 and 50.
        match d.pcts[1] {
            Pct::Value(t) => {
                assert_eq!(t.v, 40.0 * (4.0 - 3.6) + 50.0 * (3.6 - 3.0));
                assert!(!t.np);
            }
            other => panic!("{other:?}"),
        }
        let d = dist(&[]).unwrap();
        assert!(d.mean.is_none() && d.pcts == [Pct::Zero; 3]);
        let d = dist(&[np(7.0)]).unwrap();
        assert_eq!(d.pcts, [Pct::Item(0); 3]);
    }

    #[test]
    fn equal_values_keep_their_order() {
        // 0.0 and -0.0 compare equal; the stable sort leaves them as given.
        let xs = [fl(0.0), np(-0.0), fl(1.0)];
        let d = dist(&xs).unwrap();
        assert_eq!(d.pcts[0], Pct::Item(1));
        let xs = [np(-0.0), fl(0.0), fl(1.0)];
        assert_eq!(dist(&xs).unwrap().pcts[0], Pct::Item(1));
    }

    #[test]
    fn slope_of_a_line_and_of_degenerate_input() {
        let xs: Vec<T> = (0..10).map(|i| fl(i as f64)).collect();
        let ys: Vec<T> = (0..10).map(|i| fl(3.0 * i as f64 + 1.0)).collect();
        assert_eq!(slope(&xs, &ys).unwrap().v, 3.0);
        assert_eq!(slope(&xs[..1], &ys[..1]).unwrap().v, 0.0);
        let flat = vec![fl(2.0); 5];
        let got = slope(&flat, &ys[..5]).unwrap();
        assert!(got.v == 0.0 && !got.np);
        let np_xs: Vec<T> = (0..10).map(|i| np(i as f64)).collect();
        assert!(slope(&np_xs, &ys).unwrap().np);
    }
}
