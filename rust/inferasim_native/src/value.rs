///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Python-number emulation for the collective model port.
//!
//! The port has to return *exactly* what `collective_model.py` returns: the
//! same IEEE-754 double, bit for bit, and the same Python type (`int`,
//! `float` or `numpy.float64`), because both leak into projection results.
//!
//! `V` therefore carries a double plus the Python type the value would have,
//! and the operators below reproduce Python's promotion rules:
//!
//! * `int (op) int -> int`, except true division, which gives `float`;
//! * anything with a `float` gives `float`;
//! * anything with a `numpy.float64` gives `numpy.float64`.
//!
//! Whenever the emulation cannot *guarantee* the Python result -- a divisor of
//! zero (Python raises), a non-finite intermediate (numpy warns), an integer
//! at or beyond 2^53 (Python integers are exact, doubles are not), an
//! unsupported operand type -- it sets a thread-local "poison" flag. The
//! caller checks the flag once at the end and, if it is set, discards the
//! result and lets the Python implementation run instead. Arithmetic keeps
//! going after a poison so that the formulas can be written as plain
//! expressions; nothing computed after that point is ever used.

use std::cell::Cell;
use std::hint::black_box;
use std::ops::{Add, Div, Mul, Sub};

thread_local! {
    static POISON: Cell<bool> = const { Cell::new(false) };
}

/// Mark the current evaluation as not reproducible natively.
#[cold]
pub fn poison() {
    POISON.with(|p| p.set(true));
}

/// Read and clear the poison flag.
pub fn take_poison() -> bool {
    POISON.with(|p| p.replace(false))
}

/// The Python type a value would have. Ordered by promotion rank.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Kind {
    /// Python `int`. Always an exact integer with magnitude below 2^53.
    Int,
    /// Python `float`.
    Float,
    /// `numpy.float64`.
    Np,
}

#[derive(Clone, Copy, Debug)]
pub struct V {
    pub v: f64,
    pub k: Kind,
}

/// First integer magnitude a double can no longer represent exactly.
pub const EXACT_LIMIT: f64 = 9_007_199_254_740_992.0; // 2^53

#[inline]
fn mk(v: f64, k: Kind) -> V {
    if k == Kind::Int {
        // `+ 0.0` turns the -0.0 a double product can produce into the +0.0
        // a Python int zero converts to.
        let v = v + 0.0;
        if !(v.abs() < EXACT_LIMIT) {
            poison();
        }
        V { v, k }
    } else {
        if !v.is_finite() {
            poison();
        }
        V { v, k }
    }
}

/// Python int literal.
#[inline]
pub fn i(n: i64) -> V {
    V {
        v: n as f64,
        k: Kind::Int,
    }
}

/// Python float literal.
#[inline]
pub fn f(x: f64) -> V {
    V {
        v: x,
        k: Kind::Float,
    }
}

impl Add for V {
    type Output = V;
    #[inline]
    fn add(self, o: V) -> V {
        mk(self.v + o.v, self.k.max(o.k))
    }
}

impl Sub for V {
    type Output = V;
    #[inline]
    fn sub(self, o: V) -> V {
        mk(self.v - o.v, self.k.max(o.k))
    }
}

impl Mul for V {
    type Output = V;
    #[inline]
    fn mul(self, o: V) -> V {
        mk(self.v * o.v, self.k.max(o.k))
    }
}

/// Python true division (`/`).
impl Div for V {
    type Output = V;
    #[inline]
    fn div(self, o: V) -> V {
        if o.v == 0.0 {
            // int and float raise ZeroDivisionError; numpy warns and returns
            // inf or nan. Neither is reproduced here.
            poison();
            return f(0.0);
        }
        // int / int is correctly rounded in Python; with both operands exact
        // in a double, so is this.
        mk(self.v / o.v, self.k.max(o.k).max(Kind::Float))
    }
}

impl PartialEq for V {
    #[inline]
    fn eq(&self, o: &V) -> bool {
        self.v == o.v
    }
}

impl PartialOrd for V {
    #[inline]
    fn partial_cmp(&self, o: &V) -> Option<std::cmp::Ordering> {
        self.v.partial_cmp(&o.v)
    }
}

extern "C" {
    /// libm `pow`, the function CPython's `float.__pow__` calls.
    fn pow(x: f64, y: f64) -> f64;
}

impl V {
    /// Python `int(x)`: truncate toward zero.
    #[inline]
    pub fn int(self) -> V {
        if self.k == Kind::Int {
            return self;
        }
        mk(self.v.trunc(), Kind::Int)
    }

    /// Python `math.ceil(x)`, which returns an `int` for every real type used
    /// here (`numpy.float64` subclasses `float`).
    #[inline]
    pub fn ceil(self) -> V {
        if self.k == Kind::Int {
            return self;
        }
        mk(self.v.ceil(), Kind::Int)
    }

    /// `numpy.ceil(x)` of a float scalar.
    #[inline]
    pub fn np_ceil(self) -> V {
        if self.k == Kind::Int {
            // numpy >= 2.1 keeps integer input integer; older versions return
            // float64. The model never does this, so do not guess.
            poison();
            return self;
        }
        mk(self.v.ceil(), Kind::Np)
    }

    /// `numpy.ceil(numpy.log2(x))` for `x >= 1`.
    ///
    /// numpy's `log2` is not guaranteed to be libm's (it may be a vectorised
    /// routine that differs in the last bit), so this never trusts the last
    /// bits of a logarithm:
    ///
    /// * an exact power of two gives exactly its exponent (every `log2` is
    ///   exact there; the equivalence test checks numpy's is);
    /// * anything whose logarithm is clearly away from an integer rounds up
    ///   the same way whatever the last bits are;
    /// * the sliver in between -- not a power of two, yet within 1e-9 of one
    ///   on the log scale -- is left to Python.
    ///
    /// The model only feeds this GPU counts, node counts and their ratios,
    /// which are never in that sliver.
    #[inline]
    pub fn np_ceil_log2(self) -> V {
        let x = self.v;
        let bad = V {
            v: 0.0,
            k: Kind::Np,
        };
        if !(x >= 1.0 && x.is_finite()) {
            // log2 of a value below 1 is negative or undefined: the sign of a
            // zero result and numpy's warnings are not modelled.
            poison();
            return bad;
        }
        let bits = x.to_bits();
        let mantissa = bits & ((1u64 << 52) - 1);
        if mantissa == 0 {
            let exponent = ((bits >> 52) & 0x7ff) as i64 - 1023;
            return V {
                v: exponent as f64,
                k: Kind::Np,
            };
        }
        let l = x.log2();
        if (l - l.round()).abs() < 1.0e-9 {
            poison();
            return bad;
        }
        V {
            v: l.ceil(),
            k: Kind::Np,
        }
    }

    /// Python `x ** e` for a `float` base and an `int` or `float` exponent.
    #[inline]
    pub fn powv(self, e: V) -> V {
        if self.k != Kind::Float || e.k == Kind::Np {
            // int ** int stays an (unbounded) int and numpy has its own power
            // routine; neither is needed by the model.
            poison();
            return self;
        }
        if (self.v < 0.0 && e.v.fract() != 0.0) || (self.v == 0.0 && e.v < 0.0) {
            // complex result / ZeroDivisionError in Python.
            poison();
            return self;
        }
        // `black_box` keeps LLVM from rewriting pow(x, 2.0) as x * x, which
        // is not guaranteed to round the way libm's pow does.
        let r = unsafe { pow(black_box(self.v), black_box(e.v)) };
        mk(r, Kind::Float)
    }

    /// Python `a // b` for two ints.
    #[inline]
    pub fn floordiv(self, o: V) -> V {
        if self.k != Kind::Int || o.k != Kind::Int || o.v == 0.0 {
            poison();
            return i(0);
        }
        let (a, b) = (self.v as i64, o.v as i64);
        let q = a / b;
        let q = if a % b != 0 && ((a < 0) != (b < 0)) {
            q - 1
        } else {
            q
        };
        mk(q as f64, Kind::Int)
    }

    /// Python truthiness of a number.
    #[inline]
    pub fn truthy(self) -> bool {
        self.v != 0.0
    }
}

/// Python `max(a, b)`: the first of two equal arguments wins, and the
/// *object* is returned, so the type follows the winner.
#[inline]
pub fn pymax(a: V, b: V) -> V {
    if b > a {
        b
    } else {
        a
    }
}

/// Python `min(a, b)`; see [`pymax`].
#[inline]
pub fn pymin(a: V, b: V) -> V {
    if b < a {
        b
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotion_follows_python() {
        assert_eq!((i(2) + i(3)).k, Kind::Int);
        assert_eq!((i(2) * f(3.0)).k, Kind::Float);
        assert_eq!((i(6) / i(3)).k, Kind::Float);
        let np = f(8.0).np_ceil_log2();
        assert_eq!(np.k, Kind::Np);
        assert_eq!((i(2) * np).k, Kind::Np);
        assert_eq!((f(2.0) - np).k, Kind::Np);
        assert_eq!((np / i(2)).k, Kind::Np);
        assert_eq!(np.int().k, Kind::Int);
        assert_eq!(np.ceil().k, Kind::Int);
        assert!(!take_poison());
    }

    #[test]
    fn ceil_log2_is_exact() {
        for (x, want) in [
            (1.0, 0.0),
            (2.0, 1.0),
            (3.0, 2.0),
            (4.0, 2.0),
            (5.0, 3.0),
            (1.5, 1.0),
            (1024.0, 10.0),
            (1025.0, 11.0),
        ] {
            assert_eq!(f(x).np_ceil_log2().v, want, "x = {x}");
        }
        assert!(!take_poison());
        f(0.5).np_ceil_log2();
        assert!(take_poison());
        // Indistinguishable from 16 for a rounded log2: not ours to decide.
        f(16.000000000000004).np_ceil_log2();
        assert!(take_poison());
    }

    #[test]
    fn floordiv_floors() {
        assert_eq!(i(7).floordiv(i(2)).v, 3.0);
        assert_eq!(i(-7).floordiv(i(2)).v, -4.0);
        assert_eq!(i(7).floordiv(i(-2)).v, -4.0);
        assert_eq!(i(-8).floordiv(i(2)).v, -4.0);
        assert!(!take_poison());
        i(1).floordiv(i(0));
        assert!(take_poison());
    }

    #[test]
    fn unrepresentable_results_poison() {
        let _ = f(1.0) / f(0.0);
        assert!(take_poison());
        let _ = i(1 << 52) * i(4);
        assert!(take_poison());
        let _ = f(1e308) * f(10.0);
        assert!(take_poison());
        let _ = f(-1.0).powv(f(2.5));
        assert!(take_poison());
        let _ = i(3).np_ceil();
        assert!(take_poison());
    }

    #[test]
    fn int_zero_is_positive() {
        let z = i(-3) * i(0);
        assert!(z.v.is_sign_positive());
        let c = f(-0.5).ceil();
        assert!(c.v.is_sign_positive());
        assert!(!take_poison());
    }

    #[test]
    fn min_max_keep_first_on_ties() {
        let a = i(2);
        let b = f(2.0);
        assert_eq!(pymax(a, b).k, Kind::Int);
        assert_eq!(pymin(a, b).k, Kind::Int);
        assert_eq!(pymax(b, a).k, Kind::Float);
    }
}
