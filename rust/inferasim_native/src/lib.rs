///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Native (Rust) kernels for InferaSim.
//!
//! The Python implementation stays the reference. Each function exported
//! here either returns exactly what the Python function would return -- the
//! same double bit for bit, in the same Python type -- or returns `None`,
//! which tells the Python wrapper to run the reference implementation. There
//! is no third outcome: anything this crate cannot reproduce with certainty
//! (unusual argument types, divisions by zero, overflow, ...) is a `None`.

// The model files mirror their Python references statement by statement so the
// two can be read side by side, and negated comparisons are how NaN is kept on
// the "not reproducible" side of a check. Style lints that would reshape
// either are off for the whole crate.
#![allow(
    clippy::neg_cmp_op_on_partial_ord,
    clippy::needless_late_init,
    clippy::nonminimal_bool
)]

mod collective;
mod collective_model;
mod des;
mod des_py;
mod origami;
mod pcg64;
mod rankload;
mod rankload_py;
mod split;
mod split_py;
mod stats;
mod stats_py;
mod value;

use pyo3::prelude::*;

#[pymodule]
fn _inferasim_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    collective::register(m)?;
    rankload_py::register(m)?;
    origami::register(m)?;
    des_py::register(m)?;
    split_py::register(m)?;
    stats_py::register(m)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // Bumped whenever a Python reference changes in a way this crate has to
    // follow; the Python side refuses a binary built for another revision.
    m.add("ABI", 1)?;
    Ok(())
}
