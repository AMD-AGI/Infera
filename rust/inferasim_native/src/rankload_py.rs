///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Python bindings for the rank-load sampler and the RNG it is built on.

use crate::pcg64::Pcg64;
use crate::rankload;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyFloat, PyInt, PyTuple};
use std::sync::atomic::{AtomicUsize, Ordering};

static NP_FLOAT64: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
/// 0 = not configured yet (read INFERASIM_NATIVE_THREADS on first use).
static THREADS: AtomicUsize = AtomicUsize::new(0);
const DEFAULT_THREADS: usize = 4;

fn threads() -> usize {
    let cached = THREADS.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    let configured = std::env::var("INFERASIM_NATIVE_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_THREADS);
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let n = configured.min(available).max(1);
    THREADS.store(n, Ordering::Relaxed);
    n
}

fn exact_int(obj: &Bound<'_, PyAny>) -> Option<i64> {
    if obj.is_exact_instance_of::<PyInt>() {
        obj.extract::<i64>().ok()
    } else {
        None
    }
}

/// `moe_mlp._sample_busiest_rank_load(num_experts, topk, ep, tokens, skew)`:
/// the same `(numpy.float64, numpy.float64)` pair, or `None` to fall back.
#[pyfunction]
fn rank_load_sample<'py>(
    py: Python<'py>,
    num_experts: &Bound<'py, PyAny>,
    topk: &Bound<'py, PyAny>,
    ep: &Bound<'py, PyAny>,
    tokens: &Bound<'py, PyAny>,
    skew: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let (Some(num_experts), Some(topk), Some(ep), Some(tokens)) = (
        exact_int(num_experts),
        exact_int(topk),
        exact_int(ep),
        exact_int(tokens),
    ) else {
        return Ok(None);
    };
    let skew = if let Ok(x) = skew.cast_exact::<PyFloat>() {
        x.value()
    } else if let Some(n) = exact_int(skew) {
        n as f64
    } else {
        return Ok(None);
    };
    let workers = threads();
    let Some((rows, experts)) =
        py.detach(|| rankload::sample(num_experts, topk, ep, tokens, skew, workers))
    else {
        return Ok(None);
    };
    let ty = NP_FLOAT64.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        Ok(py.import("numpy")?.getattr("float64")?.unbind())
    })?;
    let ty = ty.bind(py);
    let pair = PyTuple::new(py, [ty.call1((rows,))?, ty.call1((experts,))?])?;
    Ok(Some(pair))
}

/// First `n` doubles of `numpy.random.default_rng(seed).random(n)`, after
/// skipping `skip` draws. For the test that checks the stream against numpy.
#[pyfunction]
#[pyo3(signature = (seed, n, skip=0))]
fn pcg64_random(seed: u64, n: usize, skip: u64) -> Vec<f64> {
    let mut rng = Pcg64::from_seed(seed);
    rng.advance(skip as u128);
    (0..n).map(|_| rng.next_double()).collect()
}

/// Threads the sampler may use (also `INFERASIM_NATIVE_THREADS`).
#[pyfunction]
fn set_threads(n: usize) {
    THREADS.store(n.max(1), Ordering::Relaxed);
}

#[pyfunction]
fn get_threads() -> usize {
    threads()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rank_load_sample, m)?)?;
    m.add_function(wrap_pyfunction!(pcg64_random, m)?)?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_threads, m)?)?;
    Ok(())
}
