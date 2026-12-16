///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Python bindings for the collective model port (`collective_model.rs`).

use crate::collective_model::{self as model, At, Cp, Proto, ATTR_NAMES, FUNCTIONS};
use crate::value::{take_poison, Kind, EXACT_LIMIT, V};
use pyo3::exceptions::{PyAttributeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};
use std::sync::atomic::{AtomicU64, Ordering};

static NATIVE_CALLS: AtomicU64 = AtomicU64::new(0);
static FALLBACK_CALLS: AtomicU64 = AtomicU64::new(0);

static NP_FLOAT64: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static NAMES: PyOnceLock<Vec<Py<PyString>>> = PyOnceLock::new();

fn attr_names(py: Python<'_>) -> &Vec<Py<PyString>> {
    NAMES.get_or_init(py, || {
        ATTR_NAMES
            .iter()
            .map(|n| PyString::intern(py, n).unbind())
            .collect()
    })
}

/// Classify a Python object the way the model needs it. Only *exact* `int`,
/// `float`, `bool`, `str` and `None` are understood; subclasses (including
/// numpy scalars) may override arithmetic and are left to Python.
fn classify(obj: &Bound<'_, PyAny>) -> At {
    if let Ok(x) = obj.cast_exact::<PyFloat>() {
        let v = x.value();
        if v.is_finite() {
            At::Num(V { v, k: Kind::Float })
        } else {
            At::Bad
        }
    } else if obj.is_exact_instance_of::<PyInt>() {
        match obj.extract::<i64>() {
            Ok(n) if (n as f64).abs() < EXACT_LIMIT => At::Num(V {
                v: n as f64,
                k: Kind::Int,
            }),
            _ => At::Bad,
        }
    } else if obj.is_none() {
        At::NoneV
    } else if let Ok(b) = obj.cast_exact::<PyBool>() {
        At::Bool(b.is_true())
    } else if let Ok(s) = obj.cast_exact::<PyString>() {
        match s.to_str() {
            Ok(s) => At::Str(s == "mesh"),
            Err(_) => At::Bad,
        }
    } else {
        At::Bad
    }
}

fn number(obj: &Bound<'_, PyAny>) -> Option<V> {
    match classify(obj) {
        At::Num(v) => Some(v),
        _ => None,
    }
}

fn fetch_attr(args: &Bound<'_, PyAny>, names: &[Py<PyString>], idx: usize) -> At {
    let py = args.py();
    match args.getattr(names[idx].bind(py)) {
        Ok(v) => classify(&v),
        Err(e) => {
            if e.is_instance_of::<PyAttributeError>(py) {
                At::Missing
            } else {
                At::Bad
            }
        }
    }
}

fn parse_protocol(obj: &Bound<'_, PyAny>) -> Proto {
    let Ok(s) = obj.cast_exact::<PyString>() else {
        return Proto::Unknown;
    };
    match s.to_str() {
        Ok("simple") => Proto::Simple,
        Ok("ll") => Proto::Ll,
        Ok("ll64") => Proto::Ll64,
        Ok("ll128") => Proto::Ll128,
        _ => Proto::Unknown,
    }
}

/// Build the Python object the reference implementation would have returned.
fn to_python<'py>(py: Python<'py>, r: V) -> PyResult<Bound<'py, PyAny>> {
    match r.k {
        Kind::Int => Ok((r.v as i64).into_pyobject(py)?.into_any()),
        Kind::Float => Ok(PyFloat::new(py, r.v).into_any()),
        Kind::Np => {
            let ty = NP_FLOAT64.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
                Ok(py.import("numpy")?.getattr("float64")?.unbind())
            })?;
            ty.bind(py).call1((r.v,))
        }
    }
}

fn finish<'py>(py: Python<'py>, r: V) -> Option<Bound<'py, PyAny>> {
    if take_poison() {
        FALLBACK_CALLS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    match to_python(py, r) {
        Ok(obj) => {
            NATIVE_CALLS.fetch_add(1, Ordering::Relaxed);
            Some(obj)
        }
        Err(_) => {
            FALLBACK_CALLS.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

fn miss<'py>() -> Option<Bound<'py, PyAny>> {
    FALLBACK_CALLS.fetch_add(1, Ordering::Relaxed);
    None
}

/// Evaluate collective-model function `fid` (see `FUNCTIONS`).
///
/// Returns the value the Python function of that name returns for
/// `(args, msg_size, gpus, groups, protocol)`, or `None` when the caller must
/// run the Python function instead.
#[pyfunction]
#[pyo3(name = "collective_call")]
pub fn call<'py>(
    py: Python<'py>,
    fid: usize,
    args: &Bound<'py, PyAny>,
    msg_size: &Bound<'py, PyAny>,
    gpus: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    protocol: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(&(_, func)) = FUNCTIONS.get(fid) else {
        return Err(PyValueError::new_err("unknown collective function id"));
    };
    let Some(msg) = number(msg_size) else {
        return Ok(miss());
    };
    let gpus = match number(gpus) {
        Some(g) if g.k == Kind::Int => g,
        _ => return Ok(miss()),
    };
    let cp = if model::uses_groups(func) {
        match groups.contains("cp") {
            Ok(true) => Cp::Yes,
            Ok(false) => Cp::No,
            Err(_) => Cp::Error,
        }
    } else {
        Cp::No
    };
    let proto = parse_protocol(protocol);
    let names = attr_names(py);
    let fetch = |idx: usize| fetch_attr(args, names, idx);
    let a = model::Args::new(&fetch);
    take_poison();
    let r = model::dispatch(func, &a, msg, gpus, cp, proto);
    Ok(finish(py, r))
}

/// `collective_model.sendrecv(args, msg_size)`, or `None` to fall back.
#[pyfunction]
#[pyo3(name = "collective_sendrecv")]
pub fn sendrecv<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyAny>,
    msg_size: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(msg) = number(msg_size) else {
        return Ok(miss());
    };
    let names = attr_names(py);
    let fetch = |idx: usize| fetch_attr(args, names, idx);
    let a = model::Args::new(&fetch);
    take_poison();
    let r = model::sendrecv(&a, msg);
    Ok(finish(py, r))
}

/// `numpy.ceil(numpy.log2(x))` as this crate computes it, for the test that
/// checks it against numpy. Returns `None` outside the supported domain.
#[pyfunction]
pub fn ceil_log2(x: f64) -> Option<f64> {
    take_poison();
    let r = V {
        v: x,
        k: Kind::Float,
    }
    .np_ceil_log2();
    if take_poison() {
        None
    } else {
        Some(r.v)
    }
}

/// `(native, fallback)`: how many calls were answered here and how many were
/// handed back to Python since the last `reset_stats()`.
#[pyfunction]
#[pyo3(name = "collective_stats")]
pub fn stats() -> (u64, u64) {
    (
        NATIVE_CALLS.load(Ordering::Relaxed),
        FALLBACK_CALLS.load(Ordering::Relaxed),
    )
}

#[pyfunction]
#[pyo3(name = "collective_reset_stats")]
pub fn reset_stats() {
    NATIVE_CALLS.store(0, Ordering::Relaxed);
    FALLBACK_CALLS.store(0, Ordering::Relaxed);
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_function(wrap_pyfunction!(call, m)?)?;
    m.add_function(wrap_pyfunction!(sendrecv, m)?)?;
    m.add_function(wrap_pyfunction!(ceil_log2, m)?)?;
    m.add_function(wrap_pyfunction!(stats, m)?)?;
    m.add_function(wrap_pyfunction!(reset_stats, m)?)?;
    let functions = PyDict::new(py);
    for (idx, (name, func)) in FUNCTIONS.iter().enumerate() {
        debug_assert_eq!(*func as usize, idx);
        functions.set_item(*name, idx)?;
    }
    m.add("COLLECTIVE_FUNCTIONS", functions)?;
    Ok(())
}
