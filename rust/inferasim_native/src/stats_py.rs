///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Python bindings for the latency statistics (`stats.rs`).

use crate::des::T;
use crate::des_py::{np_float64, pool_objects, time_object};
use crate::stats::{self, Dist, Pct, Rule};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyList, PyTuple, PyType};

/// A sample longer than this is left to Python (the indices are `u32`).
const MAX_ITEMS: usize = 1 << 31;

/// The items of an exact `list` of finite `float` / `numpy.float64` values.
fn read<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> Option<Vec<T>> {
    let list = obj.cast_exact::<PyList>().ok()?;
    let mut out = Vec::with_capacity(list.len());
    read_into(py, list, 0.0, false, &mut out)?;
    Some(out)
}

/// Append the items of `list` to `out`, each as `x + shift` when `shifted`:
/// a `float` stays a `float` and a `numpy.float64` a `numpy.float64`, as
/// adding a plain `float` to either leaves them.
fn read_into<'py>(
    py: Python<'py>,
    list: &Bound<'py, PyList>,
    shift: f64,
    shifted: bool,
    out: &mut Vec<T>,
) -> Option<()> {
    if out.len() + list.len() >= MAX_ITEMS {
        return None;
    }
    let np = np_float64(py);
    for item in list.iter() {
        let t = if let Ok(x) = item.cast_exact::<PyFloat>() {
            T::float(x.value())
        } else if np.is_some_and(|ty| item.get_type().is(ty)) {
            // numpy.float64 is a float subclass that keeps its value where
            // a float does.
            T {
                v: item.cast::<PyFloat>().ok()?.value(),
                np: true,
            }
        } else {
            return None;
        };
        let t = if shifted {
            T {
                v: t.v + shift,
                np: t.np,
            }
        } else {
            t
        };
        if !t.v.is_finite() {
            return None;
        }
        out.push(t);
    }
    Some(())
}

/// The dict `des._dist` returns. `item(i)` is the sample's `i`-th element,
/// which is what a percentile that falls on an element is.
fn dist_dict<'py>(
    py: Python<'py>,
    d: &Dist,
    mut item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let mean = match d.mean {
        Some(t) => time_object(py, t)?,
        None => PyFloat::new(py, 0.0).into_any(),
    };
    out.set_item(intern!(py, "mean"), mean)?;
    // In the order the Python dict is written: the band sits after the p90.
    let keys = [
        intern!(py, "p50"),
        intern!(py, "p75"),
        intern!(py, "p90"),
        intern!(py, "p99"),
    ];
    for (key, pct) in keys.into_iter().zip(d.pcts) {
        if key.is(intern!(py, "p99")) {
            let band = match d.band {
                Some(t) => time_object(py, t)?,
                None => PyFloat::new(py, 0.0).into_any(),
            };
            out.set_item(intern!(py, "p90_band"), band)?;
        }
        let value = match pct {
            Pct::Zero => PyFloat::new(py, 0.0).into_any(),
            // The element itself, as ``s[int(k)]`` is.
            Pct::Item(i) => item(i)?,
            Pct::Value(t) => time_object(py, t)?,
        };
        out.set_item(key, value)?;
    }
    Ok(out)
}

/// How this interpreter's `sum()` adds floats: compensated from 3.12 on.
fn rule(py: Python<'_>) -> Rule {
    if py.version_info() >= (3, 12) {
        Rule::Compensated
    } else {
        Rule::Plain
    }
}

/// `des._dist(xs)`, or `None` when the Python function has to run.
#[pyfunction]
fn des_dist<'py>(py: Python<'py>, xs: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(items) = read(py, xs) else {
        return Ok(None);
    };
    let Some(d) = stats::dist(&items, rule(py)) else {
        return Ok(None);
    };
    let list = xs.cast_exact::<PyList>()?;
    if list.len() != items.len() {
        return Ok(None);
    }
    dist_dict(py, &d, |i| list.get_item(i)).map(Some)
}

/// `des._itl_dist(sample, detok_ms, keep)`, or `None` when the Python
/// function has to run: the distribution of every scored request's
/// inter-token gaps, each with `detok_ms` added, and the list of them when
/// `keep`. Without `keep` the half million numbers of a long run are never
/// made into Python objects at all.
#[pyfunction]
fn des_itl_dist<'py>(
    py: Python<'py>,
    req_type: &Bound<'py, PyType>,
    sample: &Bound<'py, PyAny>,
    detok_ms: &Bound<'py, PyAny>,
    keep: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let (Ok(sample), Ok(detok), Ok(keep)) = (
        sample.cast_exact::<PyList>(),
        detok_ms.cast_exact::<PyFloat>(),
        keep.cast_exact::<PyBool>(),
    ) else {
        return Ok(None);
    };
    let detok = detok.value();
    if !detok.is_finite() {
        return Ok(None);
    }
    let mut items: Vec<T> = Vec::new();
    for r in sample.iter() {
        if !r.get_type().is(req_type) {
            return Ok(None);
        }
        let Ok(fields) = r.getattr(intern!(py, "__dict__")) else {
            return Ok(None);
        };
        let Ok(fields) = fields.cast_exact::<PyDict>() else {
            return Ok(None);
        };
        let Some(itls) = fields.get_item(intern!(py, "itls"))? else {
            return Ok(None);
        };
        let Ok(itls) = itls.cast_exact::<PyList>() else {
            return Ok(None);
        };
        if read_into(py, itls, detok, true, &mut items).is_none() {
            return Ok(None);
        }
    }
    let Some(d) = stats::dist(&items, rule(py)) else {
        return Ok(None);
    };
    let (dist, kept) = if keep.is_true() {
        let objects = pool_objects(py, &items)?;
        let dist = dist_dict(py, &d, |i| Ok(objects[i].clone()))?;
        (dist, PyList::new(py, objects)?.into_any())
    } else {
        // One object per element a percentile falls on, however many do.
        let mut made: Vec<(usize, Bound<'py, PyAny>)> = Vec::new();
        let dist = dist_dict(py, &d, |i| {
            if let Some((_, object)) = made.iter().find(|(at, _)| *at == i) {
                return Ok(object.clone());
            }
            let object = time_object(py, items[i])?;
            made.push((i, object.clone()));
            Ok(object)
        })?;
        (dist, py.None().into_bound(py))
    };
    PyTuple::new(py, [dist.into_any(), kept]).map(Some)
}

/// `des._slope(xs, ys)`, or `None` when the Python function has to run.
#[pyfunction]
fn des_slope<'py>(
    py: Python<'py>,
    xs: &Bound<'py, PyAny>,
    ys: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let (Some(a), Some(b)) = (read(py, xs), read(py, ys)) else {
        return Ok(None);
    };
    if a.len() != b.len() {
        return Ok(None);
    }
    match stats::slope(&a, &b, rule(py)) {
        Some(t) => Ok(Some(time_object(py, t)?)),
        None => Ok(None),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(des_dist, m)?)?;
    m.add_function(wrap_pyfunction!(des_slope, m)?)?;
    m.add_function(wrap_pyfunction!(des_itl_dist, m)?)?;
    Ok(())
}
