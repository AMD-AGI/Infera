//! Python bindings for the latency statistics (`stats.rs`).

use crate::des::T;
use crate::des_py::{np_float64, time_object};
use crate::stats::{self, Pct};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyList};

/// A sample longer than this is left to Python (the indices are `u32`).
const MAX_ITEMS: usize = 1 << 31;

/// The items of an exact `list` of finite `float` / `numpy.float64` values.
fn read<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> Option<Vec<T>> {
    let list = obj.cast_exact::<PyList>().ok()?;
    if list.len() >= MAX_ITEMS {
        return None;
    }
    let np = np_float64(py);
    let mut out = Vec::with_capacity(list.len());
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
        if !t.v.is_finite() {
            return None;
        }
        out.push(t);
    }
    Some(out)
}

/// `des._dist(xs)`, or `None` when the Python function has to run.
#[pyfunction]
fn des_dist<'py>(py: Python<'py>, xs: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(items) = read(py, xs) else {
        return Ok(None);
    };
    let Some(d) = stats::dist(&items) else {
        return Ok(None);
    };
    let list = xs.cast_exact::<PyList>()?;
    if list.len() != items.len() {
        return Ok(None);
    }
    let out = PyDict::new(py);
    let mean = match d.mean {
        Some(t) => time_object(py, t)?,
        None => PyFloat::new(py, 0.0).into_any(),
    };
    out.set_item(intern!(py, "mean"), mean)?;
    let keys = [intern!(py, "p50"), intern!(py, "p90"), intern!(py, "p99")];
    for (key, pct) in keys.into_iter().zip(d.pcts) {
        let value = match pct {
            Pct::Zero => PyFloat::new(py, 0.0).into_any(),
            // The element itself, as ``s[int(k)]`` is.
            Pct::Item(i) => list.get_item(i)?,
            Pct::Value(t) => time_object(py, t)?,
        };
        out.set_item(key, value)?;
    }
    Ok(Some(out))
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
    match stats::slope(&a, &b) {
        Some(t) => Ok(Some(time_object(py, t)?)),
        None => Ok(None),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(des_dist, m)?)?;
    m.add_function(wrap_pyfunction!(des_slope, m)?)?;
    Ok(())
}
