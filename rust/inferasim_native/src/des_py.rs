///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Python bindings for the scheduling loop (`des.rs`).

use crate::des::{self, Host, Outcome, Params, Req, Status, T};
use pyo3::exceptions::PyException;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use std::collections::{HashMap, HashSet};

use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};

static NP_FLOAT64: PyOnceLock<Option<Py<PyAny>>> = PyOnceLock::new();
static NP_FROMBUFFER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// `numpy.float64`, or `None` where numpy cannot be imported (and so no
/// value of that type can turn up).
pub(crate) fn np_float64(py: Python<'_>) -> Option<&Bound<'_, PyAny>> {
    NP_FLOAT64
        .get_or_init(py, || {
            py.import("numpy")
                .and_then(|m| m.getattr("float64"))
                .ok()
                .map(Bound::unbind)
        })
        .as_ref()
        .map(|t| t.bind(py))
}

/// One `numpy.float64` object per value, made the way numpy makes them when
/// an array is iterated (much cheaper than calling the type per value).
pub(crate) fn np_scalars<'py>(py: Python<'py>, values: &[f64]) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if values.is_empty() {
        return Ok(Vec::new());
    }
    let frombuffer = NP_FROMBUFFER.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        Ok(py.import("numpy")?.getattr("frombuffer")?.unbind())
    })?;
    let mut raw = Vec::with_capacity(values.len() * 8);
    for v in values {
        raw.extend_from_slice(&v.to_ne_bytes());
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", np_float64(py).expect("numpy imported above"))?;
    let array = frombuffer
        .bind(py)
        .call((PyBytes::new(py, &raw),), Some(&kwargs))?;
    let mut out = Vec::with_capacity(values.len());
    for item in array.try_iter()? {
        out.push(item?);
    }
    Ok(out)
}

/// The Python object for one time value.
pub(crate) fn time_object<'py>(py: Python<'py>, t: T) -> PyResult<Bound<'py, PyAny>> {
    if t.np {
        np_float64(py)
            .expect("a numpy value implies numpy")
            .call1((t.v,))
    } else {
        Ok(PyFloat::new(py, t.v).into_any())
    }
}

/// Bound on every per-request token count and on the number of requests, so
/// no sum the loop forms can leave an `i64`.
pub(crate) const FIELD_LIMIT: i64 = 1 << 36;
pub(crate) const MAX_REQUESTS: usize = 1 << 22;
pub(crate) const STEP_LIMIT: i64 = 1 << 53;

pub(crate) fn exact_int(obj: &Bound<'_, PyAny>, lo: i64, hi: i64) -> Option<i64> {
    if !obj.is_exact_instance_of::<PyInt>() {
        return None;
    }
    let v = obj.extract::<i64>().ok()?;
    (lo..=hi).contains(&v).then_some(v)
}

pub(crate) fn count(obj: &Bound<'_, PyAny>) -> Option<i64> {
    exact_int(obj, -FIELD_LIMIT, FIELD_LIMIT)
}

/// An exact `float` that is not NaN (infinities are meaningful here).
pub(crate) fn exact_float(obj: &Bound<'_, PyAny>) -> Option<f64> {
    let v = obj.cast_exact::<PyFloat>().ok()?.value();
    (!v.is_nan()).then_some(v)
}

pub(crate) fn exact_bool(obj: &Bound<'_, PyAny>) -> Option<bool> {
    Some(obj.cast_exact::<PyBool>().ok()?.is_true())
}

/// The drafter's per-position acceptance rates: `None`, or a list or tuple
/// of floats.
pub(crate) fn read_rates(obj: &Bound<'_, PyAny>) -> Option<Option<Vec<f64>>> {
    if obj.is_none() {
        return Some(None);
    }
    let mut rates = Vec::new();
    if let Ok(list) = obj.cast_exact::<PyList>() {
        for item in list.iter() {
            rates.push(exact_float(&item)?);
        }
    } else {
        for item in obj.cast_exact::<PyTuple>().ok()?.iter() {
            rates.push(exact_float(&item)?);
        }
    }
    Some(Some(rates))
}

/// A `float` that is not NaN, or an int small enough to be exact as one.
pub(crate) fn float_or_int(obj: &Bound<'_, PyAny>) -> Option<f64> {
    match exact_float(obj) {
        Some(v) => Some(v),
        None => Some(exact_int(obj, -STEP_LIMIT + 1, STEP_LIMIT - 1)? as f64),
    }
}

/// Whether every entry of `list` is a different object. The loops keep one
/// record per entry, which is only the Python loop's view if no request is
/// listed twice.
pub(crate) fn all_distinct(list: &Bound<'_, PyList>) -> bool {
    let mut seen = HashSet::with_capacity(list.len());
    list.iter().all(|item| seen.insert(item.as_ptr() as usize))
}

fn read_params(t: &Bound<'_, PyTuple>, n: usize) -> Option<Params> {
    if t.len() != 18 {
        return None;
    }
    let at = |i: usize| t.get_item(i).ok();
    let clients = exact_int(&at(0)?, 0, n as i64)?;
    let closed_loop = exact_bool(&at(1)?)?;
    if closed_loop != (clients > 0) {
        return None;
    }
    let spec_rates = read_rates(&at(9)?)?;
    let horizon = float_or_int(&at(13)?)?;
    Some(Params {
        clients,
        closed_loop,
        think_ms: exact_float(&at(2)?)?,
        max_running: count(&at(3)?)?,
        token_budget: count(&at(4)?)?,
        long_prefill: count(&at(5)?)?,
        max_model_len: count(&at(6)?)?,
        spec_k: exact_int(&at(7)?, -(1 << 20), 1 << 20)?,
        accept: exact_float(&at(8)?)?,
        spec_rates,
        q_len: exact_int(&at(10)?, 1, 1 << 20)?,
        kv_pool: exact_int(&at(11)?, -STEP_LIMIT + 1, STEP_LIMIT - 1)?,
        input_len: count(&at(12)?)?,
        horizon,
        max_steps: exact_int(&at(14)?, 0, STEP_LIMIT - 1)?,
        prefill_exclusive: exact_bool(&at(15)?)?,
        new_seqs_per_step: count(&at(16)?)?,
        fast_decode: exact_bool(&at(17)?)?,
    })
}

/// Copy one `_Req` out of Python. Only a request the loop has not touched yet
/// (waiting, not prefilled) with plain field types is accepted.
fn read_req<'py>(item: &Bound<'py, PyAny>, req_type: &Bound<'py, PyType>) -> Option<Req> {
    let py = item.py();
    if !item.get_type().is(req_type) {
        return None;
    }
    let d = item.getattr(intern!(py, "__dict__")).ok()?;
    let d = d.cast_exact::<PyDict>().ok()?;
    let get = |name: &Bound<'py, PyString>| -> Option<Bound<'py, PyAny>> { d.get_item(name).ok()? };

    let prompt_len = count(&get(intern!(py, "prompt_len"))?)?;
    let output_len = count(&get(intern!(py, "output_len"))?)?;
    let cached_prefix = count(&get(intern!(py, "cached_prefix"))?)?;
    if exact_bool(&get(intern!(py, "prefill_done"))?)? {
        return None;
    }
    let status = get(intern!(py, "status"))?;
    if status.cast_exact::<PyString>().ok()?.to_str().ok()? != "WAITING" {
        return None;
    }
    if !get(intern!(py, "itls"))?.is_exact_instance_of::<PyList>() {
        return None;
    }
    let think = get(intern!(py, "think_ms"))?;
    let think_ms = if think.is_none() {
        None
    } else {
        Some(match exact_float(&think) {
            Some(v) => v,
            None => count(&think)? as f64,
        })
    };
    // _Req.reserved_kv
    let reserved_kv = if exact_bool(&get(intern!(py, "shared_prefix_credit"))?)? {
        prompt_len - cached_prefix + output_len
    } else {
        prompt_len + output_len
    };
    let time =
        |name: &Bound<'py, PyString>| -> Option<T> { Some(T::float(exact_float(&get(name)?)?)) };
    Some(Req {
        arrival_ms: time(intern!(py, "arrival_ms"))?,
        prompt_len,
        output_len,
        num_computed: count(&get(intern!(py, "num_computed"))?)?,
        generated: count(&get(intern!(py, "generated"))?)?,
        prefill_done: false,
        status: Status::Waiting,
        admit_ms: time(intern!(py, "admit_ms"))?,
        first_token_ms: time(intern!(py, "first_token_ms"))?,
        finish_ms: time(intern!(py, "finish_ms"))?,
        last_emit_ms: time(intern!(py, "last_emit_ms"))?,
        reserved_kv,
        think_ms,
        itls: Vec::new(),
    })
}

/// Store what the loop changed back on the `_Req`, in the types Python gives
/// each field. `pool` holds the objects the `itls` indices refer to.
fn write_req<'py>(
    item: &Bound<'py, PyAny>,
    before: &Req,
    after: &Req,
    pool: &[Bound<'py, PyAny>],
) -> PyResult<()> {
    let py = item.py();
    let changed = |a: T, b: T| a.v.to_bits() != b.v.to_bits() || a.np != b.np;
    if changed(before.arrival_ms, after.arrival_ms) {
        item.setattr(
            intern!(py, "arrival_ms"),
            time_object(py, after.arrival_ms)?,
        )?;
    }
    if before.num_computed != after.num_computed {
        item.setattr(intern!(py, "num_computed"), after.num_computed)?;
    }
    if before.generated != after.generated {
        item.setattr(intern!(py, "generated"), after.generated)?;
    }
    if after.prefill_done {
        item.setattr(intern!(py, "prefill_done"), true)?;
    }
    match after.status {
        Status::Waiting => {}
        Status::Running => item.setattr(intern!(py, "status"), intern!(py, "RUNNING"))?,
        Status::Finished => item.setattr(intern!(py, "status"), intern!(py, "FINISHED"))?,
    }
    if changed(before.admit_ms, after.admit_ms) {
        item.setattr(intern!(py, "admit_ms"), time_object(py, after.admit_ms)?)?;
    }
    if changed(before.first_token_ms, after.first_token_ms) {
        let at = time_object(py, after.first_token_ms)?;
        item.setattr(intern!(py, "first_token_ms"), &at)?;
        // With a stream interval of one token, which is the only one this
        // loop is run for, the client sees the first token as it is emitted.
        item.setattr(intern!(py, "visible_ms"), &at)?;
    }
    if changed(before.finish_ms, after.finish_ms) {
        item.setattr(intern!(py, "finish_ms"), time_object(py, after.finish_ms)?)?;
    }
    if changed(before.last_emit_ms, after.last_emit_ms) {
        item.setattr(
            intern!(py, "last_emit_ms"),
            time_object(py, after.last_emit_ms)?,
        )?;
    }
    if !after.itls.is_empty() {
        let itls = item.getattr(intern!(py, "itls"))?;
        let itls = itls.cast_exact::<PyList>()?;
        for &id in &after.itls {
            itls.append(&pool[id as usize])?;
        }
    }
    Ok(())
}

/// Remember an error that is not an `Exception` (KeyboardInterrupt,
/// SystemExit): it must reach the caller rather than be retried in Python.
pub(crate) fn note_failure(py: Python<'_>, e: PyErr, fatal: &mut Option<PyErr>) {
    if !e.is_instance_of::<PyException>(py) {
        *fatal = Some(e);
    }
}

/// A step cost: a finite `float` or `numpy.float64`, and which.
pub(crate) fn step_cost(
    py: Python<'_>,
    r: PyResult<Bound<'_, PyAny>>,
    fatal: &mut Option<PyErr>,
) -> Option<T> {
    let v = match r {
        Ok(v) => v,
        Err(e) => {
            note_failure(py, e, fatal);
            return None;
        }
    };
    let t = if let Ok(x) = v.cast_exact::<PyFloat>() {
        T::float(x.value())
    } else if v.get_type().is(np_float64(py)?) {
        T {
            v: v.extract::<f64>().ok()?,
            np: true,
        }
    } else {
        return None;
    };
    t.v.is_finite().then_some(t)
}

/// `rng.random()`
pub(crate) fn draw(random: &Bound<'_, PyAny>, fatal: &mut Option<PyErr>) -> Option<f64> {
    match random.call0() {
        Ok(v) => {
            let x = v.cast_exact::<PyFloat>().ok()?.value();
            x.is_finite().then_some(x)
        }
        Err(e) => {
            note_failure(random.py(), e, fatal);
            None
        }
    }
}

/// `kernel.decode_step_ms(batch, ctx, kvs=None)`, asked once per key when
/// the method is the stock memoised one.
pub(crate) struct DecodeStep<'a, 'py> {
    decode: &'a Bound<'py, PyAny>,
    kwargs: Bound<'py, PyDict>,
    /// `_CTX_BUCKET` when step costs may be remembered here, else 0.
    bucket: i64,
    /// What the method returned for each `(batch, bucket)`.
    memo: HashMap<(i64, i64), T>,
}

impl<'a, 'py> DecodeStep<'a, 'py> {
    pub(crate) fn new(decode: &'a Bound<'py, PyAny>, bucket: i64) -> PyResult<Self> {
        let py = decode.py();
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "kvs"), py.None())?;
        Ok(DecodeStep {
            decode,
            kwargs,
            bucket,
            memo: HashMap::new(),
        })
    }

    pub(crate) fn cost(&mut self, batch: i64, ctx: i64, fatal: &mut Option<PyErr>) -> Option<T> {
        let py = self.decode.py();
        if self.bucket <= 0 {
            let r = self.decode.call((batch, ctx), Some(&self.kwargs));
            return step_cost(py, r, fatal);
        }
        // ``_CostKernel.decode_step_ms`` keeps one cost per
        // ``(batch, _bucket(ctx))`` and, with no shape trace active, does
        // nothing else; a long decode stretch asks for the same few keys tens
        // of thousands of times. The first request for a key goes to Python
        // (which computes and stores it as it always did); repeats are
        // answered from here with that same value.
        if !(0..(1i64 << 53)).contains(&ctx) {
            return None;
        }
        let b = self.bucket;
        // max(_CTX_BUCKET, int(round(ctx / _CTX_BUCKET)) * _CTX_BUCKET)
        let bucket = (((ctx as f64 / b as f64).round_ties_even() as i64) * b).max(b);
        if let Some(t) = self.memo.get(&(batch, bucket)) {
            return Some(*t);
        }
        let r = self.decode.call((batch, ctx), Some(&self.kwargs));
        let t = step_cost(py, r, fatal)?;
        self.memo.insert((batch, bucket), t);
        Some(t)
    }
}

struct PyHost<'a, 'py> {
    py: Python<'py>,
    decode: DecodeStep<'a, 'py>,
    mixed: &'a Bound<'py, PyAny>,
    random: &'a Bound<'py, PyAny>,
    mixed_kwargs: Bound<'py, PyDict>,
    fatal: Option<PyErr>,
}

impl Host for PyHost<'_, '_> {
    fn decode_step(&mut self, batch: i64, ctx: i64) -> Option<T> {
        self.decode.cost(batch, ctx, &mut self.fatal)
    }

    fn mixed_step(&mut self, d: i64, tok: i64, ctx: i64, kv: i64, reqs: i64) -> Option<T> {
        let r = self
            .mixed
            .call((d, tok, ctx, kv, reqs), Some(&self.mixed_kwargs));
        step_cost(self.py, r, &mut self.fatal)
    }

    fn random(&mut self) -> Option<f64> {
        draw(self.random, &mut self.fatal)
    }
}

/// One Python object per entry of `out.pool`.
pub(crate) fn pool_objects<'py>(py: Python<'py>, pool: &[T]) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let np_values: Vec<f64> = pool.iter().filter(|t| t.np).map(|t| t.v).collect();
    let mut np_objects = np_scalars(py, &np_values)?.into_iter();
    let mut objects = Vec::with_capacity(pool.len());
    for t in pool {
        objects.push(if t.np {
            np_objects.next().expect("one object per numpy value")
        } else {
            PyFloat::new(py, t.v).into_any()
        });
    }
    Ok(objects)
}

fn build_result<'py>(
    py: Python<'py>,
    pending: &Bound<'py, PyList>,
    out: &Outcome,
    pool: &[Bound<'py, PyAny>],
) -> PyResult<Bound<'py, PyTuple>> {
    let pick = |idx: &[usize]| -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for &i in idx {
            list.append(pending.get_item(i)?)?;
        }
        Ok(list)
    };
    let backlog = PyList::empty(py);
    for &(stamp, depth) in &out.backlog {
        backlog.append((&pool[stamp as usize], depth))?;
    }
    let items: Vec<Bound<'py, PyAny>> = vec![
        time_object(py, out.now)?,
        time_object(py, out.busy_ms)?,
        out.steps.into_pyobject(py)?.into_any(),
        out.stalled.into_pyobject(py)?.into_any(),
        out.kv_used.into_pyobject(py)?.into_any(),
        backlog.into_any(),
        out.pk_steps.into_pyobject(py)?.into_any(),
        out.pk_batch.into_pyobject(py)?.into_any(),
        out.pk_maxbatch.into_pyobject(py)?.into_any(),
        out.pk_prefill_reqs.into_pyobject(py)?.into_any(),
        out.pk_decode_reqs.into_pyobject(py)?.into_any(),
        out.pk_qtokens.into_pyobject(py)?.into_any(),
        out.pk_prefill_steps.into_pyobject(py)?.into_any(),
        out.pk_kv_peak.into_pyobject(py)?.into_any(),
        out.pk_kv_sum.into_pyobject(py)?.into_any(),
        pick(&out.done)?.into_any(),
        pick(&out.running)?.into_any(),
        pick(&out.waiting)?.into_any(),
    ];
    PyTuple::new(py, items)
}

/// Run the scheduling loop of `des.simulate_once`.
///
/// `pending` is the sorted request list, `decode_step` / `mixed_step` the
/// cost kernel's two methods, `random` the run's `rng.random`, and `params`
/// the loop's scalar inputs in the order `read_params` reads them. Returns
/// the locals the code after the loop uses, with the requests updated in
/// place -- or `None`, with nothing changed except what calling the cost
/// kernel and `random` changes, when the Python loop has to run instead.
///
/// `decode_bucket` is the cost kernel's context bucket size when
/// `decode_step` is the stock, memoised `_CostKernel.decode_step_ms` (so its
/// repeats need not be asked for again), and 0 to call it for every step.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn des_loop<'py>(
    py: Python<'py>,
    req_type: &Bound<'py, PyType>,
    pending: &Bound<'py, PyAny>,
    decode_step: &Bound<'py, PyAny>,
    mixed_step: &Bound<'py, PyAny>,
    random: &Bound<'py, PyAny>,
    params: &Bound<'py, PyAny>,
    decode_bucket: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let Some(decode_bucket) = exact_int(decode_bucket, 0, 1 << 30) else {
        return Ok(None);
    };
    let (Ok(pending), Ok(params)) = (
        pending.cast_exact::<PyList>(),
        params.cast_exact::<PyTuple>(),
    ) else {
        return Ok(None);
    };
    let n = pending.len();
    if n > MAX_REQUESTS || !all_distinct(pending) {
        return Ok(None);
    }
    let Some(params) = read_params(params, n) else {
        return Ok(None);
    };
    let mut before: Vec<Req> = Vec::with_capacity(n);
    for item in pending.iter() {
        match read_req(&item, req_type) {
            Some(r) => before.push(r),
            None => return Ok(None),
        }
    }
    let mut reqs = before.clone();

    let mixed_kwargs = PyDict::new(py);
    mixed_kwargs.set_item(intern!(py, "decode_kvs"), py.None())?;
    mixed_kwargs.set_item(intern!(py, "prefill_seqs"), py.None())?;
    let mut host = PyHost {
        py,
        decode: DecodeStep::new(decode_step, decode_bucket)?,
        mixed: mixed_step,
        random,
        mixed_kwargs,
        fatal: None,
    };
    let Some(out) = des::run(&mut reqs, &params, &mut host) else {
        return match host.fatal.take() {
            Some(err) => Err(err),
            None => Ok(None),
        };
    };
    // The request list must still be what was read (the callbacks had the
    // chance to change it).
    if pending.len() != n {
        return Ok(None);
    }
    let pool = pool_objects(py, &out.pool)?;
    for (i, (b, a)) in before.iter().zip(&reqs).enumerate() {
        write_req(&pending.get_item(i)?, b, a, &pool)?;
    }
    build_result(py, pending, &out, &pool).map(Some)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(des_loop, m)?)?;
    Ok(())
}
