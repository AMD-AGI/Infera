///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Python bindings for the disaggregated event loop (`split.rs`).

use crate::des::{Status, T};
use crate::des_py::{
    all_distinct, count, draw, exact_bool, exact_float, exact_int, float_or_int, pool_objects,
    read_rates, step_cost, time_object, DecodeStep, MAX_REQUESTS, STEP_LIMIT,
};
use crate::split::{self, Host, Outcome, Params, Req};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PyString, PyTuple, PyType};

/// Most replicas a pool is given here; a deployment has a handful.
const MAX_REPLICAS: i64 = 4096;

fn read_params(t: &Bound<'_, PyTuple>, n: usize) -> Option<Params> {
    if t.len() != 22 {
        return None;
    }
    let at = |i: usize| t.get_item(i).ok();
    let clients = exact_int(&at(0)?, 0, n as i64)?;
    let closed_loop = exact_bool(&at(1)?)?;
    if closed_loop != (clients > 0) {
        return None;
    }
    let rank_budget = float_or_int(&at(6)?)?;
    Some(Params {
        clients,
        closed_loop,
        think_ms: exact_float(&at(2)?)?,
        p_max_running: count(&at(3)?)?,
        d_max_running: count(&at(4)?)?,
        token_budget: exact_int(&at(5)?, -STEP_LIMIT + 1, STEP_LIMIT - 1)?,
        rank_budget,
        long_prefill: count(&at(7)?)?,
        max_model_len: count(&at(8)?)?,
        spec_k: exact_int(&at(9)?, -(1 << 20), 1 << 20)?,
        accept: exact_float(&at(10)?)?,
        spec_rates: read_rates(&at(11)?)?,
        q_len: exact_int(&at(12)?, 1, 1 << 20)?,
        input_len: count(&at(13)?)?,
        p_replicas: exact_int(&at(14)?, 1, MAX_REPLICAS)? as usize,
        replicas: exact_int(&at(15)?, 1, MAX_REPLICAS)? as usize,
        p_pool: exact_int(&at(16)?, -STEP_LIMIT + 1, STEP_LIMIT - 1)?,
        d_pool: exact_int(&at(17)?, -STEP_LIMIT + 1, STEP_LIMIT - 1)?,
        ttft_at_decode: exact_bool(&at(18)?)?,
        ttft_at_admit: exact_bool(&at(19)?)?,
        horizon: float_or_int(&at(20)?)?,
        bound: exact_int(&at(21)?, 0, STEP_LIMIT - 1)?,
    })
}

/// Copy one `_Req` out of Python, with the object it is keyed on in the
/// handoff table. Only a request the loop has not touched yet (waiting, not
/// prefilled) with plain field types is accepted.
fn read_req<'py>(
    item: &Bound<'py, PyAny>,
    req_type: &Bound<'py, PyType>,
) -> Option<(Req, Bound<'py, PyAny>)> {
    let py = item.py();
    if !item.get_type().is(req_type) {
        return None;
    }
    let d = item.getattr(intern!(py, "__dict__")).ok()?;
    let d = d.cast_exact::<PyDict>().ok()?;
    let get = |name: &Bound<'py, PyString>| -> Option<Bound<'py, PyAny>> { d.get_item(name).ok()? };

    let idx = get(intern!(py, "idx"))?;
    if !idx.is_exact_instance_of::<PyInt>() {
        return None;
    }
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
    let kv_load_ms = exact_float(&get(intern!(py, "kv_load_ms"))?)?;
    if !kv_load_ms.is_finite() {
        return None;
    }
    let time =
        |name: &Bound<'py, PyString>| -> Option<T> { Some(T::float(exact_float(&get(name)?)?)) };
    let req = Req {
        arrival_ms: time(intern!(py, "arrival_ms"))?,
        kv_load_ms,
        prompt_len,
        output_len,
        num_computed: count(&get(intern!(py, "num_computed"))?)?,
        generated: count(&get(intern!(py, "generated"))?)?,
        prefill_done: false,
        status: Status::Waiting,
        admit_ms: time(intern!(py, "admit_ms"))?,
        first_token_ms: time(intern!(py, "first_token_ms"))?,
        finish_ms: time(intern!(py, "finish_ms"))?,
        decode_ready_ms: time(intern!(py, "decode_ready_ms"))?,
        decode_seen: exact_bool(&get(intern!(py, "decode_seen"))?)?,
        reserved_kv,
        pool_inst: count(&get(intern!(py, "pool_inst"))?)?,
        think_ms,
        itls: Vec::new(),
    };
    Some((req, idx))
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
    let time = |name: &Bound<'py, PyString>, a: T, b: T| -> PyResult<()> {
        if changed(a, b) {
            item.setattr(name, time_object(py, b)?)?;
        }
        Ok(())
    };
    time(
        intern!(py, "arrival_ms"),
        before.arrival_ms,
        after.arrival_ms,
    )?;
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
    time(intern!(py, "admit_ms"), before.admit_ms, after.admit_ms)?;
    time(
        intern!(py, "first_token_ms"),
        before.first_token_ms,
        after.first_token_ms,
    )?;
    time(intern!(py, "finish_ms"), before.finish_ms, after.finish_ms)?;
    time(
        intern!(py, "decode_ready_ms"),
        before.decode_ready_ms,
        after.decode_ready_ms,
    )?;
    if after.decode_seen && !before.decode_seen {
        item.setattr(intern!(py, "decode_seen"), true)?;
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

struct PyHost<'a, 'py> {
    py: Python<'py>,
    prefill: &'a Bound<'py, PyAny>,
    prefill_kwargs: Bound<'py, PyDict>,
    decode: DecodeStep<'a, 'py>,
    random: &'a Bound<'py, PyAny>,
    handoff: &'a Bound<'py, PyAny>,
    decode_proj: &'a Bound<'py, PyAny>,
    /// What `kv_handoff_ms` returned, call by call: the table the Python
    /// code keeps holds these very objects.
    handed: Vec<Bound<'py, PyAny>>,
    fatal: Option<PyErr>,
}

impl Host for PyHost<'_, '_> {
    fn prefill_step(&mut self, tok: i64, ctx: i64, kv: i64, reqs: i64) -> Option<T> {
        let r = self
            .prefill
            .call((0, tok, ctx, kv, reqs), Some(&self.prefill_kwargs));
        step_cost(self.py, r, &mut self.fatal)
    }

    fn decode_step(&mut self, batch: i64, ctx: i64) -> Option<T> {
        self.decode.cost(batch, ctx, &mut self.fatal)
    }

    fn random(&mut self) -> Option<f64> {
        draw(self.random, &mut self.fatal)
    }

    fn handoff(&mut self, prompt_len: i64) -> Option<T> {
        let r = self.handoff.call1((self.decode_proj, prompt_len));
        let kept = r.as_ref().ok().cloned();
        let t = step_cost(self.py, r, &mut self.fatal)?;
        self.handed.push(kept?);
        Some(t)
    }
}

fn times<'py>(py: Python<'py>, values: &[T]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for &t in values {
        list.append(time_object(py, t)?)?;
    }
    Ok(list)
}

fn build_result<'py>(
    py: Python<'py>,
    pending: &Bound<'py, PyList>,
    keys: &[Bound<'py, PyAny>],
    handed: &[Bound<'py, PyAny>],
    out: &Outcome,
) -> PyResult<Bound<'py, PyTuple>> {
    let done = PyList::empty(py);
    for &i in &out.done {
        done.append(pending.get_item(i)?)?;
    }
    // handoff[r.idx] = ms, in the order the handoffs were priced.
    let handoff = PyDict::new(py);
    for (&ri, ms) in out.handoffs.iter().zip(handed) {
        handoff.set_item(&keys[ri], ms)?;
    }
    let items: Vec<Bound<'py, PyAny>> = vec![
        done.into_any(),
        handoff.into_any(),
        times(py, &out.now_p)?.into_any(),
        times(py, &out.now_d)?.into_any(),
        times(py, &out.p_busy)?.into_any(),
        times(py, &out.d_busy)?.into_any(),
        out.p_steps.into_pyobject(py)?.into_any(),
        out.d_steps.into_pyobject(py)?.into_any(),
        out.pk_p_batch.into_pyobject(py)?.into_any(),
        out.pk_d_batch.into_pyobject(py)?.into_any(),
        out.pk_q_tokens.into_pyobject(py)?.into_any(),
        out.pk_maxbatch.into_pyobject(py)?.into_any(),
        out.pk_kv_peak.into_pyobject(py)?.into_any(),
    ];
    PyTuple::new(py, items)
}

/// Run the event loop of `des.simulate_disaggregated`.
///
/// `pending` is the request list as the loop finds it, `prefill_step` the
/// prefill pool's `mixed_step_ms`, `decode_step` the decode pool's
/// `decode_step_ms`, `random` the run's `rng.random`, `handoff` the
/// projector's `kv_handoff_ms` (called with `decode_proj` and a prompt
/// length), and `params` the loop's scalar inputs in the order `read_params`
/// reads them. Returns the locals the code after the loop uses, with the
/// requests updated in place -- or `None`, with nothing changed except what
/// calling those four changes, when the Python loop has to run instead.
///
/// `decode_bucket` is as for `des_loop`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn des_split_loop<'py>(
    py: Python<'py>,
    req_type: &Bound<'py, PyType>,
    pending: &Bound<'py, PyAny>,
    prefill_step: &Bound<'py, PyAny>,
    decode_step: &Bound<'py, PyAny>,
    random: &Bound<'py, PyAny>,
    handoff: &Bound<'py, PyAny>,
    decode_proj: &Bound<'py, PyAny>,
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
    if n == 0 || n > MAX_REQUESTS || !all_distinct(pending) {
        return Ok(None);
    }
    let Some(params) = read_params(params, n) else {
        return Ok(None);
    };
    let mut before: Vec<Req> = Vec::with_capacity(n);
    let mut keys: Vec<Bound<'py, PyAny>> = Vec::with_capacity(n);
    for item in pending.iter() {
        match read_req(&item, req_type) {
            Some((r, idx)) => {
                before.push(r);
                keys.push(idx);
            }
            None => return Ok(None),
        }
    }
    let mut reqs = before.clone();

    let prefill_kwargs = PyDict::new(py);
    prefill_kwargs.set_item(intern!(py, "prefill_seqs"), py.None())?;
    let mut host = PyHost {
        py,
        prefill: prefill_step,
        prefill_kwargs,
        decode: DecodeStep::new(decode_step, decode_bucket)?,
        random,
        handoff,
        decode_proj,
        handed: Vec::new(),
        fatal: None,
    };
    let Some(out) = split::run(&mut reqs, &params, &mut host) else {
        return match host.fatal.take() {
            Some(err) => Err(err),
            None => Ok(None),
        };
    };
    // The request list must still be what was read (the callbacks had the
    // chance to change it).
    if pending.len() != n || out.handoffs.len() != host.handed.len() {
        return Ok(None);
    }
    let pool = pool_objects(py, &out.pool)?;
    let result = build_result(py, pending, &keys, &host.handed, &out)?;
    for (i, (b, a)) in before.iter().zip(&reqs).enumerate() {
        write_req(&pending.get_item(i)?, b, a, &pool)?;
    }
    Ok(Some(result))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(des_split_loop, m)?)?;
    Ok(())
}
