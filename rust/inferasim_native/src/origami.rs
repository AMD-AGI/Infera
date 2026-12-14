///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Steady-state path of `OrigamiGEMMBackend.simulate_gemm`.
//!
//! A projection prices the same few hundred GEMM shapes thousands of times.
//! After the first time, the Python method does no modelling at all: it finds
//! the hardware it already built, finds the tile Origami already selected in
//! the module's memo, converts cycles to milliseconds and applies the roofline
//! cap. That path -- and only that path -- is reproduced here.
//!
//! Everything is read from the live Python objects on every call (the
//! module's tables and switches, the backend's attributes, `os.environ`), so
//! a change to any of them is seen exactly as the Python method would see it.
//! Whatever is not the steady state is declined with `None` and the Python
//! method runs: a backend that still has to initialise, hardware or a tile
//! that is not memoised yet, a clock set through the environment after the
//! backend was built, argument types other than plain `int` / `str` / `bool`,
//! a subclass, or a helper that has been replaced (monkeypatched).
//!
//! One piece of `_ensure_initialized` is reproduced as well: going back to a
//! datatype the backend has been initialised for before. A projection's
//! profilers share one backend and ask it for `bf16` and `fp8` GEMMs in turn,
//! and each turn rebuilt the same few dozen candidate configs through the
//! Origami bindings. `remember` notes what an initialisation left behind;
//! `switch_dtype` puts it back -- the same attributes, the same line on
//! stdout -- after checking that an initialisation now would be given the
//! same hardware, datatype, tiles and occupancies.

use crate::value::{f, i, pymax, pymin, take_poison, Kind, EXACT_LIMIT, V};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};
use std::sync::atomic::{AtomicU64, Ordering};

macro_rules! names {
    ($($id:ident = $s:literal),* $(,)?) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        enum N { $($id),* }
        const NAME_STRS: &[&str] = &[$($s),*];
    };
}

names! {
    // instance attributes
    dict = "__dict__",
    gpu_arch = "_gpu_arch",
    clock_override_mhz = "_clock_override_mhz",
    hardware = "_hardware",
    hardware_by_khz = "_hardware_by_khz",
    hardware_keys = "_hardware_keys",
    configs_key = "_configs_key",
    initialized = "_initialized",
    init_dtype = "_init_dtype",
    fp8_origami_str = "_fp8_origami_str",
    configs = "_configs",
    clock_ghz_attr = "_clock_ghz",
    init_memo = "_native_init_memo",
    // methods this path stands in for
    is_available = "is_available",
    ensure_initialized = "_ensure_initialized",
    hardware_at = "_hardware_at",
    roofline_ceiling_ms = "_roofline_ceiling_ms",
    hbm_bandwidth_gbps = "hbm_bandwidth_gbps",
    resolve_fp8_mi = "_resolve_fp8_mi",
    // module functions this path stands in for
    resolve_clock_mhz = "resolve_clock_mhz",
    profile_arch = "_profile_arch",
    peak_dtype = "_peak_dtype",
    dtype_peak_tflops = "dtype_peak_tflops",
    dtype_clock_mhz = "dtype_clock_mhz",
    dtype_operand_bytes = "_dtype_operand_bytes",
    try_import_origami = "_try_import_origami",
    os = "os",
    // module state
    origami_available = "_origami_available",
    origami = "_origami",
    select_cache_enabled = "_SELECT_CACHE_ENABLED",
    select_cache = "_SELECT_CACHE",
    known_profiles = "_KNOWN_PROFILES",
    peak_tflops = "_PEAK_TFLOPS",
    flops_per_cu_clock = "_FLOPS_PER_CU_CLOCK",
    dtype_fallback = "_DTYPE_FALLBACK",
    operand_bytes = "_OPERAND_BYTES",
    dtype_map = "_DTYPE_MAP",
    roofline_mem_eff = "_ROOFLINE_MEM_EFF",
    roofline_compute_eff = "_ROOFLINE_COMPUTE_EFF",
    fallback_hbm_bw_gbps = "_FALLBACK_HBM_BW_GBPS",
    simulation_result = "SimulationResult",
    candidate_tile_sizes = "_candidate_tile_sizes",
    default_occupancies = "_DEFAULT_OCCUPANCIES",
    print = "print",
    builtins = "__builtins__",
    format = "__format__",
    // Origami hardware and config attributes
    hw_n_cu = "N_CU",
    hw_num_xcd = "NUM_XCD",
    mi = "mi",
    dim_m = "m",
    dim_n = "n",
    dim_k = "k",
    // profile attributes
    n_cu = "n_cu",
    arch_enum_name = "arch_enum_name",
    // os.environ
    environ = "environ",
    data = "_data",
    // literals and result fields
    bf16 = "bf16",
    backend = "backend",
    origami_name = "origami",
    meta_gpu_arch = "gpu_arch",
    latency_cycles = "latency_cycles",
    clock_ghz = "clock_ghz",
    dtype = "dtype",
    batch = "batch",
    best_tile = "best_tile",
    best_occupancy = "best_occupancy",
    forward_time_ms = "forward_time_ms",
    tflops = "tflops",
    metadata = "metadata",
}

/// Module-level functions whose bodies are folded into this path. If the
/// module's name no longer points at the function captured at install time,
/// somebody replaced it and the Python method must run.
const GLOBAL_GUARDS: &[N] = &[
    N::resolve_clock_mhz,
    N::profile_arch,
    N::peak_dtype,
    N::dtype_peak_tflops,
    N::dtype_clock_mhz,
    N::dtype_operand_bytes,
    N::try_import_origami,
    N::os,
];

/// The same for methods (and the one property) of the backend class.
const CLASS_GUARDS: &[N] = &[
    N::is_available,
    N::ensure_initialized,
    N::hardware_at,
    N::roofline_ceiling_ms,
    N::hbm_bandwidth_gbps,
    N::resolve_fp8_mi,
];

/// Methods an instance could shadow through its own `__dict__`.
const INSTANCE_SHADOWS: &[N] = &[
    N::is_available,
    N::ensure_initialized,
    N::hardware_at,
    N::roofline_ceiling_ms,
    N::resolve_fp8_mi,
];

const RANK_ENV: &[u8] = b"RANK";
const CLOCK_ENV: &[u8] = b"INFERASIM_GPU_CLOCK_MHZ";

/// A datatype switch that has been checked and is ready to be made.
struct Switch<'py> {
    /// `_fp8_origami_str`, assigned only when the datatype is `fp8`.
    fp8_str: Option<Bound<'py, PyAny>>,
    configs: Bound<'py, PyList>,
    key: Bound<'py, PyTuple>,
    /// `print` and the line to print, when this is rank 0.
    announce: Option<(Bound<'py, PyAny>, String)>,
}

#[pyclass(frozen, module = "infera.projection.native._inferasim_native")]
pub struct OrigamiFast {
    globals: Py<PyDict>,
    cls: Py<PyType>,
    names: Vec<Py<PyString>>,
    global_guards: Vec<Py<PyAny>>,
    class_guards: Vec<Py<PyAny>>,
    environ_type: Py<PyType>,
    clock_env: Py<PyBytes>,
    rank_env: Py<PyBytes>,
    switched: AtomicU64,
    native: AtomicU64,
    fallback: AtomicU64,
}

/// An exact Python `int` or finite `float`, as the model's number type.
fn num(obj: &Bound<'_, PyAny>) -> Option<V> {
    if let Ok(x) = obj.cast_exact::<PyFloat>() {
        let v = x.value();
        v.is_finite().then_some(f(v))
    } else if obj.is_exact_instance_of::<PyInt>() {
        match obj.extract::<i64>() {
            Ok(n) if (n as f64).abs() < EXACT_LIMIT => Some(i(n)),
            _ => None,
        }
    } else {
        None
    }
}

/// An exact Python `int` small enough to be exact in a double.
fn exact_int(obj: &Bound<'_, PyAny>) -> Option<i64> {
    match num(obj) {
        Some(V { v, k: Kind::Int }) => Some(v as i64),
        _ => None,
    }
}

fn is_true(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast_exact::<PyBool>()
        .map(|b| b.is_true())
        .unwrap_or(false)
}

/// Whether `s.lower().strip()` is `s` itself, for a non-empty `s`: printable
/// ASCII with no upper-case letter and no white space anywhere.
fn normalized(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| (0x21..=0x7e).contains(&b) && !b.is_ascii_uppercase())
}

/// Python `round(x)` of a float: nearest integer, ties to even, as an `int`.
fn pyround(x: V) -> Option<i64> {
    if x.k != Kind::Float || !x.v.is_finite() {
        return None;
    }
    let r = x.v.round_ties_even();
    (r.abs() < EXACT_LIMIT).then_some(r as i64)
}

impl OrigamiFast {
    fn name<'py>(&self, py: Python<'py>, n: N) -> &Bound<'py, PyString> {
        self.names[n as usize].bind(py)
    }

    /// `os.environ` as stored: `Some(None)` when `key` is unset, the raw
    /// bytes when it is set. `None` when `os.environ` is not the mapping the
    /// interpreter created.
    fn env<'py>(
        &self,
        py: Python<'py>,
        os: &Bound<'py, PyAny>,
        key: &Bound<'py, PyBytes>,
    ) -> Option<Option<Bound<'py, PyBytes>>> {
        let environ = os.getattr(self.name(py, N::environ)).ok()?;
        if !environ.get_type().is(self.environ_type.bind(py)) {
            return None;
        }
        let data = environ.getattr(self.name(py, N::data)).ok()?;
        let data = data.cast_exact::<PyDict>().ok()?;
        match data.get_item(key).ok()? {
            None => Some(None),
            Some(v) => Some(Some(v.cast_into_exact::<PyBytes>().ok()?)),
        }
    }

    /// `os.getenv("INFERASIM_GPU_CLOCK_MHZ")` is unset or empty. `None` when
    /// it holds a value (Python would parse it).
    fn clock_env_unset(&self, py: Python<'_>, os: &Bound<'_, PyAny>) -> Option<()> {
        match self.env(py, os, self.clock_env.bind(py))? {
            None => Some(()),
            Some(v) => v.as_bytes().is_empty().then_some(()),
        }
    }

    /// `int(os.getenv("RANK", "0")) == 0`, for values that are plain decimal
    /// digits; `None` for anything else `int()` might accept or reject.
    fn is_rank_0(&self, py: Python<'_>, os: &Bound<'_, PyAny>) -> Option<bool> {
        match self.env(py, os, self.rank_env.bind(py))? {
            None => Some(true),
            Some(v) => {
                let v = v.as_bytes();
                if v.is_empty() || v.len() > 9 || !v.iter().all(u8::is_ascii_digit) {
                    return None;
                }
                Some(v.iter().all(|b| *b == b'0'))
            }
        }
    }

    /// What `_ensure_initialized(dtype)` would do for a backend that is
    /// initialised for another datatype but has been initialised for `dtype`
    /// before (see `remember`): everything checked and prepared, nothing
    /// changed yet. `None` when the Python method has to do it.
    fn plan_switch<'py>(
        &self,
        py: Python<'py>,
        g: &Bound<'py, PyDict>,
        d: &Bound<'py, PyDict>,
        dtype: &Bound<'py, PyString>,
        dtype_str: &str,
    ) -> Option<Switch<'py>> {
        let nm = |x: N| self.name(py, x);
        let glob = |x: N| -> Option<Bound<'py, PyAny>> { g.get_item(nm(x)).ok()? };
        let attr = |x: N| -> Option<Bound<'py, PyAny>> { d.get_item(nm(x)).ok()? };

        let memo = attr(N::init_memo)?.cast_into_exact::<PyDict>().ok()?;
        let entry = memo.get_item(dtype).ok()??;
        let entry = entry.cast_exact::<PyTuple>().ok()?;
        if entry.len() != 5 {
            return None;
        }
        // The same hardware object and the same Origami module as then.
        let hardware = attr(N::hardware)?;
        if hardware.is_none() || !hardware.is(&entry.get_item(0).ok()?) {
            return None;
        }
        if !glob(N::origami)?.is(&entry.get_item(1).ok()?) {
            return None;
        }
        let configs = entry.get_item(2).ok()?.cast_into_exact::<PyList>().ok()?;
        let key = entry.get_item(3).ok()?.cast_into_exact::<PyTuple>().ok()?;
        if key.len() != 4 || configs.is_empty() {
            return None;
        }
        let fp8 = dtype_str == "fp8";
        let mi_dtype_str = key.get_item(1).ok()?;
        let mi_dtype = mi_dtype_str.cast_exact::<PyString>().ok()?.to_str().ok()?;
        let fp8_str = if fp8 {
            // ``_resolve_fp8_mi`` depends on the module and the hardware only.
            let was = entry.get_item(4).ok()?;
            let s = was.cast_exact::<PyString>().ok()?.to_str().ok()?;
            if s.is_empty() || s != mi_dtype {
                return None;
            }
            Some(was)
        } else {
            // origami_str = _DTYPE_MAP.get(dtype, "bf16")
            let table = glob(N::dtype_map)?.cast_into_exact::<PyDict>().ok()?;
            let now = match table.get_item(dtype).ok()? {
                Some(v) => v.cast_into_exact::<PyString>().ok()?,
                None => nm(N::bf16).clone(),
            };
            if now.to_str().ok()? != mi_dtype {
                return None;
            }
            None
        };
        // mi_hardware_key = self._hardware_keys.get(id(self._hardware))
        let hardware_keys = attr(N::hardware_keys)?;
        let hardware_key = hardware_keys
            .cast_exact::<PyDict>()
            .ok()?
            .get_item(hardware.as_ptr() as usize)
            .ok()??;
        if hardware_key.is_none() || !hardware_key.eq(key.get_item(0).ok()?).ok()? {
            return None;
        }
        // The candidate list is tiles x occupancies around one instruction.
        let mi = configs.get_item(0).ok()?.getattr(nm(N::mi)).ok()?;
        let mi_k = mi.getattr(nm(N::dim_k)).ok()?;
        let tiles = glob(N::candidate_tile_sizes)?.call1((&mi_k,)).ok()?;
        let tiles = tiles.cast_exact::<PyList>().ok()?;
        if !tiles.to_tuple().eq(key.get_item(2).ok()?).ok()? {
            return None;
        }
        let occupancies = glob(N::default_occupancies)?;
        let occupancies = occupancies.cast_exact::<PyList>().ok()?;
        if !occupancies.to_tuple().eq(key.get_item(3).ok()?).ok()? {
            return None;
        }
        if configs.len() != tiles.len().checked_mul(occupancies.len())? {
            return None;
        }

        let os = glob(N::os)?;
        let announce = if self.is_rank_0(py, &os)? {
            // An f-string field is ``format(value, "")``.
            let text = |obj: &Bound<'py, PyAny>| -> Option<String> {
                obj.call_method1(nm(N::format), ("",))
                    .ok()?
                    .cast_into_exact::<PyString>()
                    .ok()?
                    .to_str()
                    .ok()
                    .map(str::to_owned)
            };
            let line = format!(
                "[inferasim:Origami] Initialised: N_CU={}, NUM_XCD={}, clock={} GHz, MI={}x{}x{}, dtype={}, {} candidate configs",
                text(&hardware.getattr(nm(N::hw_n_cu)).ok()?)?,
                text(&hardware.getattr(nm(N::hw_num_xcd)).ok()?)?,
                text(&attr(N::clock_ghz_attr)?)?,
                text(&mi.getattr(nm(N::dim_m)).ok()?)?,
                text(&mi.getattr(nm(N::dim_n)).ok()?)?,
                text(&mi_k)?,
                dtype_str,
                configs.len(),
            );
            let print = match glob(N::print) {
                Some(p) => p,
                None => {
                    let builtins = glob(N::builtins)?;
                    match builtins.cast_exact::<PyDict>() {
                        Ok(b) => b.get_item(nm(N::print)).ok()??,
                        Err(_) => builtins.getattr(nm(N::print)).ok()?,
                    }
                }
            };
            Some((print, line))
        } else {
            None
        };
        Some(Switch {
            fp8_str,
            configs,
            key,
            announce,
        })
    }

    /// Carry out a planned switch, in the order the Python method assigns.
    fn apply_switch<'py>(
        &self,
        py: Python<'py>,
        d: &Bound<'py, PyDict>,
        dtype: &Bound<'py, PyString>,
        plan: Switch<'py>,
    ) -> PyResult<()> {
        let nm = |x: N| self.name(py, x);
        if let Some(fp8_str) = plan.fp8_str {
            d.set_item(nm(N::fp8_origami_str), fp8_str)?;
        }
        d.set_item(nm(N::configs), plan.configs)?;
        d.set_item(nm(N::init_dtype), dtype)?;
        d.set_item(nm(N::configs_key), plan.key)?;
        if let Some((print, line)) = plan.announce {
            print.call1((line,))?;
        }
        d.set_item(nm(N::initialized), true)?;
        self.switched.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fast<'py>(
        &self,
        py: Python<'py>,
        backend: &Bound<'py, PyAny>,
        m: &Bound<'py, PyAny>,
        n: &Bound<'py, PyAny>,
        k: &Bound<'py, PyAny>,
        dtype: &Bound<'py, PyAny>,
        trans_a: &Bound<'py, PyAny>,
        trans_b: &Bound<'py, PyAny>,
        batch: &Bound<'py, PyAny>,
        raised: &mut Option<PyErr>,
    ) -> Option<Bound<'py, PyAny>> {
        let nm = |x: N| self.name(py, x);

        // ---- nothing this path stands in for has been replaced ----
        let cls = self.cls.bind(py);
        if !backend.get_type().is(cls) {
            return None;
        }
        let g = self.globals.bind(py);
        let glob = |x: N| -> Option<Bound<'py, PyAny>> { g.get_item(nm(x)).ok()? };
        for (name, want) in GLOBAL_GUARDS.iter().zip(&self.global_guards) {
            if !glob(*name)?.is(want.bind(py)) {
                return None;
            }
        }
        for (name, want) in CLASS_GUARDS.iter().zip(&self.class_guards) {
            if !cls.getattr(nm(*name)).ok()?.is(want.bind(py)) {
                return None;
            }
        }
        let d = backend.getattr(nm(N::dict)).ok()?;
        let d = d.cast_exact::<PyDict>().ok()?;
        for name in INSTANCE_SHADOWS {
            if d.get_item(nm(*name)).ok()?.is_some() {
                return None;
            }
        }
        let attr = |x: N| -> Option<Bound<'py, PyAny>> { d.get_item(nm(x)).ok()? };
        let table =
            |x: N| -> Option<Bound<'py, PyDict>> { glob(x)?.cast_into_exact::<PyDict>().ok() };

        // ---- is_available() ----
        if !is_true(&glob(N::origami_available)?) {
            return None;
        }
        let origami = glob(N::origami)?;
        if origami.is_none() {
            return None;
        }

        // ---- arguments ----
        let (mi, ni, ki, bi) = (
            exact_int(m)?,
            exact_int(n)?,
            exact_int(k)?,
            exact_int(batch)?,
        );
        let dtype_s = dtype.cast_exact::<PyString>().ok()?;
        let dtype_str = dtype_s.to_str().ok()?;
        let trans_a = trans_a.cast_exact::<PyBool>().ok()?;
        let trans_b = trans_b.cast_exact::<PyBool>().ok()?;

        // ---- _ensure_initialized(dtype): when it has nothing to do, or
        // only has to go back to a datatype it has built before ----
        if attr(N::hardware)?.is_none() || !is_true(&attr(N::initialized)?) {
            return None;
        }
        let init_dtype = attr(N::init_dtype)?;
        if init_dtype.cast_exact::<PyString>().ok()?.to_str().ok()? != dtype_str {
            let plan = self.plan_switch(py, g, d, dtype_s, dtype_str)?;
            // From here the backend is as the Python method would leave it,
            // so declining further down hands Python a finished switch.
            if let Err(err) = self.apply_switch(py, d, dtype_s, plan) {
                *raised = Some(err);
                return None;
            }
        }

        // ---- _hardware_at(dtype) ----
        let arch_obj = attr(N::gpu_arch)?;
        let arch_s = arch_obj.cast_exact::<PyString>().ok()?;
        if !normalized(arch_s.to_str().ok()?) {
            return None;
        }
        let profiles = table(N::known_profiles)?;
        let profile = profiles.get_item(arch_s).ok()??;

        // resolve_clock_mhz(self._clock_override_mhz)
        let override_obj = attr(N::clock_override_mhz)?;
        let clock: Option<V> = if override_obj.is_none() {
            None
        } else {
            match exact_int(&override_obj)? {
                0 => None,
                c => Some(i(c)),
            }
        };
        if clock.is_none() {
            self.clock_env_unset(py, &glob(N::os)?)?;
        }

        // key = str(dtype or "bf16").lower().strip()
        let bf16 = nm(N::bf16).as_any();
        let key_obj: &Bound<'py, PyAny> = if dtype_str.is_empty() { bf16 } else { dtype };
        if !dtype_str.is_empty() && !normalized(dtype_str) {
            return None;
        }

        // _peak_dtype(arch, dtype)
        let peaks = table(N::peak_tflops)?.get_item(arch_s).ok()??;
        let peaks = peaks.cast_exact::<PyDict>().ok()?;
        let fallback = table(N::dtype_fallback)?;
        let mut peak_key = key_obj.clone();
        let mut hops = 0;
        while !peaks.contains(&peak_key).ok()? {
            let Some(next) = fallback.get_item(&peak_key).ok()? else {
                break;
            };
            if !next.is_exact_instance_of::<PyString>() {
                return None;
            }
            peak_key = next;
            hops += 1;
            if hops > 32 {
                return None;
            }
        }
        if !peaks.contains(&peak_key).ok()? {
            peak_key = bf16.clone();
        }

        let n_cu = num(&profile.getattr(nm(N::n_cu)).ok()?)?;
        let enum_name = profile.getattr(nm(N::arch_enum_name)).ok()?;
        if !enum_name.is_exact_instance_of::<PyString>() {
            return None;
        }
        let per_cu = table(N::flops_per_cu_clock)?.get_item(&enum_name).ok()??;
        let per_cu = num(&per_cu
            .cast_exact::<PyDict>()
            .ok()?
            .get_item(&peak_key)
            .ok()??)?;
        let peak = num(&peaks.get_item(&peak_key).ok()??)?;

        take_poison();
        // dtype_clock_mhz(self._gpu_arch, dtype, self._clock_override_mhz)
        let clock_mhz = match clock {
            Some(c) => f(c.v),
            None => peak * f(1e6) / (n_cu * per_cu),
        };
        if take_poison() {
            return None;
        }
        let khz = pyround(clock_mhz * i(1000))?;
        let by_khz = attr(N::hardware_by_khz)?;
        let hardware = by_khz.cast_exact::<PyDict>().ok()?.get_item(khz).ok()??;
        let clock_ghz = i(khz) / f(1e6);

        // ---- the Origami datatype this GEMM is selected as ----
        let fp8_str = attr(N::fp8_origami_str)?;
        let fp8_resolved = if fp8_str.is_none() {
            false
        } else {
            !fp8_str
                .cast_exact::<PyString>()
                .ok()?
                .to_str()
                .ok()?
                .is_empty()
        };
        let origami_dtype_str = if dtype_str == "fp8" && fp8_resolved {
            fp8_str
        } else {
            match table(N::dtype_map)?.get_item(dtype).ok()? {
                Some(v) => v,
                None => bf16.clone(),
            }
        };

        // ---- the memoised tile selection ----
        if !is_true(&glob(N::select_cache_enabled)?) {
            return None;
        }
        let hardware_keys = attr(N::hardware_keys)?;
        let hardware_key = hardware_keys
            .cast_exact::<PyDict>()
            .ok()?
            .get_item(hardware.as_ptr() as usize)
            .ok()??;
        let configs_key = attr(N::configs_key)?;
        if hardware_key.is_none() || configs_key.is_none() {
            return None;
        }
        let select_key = PyTuple::new(
            py,
            [
                (origami.as_ptr() as usize)
                    .into_pyobject(py)
                    .ok()?
                    .into_any(),
                hardware_key,
                configs_key,
                m.clone(),
                n.clone(),
                k.clone(),
                batch.clone(),
                trans_a.clone().into_any(),
                trans_b.clone().into_any(),
                origami_dtype_str,
            ],
        )
        .ok()?;
        let selected = table(N::select_cache)?.get_item(&select_key).ok()??;
        let selected = selected.cast_exact::<PyTuple>().ok()?;
        if selected.len() != 3 {
            return None;
        }
        let latency_obj = selected.get_item(0).ok()?;
        let latency = num(&latency_obj)?;

        // ---- _roofline_ceiling_ms inputs ----
        let hbm = profile.getattr(nm(N::hbm_bandwidth_gbps)).ok()?;
        let bw = match if hbm.is_none() {
            None
        } else {
            Some(num(&hbm)?)
        } {
            Some(v) if v.truthy() => v,
            _ => num(&glob(N::fallback_hbm_bw_gbps)?)?,
        };
        let native_fp8 = dtype_str == "fp8";
        let in_bytes = match table(N::operand_bytes)?.get_item(key_obj).ok()? {
            Some(v) => num(&v)?,
            None => f(if native_fp8 { 1.0 } else { 2.0 }),
        };
        let mem_eff = num(&glob(N::roofline_mem_eff)?)?;
        let compute_eff = num(&glob(N::roofline_compute_eff)?)?;

        // ---- arithmetic, statement for statement ----
        take_poison();
        let (m_, n_, k_, b_) = (i(mi), i(ni), i(ki), i(bi));
        let (fm, fnn) = (f(mi as f64), f(ni as f64));

        let mut time_ms = latency / (clock_ghz * f(1e6));

        let out_bytes = i(2);
        let peak_tflops = match clock {
            None => peak,
            Some(c) => n_cu * per_cu * c / f(1e6),
        };
        let mut mem_bytes = (fm * k_ + fnn * k_) * in_bytes + fm * n_ * out_bytes;
        mem_bytes = mem_bytes * pymax(i(1), b_);
        let t_mem_ms = mem_bytes / (bw * f(1e9) * mem_eff) * f(1e3);
        let flops = f(2.0) * m_ * n_ * k_ * pymax(i(1), b_);
        let t_compute_ms = flops / (peak_tflops * f(1e12) * compute_eff) * f(1e3);
        let ceiling_ms = pymax(t_mem_ms, t_compute_ms);

        if ceiling_ms.v > 0.0 {
            time_ms = pymin(time_ms, ceiling_ms);
        }

        let flops = f(2.0) * m_ * n_ * k_ * b_;
        let time_s = time_ms / f(1e3);
        let tflops = if time_s.v > 0.0 {
            flops / time_s / f(1e12)
        } else {
            f(0.0)
        };
        if take_poison() || time_ms.k != Kind::Float || tflops.k != Kind::Float {
            return None;
        }

        // ---- SimulationResult(forward_time_ms=..., tflops=..., metadata={...}) ----
        let metadata = PyDict::new(py);
        metadata
            .set_item(nm(N::backend), nm(N::origami_name))
            .ok()?;
        metadata.set_item(nm(N::meta_gpu_arch), &arch_obj).ok()?;
        metadata
            .set_item(nm(N::latency_cycles), &latency_obj)
            .ok()?;
        metadata.set_item(nm(N::clock_ghz), clock_ghz.v).ok()?;
        metadata.set_item(nm(N::dtype), dtype).ok()?;
        metadata.set_item(nm(N::batch), batch).ok()?;
        metadata
            .set_item(nm(N::best_tile), selected.get_item(1).ok()?)
            .ok()?;
        metadata
            .set_item(nm(N::best_occupancy), selected.get_item(2).ok()?)
            .ok()?;
        let kwargs = PyDict::new(py);
        kwargs.set_item(nm(N::forward_time_ms), time_ms.v).ok()?;
        kwargs.set_item(nm(N::tflops), tflops.v).ok()?;
        kwargs.set_item(nm(N::metadata), metadata).ok()?;
        glob(N::simulation_result)?.call((), Some(&kwargs)).ok()
    }
}

impl OrigamiFast {
    fn remember_inner<'py>(
        &self,
        py: Python<'py>,
        backend: &Bound<'py, PyAny>,
        dtype: &Bound<'py, PyAny>,
    ) -> Option<()> {
        let nm = |x: N| self.name(py, x);
        if !backend.get_type().is(self.cls.bind(py)) {
            return None;
        }
        let dtype = dtype.cast_exact::<PyString>().ok()?;
        let d = backend.getattr(nm(N::dict)).ok()?;
        let d = d.cast_exact::<PyDict>().ok()?;
        let attr = |x: N| -> Option<Bound<'py, PyAny>> { d.get_item(nm(x)).ok()? };
        if !is_true(&attr(N::initialized)?) {
            return None;
        }
        let init_dtype = attr(N::init_dtype)?;
        if init_dtype.cast_exact::<PyString>().ok()?.to_str().ok()? != dtype.to_str().ok()? {
            return None;
        }
        let hardware = attr(N::hardware)?;
        let origami = self.globals.bind(py).get_item(nm(N::origami)).ok()??;
        let configs = attr(N::configs)?;
        let key = attr(N::configs_key)?;
        if hardware.is_none()
            || origami.is_none()
            || !configs.is_exact_instance_of::<PyList>()
            || !key.is_exact_instance_of::<PyTuple>()
        {
            return None;
        }
        let memo = match attr(N::init_memo) {
            Some(m) => m.cast_into_exact::<PyDict>().ok()?,
            None => {
                let m = PyDict::new(py);
                d.set_item(nm(N::init_memo), &m).ok()?;
                m
            }
        };
        if let Some(old) = memo.get_item(dtype).ok()? {
            let old = old.cast_exact::<PyTuple>().ok()?;
            if old.len() == 5
                && old.get_item(0).ok()?.is(&hardware)
                && old.get_item(1).ok()?.is(&origami)
                && old.get_item(2).ok()?.is(&configs)
                && old.get_item(3).ok()?.is(&key)
            {
                return Some(());
            }
        }
        let entry = PyTuple::new(
            py,
            [hardware, origami, configs, key, attr(N::fp8_origami_str)?],
        )
        .ok()?;
        memo.set_item(dtype, entry).ok()
    }
}

#[pymethods]
impl OrigamiFast {
    /// `globals` is the `origami_backend` module's namespace and `cls` its
    /// `OrigamiGEMMBackend`, both as they are right after the module body ran.
    #[new]
    fn new(py: Python<'_>, globals: Bound<'_, PyDict>, cls: Bound<'_, PyType>) -> PyResult<Self> {
        let names: Vec<Py<PyString>> = NAME_STRS
            .iter()
            .map(|s| PyString::intern(py, s).unbind())
            .collect();
        let name = |n: N| names[n as usize].bind(py);
        let mut global_guards = Vec::new();
        for n in GLOBAL_GUARDS {
            global_guards.push(globals.as_any().get_item(name(*n))?.unbind());
        }
        let mut class_guards = Vec::new();
        for n in CLASS_GUARDS {
            class_guards.push(cls.getattr(name(*n))?.unbind());
        }
        let os = globals.as_any().get_item(name(N::os))?;
        let environ = os.getattr(name(N::environ))?;
        environ
            .getattr(name(N::data))?
            .cast_into_exact::<PyDict>()?;
        Ok(OrigamiFast {
            environ_type: environ.get_type().unbind(),
            clock_env: PyBytes::new(py, CLOCK_ENV).unbind(),
            rank_env: PyBytes::new(py, RANK_ENV).unbind(),
            switched: AtomicU64::new(0),
            globals: globals.unbind(),
            cls: cls.unbind(),
            names,
            global_guards,
            class_guards,
            native: AtomicU64::new(0),
            fallback: AtomicU64::new(0),
        })
    }

    /// `backend.simulate_gemm(m, n, k, dtype, trans_a, trans_b, batch)` when
    /// the call is a repeat the backend has everything memoised for; `None`
    /// when the Python method has to run.
    #[allow(clippy::too_many_arguments)]
    fn gemm<'py>(
        &self,
        py: Python<'py>,
        backend: &Bound<'py, PyAny>,
        m: &Bound<'py, PyAny>,
        n: &Bound<'py, PyAny>,
        k: &Bound<'py, PyAny>,
        dtype: &Bound<'py, PyAny>,
        trans_a: &Bound<'py, PyAny>,
        trans_b: &Bound<'py, PyAny>,
        batch: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let mut raised = None;
        let out = self.fast(
            py,
            backend,
            m,
            n,
            k,
            dtype,
            trans_a,
            trans_b,
            batch,
            &mut raised,
        );
        if let Some(err) = raised {
            // ``print`` raised: the Python method would have raised it too.
            return Err(err);
        }
        if out.is_none() {
            self.fallback.fetch_add(1, Ordering::Relaxed);
        } else {
            self.native.fetch_add(1, Ordering::Relaxed);
        }
        Ok(out)
    }

    /// Note what the backend's initialisation for `dtype` left behind, so a
    /// later return to `dtype` can be made here. Called after the Python
    /// method has run; does nothing unless the backend is in exactly the
    /// state `_ensure_initialized(dtype)` produces.
    fn remember<'py>(
        &self,
        py: Python<'py>,
        backend: &Bound<'py, PyAny>,
        dtype: &Bound<'py, PyAny>,
    ) {
        let _ = self.remember_inner(py, backend, dtype);
    }

    /// How many times a datatype switch was made here.
    fn switches(&self) -> u64 {
        self.switched.load(Ordering::Relaxed)
    }

    /// `(native, fallback)` call counts since the last `reset_stats()`.
    fn stats(&self) -> (u64, u64) {
        (
            self.native.load(Ordering::Relaxed),
            self.fallback.load(Ordering::Relaxed),
        )
    }

    fn reset_stats(&self) {
        self.switched.store(0, Ordering::Relaxed);
        self.native.store(0, Ordering::Relaxed);
        self.fallback.store(0, Ordering::Relaxed);
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<OrigamiFast>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_strings() {
        for s in ["bf16", "fp8", "mi355x", "fp8_e4m3", "a-b.c"] {
            assert!(normalized(s), "{s}");
        }
        for s in ["", "FP8", " fp8", "fp8 ", "fp\t8", "fp8\u{1c}", "fpé"] {
            assert!(!normalized(s), "{s:?}");
        }
    }

    #[test]
    fn round_is_ties_to_even() {
        assert_eq!(pyround(f(0.5)), Some(0));
        assert_eq!(pyround(f(1.5)), Some(2));
        assert_eq!(pyround(f(2.5)), Some(2));
        assert_eq!(pyround(f(-2.5)), Some(-2));
        assert_eq!(pyround(f(1668930.4999)), Some(1668930));
        assert_eq!(pyround(f(f64::NAN)), None);
        assert_eq!(pyround(f(1e300)), None);
        assert_eq!(pyround(i(3)), None);
    }
}
