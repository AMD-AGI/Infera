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

use crate::value::{f, i, pymax, pymin, take_poison, Kind, EXACT_LIMIT, V};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyString, PyTuple, PyType};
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
    // methods this path stands in for
    is_available = "is_available",
    ensure_initialized = "_ensure_initialized",
    hardware_at = "_hardware_at",
    roofline_ceiling_ms = "_roofline_ceiling_ms",
    hbm_bandwidth_gbps = "hbm_bandwidth_gbps",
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
];

/// Methods an instance could shadow through its own `__dict__`.
const INSTANCE_SHADOWS: &[N] = &[
    N::is_available,
    N::ensure_initialized,
    N::hardware_at,
    N::roofline_ceiling_ms,
];

const CLOCK_ENV: &[u8] = b"INFERASIM_GPU_CLOCK_MHZ";

#[pyclass(frozen, module = "infera.projection.native._inferasim_native")]
pub struct OrigamiFast {
    globals: Py<PyDict>,
    cls: Py<PyType>,
    names: Vec<Py<PyString>>,
    global_guards: Vec<Py<PyAny>>,
    class_guards: Vec<Py<PyAny>>,
    environ_type: Py<PyType>,
    clock_env: Py<PyBytes>,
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

    /// `os.getenv("INFERASIM_GPU_CLOCK_MHZ")` is unset or empty. `None` when
    /// it holds a value (Python would parse it) or `os.environ` is not the
    /// mapping the interpreter created.
    fn clock_env_unset(&self, py: Python<'_>, os: &Bound<'_, PyAny>) -> Option<()> {
        let environ = os.getattr(self.name(py, N::environ)).ok()?;
        if !environ.get_type().is(self.environ_type.bind(py)) {
            return None;
        }
        let data = environ.getattr(self.name(py, N::data)).ok()?;
        let data = data.cast_exact::<PyDict>().ok()?;
        match data.get_item(self.clock_env.bind(py)).ok()? {
            None => Some(()),
            Some(v) => {
                let v = v.cast_exact::<PyBytes>().ok()?;
                v.as_bytes().is_empty().then_some(())
            }
        }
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

        // ---- _ensure_initialized(dtype): only when it has nothing to do ----
        if attr(N::hardware)?.is_none() || !is_true(&attr(N::initialized)?) {
            return None;
        }
        let init_dtype = attr(N::init_dtype)?;
        if init_dtype.cast_exact::<PyString>().ok()?.to_str().ok()? != dtype_str {
            return None;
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
    ) -> Option<Bound<'py, PyAny>> {
        let out = self.fast(py, backend, m, n, k, dtype, trans_a, trans_b, batch);
        if out.is_none() {
            self.fallback.fetch_add(1, Ordering::Relaxed);
        } else {
            self.native.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    /// `(native, fallback)` call counts since the last `reset_stats()`.
    fn stats(&self) -> (u64, u64) {
        (
            self.native.load(Ordering::Relaxed),
            self.fallback.load(Ordering::Relaxed),
        )
    }

    fn reset_stats(&self) {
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
