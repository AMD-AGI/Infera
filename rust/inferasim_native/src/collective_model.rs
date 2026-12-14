///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////

//! Line-for-line port of
//! `infera/projection/core/projection/module_profilers/collective_model.py`.
//!
//! Every function below mirrors the Python function of the same name:
//! same operations, same order, same short-circuiting. Do not "simplify" an
//! expression here -- `a * b / c` and `a * (b / c)` round differently, and
//! the contract is a bit-identical result. When the Python changes, change
//! this file the same way; the equivalence test compares the two on a large
//! random corpus and fails on the first differing bit.

use crate::value::{f, i, poison, pymax, pymin, V};
use std::cell::Cell;

/// An attribute of the Python `args` object, as far as the model cares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum At {
    /// `getattr` raised AttributeError.
    Missing,
    /// The attribute is `None`.
    NoneV,
    /// Present, but of a type (or value) this port does not reproduce.
    Bad,
    /// An exact Python `int` or finite `float`.
    Num(V),
    /// An exact Python `bool`.
    Bool(bool),
    /// An exact Python `str`; the payload is `value == "mesh"`.
    Str(bool),
}

macro_rules! attrs {
    ($($name:ident => $py:literal),* $(,)?) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        pub enum Attr { $($name),* }
        /// Python attribute names, indexed by `Attr as usize`.
        pub const ATTR_NAMES: &[&str] = &[$($py),*];
    };
}

attrs! {
    NodeSize => "node_size",
    PodSize => "pod_size",
    NumNodes => "num_nodes",
    Hp => "hp",
    Pp => "pp",
    Cp => "cp",
    Ep => "ep",
    NodeBw => "node_bw",
    PodBw => "pod_bw",
    ClusterBw => "cluster_bw",
    BwEff => "bw_eff",
    P2pBwEff => "p2p_bw_eff",
    NodeLat => "node_lat",
    PodLat => "pod_lat",
    ClusterLat => "cluster_lat",
    HbmLatency => "hbm_latency",
    WriteLatency => "write_latency",
    WriteResp => "write_resp",
    KernelLaunchLatency => "kernel_launch_latency",
    VectorFlops => "vector_flops",
    RcclOverheadUs => "rccl_overhead_us",
    SwitchTopology => "switch_topology",
    NodeTopology => "node_topology",
    NicsPerNode => "nics_per_node",
    ArOverlapFactor => "ar_overlap_factor",
    ArWarmupChunkBytes => "ar_warmup_chunk_bytes",
    NicRdmaSetupUs => "nic_rdma_setup_us",
    NicWarmupBytes => "nic_warmup_bytes",
    A2aPeerLat => "a2a_peer_lat",
    A2aIntraSyncOverhead => "a2a_intra_sync_overhead",
    A2aIntraNodePeerLat => "a2a_intra_node_peer_lat",
    A2aMeshContention => "a2a_mesh_contention",
    A2aRcclOverheadUs => "a2a_rccl_overhead_us",
    A2aRemoteContention => "a2a_remote_contention",
    RawNodeBw => "_raw_node_bw",
    RawPodBw => "_raw_pod_bw",
}

pub const N_ATTRS: usize = ATTR_NAMES.len();

/// Lazy view of the Python `args` object. An attribute is read from Python
/// the first time the model touches it, exactly as the Python code would, and
/// cached for the rest of the call.
pub struct Args<'a> {
    fetch: &'a dyn Fn(usize) -> At,
    slots: [Cell<Option<At>>; N_ATTRS],
}

impl<'a> Args<'a> {
    pub fn new(fetch: &'a dyn Fn(usize) -> At) -> Self {
        Args {
            fetch,
            slots: [const { Cell::new(None) }; N_ATTRS],
        }
    }

    #[inline]
    fn at(&self, a: Attr) -> At {
        let slot = &self.slots[a as usize];
        match slot.get() {
            Some(v) => v,
            None => {
                let v = (self.fetch)(a as usize);
                slot.set(Some(v));
                v
            }
        }
    }

    /// `args.<name>` used as a number.
    #[inline]
    fn req(&self, a: Attr) -> V {
        match self.at(a) {
            At::Num(v) => v,
            _ => {
                poison();
                i(0)
            }
        }
    }

    /// `getattr(args, "<name>", default)` used as a number.
    #[inline]
    fn opt(&self, a: Attr, default: V) -> V {
        match self.at(a) {
            At::Num(v) => v,
            At::Missing => default,
            _ => {
                poison();
                default
            }
        }
    }

    /// `args.nics_per_node if args.nics_per_node else <fallback>`.
    #[inline]
    fn nics_or(&self, fallback: V) -> V {
        match self.at(Attr::NicsPerNode) {
            At::Num(v) if v.truthy() => v,
            At::Num(_) | At::NoneV => fallback,
            _ => {
                poison();
                fallback
            }
        }
    }

    /// `if args.switch_topology:`
    #[inline]
    fn switch_topology(&self) -> bool {
        match self.at(Attr::SwitchTopology) {
            At::Bool(b) => b,
            At::Num(v) => v.truthy(),
            At::NoneV => false,
            _ => {
                poison();
                false
            }
        }
    }

    /// `args.node_topology == "mesh"`
    #[inline]
    fn mesh(&self) -> bool {
        match self.at(Attr::NodeTopology) {
            At::Str(is_mesh) => is_mesh,
            // None, numbers and bools compare unequal to any str.
            At::NoneV | At::Num(_) | At::Bool(_) => false,
            At::Missing | At::Bad => {
                poison();
                false
            }
        }
    }

    #[inline]
    fn node_size(&self) -> V {
        self.req(Attr::NodeSize)
    }
    #[inline]
    fn pod_size(&self) -> V {
        self.req(Attr::PodSize)
    }
    #[inline]
    fn hp(&self) -> V {
        self.req(Attr::Hp)
    }
    #[inline]
    fn node_bw(&self) -> V {
        self.req(Attr::NodeBw)
    }
    #[inline]
    fn pod_bw(&self) -> V {
        self.req(Attr::PodBw)
    }
    #[inline]
    fn cluster_bw(&self) -> V {
        self.req(Attr::ClusterBw)
    }
    #[inline]
    fn node_lat(&self) -> V {
        self.req(Attr::NodeLat)
    }
    #[inline]
    fn pod_lat(&self) -> V {
        self.req(Attr::PodLat)
    }
    #[inline]
    fn cluster_lat(&self) -> V {
        self.req(Attr::ClusterLat)
    }
    #[inline]
    fn kll(&self) -> V {
        self.req(Attr::KernelLaunchLatency)
    }
    #[inline]
    fn vector_flops(&self) -> V {
        self.req(Attr::VectorFlops)
    }

    /// `getattr(args, "_raw_pod_bw", args.pod_bw / args.bw_eff)`. Python
    /// evaluates the default before the lookup, so a zero `bw_eff` raises
    /// even when `_raw_pod_bw` exists; evaluating it here first keeps that.
    #[inline]
    fn raw_pod_bw(&self) -> V {
        let default = self.pod_bw() / self.req(Attr::BwEff);
        self.opt(Attr::RawPodBw, default)
    }

    /// `getattr(args, "_raw_node_bw", args.node_bw / args.bw_eff)`.
    #[inline]
    fn raw_node_bw(&self) -> V {
        let default = self.node_bw() / self.req(Attr::BwEff);
        self.opt(Attr::RawNodeBw, default)
    }

    #[inline]
    fn p2p_bw_eff(&self) -> V {
        self.opt(Attr::P2pBwEff, f(0.80))
    }
}

/// Packetisation protocol; `Unknown` covers `None` and anything Python would
/// reject with ValueError.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Proto {
    Simple,
    Ll,
    Ll64,
    Ll128,
    Unknown,
}

pub const PROTOCOLS: [Proto; 4] = [Proto::Simple, Proto::Ll, Proto::Ll64, Proto::Ll128];

/// Result of `"cp" in groups`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cp {
    No,
    Yes,
    /// The membership test itself raised (e.g. `groups=None`).
    Error,
}

const WARMUP_DEFAULT: i64 = 32 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Utility functions
// ---------------------------------------------------------------------------

/// `get_effective_node_bw(args, group_size=None, a2a=False)`
fn get_effective_node_bw(a: &Args, group_size: Option<V>, a2a: bool) -> V {
    let g = match group_size {
        Some(g) => g,
        None => a.hp(),
    };
    let mut bw;
    if a.mesh() && g > i(1) && g < a.node_size() {
        let derate_factor = (g - i(1)) / (a.node_size() - i(1));
        bw = a.node_bw() * derate_factor;
    } else {
        bw = a.node_bw();
    }

    if a2a && a.mesh() && g > i(1) && a.node_size() > i(2) {
        let contention = a.opt(Attr::A2aMeshContention, f(0.0));
        if contention > i(0) {
            let link_saturation = (g - i(1)) / (a.node_size() - i(1));
            bw = bw * (i(1) - contention * link_saturation.powv(i(2)));
        }
    }
    bw
}

/// `remote_contention_factor(args, num_nodes)`
fn remote_contention_factor(a: &Args, num_nodes: V) -> V {
    let c = a.opt(Attr::A2aRemoteContention, f(0.0));
    f(1.0) / (f(1.0) + pymax(f(0.0), c) * pymax(i(0), num_nodes - i(1)))
}

/// `node_latency_and_volume_protocol(args, msg_size, protocol)`
fn node_latency_and_volume_protocol(a: &Args, msg_size: V, protocol: Proto) -> (V, V) {
    let wl = Attr::WriteLatency;
    let (mut node_lat, msg_size) = match protocol {
        Proto::Simple => (
            a.req(wl) + a.req(Attr::WriteResp) + a.req(wl),
            msg_size + i(8),
        ),
        Proto::Ll => (a.req(wl), (msg_size / i(4)).ceil() * i(8)),
        Proto::Ll64 => (a.req(wl), (msg_size / i(56)).ceil() * i(64)),
        Proto::Ll128 => (a.req(wl), (msg_size / i(120)).ceil() * i(128)),
        Proto::Unknown => {
            poison(); // ValueError in Python
            (i(0), msg_size)
        }
    };
    node_lat = node_lat + a.req(Attr::HbmLatency);
    (node_lat, msg_size)
}

/// `get_max_fanout(args)`
fn get_max_fanout(a: &Args) -> (V, V) {
    (a.node_size() - i(1), a.pod_size() - i(1))
}

/// The `if gpus == 1 or msg_size == 0: return 0` guard shared by every
/// algorithm.
#[inline]
fn trivial(msg_size: V, gpus: V) -> bool {
    gpus == i(1) || msg_size == i(0)
}

// ---------------------------------------------------------------------------
// Collective algorithms
// ---------------------------------------------------------------------------

/// `sendrecv(args, msg_size)`
pub fn sendrecv(a: &Args, msg_size: V) -> V {
    let pp = a.opt(Attr::Pp, i(1));
    let num_nodes = a.opt(Attr::NumNodes, i(1));
    let total_gpus = num_nodes * a.node_size();
    let gpus_per_pp_stage = total_gpus.floordiv(pymax(pp, i(1)));

    let pp_is_inter_node = pp > i(1) && num_nodes > i(1) && gpus_per_pp_stage >= a.node_size();

    let (bw, lat);
    if pp_is_inter_node {
        let raw_pod = a.raw_pod_bw();
        let p2p_eff = a.p2p_bw_eff();
        bw = raw_pod * p2p_eff;
        lat = a.pod_lat();
    } else {
        let domain = a.hp() * a.req(Attr::Cp) * a.req(Attr::Ep);
        if domain <= a.node_size() {
            let raw_bw = a.raw_node_bw();
            let p2p_eff = a.p2p_bw_eff();
            let mut p2p_node_bw = raw_bw * p2p_eff;
            if a.mesh() && a.node_size() > i(2) {
                p2p_node_bw = p2p_node_bw * (i(1) / (a.node_size() - i(1)));
            }
            bw = p2p_node_bw;
            lat = a.node_lat();
        } else if domain <= a.pod_size() {
            bw = a.pod_bw();
            lat = a.pod_lat();
        } else {
            bw = a.cluster_bw();
            lat = a.cluster_lat();
        }
    }
    (msg_size / bw) * f(1.0e-3) + lat + a.kll()
}

/// `direct_alltoall(args, msg_size, gpus, groups, protocol, original_msg_size)`
fn direct_alltoall(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if !(a.hp() == i(1)) {
        poison(); // AssertionError
    }
    if !((a.hp() * gpus > a.node_size()) && (a.hp() * gpus) <= a.pod_size()) {
        poison(); // AssertionError
    }

    let gpus_per_node = a.node_size();
    let num_nodes = (gpus / gpus_per_node).np_ceil().int();
    let nics_per_node = a.nics_or(gpus_per_node);

    let inter_node_peers = gpus - gpus_per_node;

    let intra_fraction = (gpus_per_node - i(1)) / (gpus - i(1));
    let inter_fraction = i(1) - intra_fraction;

    let intra_node_volume = msg_size * intra_fraction;
    let inter_node_volume_per_gpu = msg_size * inter_fraction;

    let (node_lat, intra_vol_adj) =
        node_latency_and_volume_protocol(a, intra_node_volume, protocol);
    let pod_lat = a.pod_lat();

    let t_intra =
        intra_vol_adj / get_effective_node_bw(a, Some(gpus_per_node), true) * f(1.0e-3) + node_lat;

    let raw_pod = a.raw_pod_bw();
    let p2p_eff = a.p2p_bw_eff();
    let contention_factor = remote_contention_factor(a, num_nodes);
    let effective_pod_bw = raw_pod * p2p_eff * contention_factor;
    let t_inter;
    if a.switch_topology() {
        let total_inter_volume = inter_node_volume_per_gpu * gpus_per_node;
        let aggregate_inter_bw = effective_pod_bw * nics_per_node;
        t_inter = total_inter_volume / aggregate_inter_bw * f(1.0e-3) + pod_lat;
    } else {
        let remote_nodes = num_nodes - i(1);
        t_inter = inter_node_volume_per_gpu / effective_pod_bw * f(1.0e-3) + pod_lat * remote_nodes;
    }

    let mut t_a2a = pymax(t_intra, t_inter);

    let sync_overhead = (num_nodes - i(1)) * a.pod_lat() * f(0.5);
    t_a2a = t_a2a + sync_overhead;

    // `hasattr(args, "a2a_peer_lat") and args.a2a_peer_lat > 0`
    if a.at(Attr::A2aPeerLat) != At::Missing && a.req(Attr::A2aPeerLat) > i(0) {
        let peer_overhead = a.req(Attr::A2aPeerLat) * inter_node_peers;
        t_a2a = t_a2a + peer_overhead;
    }

    t_a2a = t_a2a + a.kll();
    t_a2a
}

/// `run_alltoall(args, msg_size, gpus, groups, protocol)`
pub fn run_alltoall(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let msg_size = (msg_size * (gpus - i(1)) / gpus).int();
    let (node_lat, msg_size) = node_latency_and_volume_protocol(a, msg_size, protocol);
    let (bw, lat);
    if (a.hp() * gpus) <= a.node_size() {
        bw = get_effective_node_bw(a, Some(gpus), true);
        lat = node_lat;
    } else if (a.hp() * gpus > a.node_size()) && (a.hp() * gpus) <= a.pod_size() {
        if a.hp() == i(1) {
            return direct_alltoall(a, msg_size, gpus, protocol);
        }
        bw = a.pod_bw();
        lat = a.pod_lat();
    } else {
        bw = a.cluster_bw();
        lat = a.cluster_lat();
    }
    msg_size / bw * f(1.0e-3) + lat + a.kll()
}

/// `cp_allgather(args, msg_size, gpus, protocol)`
pub fn cp_allgather(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let msg_scale = (gpus - i(1)) / gpus;
    let msg_size = (msg_size * msg_scale).int();
    let (node_lat, msg_size) = node_latency_and_volume_protocol(a, msg_size, protocol);
    let pod_lat = a.pod_lat();
    let cpxhp = a.req(Attr::Cp) * a.hp();
    let (bw, lat);
    if cpxhp > a.node_size() && cpxhp <= a.pod_size() {
        bw = a.pod_bw();
        lat = pod_lat;
    } else if cpxhp <= a.node_size() {
        bw = get_effective_node_bw(a, None, false);
        lat = node_lat;
    } else {
        bw = a.cluster_bw();
        lat = a.cluster_lat();
    }
    msg_size / bw * f(1.0e-3) + lat * gpus.np_ceil_log2() + a.kll()
}

/// `run_allgather(args, msg_size, gpus, groups, protocol)`
pub fn run_allgather(a: &Args, msg_size: V, gpus: V, cp: Cp, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    match cp {
        Cp::Yes => return cp_allgather(a, msg_size, gpus, protocol),
        Cp::Error => poison(),
        Cp::No => {}
    }
    let msg_scale = (gpus - i(1)) / gpus;
    let msg_size = (msg_size * msg_scale).int();
    let (node_lat, msg_size) = node_latency_and_volume_protocol(a, msg_size, protocol);
    let pod_lat = a.pod_lat();
    let mut t;
    let mut lat = i(0);
    if gpus > a.node_size() {
        let base_overlap = a.opt(Attr::ArOverlapFactor, f(0.9));
        let warmup_bytes = a.opt(Attr::ArWarmupChunkBytes, i(WARMUP_DEFAULT));
        let chunk_per_gpu = (msg_size * gpus / (gpus - i(1))) / a.node_size();
        let warmup_ratio = if warmup_bytes > i(0) {
            pymin(f(1.0), chunk_per_gpu / warmup_bytes)
        } else {
            f(1.0)
        };
        let effective_overlap = base_overlap * warmup_ratio;
        let bw = get_effective_node_bw(a, None, false);
        let node_msg_volume = msg_size * (a.node_size() - i(1)) / a.node_size();
        let t_intra = node_msg_volume / bw * f(1.0e-3) + node_lat * a.node_size().np_ceil_log2();
        let bw = a.pod_bw();
        let pod_msg_volume = msg_size - node_msg_volume;
        let t_inter =
            pod_msg_volume / bw * f(1.0e-3) + pod_lat * (gpus / a.node_size()).np_ceil_log2();
        t = pymax(t_intra, t_inter) + (i(1) - effective_overlap) * pymin(t_intra, t_inter);
    } else {
        let bw = get_effective_node_bw(a, None, false);
        t = msg_size / bw * f(1.0e-3);
        lat = lat + node_lat * gpus.np_ceil_log2();
        t = t + lat;
    }
    t = t + a.kll();
    t
}

/// `run_reduce_scatter(args, msg_size, gpus, groups, protocol)`
pub fn run_reduce_scatter(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let msg_scale = (gpus - i(1)) / gpus;
    let msg_size = (msg_size * msg_scale).int();
    let (node_lat, msg_size) = node_latency_and_volume_protocol(a, msg_size, protocol);
    let mut t;
    let mut lat = i(0);
    if gpus > a.node_size() {
        let base_overlap = a.opt(Attr::ArOverlapFactor, f(0.9));
        let warmup_bytes = a.opt(Attr::ArWarmupChunkBytes, i(WARMUP_DEFAULT));
        let chunk_per_gpu = (msg_size * gpus / (gpus - i(1))) / a.node_size();
        let warmup_ratio = if warmup_bytes > i(0) {
            pymin(f(1.0), chunk_per_gpu / warmup_bytes)
        } else {
            f(1.0)
        };
        let effective_overlap = base_overlap * warmup_ratio;
        let bw = get_effective_node_bw(a, None, false);
        let node_msg_volume = msg_size * (a.node_size() - i(1)) / a.node_size();
        let t_intra = node_msg_volume / bw * f(1.0e-3) + node_lat * a.node_size().np_ceil_log2();
        let bw = a.pod_bw();
        let pod_msg_volume = msg_size - node_msg_volume;
        let pod_lat = a.pod_lat();
        let t_inter =
            pod_msg_volume / bw * f(1.0e-3) + pod_lat * (gpus / a.node_size()).np_ceil_log2();
        t = pymax(t_intra, t_inter) + (i(1) - effective_overlap) * pymin(t_intra, t_inter);
    } else {
        let bw = get_effective_node_bw(a, None, false);
        t = msg_size / bw * f(1.0e-3);
        lat = lat + node_lat * gpus.np_ceil_log2();
        t = t + lat;
    }
    let tensor_elems = msg_size / i(2);
    t = t + tensor_elems / a.vector_flops() * f(1.0e6);
    t = t + a.kll();
    t
}

/// The part `RingAllreduce`, `RingAllgather` and `RingRS` share: scale the
/// message, apply the protocol, and walk the ring once.
fn ring_pass(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> (V, V) {
    let msg_scale = (gpus - i(1)) / gpus;
    let msg_size = (msg_size * msg_scale).int();
    let (node_lat, msg_size) = node_latency_and_volume_protocol(a, msg_size, protocol);
    let pod_lat = a.pod_lat();
    let mut t = i(0);
    if gpus <= a.node_size() {
        t = t + node_lat * (gpus - i(1));
        t = t + msg_size / get_effective_node_bw(a, None, false) * f(1.0e-3);
    } else if gpus <= a.pod_size() {
        t = t + pod_lat * (gpus - i(1));
        let bw = pymin(a.node_bw(), a.node_size() * a.pod_bw());
        t = t + msg_size / bw * f(1.0e-3);
    } else {
        t = t + a.cluster_lat() * (gpus - i(1));
        let bw = pymin(a.node_bw(), a.node_size() * a.cluster_bw());
        t = t + msg_size / bw * f(1.0e-3);
    }
    (t, msg_size)
}

/// `RingAllreduce(args, msg_size, gpus, groups, protocol)`
#[allow(non_snake_case)]
pub fn RingAllreduce(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let (mut t, msg_size) = ring_pass(a, msg_size, gpus, protocol);
    t = i(2) * t;
    let tensor_elems = msg_size * gpus / i(2);
    t = t + tensor_elems / a.vector_flops() * f(1.0e6);
    t = t + a.kll();
    t
}

/// `RingAllgather(args, msg_size, gpus, groups, protocol)`
#[allow(non_snake_case)]
pub fn RingAllgather(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let (mut t, _) = ring_pass(a, msg_size, gpus, protocol);
    t = t + a.kll();
    t
}

/// `RingRS(args, msg_size, gpus, groups, protocol)`
#[allow(non_snake_case)]
pub fn RingRS(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let (mut t, msg_size) = ring_pass(a, msg_size, gpus, protocol);
    let tensor_elems = msg_size * gpus / i(2);
    t = t + tensor_elems / a.vector_flops() * f(1.0e6);
    t = t + a.kll();
    t
}

/// `oneshotHCallreduce(args, msg_size, gpus, groups, protocol)`
#[allow(non_snake_case)]
pub fn oneshotHCallreduce(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let (node_lat, msg_size) = node_latency_and_volume_protocol(a, msg_size, protocol);
    let pod_lat = a.pod_lat();
    let mut t;
    let mut lat = i(0);
    if gpus > a.node_size() {
        let bw = get_effective_node_bw(a, None, false);
        let node_msg_volume = msg_size * (a.node_size() - i(1));
        t = node_msg_volume / bw * f(1.0e-3);
        lat = lat + node_lat * a.node_size().np_ceil_log2();
        let bw = a.pod_bw();
        let pod_msg_volume = msg_size * (gpus - a.node_size()).np_ceil_log2();
        t = t + pod_msg_volume / bw * f(1.0e-3);
        lat = lat + pod_lat * (gpus / a.node_size()).np_ceil_log2();
    } else {
        let bw = get_effective_node_bw(a, None, false);
        let node_msg_volume = msg_size * (gpus - i(1));
        t = node_msg_volume / bw * f(1.0e-3);
        lat = lat + node_lat * gpus.np_ceil_log2();
    }
    t = t + lat;
    let tensor_elems = msg_size * gpus / i(2);
    t = t + tensor_elems / a.vector_flops() * f(1.0e6);
    t = t + a.kll();
    t
}

// ---------------------------------------------------------------------------
// Single-shot collectives
// ---------------------------------------------------------------------------

/// `single_shot_alltoall(args, msg_size, gpus, groups, protocol)`
pub fn single_shot_alltoall(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let (intra_node_fanout, inter_node_fanout) = get_max_fanout(a);
    let msg_size_per_peer = (msg_size / gpus).ceil();
    let hp = a.opt(Attr::Hp, i(1));
    let gpus_per_node = pymin(gpus, pymax(i(1), a.node_size().floordiv(pymax(hp, i(1)))));
    let nics_per_node = a.nics_or(gpus_per_node);
    let intra_node_gpus = gpus_per_node - i(1);
    let inter_node_gpus = pymax(i(0), gpus - gpus_per_node);

    let mut t_intra_node = i(0);
    let mut t_inter_node = i(0);
    if intra_node_gpus > i(0) {
        let (node_lat, msg_size_per_peer_adj) =
            node_latency_and_volume_protocol(a, msg_size_per_peer, protocol);
        let node_bw = get_effective_node_bw(a, Some(gpus_per_node), true);
        let intra_node_rounds = (intra_node_gpus / intra_node_fanout).ceil();
        t_intra_node = intra_node_rounds * node_lat;
        let intra_node_msg_size = msg_size_per_peer_adj * intra_node_gpus;
        t_intra_node = t_intra_node + intra_node_msg_size / node_bw * f(1.0e-3);
    }
    if inter_node_gpus > i(0) {
        let pod_lat = a.pod_lat();
        let inter_node_msg_size_per_gpu = msg_size_per_peer * inter_node_gpus;
        let raw_pod = a.raw_pod_bw();
        let p2p_eff = a.p2p_bw_eff();
        let num_nodes_a2a = (gpus / a.node_size()).np_ceil().int();
        let contention_factor = remote_contention_factor(a, num_nodes_a2a);
        let eff_pod_bw = raw_pod * p2p_eff * contention_factor;
        if a.switch_topology() {
            let total_inter_volume = inter_node_msg_size_per_gpu * gpus_per_node;
            let aggregate_bw = eff_pod_bw * nics_per_node;
            let inter_node_rounds = (inter_node_gpus / inter_node_fanout).ceil();
            t_inter_node = inter_node_rounds * pod_lat;
            t_inter_node = t_inter_node + total_inter_volume / aggregate_bw * f(1.0e-3);
        } else {
            let inter_node_rounds = (inter_node_gpus / inter_node_fanout).ceil();
            t_inter_node = inter_node_rounds * pod_lat;
            t_inter_node = t_inter_node + inter_node_msg_size_per_gpu / eff_pod_bw * f(1.0e-3);
        }
    }
    let mut t_a2a = pymax(t_intra_node, t_inter_node);
    t_a2a = t_a2a + a.kll();
    t_a2a
}

/// `hierarchical_alltoall(args, msg_size, gpus, groups, protocol)`
pub fn hierarchical_alltoall(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let hp = a.opt(Attr::Hp, i(1));
    let gpus_per_node = pymin(gpus, pymax(i(1), a.node_size().floordiv(pymax(hp, i(1)))));
    let num_nodes = (gpus / pymax(gpus_per_node, i(1))).ceil();
    let nics_per_node = a.nics_or(gpus_per_node);

    if num_nodes == i(1) {
        return single_shot_alltoall(a, msg_size, gpus, protocol);
    }

    let intra_node_volume = msg_size * (gpus_per_node - i(1)) / gpus;
    let inter_node_volume_per_gpu = msg_size * (gpus - gpus_per_node) / gpus;

    let (node_lat, intra_vol_adj) =
        node_latency_and_volume_protocol(a, intra_node_volume, protocol);
    let node_bw = get_effective_node_bw(a, Some(gpus_per_node), true);
    let t_intra = node_lat + intra_vol_adj / node_bw * f(1.0e-3);

    let raw_pod = a.raw_pod_bw();
    let p2p_eff = a.p2p_bw_eff();
    let contention_factor = remote_contention_factor(a, num_nodes);
    let eff_pod_bw = raw_pod * p2p_eff * contention_factor;
    let t_inter;
    if a.switch_topology() {
        let total_inter_volume = inter_node_volume_per_gpu * gpus_per_node;
        let aggregate_inter_bw = eff_pod_bw * nics_per_node;
        t_inter = a.pod_lat() + total_inter_volume / aggregate_inter_bw * f(1.0e-3);
    } else {
        t_inter = a.pod_lat() * num_nodes + inter_node_volume_per_gpu / eff_pod_bw * f(1.0e-3);
    }

    let mut t_total = pymax(t_intra, t_inter);
    t_total = t_total + a.kll();
    t_total
}

/// Shared body of `single_shot_allgather` and `single_shot_reduce_scatter`
/// up to (not including) the trailing compute / kernel-launch terms.
/// Returns `(max(t_intra_node, t_inter_node), msg_size_per_peer)`.
fn single_shot_fanout(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> (V, V) {
    let (intra_node_fanout, inter_node_fanout) = get_max_fanout(a);
    let msg_size_per_peer = (msg_size / gpus).ceil();
    let gpus_per_node = pymin(gpus, a.node_size());
    let intra_node_gpus = gpus_per_node - i(1);
    let inter_node_gpus = pymax(i(0), gpus - gpus_per_node);
    let mut t_intra_node = i(0);
    let mut t_inter_node = i(0);
    if intra_node_gpus > i(0) {
        let (node_lat, msg_size_per_peer_node) =
            node_latency_and_volume_protocol(a, msg_size_per_peer, protocol);
        let node_bw = get_effective_node_bw(a, None, false);
        let intra_node_rounds = (intra_node_gpus / intra_node_fanout).ceil();
        t_intra_node = intra_node_rounds * node_lat;
        let intra_node_msg_size = msg_size_per_peer_node * intra_node_gpus;
        t_intra_node = t_intra_node + intra_node_msg_size / node_bw * f(1.0e-3);
    }
    if inter_node_gpus > i(0) {
        let pod_lat = a.pod_lat();
        let inter_node_rounds = (inter_node_gpus / inter_node_fanout).ceil();
        t_inter_node = inter_node_rounds * pod_lat;
        let inter_node_msg_size = msg_size_per_peer * inter_node_gpus;
        t_inter_node = t_inter_node + inter_node_msg_size / a.pod_bw() * f(1.0e-3);
    }
    (pymax(t_intra_node, t_inter_node), msg_size_per_peer)
}

/// `single_shot_allgather(args, msg_size, gpus, groups, protocol)`
pub fn single_shot_allgather(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let (mut t_ag, _) = single_shot_fanout(a, msg_size, gpus, protocol);
    t_ag = t_ag + a.kll();
    t_ag
}

/// `single_shot_reduce_scatter(args, msg_size, gpus, groups, protocol)`
pub fn single_shot_reduce_scatter(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let (mut t_rs, msg_size_per_peer) = single_shot_fanout(a, msg_size, gpus, protocol);
    let tensor_elems = ((msg_size_per_peer * (gpus - i(1))) / i(2)).np_ceil();
    t_rs = t_rs + tensor_elems / a.vector_flops() * f(1.0e6);
    t_rs = t_rs + a.kll();
    t_rs
}

/// `single_shot_allreduce(args, msg_size, gpus, groups, protocol)`
pub fn single_shot_allreduce(a: &Args, msg_size: V, gpus: V, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let t_rs = single_shot_reduce_scatter(a, msg_size, gpus, protocol);
    let t_ag = single_shot_allgather(a, msg_size, gpus, protocol);
    t_rs + t_ag - a.kll()
}

// ---------------------------------------------------------------------------
// Hierarchical AllReduce
// ---------------------------------------------------------------------------

/// `hierarchical_allreduce(args, msg_size, gpus, groups, protocol)`
pub fn hierarchical_allreduce(a: &Args, msg_size: V, gpus: V, cp: Cp, protocol: Proto) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    if gpus <= a.node_size() {
        return run_reduce_scatter(a, msg_size, gpus, protocol)
            + run_allgather(a, msg_size, gpus, cp, protocol)
            - a.kll();
    }

    let node_size = a.node_size();
    let num_nodes = (gpus / node_size).np_ceil().int();
    let nics_per_node = a.nics_or(node_size);
    let base_overlap = a.opt(Attr::ArOverlapFactor, f(0.9));
    let warmup_bytes = a.opt(Attr::ArWarmupChunkBytes, i(WARMUP_DEFAULT));

    // Phase 1: intra-node reduce-scatter
    let rs_volume = msg_size * (node_size - i(1)) / node_size;
    let (node_lat_rs, rs_vol_adj) = node_latency_and_volume_protocol(a, rs_volume, protocol);
    let node_bw = get_effective_node_bw(a, None, false);
    let mut t_intra_rs = rs_vol_adj / node_bw * f(1.0e-3) + node_lat_rs * node_size.np_ceil_log2();
    let rs_compute = (rs_vol_adj / i(2)) / a.vector_flops() * f(1.0e6);
    t_intra_rs = t_intra_rs + rs_compute;

    // Phase 2: inter-node allreduce of the reduced chunk
    let chunk_size = msg_size / node_size;
    let inter_ar_volume = chunk_size * (num_nodes - i(1)) / num_nodes;
    let inter_bw = if a.switch_topology() {
        a.pod_bw() * nics_per_node
    } else {
        a.pod_bw()
    };
    let pod_lat = a.pod_lat();
    let mut t_inter_ar =
        f(2.0) * (inter_ar_volume / inter_bw * f(1.0e-3) + pod_lat * num_nodes.np_ceil_log2());
    let inter_compute = (inter_ar_volume / i(2)) / a.vector_flops() * f(1.0e6);
    t_inter_ar = t_inter_ar + inter_compute;

    // Phase 3: intra-node allgather
    let ag_volume = msg_size * (node_size - i(1)) / node_size;
    let (node_lat_ag, ag_vol_adj) = node_latency_and_volume_protocol(a, ag_volume, protocol);
    let t_intra_ag = ag_vol_adj / node_bw * f(1.0e-3) + node_lat_ag * node_size.np_ceil_log2();

    // Size-dependent pipelined overlap
    let chunk_per_gpu = msg_size / node_size;
    let warmup_ratio = if warmup_bytes > i(0) {
        pymin(f(1.0), chunk_per_gpu / warmup_bytes)
    } else {
        f(1.0)
    };
    let effective_overlap = base_overlap * warmup_ratio;

    let t_intra = t_intra_rs + t_intra_ag;
    let t_inter = t_inter_ar;
    let mut t = pymax(t_intra, t_inter) + (i(1) - effective_overlap) * pymin(t_intra, t_inter);
    t = t + a.kll();
    t
}

// ---------------------------------------------------------------------------
// Algorithm selection wrappers
// ---------------------------------------------------------------------------

/// `if candidate < best: best = candidate`, with `best` starting at
/// `float("inf")`. A candidate is always finite here (anything else has
/// already poisoned the evaluation), so the first one always replaces it.
#[inline]
fn keep_min(best: &mut Option<V>, candidate: V) {
    match best {
        Some(b) if !(candidate < *b) => {}
        _ => *best = Some(candidate),
    }
}

#[inline]
fn unwrap_min(best: Option<V>) -> V {
    match best {
        Some(b) => b,
        None => {
            poison();
            f(0.0)
        }
    }
}

/// `allreduce(args, msg_size, gpus, groups)`
pub fn allreduce(a: &Args, msg_size: V, gpus: V, cp: Cp) -> V {
    if trivial(msg_size, gpus) {
        return i(0);
    }
    let mut best = None;
    for p in PROTOCOLS {
        let rs_time = run_reduce_scatter(a, msg_size, gpus, p);
        // Called with the default groups=("hp",), so never the CP variant.
        let ag_time = run_allgather(a, msg_size, gpus, Cp::No, p);
        let bruck_time = rs_time + ag_time;
        let hypercubeallreduce = oneshotHCallreduce(a, msg_size, gpus, p);
        let ss_allreduce = single_shot_allreduce(a, msg_size, gpus, p);
        let ringallreduce = RingAllreduce(a, msg_size, gpus, p);
        let hier_allreduce = hierarchical_allreduce(a, msg_size, gpus, cp, p);
        let mut m = ringallreduce;
        m = pymin(m, bruck_time);
        m = pymin(m, hypercubeallreduce);
        m = pymin(m, ss_allreduce);
        m = pymin(m, hier_allreduce);
        keep_min(&mut best, m);
    }
    let mut min_ar_time = unwrap_min(best);
    let rccl_overhead = a.opt(Attr::RcclOverheadUs, f(0.0));
    min_ar_time = min_ar_time + rccl_overhead;
    if gpus > a.node_size() {
        // `getattr(args, "nics_per_node", None) or args.node_size`
        let nics = match a.at(Attr::NicsPerNode) {
            At::Num(v) if v.truthy() => v,
            At::Num(_) | At::NoneV | At::Missing => a.node_size(),
            _ => {
                poison();
                i(1)
            }
        };
        let num_nodes = gpus.floordiv(a.node_size());
        let node_steps = pymax(i(1), num_nodes.np_ceil_log2().int());
        let per_nic_bytes = msg_size / (nics * node_steps);
        let warmup = a.opt(Attr::NicWarmupBytes, i(WARMUP_DEFAULT));
        let ratio = if warmup > i(0) {
            pymin(f(1.0), per_nic_bytes / warmup)
        } else {
            f(1.0)
        };
        if ratio < f(1.0) {
            let setup_us = a.opt(Attr::NicRdmaSetupUs, f(0.0)) * node_steps;
            min_ar_time = min_ar_time + setup_us * (f(1.0) - ratio.powv(f(2.5)));
        }
    }
    min_ar_time
}

/// `alltoall(args, msg_size, gpus, groups)`
pub fn alltoall(a: &Args, msg_size: V, gpus: V) -> V {
    let mut best = None;
    for p in PROTOCOLS {
        let direct_a2a_time = run_alltoall(a, msg_size, gpus, p);
        let single_shot_a2a_time = single_shot_alltoall(a, msg_size, gpus, p);
        let hierarchical_a2a_time = hierarchical_alltoall(a, msg_size, gpus, p);
        let mut m = direct_a2a_time;
        m = pymin(m, single_shot_a2a_time);
        m = pymin(m, hierarchical_a2a_time);
        keep_min(&mut best, m);
    }
    let mut min_a2a_time = unwrap_min(best);

    let gpus_per_node = a.node_size();
    let intra_node_peers = pymin(gpus - i(1), gpus_per_node - i(1));
    let inter_node_peers = pymax(i(0), gpus - gpus_per_node);

    let intra_sync = a.opt(Attr::A2aIntraSyncOverhead, f(50.0));
    let intra_per_peer = a.opt(Attr::A2aIntraNodePeerLat, f(2.5));
    let intra_overhead = if intra_node_peers > i(0) {
        intra_sync + intra_per_peer * intra_node_peers
    } else {
        i(0)
    };

    let inter_per_peer = a.opt(Attr::A2aPeerLat, f(0.45));
    let inter_overhead = inter_per_peer * inter_node_peers;

    min_a2a_time = min_a2a_time + (intra_overhead + inter_overhead);
    min_a2a_time = min_a2a_time + a.opt(Attr::A2aRcclOverheadUs, f(0.0));
    min_a2a_time
}

/// `allgather(args, msg_size, gpus, groups)`
pub fn allgather(a: &Args, msg_size: V, gpus: V) -> V {
    let mut best = None;
    for p in PROTOCOLS {
        let bruck_ag_time = run_allgather(a, msg_size, gpus, Cp::No, p);
        let single_shot_ag_time = single_shot_allgather(a, msg_size, gpus, p);
        let ring_ag_time = RingAllgather(a, msg_size, gpus, p);
        let mut m = bruck_ag_time;
        m = pymin(m, ring_ag_time);
        m = pymin(m, single_shot_ag_time);
        keep_min(&mut best, m);
    }
    unwrap_min(best)
}

/// `reduce_scatter(args, msg_size, gpus, groups)`
pub fn reduce_scatter(a: &Args, msg_size: V, gpus: V) -> V {
    let mut best = None;
    for p in PROTOCOLS {
        let rs_bruck = run_reduce_scatter(a, msg_size, gpus, p);
        let rs_ring = RingRS(a, msg_size, gpus, p);
        let rs_single_shot = single_shot_reduce_scatter(a, msg_size, gpus, p);
        let mut m = rs_bruck;
        m = pymin(m, rs_ring);
        m = pymin(m, rs_single_shot);
        keep_min(&mut best, m);
    }
    unwrap_min(best)
}

/// Functions callable from Python by id. The ids are exported to Python as
/// the `FUNCTIONS` dict; nothing on the Python side hard-codes them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Func {
    Allreduce,
    Alltoall,
    Allgather,
    ReduceScatter,
    RunAlltoall,
    RunAllgather,
    RunReduceScatter,
    RingAllreduce,
    RingAllgather,
    RingRS,
    OneshotHCallreduce,
    SingleShotAlltoall,
    HierarchicalAlltoall,
    SingleShotAllgather,
    SingleShotReduceScatter,
    SingleShotAllreduce,
    HierarchicalAllreduce,
    CpAllgather,
}

/// `(python name, id)` for every entry of [`Func`].
pub const FUNCTIONS: &[(&str, Func)] = &[
    ("allreduce", Func::Allreduce),
    ("alltoall", Func::Alltoall),
    ("allgather", Func::Allgather),
    ("reduce_scatter", Func::ReduceScatter),
    ("run_alltoall", Func::RunAlltoall),
    ("run_allgather", Func::RunAllgather),
    ("run_reduce_scatter", Func::RunReduceScatter),
    ("RingAllreduce", Func::RingAllreduce),
    ("RingAllgather", Func::RingAllgather),
    ("RingRS", Func::RingRS),
    ("oneshotHCallreduce", Func::OneshotHCallreduce),
    ("single_shot_alltoall", Func::SingleShotAlltoall),
    ("hierarchical_alltoall", Func::HierarchicalAlltoall),
    ("single_shot_allgather", Func::SingleShotAllgather),
    ("single_shot_reduce_scatter", Func::SingleShotReduceScatter),
    ("single_shot_allreduce", Func::SingleShotAllreduce),
    ("hierarchical_allreduce", Func::HierarchicalAllreduce),
    ("cp_allgather", Func::CpAllgather),
];

/// Does this function ever look at `"cp" in groups`?
pub fn uses_groups(func: Func) -> bool {
    matches!(
        func,
        Func::Allreduce | Func::RunAllgather | Func::HierarchicalAllreduce
    )
}

pub fn dispatch(func: Func, a: &Args, msg_size: V, gpus: V, cp: Cp, protocol: Proto) -> V {
    match func {
        Func::Allreduce => allreduce(a, msg_size, gpus, cp),
        Func::Alltoall => alltoall(a, msg_size, gpus),
        Func::Allgather => allgather(a, msg_size, gpus),
        Func::ReduceScatter => reduce_scatter(a, msg_size, gpus),
        Func::RunAlltoall => run_alltoall(a, msg_size, gpus, protocol),
        Func::RunAllgather => run_allgather(a, msg_size, gpus, cp, protocol),
        Func::RunReduceScatter => run_reduce_scatter(a, msg_size, gpus, protocol),
        Func::RingAllreduce => RingAllreduce(a, msg_size, gpus, protocol),
        Func::RingAllgather => RingAllgather(a, msg_size, gpus, protocol),
        Func::RingRS => RingRS(a, msg_size, gpus, protocol),
        Func::OneshotHCallreduce => oneshotHCallreduce(a, msg_size, gpus, protocol),
        Func::SingleShotAlltoall => single_shot_alltoall(a, msg_size, gpus, protocol),
        Func::HierarchicalAlltoall => hierarchical_alltoall(a, msg_size, gpus, protocol),
        Func::SingleShotAllgather => single_shot_allgather(a, msg_size, gpus, protocol),
        Func::SingleShotReduceScatter => single_shot_reduce_scatter(a, msg_size, gpus, protocol),
        Func::SingleShotAllreduce => single_shot_allreduce(a, msg_size, gpus, protocol),
        Func::HierarchicalAllreduce => hierarchical_allreduce(a, msg_size, gpus, cp, protocol),
        Func::CpAllgather => cp_allgather(a, msg_size, gpus, protocol),
    }
}
