#!/usr/bin/env python3
"""Unit test for instr/p_moe_chunk3.py (k26), 2 ranks = DP2 like the P engine (torchrun --nproc_per_node 2).

Real vLLM pieces: distributed init with DP2 (external_launcher, all2all allgather_reducescatter -> AgRsAll2AllManager),
MoEPrepareAndFinalizeNaiveDPEPModular + FusedMoEKernelModularImpl, the runner's SharedExperts object (aux stream made
high priority by instr/aux_prio.py, VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 as on P), a DPMetadata forward
context, and the prefill runtime patches p_fp4_dispatch (MXFP4 all-gather) + p_fp8_combine (FP8 combine). Each "layer"
call follows MoERunner._forward_impl / _apply_quant_method: maybe_forward_async -> router GEMM stand-in -> shared
NO_OVERLAP hook -> kernel.apply(shared_experts=...) -> wait() -> .output. The shared MLP is vLLM's real DeepseekV4MLP
(bf16 weights; the engine's is FP8) or, if that cannot be built, a stand-in with the same gate_up/act/down structure.
The routed experts op is a stand-in (as in moe_chunk_test.py): "row"/"rowslow" (row-wise exact, rowslow also catches a
combine reading a reused buffer) for the bit-exact checks; "aiter" (aiter.fused_moe a4w4 with random MXFP4 weights in
vLLM's separated layout, dsv41 tuned rows -> the real GEMM buckets) or "gemm" (dense bf16) for timing.

Both p_moe_chunk2 and p_moe_chunk3 are loaded (VPD_P_MOE_CHUNK3_TEST_COEXIST=1); a mode sets their _K / _WIN / _SPLIT.
Checks (all must hold for RESULT PASS):
  1. bucket: aiter's dsv41_fp4_tuned_fmoe.csv row (block_m, kernels) for every chunk of the split equals the equal
     split's at 16,384 tokens/rank (split must not be clamped there); table for other sizes.
  2. refusal: a fresh interpreter with p_moe_chunk2 active keeps p_moe_chunk3 off (either import order); alone it
     patches and prints exactly one "[p_moe_chunk3] patched" line.
  3. exact: routed output AND shared output torch.equal vs unchunked and vs p_moe_chunk2 for chunk3 / +SHEXP_WINDOW /
     +CHUNK_SPLIT / both, rank sizes (16384,16384) (5000,5000) (5120,4880) (16384,12000) (1500,1200), kinds row and
     rowslow; and the expected path was taken (chunked, shared window, split / clamped / equal).
  4. fallbacks: shared experts deferred but the plan says unchunked -> stock aux launch ("aux" counter), and deferred
     but never consumed by apply -> wait() runs them ("late" counter), both bit-exact.
Timing (not part of PASS): one MoE layer (router stand-in + shared + routed + residual add), median over ITERS
interleaved iterations after a SLEEP_MS GPU sleep (CPU runs ahead as in prefill), per rank, for unchunked, p_moe_chunk2,
chunk3, chunk3+window, chunk3+split, chunk3+both, at BENCH_N tokens/rank.
Env: TEST=all|exact|bench, BENCH_N (16384,5000), ITERS (40), SLEEP_MS (4), BENCH_EXPERTS (aiter|gemm), SKEW (0.6,
lognormal expert popularity for aiter routing), SHEXP (real|standin), SPLIT (27,46,27), INTER (1152 routed, per rank).
"""
import os
import statistics
import subprocess
import sys
import time
import types

W = "/shared_nfs/liyingli/vllm-pd-dpsk/w-up"
INSTR = W + "/instr"
TEST = os.environ.get("TEST", "all")
BENCH_N = [int(v) for v in os.environ.get("BENCH_N", "16384,5000").split(",") if v]
ITERS = int(os.environ.get("ITERS", "40"))
SLEEP_MS = float(os.environ.get("SLEEP_MS", "4"))
BENCH_EXPERTS = os.environ.get("BENCH_EXPERTS", "aiter")
SKEW = float(os.environ.get("SKEW", "0.6"))
SHEXP = os.environ.get("SHEXP", "real")
SPLIT_S = os.environ.get("SPLIT", "27,46,27")
INTER = int(os.environ.get("INTER", "1152"))
H, E, TOPK, SH_INTER = 5120, 384, 6, 2304

# Engine-like env before anything imports vLLM. p_moe_chunk3 must see its env at import (patch install).
os.environ.update(VPD_P_MOE_CHUNKS="3", VPD_P_MOE_CHUNK3="1", VPD_P_MOE_SHEXP_WINDOW="1",
                  VPD_P_MOE_CHUNK_SPLIT=SPLIT_S, VPD_P_MOE_CHUNK3_TEST_COEXIST="1", VPD_P_MOE_CHUNK_LOG_EVERY="0",
                  VPD_P_FP4_DISPATCH="1", VPD_P_FP8_COMBINE="1", VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4="1",
                  AUX_STREAM_PRIORITY="1", VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD="65536")
sys.path.insert(0, INSTR)
import aux_prio  # noqa: E402,F401
import p_fp4_dispatch  # noqa: E402,F401
import p_fp8_combine  # noqa: E402,F401
import p_moe_chunk3 as P3  # noqa: E402
import p_moe_chunk2 as P2  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

SPLIT = P3._parse_split(SPLIT_S, 3)
FAILS = []


def fail(msg):
    FAILS.append(msg)
    print(f"RESULT check FAIL: {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- stand-ins

class StandInExperts:
    """Duck-typed FusedMoEExpertsModular (see moe_chunk_test.py)."""

    def __init__(self, kind, dev, seed=1234):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.kind = kind
        self.moe_config = types.SimpleNamespace(moe_parallel_config=types.SimpleNamespace(
            dp_size=2, use_ep=False, use_passthrough_all2all=False))
        self.quant_config = types.SimpleNamespace(use_mxfp4_w4a4=True, use_mxfp4_w4a16=False, quant_dtype="mxfp4",
                                                  is_scale_swizzled=False)
        self.expects_unquantized_inputs = True
        self.a2_scale = None
        self.escale = torch.rand(E, generator=g, device=dev) + 0.5
        if kind in ("gemm", "rowslow"):
            self.wgu = (torch.randn(H, 2 * INTER, generator=g, device=dev) / H ** 0.5).to(torch.bfloat16)
            self.wd = (torch.randn(INTER, H, generator=g, device=dev) / INTER ** 0.5).to(torch.bfloat16)
        if kind == "aiter":
            self._init_aiter(dev, seed)

    def _init_aiter(self, dev, seed):
        # Random MXFP4 weights in vLLM's a4w4 separated layout (scripts/gemm2_variant_bench.py).
        from aiter import dtypes
        from aiter.ops.shuffle import shuffle_scale, shuffle_weight

        g = torch.Generator(device=dev).manual_seed(seed + 1)
        I = INTER
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev, generator=g)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev, generator=g)
        s13 = torch.randint(119, 122, (E, 2 * I, H // 32), dtype=torch.uint8, device=dev, generator=g)
        s2 = torch.randint(119, 122, (E, H, I // 32), dtype=torch.uint8, device=dev, generator=g)
        self.w13 = shuffle_weight(w13.view(dtypes.fp4x2), is_guinterleave=False, gate_up=True)
        self.w2 = shuffle_weight(w2.view(dtypes.fp4x2), is_guinterleave=False, gate_up=False)
        self.w13_s = shuffle_scale(s13.view(dtypes.fp8_e8m0).reshape(-1, H // 32), E, False, True)
        self.w2_s = shuffle_scale(s2.view(dtypes.fp8_e8m0).reshape(-1, I // 32), E, False, False)
        self.w13.is_shuffled = True
        self.w2.is_shuffled = True
        self.use_out = True

    def workspace_dtype(self, d):
        return d

    def workspace_shapes(self, M, N, K, topk, *a):
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self):
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP

        return TopKWeightAndReduceNoOP()

    def moe_problem_size(self, a1q, w1, w2, topk_ids):
        return w1.shape[0], a1q.shape[0], w1.shape[1], a1q.shape[1], topk_ids.shape[1]

    def output_hidden_dim(self, k):
        return k

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, **kw):
        x = hidden_states
        if self.kind == "aiter":
            if x.shape[0] == 0:
                return
            import aiter.fused_moe as fm
            from aiter import ActivationType, QuantType, dtypes

            args = (x, self.w13, self.w2, topk_weights, topk_ids, None, ActivationType.Silu, QuantType.per_1x32, False,
                    self.w13_s, self.w2_s)
            kws = dict(gate_mode="separated", quant_dtype_a=dtypes.fp4x2, swiglu_limit=10.0)
            if self.use_out:
                try:
                    r = fm.fused_moe(*args, **kws, output=output)
                    if r is not output and r.data_ptr() != output.data_ptr():
                        output.copy_(r)
                    return
                except Exception as e:  # noqa: BLE001
                    self.use_out = False
                    print(f"aiter fused_moe(output=...) not usable ({e!r}); copying the result", flush=True)
            output.copy_(fm.fused_moe(*args, **kws))
            return
        if self.kind != "gemm":
            s = topk_weights[:, 0].float() * self.escale[topk_ids[:, 0].long()]
            for j in range(1, topk_ids.shape[1]):
                s = s + topk_weights[:, j].float() * self.escale[topk_ids[:, j].long()]
        if self.kind == "row":
            output.copy_((x.float() * s[:, None]).to(output.dtype))
            return
        if self.kind == "rowslow":
            output.fill_(12345.0)
        h = x @ self.wgu
        a = torch.nn.functional.silu(h[:, :INTER]) * h[:, INTER:]
        if self.kind == "gemm":
            output.copy_(a @ self.wd)
            return
        a @ self.wd
        output.copy_((x.float() * s[:, None]).to(output.dtype))


class _Lin(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return x @ self.weight, None


class StandInShared(torch.nn.Module):
    """Same call structure as DeepseekV4MLP: gate_up_proj -> SiLU-and-mul (clamp 10) -> x, _ = down_proj(x)."""
    _vpd_shexp_split = True

    def __init__(self, dev):
        super().__init__()
        g = torch.Generator(device=dev).manual_seed(77)
        self.gate_up_proj = _Lin((torch.randn(H, 2 * SH_INTER, generator=g, device=dev) / H ** 0.5).bfloat16())
        self.down_proj = _Lin((torch.randn(SH_INTER, H, generator=g, device=dev) / SH_INTER ** 0.5).bfloat16())

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up[:, :SH_INTER], gate_up[:, SH_INTER:]
        x = torch.nn.functional.silu(gate.clamp(max=10.0)) * up.clamp(-10.0, 10.0)
        x, _ = self.down_proj(x)
        return x


def make_shared_layer(dev):
    if SHEXP == "real":
        try:
            from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP

            old = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with torch.device(dev):
                    mlp = DeepseekV4MLP(hidden_size=H, intermediate_size=SH_INTER, hidden_act="silu",
                                        swiglu_limit=10.0, quant_config=None, reduce_results=False,
                                        prefix="model.layers.0.ffn.shared_experts")
            finally:
                torch.set_default_dtype(old)
            g = torch.Generator(device=dev).manual_seed(77)
            with torch.no_grad():
                for _, p in mlp.named_parameters():
                    p.copy_((torch.randn(p.shape, generator=g, device=dev) / p.shape[-1] ** 0.5).to(p.dtype))
            for mod in (mlp.gate_up_proj, mlp.down_proj):
                qm = getattr(mod, "quant_method", None)
                if qm is not None and hasattr(qm, "process_weights_after_loading"):
                    qm.process_weights_after_loading(mod)
            mlp(torch.randn(8, H, device=dev, dtype=torch.bfloat16))
            return mlp, "DeepseekV4MLP (vLLM, bf16 weights)"
        except Exception as e:  # noqa: BLE001
            print(f"real DeepseekV4MLP not usable here ({e!r}); using the stand-in shared MLP", flush=True)
    return StandInShared(dev), "stand-in shared MLP (bf16 matmul)"


def make_shared_experts(layer):
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

    mc = types.SimpleNamespace(moe_parallel_config=types.SimpleNamespace(
        enable_eplb=False, all2all_backend="allgather_reducescatter", use_fi_nvl_two_sided_kernels=False))
    return SharedExperts(layer, mc, enable_dbo=False, mk_can_overlap_shared_experts=lambda: False)


# ------------------------------------------------------------------------------------------------- harness

def init_vllm(rank, local):
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    pc = ParallelConfig(data_parallel_size=2, distributed_executor_backend="external_launcher",
                        all2all_backend="allgather_reducescatter")
    cm = set_current_vllm_config(VllmConfig(parallel_config=pc))
    cm.__enter__()
    init_distributed_environment(world_size=2, rank=rank, distributed_init_method="env://", local_rank=local,
                                 backend="nccl")
    initialize_model_parallel(1, 1)
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda", local))
    return cm


def make_kernel(kind, dev):
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernelModularImpl
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular)

    return FusedMoEKernelModularImpl(MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2),
                                     StandInExperts(kind, dev))


_W1 = {}


def run_layer(kern, se, x, ids, wts, sizes, wg=None, skip_apply=False):
    """One MoE layer in the runner's order; returns (routed output, shared output)."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import DPMetadata, override_forward_context
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder

    md = DPMetadata(torch.tensor(sizes, dtype=torch.int32))
    ctx = types.SimpleNamespace(dp_metadata=md, cudagraph_runtime_mode=CUDAGraphMode.NONE, batch_descriptor=None)
    w1 = _W1.get(x.device.index)
    if w1 is None:
        w1 = _W1[x.device.index] = torch.empty((E, 2), device=x.device, dtype=torch.bfloat16)
    out = None
    with override_forward_context(ctx):
        overlapping = se.maybe_forward_async(x)  # runner: before the gate / router
        if wg is not None:
            torch.mm(x, wg)  # router gate GEMM stand-in on the main stream
        md.local_sizes = list(sizes)  # runner: _sequence_parallel_context
        try:
            se(x, SharedExpertsOrder.NO_OVERLAP)
            if not skip_apply:
                out = kern.apply(x, w1, w1, ids, wts, shared_experts=se, shared_experts_input=x)
        finally:
            md.local_sizes = None
        if overlapping:
            se.wait()
        sh = se.output
    return out, sh


def inputs(n, rank, seed, dev, skew=None):
    g = torch.Generator(device=dev).manual_seed(seed * 7 + rank)
    rowscale = torch.exp(torch.randn(n, 1, generator=g, device=dev) * 0.5)
    x = (torch.randn(n, H, generator=g, device=dev) * rowscale).to(torch.bfloat16)
    if skew is None:
        ids = torch.randint(0, E, (n, TOPK), generator=g, device=dev, dtype=torch.int32)
    else:  # distinct experts per token, lognormal popularity (gemm2_variant_bench.py)
        pop = torch.exp(skew * torch.randn(E, generator=g, device=dev)) if skew > 0 else torch.ones(E, device=dev)
        ids = torch.multinomial(pop.expand(max(n, 1), E), TOPK, replacement=False, generator=g)[:n].to(torch.int32)
    wts = torch.rand(n, TOPK, generator=g, device=dev)
    return x, ids, wts


def all_ok(flag):
    t = torch.tensor([1 if flag else 0], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


MODES = {  # name: (p_moe_chunk2 K, p_moe_chunk3 K, shared window, split)
    "unchunked": (1, 1, False, None),
    "chunk2": (3, 1, False, None),
    "chunk3": (1, 3, False, None),
    "chunk3+win": (1, 3, True, None),
    "chunk3+split": (1, 3, False, SPLIT),
    "chunk3+win+split": (1, 3, True, SPLIT),
}


def set_mode(name):
    P2._K, P3._K, P3._WIN, P3._SPLIT = MODES[name]


def snap():
    return (P2._st["chunked"], P3._st["chunked"], P3._st["shexp_win"], P3._st["shexp_aux"], P3._st["shexp_late"],
            dict(P3._st["how"]))


def last_how(before, after):
    for k, v in after.items():
        if v > before.get(k, 0):
            return k
    return "-"


# ------------------------------------------------------------------------------------------------- checks

def check_buckets():
    """Rank 0: the split keeps every chunk on the equal split's tuned row (aiter dsv41 csv)."""
    import csv

    try:
        import aiter
        import aiter.fused_moe as fm
    except Exception as e:  # noqa: BLE001
        fail(f"bucket: aiter not importable ({e!r})")
        return
    pad = fm.get_padded_M
    path = os.path.join(os.path.dirname(aiter.__file__), "configs", "model_configs", "dsv41_fp4_tuned_fmoe.csv")
    rows = {}
    try:
        with open(path) as f:
            for r in csv.DictReader(f):
                if (r["model_dim"], r["inter_dim"], r["expert"], r["topk"]) == ("5120", str(INTER), str(E), str(TOPK)) \
                        and "float4" in r["q_dtype_a"]:
                    rows[int(r["token"])] = (r["block_m"], r["kernelName1"], r["kernelName2"])
    except Exception as e:  # noqa: BLE001
        fail(f"bucket: cannot read {path} ({e!r})")
        return
    print(f"RESULT bucket csv {path}: get_padded_M from aiter ({fm.__file__}); p_moe_chunk3 bucket fn "
          f"{P3._st['padm_src'] or 'not used yet'}", flush=True)
    for t in sorted(rows):
        if t >= 1024:
            print(f"RESULT bucket row token={t}: block_m {rows[t][0]} {rows[t][1]} {rows[t][2]}", flush=True)
    for v in (8192, 8193, 16384, 16385, 32767, 32768):
        if pad(v) != P3._pad_m_local(v):
            fail(f"bucket: aiter get_padded_M({v})={pad(v)} != p_moe_chunk3 local copy {P3._pad_m_local(v)}")

    def row(m):
        return rows.get(pad(m))

    for n in (16384, 16000, 15000, 12000, 8192, 5000, 2048):
        sizes = [n, n]
        eq = [sum(s * (k + 1) // 3 - s * k // 3 for s in sizes) for k in range(3)]
        b, how = P3._bounds(sizes, 3, SPLIT)
        tot = [sum(x[k + 1] - x[k] for x in b) for k in range(3)]
        same = all(row(t) == row(e) for t, e in zip(tot, eq))
        print(f"RESULT bucket N={n}/rank split {SPLIT_S}: {how} totals {tot} padded {[pad(t) for t in tot]} "
              f"block_m {[row(t)[0] if row(t) else None for t in tot]} | equal {eq} padded {[pad(e) for e in eq]} "
              f"block_m {[row(e)[0] if row(e) else None for e in eq]} -> {'same rows' if same else 'ROWS DIFFER'}",
              flush=True)
        if not same:
            fail(f"bucket: N={n} split chunk rows differ from equal split")
        if n == 16384 and how != "split":
            fail(f"bucket: N=16384 split {SPLIT_S} is not used as given ({how}); adjust the default split")
    lo = 16384 // 2 + 1
    print(f"RESULT bucket legal split at 16384+16384 rows: every chunk total in {lo}..16384 -> first/last share >= "
          f"{100 * (lo + 2) / 32768:.2f}%, middle <= {100 * (16384 - 2) / 32768:.2f}%", flush=True)


def check_refusal():
    """Rank 0, fresh interpreters (no GPU work): never two chunk modules at once."""
    env = {k: v for k, v in os.environ.items() if k != "VPD_P_MOE_CHUNK3_TEST_COEXIST"}
    env.update(VPD_P_MOE_CHUNKS="3", VPD_P_MOE_CHUNK3="1", VPD_P_MOE_SHEXP_WINDOW="1", PYTHONDONTWRITEBYTECODE="1")
    mk = "import vllm.model_executor.layers.fused_moe.modular_kernel as mk; "
    cases = [
        ("chunk2 then chunk3", "import p_moe_chunk2, p_moe_chunk3; " + mk +
         "print('R', p_moe_chunk3._ON, p_moe_chunk3._st['patched'], mk.FusedMoEKernelModularImpl.apply.__module__)",
         "R False False p_moe_chunk2"),
        ("chunk3 then chunk2", "import p_moe_chunk3, p_moe_chunk2; " + mk +
         "print('R', p_moe_chunk3._ON, p_moe_chunk3._st['patched'], mk.FusedMoEKernelModularImpl.apply.__module__)",
         "R True False p_moe_chunk2"),
        ("chunk3 alone", "import p_moe_chunk3; " + mk +
         "print('R', p_moe_chunk3._ON, p_moe_chunk3._st['patched'], mk.FusedMoEKernelModularImpl.apply.__module__)",
         "R True True p_moe_chunk3"),
    ]
    for name, code, want in cases:
        try:
            r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {INSTR!r}); " + code], env=env,
                               capture_output=True, text=True, timeout=600, cwd="/")
            got = [ln for ln in r.stdout.splitlines() if ln.startswith("R ")]
            logs = [ln for ln in r.stderr.splitlines() if ln.startswith("[p_moe_chunk3]")]
            n_patched = sum(1 for ln in logs if ln.startswith("[p_moe_chunk3] patched"))
            ok = got == [want] and n_patched == (1 if "alone" in name else 0)
            print(f"RESULT refusal {name}: {got} (want {want!r}), patched lines {n_patched}; "
                  f"{'OK' if ok else 'BAD'}; logs: {logs}", flush=True)
            if not ok:
                fail(f"refusal {name}: rc {r.returncode} stdout {r.stdout[-300:]!r} stderr {r.stderr[-800:]!r}")
        except Exception as e:  # noqa: BLE001
            fail(f"refusal {name}: {e!r}")


def test_exact(rank, dev, se):
    cases = [(16384, 16384), (5000, 5000), (5120, 4880), (16384, 12000), (1500, 1200)]
    modes = [m for m in MODES if m != "unchunked"]
    for kind in ("row", "rowslow"):
        kern = make_kernel(kind, dev)
        for ci, sizes in enumerate(cases):
            x, ids, wts = inputs(sizes[rank], rank, ci, dev)
            big = sum(sizes) >= P3._MIN
            set_mode("unchunked")
            ref_o, ref_s = run_layer(kern, se, x, ids, wts, sizes)
            ref_o, ref_s = ref_o.clone(), ref_s.clone()
            o2, s2 = run_layer(kern, se, x, ids, wts, sizes)
            det = torch.equal(ref_o, o2) and torch.equal(ref_s, s2)
            if not all_ok(det):
                fail(f"exact {kind} {sizes}: unchunked reference not deterministic")
            res, c2 = [], None
            for mode in modes:
                set_mode(mode)
                b = snap()
                o, s = run_layer(kern, se, x, ids, wts, sizes)
                torch.cuda.synchronize()
                a = snap()
                eq_o, eq_s = torch.equal(o, ref_o), torch.equal(s, ref_s)
                if mode == "chunk2":
                    c2 = (o.clone(), s.clone())
                    vs2 = True
                else:
                    vs2 = torch.equal(o, c2[0]) and torch.equal(s, c2[1])
                k2, k3 = MODES[mode][0], MODES[mode][1]
                chunked = (a[0] > b[0]) if k2 >= 2 else (a[1] > b[1]) if k3 >= 2 else False
                win = a[2] > b[2]
                how = last_how(b[5], a[5]) if k3 >= 2 and chunked else "-"
                path_ok = (chunked == big) and (win == (big and MODES[mode][2]))
                if MODES[mode][3] and big and k3 >= 2:
                    path_ok &= how in ("split", "clamped", "equal:bucket", "equal:range")
                    if tuple(sizes) == (16384, 16384):
                        path_ok &= how == "split"
                ok = all_ok(eq_o and eq_s and vs2 and path_ok)
                if not ok:
                    fail(f"exact {kind} {sizes} {mode}: out {eq_o} shared {eq_s} vs_chunk2 {vs2} chunked {chunked} "
                         f"window {win} split {how} (rank {rank})")
                res.append(f"{mode}:{'EQ' if eq_o and eq_s and vs2 else 'DIFF'}"
                           f"[{'chunked' if chunked else 'plain'}{',win' if win else ''}{',' + how if how != '-' else ''}]")
            print(f"RESULT exact kind={kind} rank {rank} sizes {sizes}: ref_det={det} " + " ".join(res), flush=True)
            dist.barrier()
    # fallbacks (row kind, full step)
    kern = make_kernel("row", dev)
    sizes = (16384, 16384)
    x, ids, wts = inputs(sizes[rank], rank, 0, dev)
    set_mode("unchunked")
    ref_o, ref_s = run_layer(kern, se, x, ids, wts, sizes)
    ref_o, ref_s = ref_o.clone(), ref_s.clone()
    set_mode("chunk3+win+split")
    P3._FORCE_PLAIN = "forced"
    try:
        b = snap()
        o, s = run_layer(kern, se, x, ids, wts, sizes)
        torch.cuda.synchronize()
        a = snap()
    finally:
        P3._FORCE_PLAIN = None
    ok = all_ok(torch.equal(o, ref_o) and torch.equal(s, ref_s) and a[3] == b[3] + 1 and a[1] == b[1])
    print(f"RESULT fallback plan-unchunked (deferred shared experts -> stock aux launch) rank {rank}: aux "
          f"{a[3] - b[3]} chunked {a[1] - b[1]} -> {'OK' if ok else 'BAD'}", flush=True)
    if not ok:
        fail("fallback plan-unchunked")
    b = snap()
    _, s = run_layer(kern, se, x, ids, wts, sizes, skip_apply=True)
    torch.cuda.synchronize()
    a = snap()
    ok = all_ok(torch.equal(s, ref_s) and a[4] == b[4] + 1)
    print(f"RESULT fallback never-consumed (wait() launches them) rank {rank}: late {a[4] - b[4]} -> "
          f"{'OK' if ok else 'BAD'}", flush=True)
    if not ok:
        fail("fallback never-consumed")
    dist.barrier()


def test_bench(rank, dev, se):
    kind = BENCH_EXPERTS
    try:
        kern = make_kernel(kind, dev)
    except Exception as e:  # noqa: BLE001
        print(f"bench experts {kind} not usable ({e!r}); using gemm", flush=True)
        kind = "gemm"
        kern = make_kernel(kind, dev)
    g = torch.Generator(device=dev).manual_seed(5)
    wg = (torch.randn(H, E, generator=g, device=dev) / H ** 0.5).to(torch.bfloat16)
    names = list(MODES)
    for n in BENCH_N:
        sizes = (n, n)
        x, ids, wts = inputs(n, rank, 42, dev, skew=SKEW if kind == "aiter" else None)

        def one(mode):
            set_mode(mode)
            o, s = run_layer(kern, se, x, ids, wts, sizes, wg=wg)
            return o + s  # residual-add stand-in: the tail ends when both are on the main stream

        for mode in names:
            for _ in range(3):
                one(mode)
        torch.cuda.synchronize()
        times = {m: [] for m in names}
        cyc = int(SLEEP_MS * 2.1e6)
        for it in range(ITERS):
            order = names[it % len(names):] + names[:it % len(names)]
            for mode in order:
                torch.cuda.synchronize()
                dist.barrier()
                if cyc:
                    torch.cuda._sleep(cyc)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                y = one(mode)
                e1.record()
                torch.cuda.synchronize()
                times[mode].append(e0.elapsed_time(e1))
                del y
        med = torch.tensor([statistics.median(times[m]) for m in names], device=dev)
        allm = [torch.zeros_like(med) for _ in range(2)]
        dist.all_gather(allm, med)
        if rank == 0:
            base = names.index("chunk2")
            for i, m in enumerate(names):
                r0, r1 = allm[0][i].item(), allm[1][i].item()
                mx, b2 = max(r0, r1), max(allm[0][base].item(), allm[1][base].item())
                print(f"RESULT bench N={n}/rank experts={kind} shexp={SHEXP_DESC} {m:17s}: median {r0:.3f} / {r1:.3f} "
                      f"ms (rank0 / rank1), vs chunk2 {mx - b2:+.3f} ms/layer = {20 * (mx - b2):+.2f} ms per step "
                      f"of 20 full layers", flush=True)
        dist.barrier()


SHEXP_DESC = "?"


def main():
    global SHEXP_DESC
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    t0 = time.time()
    if rank == 0 and TEST in ("all", "exact"):
        check_refusal()
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    cm = init_vllm(rank, local)
    import vllm.model_executor.layers.fused_moe.modular_kernel  # noqa: F401  (triggers the import-hook patches)

    print(f"rank {rank}: split {SPLIT} (env {SPLIT_S!r}), GPU_MAX_HW_QUEUES={os.environ.get('GPU_MAX_HW_QUEUES')} "
          f"prio range {torch.cuda.Stream.priority_range()}, p_moe_chunk3 patched {P3._st['patched']} shared-experts "
          f"patch {P3._st['se_patched']}", flush=True)
    if not (P3._st["patched"] and P3._st["se_patched"]):
        fail("p_moe_chunk3 did not patch (see [p_moe_chunk3] lines)")
    if SPLIT is None:
        fail(f"SPLIT {SPLIT_S!r} rejected by p_moe_chunk3._parse_split")
    layer, SHEXP_DESC = make_shared_layer(dev)
    se = make_shared_experts(layer)
    aux = se._stream
    print(f"rank {rank}: shared MLP = {SHEXP_DESC}, splittable {P3._split_ok(layer)}, aux stream "
          f"{(hex(aux.cuda_stream) + ' prio ' + str(aux.priority)) if aux is not None else None}", flush=True)
    if aux is None:
        fail("SharedExperts has no aux stream (VLLM_DISABLE_SHARED_EXPERTS_STREAM?)")
    if not P3._split_ok(layer):
        fail("shared MLP not splittable by p_moe_chunk3")
    if rank == 0 and TEST in ("all", "exact"):
        check_buckets()
    dist.barrier()
    if TEST in ("all", "exact"):
        test_exact(rank, dev, se)
    if TEST in ("all", "bench"):
        test_bench(rank, dev, se)
    print(f"rank {rank}: done in {time.time() - t0:.0f} s; p_moe_chunk3 chunked {P3._st['chunked']} {P3._st['how']} "
          f"unchunked {P3._st['plain']} {P3._st['why']} shexp window {P3._st['shexp_win']} aux {P3._st['shexp_aux']} "
          f"late {P3._st['shexp_late']}; p_moe_chunk2 chunked {P2._st['chunked']}", flush=True)
    ok = all_ok(not FAILS)
    dist.barrier()
    cm.__exit__(None, None, None)
    if rank == 0:
        time.sleep(1)
        print(f"RESULT {'PASS' if ok else 'FAIL'}" + ("" if ok else f" ({len(FAILS)} rank-0 failures: {FAILS[:3]})"),
              flush=True)


if __name__ == "__main__":
    main()
