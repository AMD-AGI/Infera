###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""AKLR kernels for a replay's kernels, and what they buy end to end.

AKLR (github.com/AMD-AGI/AKLR) keeps kernels as schemas: an operator contract
pinned to one shape (``gemm_n5120_k2880``), the workloads it is scored on, and
the kernel's sources. Its ``forge_task`` harness hands a schema without a
kernel to KernelForge's agents and scores each candidate against AKLR's
baseline (aiter), workload by workload.

This module joins that to a replay's kernel tasks (:mod:`kernel_tasks`):

* ``targets``: the tasks an AKLR contract can express, one target per schema,
  its workloads the shapes the replay runs, heaviest first;
* ``schemas``: each target written as a kernel-less AKLR schema in an AKLR
  checkout, by AKLR's own code (it needs torch, so run it in AKLR's image);
* ``campaign``: the commands that prepare and run one target's KernelForge
  campaign;
* ``speedups``: the campaigns' kept kernels, or AKLR's committed ones, as an
  ``inferasim.kernel_speedups`` file, which ``--kernel-speedups`` charges to
  the replay's steps.

A speedup is measured on the GPU, the kernel's time against the kernel the
serving stack runs, and applied to InferaSim's time for that shape: it is the
ratio that carries over, not the absolute time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from dataclasses import dataclass, field

from . import kernel_speedups as ksp

TARGETS_SCHEMA = "inferasim.aklr_targets"

# AKLR's contract per (task kind, dtype), and how the task's dims name its axes.
_CONTRACTS = {
    ("gemm", "bf16"): {
        "contract": "gemm@1.0",
        "op_dir": "gemm",
        "var": ("m", "m"),
        "const": (("n", "n"), ("k", "k")),
        "name": "gemm_n{n}_k{k}",
        "dtypes": {"a": "bfloat16", "b": "bfloat16", "bias": None, "out": "bfloat16"},
        "attrs": {"trans_b": True, "has_bias": False},
    },
    ("gemm", "fp16"): {
        "contract": "gemm@1.0",
        "op_dir": "gemm",
        "var": ("m", "m"),
        "const": (("n", "n"), ("k", "k")),
        "name": "gemm_n{n}_k{k}_fp16",
        "dtypes": {"a": "float16", "b": "float16", "bias": None, "out": "float16"},
        "attrs": {"trans_b": True, "has_bias": False},
    },
    # DeepSeek-style fp8 linears: e4m3 operands, a fp32 scale per 1 x 128 of a and per 128 x 128 of b
    ("gemm", "fp8"): {
        "contract": "gemm_a8w8_blockwise_scaled@1.0",
        "op_dir": "gemm",
        "var": ("m", "m"),
        "const": (("n", "n"), ("k", "k")),
        "name": "gemm_a8w8_blockwise_scaled_n{n}_k{k}",
        "dtypes": {
            "a": "float8_e4m3fn",
            "b": "float8_e4m3fn",
            "a_scale": "float32",
            "b_scale": "float32",
            "bias": None,
            "out": "bfloat16",
        },
        "attrs": {"trans_b": True, "has_bias": False, "scale_major_mode": "K"},
        "starting_kernel": True,
    },
    ("norm", "bf16"): {
        "contract": "add_rms_norm@1.0",
        "op_dir": "rms_norm",
        "var": ("tokens", "n_tokens"),
        "const": (("width", "hidden_size"),),
        "name": "add_rms_norm_hidden_size{hidden_size}",
        "dtypes": {
            "x": "bfloat16",
            "residual": "bfloat16",
            "weight": "bfloat16",
            "normalized": "bfloat16",
            "residual_out": "bfloat16",
        },
        "attrs": {},
        # 1e-5 as float32 holds it
        "scalars": {"epsilon": 9.999999747378752e-06},
        "starting_kernel": True,
    },
}
# What a campaign starts from when none is given: torch, correct and slow, written into AKLR's
# preallocated outputs; the score is against AKLR's baseline, not this.
_STARTING_KERNELS = {
    "add_rms_norm@1.0": '''"""Starting point: torch, in float32, into the preallocated outputs."""

import torch


def run(*, x, residual, weight, epsilon, normalized, residual_out, **_):
    total = x.float() + residual.float()
    residual_out.copy_(total)
    rms = torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + epsilon)
    normalized.copy_(total * rms * weight.float())
''',
    "gemm_a8w8_blockwise_scaled@1.0": '''"""Starting point: torch dequantizes per block, then multiplies in float32."""

import torch


def run(*, a, b, a_scale, b_scale, out=None, scale_major_mode="K", trans_b=True, bias=None, **_):
    w = b.float() if trans_b else b.float().t()
    n, k = w.shape
    sa = a_scale.t() if scale_major_mode == "MN" else a_scale
    sa = sa.float().repeat_interleave(128, dim=1)[:, :k]
    sb = b_scale.float().repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:n, :k]
    product = (a.float() * sa) @ (w * sb).t()
    if bias is not None:
        product = product + bias.float()
    if out is None:
        return product.to(torch.bfloat16)
    out.copy_(product)
    return out
''',
}
_LAYOUT = "row_major"
_GPU_TARGETS = {
    "mi355x": {"arch": "gfx950", "hardware": "MI355X"},
    "mi325x": {"arch": "gfx942", "hardware": "MI325X"},
}
# Contracts a GPU cannot run, and why: the target is left out rather than forged for nothing.
_UNSUPPORTED = {
    ("gemm_a8w8_blockwise_scaled@1.0", "mi325x"): (
        "the contract takes OCP float8_e4m3fn and gfx942's MFMA runs float8_e4m3fnuz"
    ),
}


def gpu_target(deployment: dict | None, override: str | None = None) -> str:
    """The AKLR GPU target: ``override``, else the deployment's GPU when AKLR knows it."""
    gpu = str(override or (deployment or {}).get("gpu_arch") or "mi355x").lower()
    if gpu not in _GPU_TARGETS:
        if override:
            raise ValueError(f"no AKLR GPU target {gpu!r}; known: {sorted(_GPU_TARGETS)}")
        gpu = "mi355x"
    return gpu


def unsupported(contract: str, gpu: str) -> str | None:
    return _UNSUPPORTED.get((contract, gpu))


@dataclass
class Workload:
    value: int
    calls: int = 0
    est_us: float = 0.0
    ops: list[str] = field(default_factory=list)

    @property
    def total_ms(self) -> float:
        return self.calls * self.est_us / 1000.0


@dataclass
class Target:
    name: str
    contract: str
    op_dir: str
    kind: str
    dtype: str
    var_axis: str
    var_dim: str
    const: dict[str, int]
    const_dims: dict[str, int]
    workloads: list[Workload]
    share_pct: float = 0.0

    @property
    def ops(self) -> list[str]:
        return sorted({op for w in self.workloads for op in w.ops})

    @property
    def total_ms(self) -> float:
        return sum(w.total_ms for w in self.workloads)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "contract": self.contract,
            "op_dir": self.op_dir,
            "kind": self.kind,
            "dtype": self.dtype,
            "ops": self.ops,
            "axes": {**self.const, self.var_axis: [w.value for w in self.workloads]},
            "task_dims": dict(self.const_dims),
            "var_dim": self.var_dim,
            "share_pct": round(self.share_pct, 3),
            "est_total_ms": round(self.total_ms, 3),
            "workloads": [
                {
                    "axes": {self.var_axis: w.value},
                    "calls": w.calls,
                    "est_us": round(w.est_us, 3),
                    "ops": sorted(set(w.ops)),
                }
                for w in self.workloads
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> Target:
        spec = _spec(d["kind"], d["dtype"])
        var_axis = spec["var"][1]
        const = {k: v for k, v in d["axes"].items() if k != var_axis}
        return cls(
            name=d["name"],
            contract=d["contract"],
            op_dir=d["op_dir"],
            kind=d["kind"],
            dtype=d["dtype"],
            var_axis=var_axis,
            var_dim=d["var_dim"],
            const=const,
            const_dims=dict(d["task_dims"]),
            workloads=[
                Workload(
                    w["axes"][var_axis],
                    w.get("calls", 0),
                    w.get("est_us", 0.0),
                    list(w.get("ops", [])),
                )
                for w in d["workloads"]
            ],
            share_pct=d.get("share_pct", 0.0),
        )


def _spec(kind: str, dtype: str) -> dict:
    spec = _CONTRACTS.get((kind, str(dtype)))
    if spec is None:
        raise ValueError(f"no AKLR contract for a {dtype} {kind} task")
    return spec


def targets(
    tasks_doc: dict,
    *,
    ops: list[str] | None = None,
    max_var: int | None = None,
    min_share_pct: float = 0.0,
    max_workloads: int = 8,
    gpu: str = "mi355x",
) -> list[Target]:
    """The replay's tasks AKLR can express, one per schema, heaviest first.

    A task's cases with the same constant axes become one schema; cases of
    several ops sharing those axes (two linear layers of one shape) share it.
    ``max_var`` keeps the cases whose variable axis (a GEMM's m, a norm's
    tokens) is at most that: decode's small, memory-bound calls, where a
    hand-written kernel beats the library's.
    """
    total = sum((tasks_doc.get("totals") or {}).get("est_gpu_ms", {}).values()) or 0.0
    by_name: dict[str, Target] = {}
    for task in tasks_doc.get("tasks", []):
        if ops and task.get("op") not in ops:
            continue
        spec = _CONTRACTS.get((task.get("kind"), str(task.get("dtype"))))
        if spec is None or unsupported(spec["contract"], gpu):
            continue
        var_dim, var_axis = spec["var"]
        for case in task.get("cases", []):
            dims = case.get("dims") or {}
            if dims.get("groups", 1) not in (None, 1) or dims.get("topk", 0) not in (None, 0):
                continue
            if any(dims.get(d) is None for d, _ in spec["const"]) or dims.get(var_dim) is None:
                continue
            value = int(dims[var_dim])
            if max_var is not None and value > max_var:
                continue
            const = {axis: int(dims[d]) for d, axis in spec["const"]}
            name = spec["name"].format(**const)
            target = by_name.get(name)
            if target is None:
                target = by_name[name] = Target(
                    name=name,
                    contract=spec["contract"],
                    op_dir=spec["op_dir"],
                    kind=task["kind"],
                    dtype=str(task["dtype"]),
                    var_axis=var_axis,
                    var_dim=var_dim,
                    const=const,
                    const_dims={d: int(dims[d]) for d, _ in spec["const"]},
                    workloads=[],
                )
            work = next((w for w in target.workloads if w.value == value), None)
            if work is None:
                work = Workload(value)
                target.workloads.append(work)
            # one shape run by several ops: their calls add, at the calls-weighted time
            calls = int(case.get("calls") or 0)
            est = float(case.get("est_us") or 0.0)
            both = work.calls + calls
            work.est_us = (work.est_us * work.calls + est * calls) / both if both else est
            work.calls = both
            work.ops.append(task["op"])
    out = []
    for target in by_name.values():
        target.workloads.sort(key=lambda w: -w.total_ms)
        target.workloads = sorted(target.workloads[:max_workloads], key=lambda w: w.value)
        target.share_pct = 100.0 * target.total_ms / total if total else 0.0
        if target.share_pct >= min_share_pct:
            out.append(target)
    return sorted(out, key=lambda t: -t.total_ms)


_DEPLOYMENT_KEYS = ("model", "gpu_arch", "peak_hbm_gbps")


def targets_document(
    found: list[Target],
    tasks_path: str = "",
    deployment: dict | None = None,
    gpu: str = "mi355x",
    skipped: dict[str, str] | None = None,
) -> dict:
    dep = deployment or {}
    return {
        "schema": TARGETS_SCHEMA,
        "version": 1,
        "kernel_tasks": tasks_path,
        "gpu_target": gpu,
        **({"skipped_contracts": skipped} if skipped else {}),
        "deployment": {
            **{k: dep[k] for k in _DEPLOYMENT_KEYS if dep.get(k) is not None},
            **(
                {"num_layers": dep["architecture"]["num_layers"]}
                if (dep.get("architecture") or {}).get("num_layers")
                else {}
            ),
        },
        "targets": [t.to_dict() for t in found],
    }


def _load_doc(path: str) -> dict:
    with open(path) as fh:
        doc = json.load(fh)
    if doc.get("schema") != TARGETS_SCHEMA:
        raise ValueError(f"{path}: not an {TARGETS_SCHEMA} file")
    return doc


def load_targets(path: str) -> list[Target]:
    return [Target.from_dict(t) for t in _load_doc(path)["targets"]]


def load_deployment(path: str) -> dict:
    """The deployment the targets came from: model, GPU, peak HBM bandwidth, layers (what is known)."""
    return dict(_load_doc(path).get("deployment") or {})


_ELEM_BYTES = {"bf16": 2, "fp16": 2}


def bytes_moved(target: Target, value: int) -> int:
    """The bytes one call must move at ``value`` of the varying axis: every input read and output written once."""
    e = _ELEM_BYTES.get(target.dtype, 2)
    if target.kind == "gemm":
        n, k = target.const_dims["n"], target.const_dims["k"]
        return (value * k + n * k + value * n) * e
    width = next(iter(target.const_dims.values()))
    # add_rms_norm: x and residual in, normalized and residual_out out, plus the weight.
    return (4 * value * width + width) * e


def brief(target: Target, deployment: dict) -> str:
    """The task's place in its deployment and its bandwidth floor, as a section of the campaign's program.md."""
    gbps = float(deployment.get("peak_hbm_gbps") or 0.0)
    where = " on ".join(str(deployment[k]) for k in ("model", "gpu_arch") if deployment.get(k))
    lines = [
        "",
        "## Where the time goes",
        "",
        f"In the deployment this kernel was picked from{f' ({where})' if where else ''}, these cases are "
        f"{target.share_pct:.2f}% of the GPU time.",
        "",
    ]
    head = "| case | calls | µs per call (InferaSim) | bytes moved |"
    rule = "|---|---|---|---|"
    if gbps:
        head += f" floor at {gbps / 1000:g} TB/s |"
        rule += "---|"
    lines += [head, rule]
    for w in target.workloads:
        b = bytes_moved(target, w.value)
        row = f"| `{target.var_axis}={w.value}` | {w.calls} | {w.est_us:.2f} | {b / 1e6:.2f} MB |"
        if gbps:
            row += f" {b / (gbps * 1e3):.2f} µs |"
        lines.append(row)
    lines += [
        "",
        "The floor is those bytes over peak HBM bandwidth. Launch and the first loads' latency keep a small "
        "call above it, so the gap says how much is left, not a time to hit.",
    ]
    if target.kind == "gemm" and deployment.get("num_layers"):
        lines += [
            "",
            f"Each of the model's {deployment['num_layers']} layers has its own weight, so in serving `b` "
            "streams from HBM on every call; it is not resident in L2 or the MALL. AKLR's timer rotates its "
            "inputs for that reason, and a gain that needs a warm `b` will not carry over.",
        ]
    return "\n".join(lines) + "\n"


# ── what the model hands the campaign: its ceiling and the power brief ──────

GUIDANCE_SUFFIX = ".model_guidance"
_MODEL_SOURCE = "InferaSim projection"


def kernel_cases(target: Target):
    """Each workload's work per call, weighted by its share of the deployment's time."""
    from infera.projection.core.projection.power.kernel_brief import KernelCase

    out = []
    for w in target.workloads:
        if target.kind == "gemm":
            flops, matrix = 2.0 * w.value * target.const_dims["n"] * target.const_dims["k"], True
        else:
            flops, matrix = 0.0, False
        out.append(
            KernelCase(
                case_id=f"{target.var_axis}={w.value}",
                flops=flops,
                bytes=float(bytes_moved(target, w.value)),
                dtype=target.dtype,
                matrix=matrix,
                weight=w.total_ms or 1.0,
            )
        )
    return out


def guidance(
    target: Target,
    deployment: dict,
    *,
    gpu: str,
    objective: str = "auto",
    cap_w: float | None = None,
    fixed_us: float = 0.0,
) -> dict:
    """The campaign's ceiling (in the objective's units), its derivation, and its power brief."""
    from infera.projection.core.projection.power import kernel_brief as kb
    from infera.projection.core.projection.power.serving import _hardware_peaks
    from infera.projection.core.projection.power.specs import resolve_power_profile

    arch = str(deployment.get("gpu_arch") or gpu)
    profile = resolve_power_profile(arch)
    if profile is None:
        raise ValueError(f"no power profile for {arch}")
    peak, hbm = _hardware_peaks(arch, None)
    hbm = float(deployment.get("peak_hbm_gbps") or hbm or profile.hbm_bandwidth_gbps or 0.0)
    if peak is None or hbm <= 0:
        raise ValueError(f"no public peaks for {arch}")
    cap = float(cap_w or profile.tbp_w)
    chars = kb.characterize(kernel_cases(target), profile, peak, hbm, cap, fixed_us=fixed_us)
    chosen = kb.choose_objective(chars) if objective == "auto" else objective
    return {
        "objective": chosen,
        "ceiling": kb.ceiling_document(chars, chosen, _MODEL_SOURCE),
        "derivation": kb.ceiling_derivation(chars, chosen, profile, cap, fixed_us),
        "power_brief": kb.power_brief_document(
            chars, chosen, cap_w=cap, gpu=arch, source=_MODEL_SOURCE
        ),
    }


def guidance_dir(run_dir: str) -> str:
    return os.path.normpath(run_dir) + GUIDANCE_SUFFIX


def write_guidance(run_dir: str, docs: dict, *, power: bool) -> dict[str, str]:
    """Write the guidance files beside ``run_dir``; the paths the campaign passes to KernelForge.

    Not inside it: ``forge_task prepare`` refuses a run directory that is not empty.
    """
    folder = guidance_dir(run_dir)
    os.makedirs(folder, exist_ok=True)
    paths = {"ceiling_report": os.path.join(folder, "performance_ceiling.json")}
    _write(paths["ceiling_report"], docs["ceiling"])
    with open(os.path.join(folder, "performance_ceiling_analysis.md"), "w") as fh:
        fh.write(docs["derivation"])
    if power:
        paths["power_brief"] = os.path.join(folder, "power_brief.json")
        _write(paths["power_brief"], docs["power_brief"])
    return paths


# ── AKLR schemas (AKLR's code: run where AKLR and torch import) ──────────────


def _import_aklr(aklr_root: str):
    if aklr_root not in sys.path:
        sys.path.insert(0, aklr_root)
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.contract.spec import PointSpec

    return ContractRegistry.default(), PointSpec


def committed(aklr_root: str, target: Target) -> list[str]:
    """The schema files AKLR already holds for ``target``'s name, any language."""
    root = os.path.join(aklr_root, "aklr", "ops", target.op_dir, "impls")
    found = []
    if os.path.isdir(root):
        for language in sorted(os.listdir(root)):
            folder = os.path.join(root, language, target.name)
            if os.path.isdir(folder):
                found += [
                    os.path.join(folder, f)
                    for f in sorted(os.listdir(folder))
                    if f.endswith(".json")
                ]
    return found


def schema_text(
    aklr_root: str, target: Target, *, language: str = "triton", gpu: str = "mi355x"
) -> tuple[str, str]:
    """A kernel-less AKLR schema for ``target``: its text, and its path under the op directory."""
    registry, point_spec = _import_aklr(aklr_root)
    spec = _spec(target.kind, target.dtype)
    contract = registry.get(target.contract)
    first = {target.var_axis: target.workloads[0].value}
    point = point_spec(
        contract_id=target.contract,
        axes={**target.const, **first},
        dtypes=dict(spec["dtypes"]),
        attrs=dict(spec["attrs"]),
        layout_variant_name=_LAYOUT,
    )
    kernel = {
        "language": language,
        "targets": [_GPU_TARGETS[gpu]],
        "author": "InferaSim kernel tasks",
        "entry_point": "kernel.py::run",
        "sources": [],
    }
    scalars = dict(spec.get("scalars") or {})
    workloads = [
        {"axes": {target.var_axis: w.value}, **({"scalars": scalars} if scalars else {})}
        for w in target.workloads
    ]
    schema = contract.narrow(point, workloads=workloads, kernel=kernel).model_copy(
        update={"name": target.name}
    )
    return schema.schema_text(), str(schema.relative_path())


def write_schema(
    aklr_root: str, target: Target, *, language: str = "triton", gpu: str = "mi355x"
) -> str:
    """Write ``target`` as a kernel-less schema in an AKLR checkout; its path."""
    text, rel = schema_text(aklr_root, target, language=language, gpu=gpu)
    path = os.path.join(aklr_root, "aklr", "ops", target.op_dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    return path


def write_starting_kernel(target: Target, folder: str) -> str:
    """The built-in starting kernel of ``target``'s contract as ``folder/kernel.py``; its path."""
    source = _STARTING_KERNELS.get(target.contract)
    if source is None:
        raise ValueError(
            f"{target.name}: no built-in starting kernel for {target.contract}; pass one"
        )
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "kernel.py")
    with open(path, "w") as fh:
        fh.write(source)
    return path


# ── KernelForge campaigns ───────────────────────────────────────────────────


def campaign_script(
    target: Target,
    *,
    aklr_root: str,
    schema_path: str,
    run_dir: str,
    hours: float,
    model: str,
    language: str = "triton",
    gpu: int = 0,
    starting_kernel: str = "",
    anchor_start: bool = False,
    context: str = "",
    roofline: bool = True,
    ceiling_report: str = "",
    power_brief: str = "",
) -> str:
    """The shell commands of one target's campaign, from AKLR's checkout: prepare the task, then KernelForge's loop.

    AKLR starts a GEMM schema from torch; any other needs ``starting_kernel``. ``anchor_start`` scores against
    the starting kernel, for a schema AKLR's baseline cannot run. ``context`` (see ``brief``) is appended to
    the task's program.md and committed before the loop starts. ``roofline`` has KernelForge estimate each
    case's achievable latency and judge the campaign's attainment against it. ``ceiling_report`` hands it the
    model's ceiling instead, so no analyst runs; ``power_brief`` sets the bench objective and power regimes, and
    anchors the scores on the loop's own first bench, which measures in the objective's units.
    """
    q = shlex.quote
    if _spec(target.kind, target.dtype).get("starting_kernel") and not starting_kernel:
        raise ValueError(
            f"{target.name}: AKLR needs a starting kernel for a {target.contract} schema"
        )
    prepare = f"--schema-file {q(schema_path)} --run-dir {q(run_dir)} --kernel-backend {language}"
    if starting_kernel:
        prepare += f" --starting-kernel {q(starting_kernel)}"
    if anchor_start:
        prepare += " --anchor start"
    loop = [
        f"{q(run_dir)}/forge_loop.sh",
        "--max-hours",
        str(hours),
        "--model",
        model,
        "--gpu",
        str(gpu),
        "--lanes",
        "1",
        "--no-experience-kb",
        "--no-kb-warmstart",
        "--no-pr-kb",
    ]
    if ceiling_report:
        loop += ["--ceiling-report", q(ceiling_report)]
    elif roofline:
        loop += ["--roofline-ceiling", "on"]
    if power_brief:
        # AKLR's baseline.json holds burst times; the last --baseline-json on the line wins.
        loop += ["--power-brief", q(power_brief), "--baseline-json", "''"]
    ws = f"{q(run_dir)}/workspace"
    prep = [
        f"if [ ! -f {q(run_dir)}/baseline.json ]; then",
        f"  python harness/scripts/forge_task prepare {prepare}",
    ]
    if context:
        prep += [
            f"  cat >> {ws}/program.md <<'AKLR_BRIEF'",
            context.rstrip("\n"),
            "AKLR_BRIEF",
            f"  git -C {ws} commit -qam 'forge_task: where the time goes'",
        ]
    prep.append("fi")
    return "\n".join(
        [
            "#!/bin/bash",
            f"# {target.name}: {', '.join(target.ops)}, {target.share_pct:.2f}% of the replay's GPU time",
            "set -e",
            f"cd {q(aklr_root)}",
            *prep,
            " ".join(loop),
            "",
        ]
    )


# ── results as speedups ─────────────────────────────────────────────────────


def _case_value(case_id: str, axis: str) -> int | None:
    for part in str(case_id).split(","):
        name, _, value = part.partition("=")
        if name.strip() == axis and value.strip().lstrip("-").isdigit():
            return int(value)
    return None


def _entries(target: Target, times: dict[int, tuple[float, float]], source: str) -> list[dict]:
    """One entry per op and workload: the kernel's measured time over the baseline's."""
    out = []
    for value, (base_ms, ms) in sorted(times.items()):
        if (
            not (base_ms and ms and math.isfinite(base_ms) and math.isfinite(ms))
            or base_ms <= 0
            or ms <= 0
        ):
            continue
        work = next((w for w in target.workloads if w.value == value), None)
        for op in sorted(set(work.ops if work else target.ops)):
            out.append(
                {
                    "op": op,
                    "kind": target.kind,
                    "dims": dict(target.const_dims),
                    "ranges": {target.var_dim: [value, value]},
                    "baseline_us": round(base_ms * 1000.0, 4),
                    "tuned_us": round(ms * 1000.0, 4),
                    "source": source,
                }
            )
    return out


def campaign_times(run_dir: str, axis: str) -> dict[int, tuple[float, float]]:
    """Per workload, AKLR's baseline and the kept kernel's time, from a forge_task run directory.

    KernelForge records both in its run state; a kernel no better than the
    baseline on a workload is reported as it measured (a speedup below 1
    there), since a dispatcher that serves the schema serves it everywhere.
    """
    state_path = os.path.join(run_dir, "workspace", "forge_experiments", "run_state.json")
    base: dict = {}
    best: dict = {}
    if os.path.exists(state_path):
        with open(state_path) as fh:
            state = json.load(fh)
        base = state.get("baseline_case_times") or {}
        best = state.get("best_case_times") or {}
    baseline_json = os.path.join(run_dir, "baseline.json")
    if os.path.exists(baseline_json):
        with open(baseline_json) as fh:
            base = (json.load(fh).get("case_times") or {}) or base
    out = {}
    for case_id, ms in best.items():
        value = _case_value(case_id, axis)
        if value is not None and case_id in base:
            out[value] = (float(base[case_id]), float(ms))
    return out


def bench_times(path: str, axis: str) -> dict[int, tuple[float, float]]:
    """Per workload, the baseline's and a kernel's time from a bench file.

    ``{"cases": {"m=64": {"baseline_ms": .., "kernel_ms": .., "library_ms": ..}}}``:
    a kernel timed again after its campaign. With ``library_ms`` (the library
    the stack would call instead, e.g. hipBLASLt through torch) the baseline is
    the faster of the two, so a kernel is credited only for beating both.
    """
    with open(path) as fh:
        doc = json.load(fh)
    out = {}
    for case_id, rec in (doc.get("cases") or {}).items():
        value = _case_value(case_id, axis)
        if value is None:
            continue
        base = [float(x) for x in (rec.get("baseline_ms"), rec.get("library_ms")) if x]
        if base and rec.get("kernel_ms"):
            out[value] = (min(base), float(rec["kernel_ms"]))
    return out


def committed_times(schema_path: str, axis: str) -> dict[int, tuple[float, float]]:
    """Per workload, AKLR's recorded speedup over its baseline, as (speedup, 1.0)."""
    with open(schema_path) as fh:
        doc = json.load(fh)
    out = {}
    for w in doc.get("workloads", []):
        value = (w.get("axes") or {}).get(axis)
        if value is not None and w.get("speedup") and w.get("accuracy") != "failed":
            out[int(value)] = (float(w["speedup"]), 1.0)
    return out


def speedups(results: list[tuple[Target, dict[int, tuple[float, float]], str]]) -> dict:
    entries = []
    for target, times, source in results:
        entries += _entries(target, times, source)
    doc = {"schema": ksp.SCHEMA, "version": 1, "entries": entries}
    ksp.Speedups.parse(doc)
    return doc


# ── CLI ─────────────────────────────────────────────────────────────────────


def _write(path: str, doc: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")


def _cmd_targets(args) -> dict:
    with open(args.kernel_tasks) as fh:
        doc = json.load(fh)
    gpu = gpu_target(doc.get("deployment"), args.gpu_target)
    found = targets(
        doc,
        ops=args.op or None,
        max_var=args.max_m,
        min_share_pct=args.min_share,
        max_workloads=args.max_workloads,
        gpu=gpu,
    )
    skipped = {c: why for (c, g), why in _UNSUPPORTED.items() if g == gpu}
    out = targets_document(found, args.kernel_tasks, doc.get("deployment"), gpu, skipped)
    _write(args.out, out)
    return {
        "gpu_target": gpu,
        **({"skipped_contracts": skipped} if skipped else {}),
        "targets": [
            {
                "name": t.name,
                "ops": t.ops,
                "share_pct": round(t.share_pct, 3),
                "workloads": len(t.workloads),
            }
            for t in found
        ],
    }


def _cmd_schemas(args) -> dict:
    written = {}
    gpu = gpu_target(None, args.gpu_target or _load_doc(args.targets).get("gpu_target"))
    for target in load_targets(args.targets):
        if args.name and target.name not in args.name:
            continue
        existing = [
            p for p in committed(args.aklr, target) if f"{os.sep}{args.language}{os.sep}" in p
        ]
        written[target.name] = (
            existing[0]
            if existing and not args.force
            else write_schema(args.aklr, target, language=args.language, gpu=gpu)
        )
    return {"gpu_target": gpu, "schemas": written}


def _cmd_campaign(args) -> dict:
    target = next((t for t in load_targets(args.targets) if t.name == args.name), None)
    if target is None:
        raise ValueError(f"no target {args.name} in {args.targets}")
    starting = os.path.abspath(args.starting_kernel) if args.starting_kernel else ""
    if not starting and _spec(target.kind, target.dtype).get("starting_kernel"):
        starting = write_starting_kernel(
            target, os.path.splitext(os.path.abspath(args.out))[0] + "_start"
        )
    run_dir = os.path.abspath(args.run_dir)
    guide = {}
    if args.ceiling == "model" or args.power_aware:
        deployment = load_deployment(args.targets)
        docs = guidance(
            target,
            deployment,
            gpu=_load_doc(args.targets).get("gpu_target", "mi355x"),
            objective=args.objective if args.power_aware else "burst",
            cap_w=args.cap_w,
            fixed_us=args.fixed_us,
        )
        guide = write_guidance(run_dir, docs, power=args.power_aware)
        if args.ceiling != "model":
            guide.pop("ceiling_report")
    text = campaign_script(
        target,
        aklr_root=os.path.abspath(args.aklr),
        schema_path=os.path.abspath(args.schema),
        run_dir=run_dir,
        hours=args.hours,
        model=args.model,
        language=args.language,
        gpu=args.gpu,
        starting_kernel=starting,
        anchor_start=args.anchor_start,
        context="" if args.no_brief else brief(target, load_deployment(args.targets)),
        roofline=args.ceiling == "analyst" and not args.no_roofline,
        **guide,
    )
    with open(args.out, "w") as fh:
        fh.write(text)
    os.chmod(args.out, 0o755)
    return {"campaign": args.out, **guide}


def _cmd_speedups(args) -> dict:
    by_name = {t.name: t for t in load_targets(args.targets)}
    results = []
    for kind, raw in (
        [("run", r) for r in args.run]
        + [("bench", r) for r in args.bench]
        + [("schema", r) for r in args.committed]
    ):
        name, _, path = raw.partition("=")
        target = by_name.get(name)
        if target is None:
            raise ValueError(f"no target {name} in {args.targets}")
        if kind == "run":
            times = campaign_times(path, target.var_axis)
        elif kind == "bench":
            times = bench_times(path, target.var_axis)
        else:
            times = committed_times(path, target.var_axis)
        results.append((target, times, f"aklr:{target.name}:{kind}"))
    doc = speedups(results)
    _write(args.out, doc)
    return {"kernel_speedups": args.out, "entries": len(doc["entries"])}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="inferasim aklr", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("targets", help="the kernel tasks AKLR can express, as AKLR targets")
    t.add_argument("--kernel-tasks", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--op", action="append", default=[], help="only these ops (repeatable)")
    t.add_argument(
        "--max-m",
        type=int,
        default=None,
        help="only cases whose m (a norm's tokens) is at most this",
    )
    t.add_argument(
        "--min-share",
        type=float,
        default=0.0,
        help="only targets with this share of GPU time, in %%",
    )
    t.add_argument("--max-workloads", type=int, default=8)
    gpu_help = f"AKLR GPU target ({', '.join(_GPU_TARGETS)}); default: the deployment's GPU"
    t.add_argument("--gpu-target", default=None, help=gpu_help)
    s = sub.add_parser(
        "schemas", help="write the targets as kernel-less AKLR schemas (needs AKLR and torch)"
    )
    s.add_argument("--targets", required=True)
    s.add_argument("--aklr", required=True, help="an AKLR checkout")
    s.add_argument("--name", action="append", default=[])
    s.add_argument("--language", default="triton", choices=("triton", "flydsl", "hip"))
    s.add_argument(
        "--force", action="store_true", help="write even when AKLR already holds the schema"
    )
    s.add_argument("--gpu-target", default=None, help=gpu_help.replace("deployment's", "targets'"))
    c = sub.add_parser("campaign", help="a KernelForge campaign script for one target")
    c.add_argument("--targets", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--aklr", required=True)
    c.add_argument("--schema", required=True)
    c.add_argument("--run-dir", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--hours", type=float, default=4.0)
    c.add_argument("--model", default="claude-opus-5-5")
    c.add_argument("--language", default="triton", choices=("triton", "flydsl", "hip"))
    c.add_argument("--gpu", type=int, default=0)
    c.add_argument(
        "--starting-kernel", default="", help="kernel.py, or a directory of them (non-GEMM schemas)"
    )
    c.add_argument("--anchor-start", action="store_true", help="score against the starting kernel")
    c.add_argument(
        "--no-brief",
        action="store_true",
        help="leave program.md as AKLR writes it (no share, bytes or bandwidth floor)",
    )
    c.add_argument(
        "--no-roofline",
        action="store_true",
        help="skip KernelForge's per-case roofline ceiling (a profiler pass and an analyst session)",
    )
    c.add_argument(
        "--ceiling",
        choices=("model", "analyst", "off"),
        default="model",
        help="where the campaign's per-case ceiling comes from: this projection's work and power model "
        "(default, no analyst session), KernelForge's analyst, or none",
    )
    c.add_argument(
        "--power-aware",
        action="store_true",
        help="hand KernelForge a power brief: score on the objective the power model picks per target "
        "(sustained time where the cap binds, EDP where it does not) and show each case's power regime",
    )
    c.add_argument(
        "--objective", choices=("auto", "burst", "sustained", "energy", "edp"), default="auto"
    )
    c.add_argument(
        "--cap-w", type=float, default=None, help="board power limit (default: the profile's TBP)"
    )
    c.add_argument(
        "--fixed-us",
        type=float,
        default=0.0,
        help="per-call cost no bandwidth removes (launch, first-load latency), from your own measurement; "
        "added to every case's ceiling (default 0: the pure peak roofline)",
    )
    r = sub.add_parser(
        "speedups", help="kernels' measured speedups as an inferasim.kernel_speedups file"
    )
    r.add_argument("--targets", required=True)
    r.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="NAME=RUN_DIR",
        help="a forge_task run directory",
    )
    r.add_argument(
        "--bench", action="append", default=[], metavar="NAME=JSON", help="a kernel timed again"
    )
    r.add_argument(
        "--committed",
        action="append",
        default=[],
        metavar="NAME=SCHEMA",
        help="an AKLR schema file",
    )
    r.add_argument("--out", required=True)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    commands = {
        "targets": _cmd_targets,
        "schemas": _cmd_schemas,
        "campaign": _cmd_campaign,
        "speedups": _cmd_speedups,
    }
    print(json.dumps(commands[args.command](args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
