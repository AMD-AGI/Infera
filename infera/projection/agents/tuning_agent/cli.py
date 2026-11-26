"""Command-line entry point.

Usage:
    python -m infera.projection.agents.tuning_agent \
        --workload examples/megatron/configs/MI355X/mixtral_8x22B_v0.1-BF16-pretrain.yaml \
        --target-cluster examples/agents/tuning_agent/target_cluster.yaml \
        [--out-dir tuning_runs/mi355x-2nodes] \
        [--dry-run] [--seed-only] [--no-agent]

Sub-modes:
    --mode dry           synthesise metrics; never call the projector CLI (good
                         for testing the agent loop on hosts without a
                         torch / origami install).
    --mode memory-real   call ``projection memory`` for real (no GPU
                         needed) and synthesise tps from a memory + axes
                         heuristic. Use when ``projection performance``
                         can't run (no Origami / no GPU).
    --mode full          call ``projection memory`` and ``projection
                         performance`` (simulate or benchmark). Default.
                         Requires Origami for simulate; a GPU for benchmark.
    --dry-run            shorthand for --mode dry.
    --seed-only          evaluate only the systematic seed plan, then exit
                         (no LLM stage).
    --no-agent           alias for --seed-only.
    --resume             reuse an existing trials.jsonl in --out-dir.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from ..projection_agent.cli import add_op_bringup_args, agent_from_args
from .config import load_config
from .evaluator import Evaluator
from .history import History
from .legality import derive_legality
from .plan import build_seed_plan
from .plotting import plot_history
from .scratchpad import Scratchpad
from .workload import _find_config_root, resolve_workload


class _NS:
    """Tiny read-only attribute view over a dict (missing keys → None).

    Lets the report block address ``best.config`` / ``best.result`` fields via
    attribute access regardless of whether the best trial came from the seed
    sweep or the LLM agent (both are stored as plain dicts in the history)."""

    def __init__(self, d: dict):
        self._d = d or {}

    def __getattr__(self, name: str):
        return self._d.get(name)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="infera.projection.agents.tuning_agent",
        description=(
            "LLM-driven search for an optimal training configuration "
            "(parallelism plus batching, schedule, memory, MoE-comm, and precision knobs)."
        ),
    )
    p.add_argument("--workload", required=True, type=Path, help="Path to a pretrain YAML.")
    p.add_argument(
        "--target-cluster", required=True, type=Path, help="Path to target_cluster.yaml."
    )
    p.add_argument(
        "--out-dir", type=Path, default=None, help="Output directory for trials, plot, scratchpad."
    )
    p.add_argument(
        "--mode",
        choices=("dry", "memory-real", "full"),
        default="full",
        help="Evaluator mode (default: full). See module docstring.",
    )
    p.add_argument(
        "--profiling-mode",
        choices=("simulate", "benchmark"),
        default="simulate",
        help=(
            "Profiling backend for `projection performance` in --mode full. "
            "`simulate` uses Origami (no GPU); `benchmark` runs real GPUs "
            "via torch.distributed.run on the local node and projects to "
            "target_cluster.num_nodes (requires has_gpu=true)."
        ),
    )
    p.add_argument("--dry-run", action="store_true", help="Shorthand for --mode dry.")
    p.add_argument(
        "--seed-only", action="store_true", help="Evaluate the systematic seed plan only; skip LLM."
    )
    p.add_argument("--no-agent", action="store_true", help="Alias for --seed-only.")
    p.add_argument(
        "--agent-only",
        action="store_true",
        help="Skip seed evaluation; run LLM agent on existing history.",
    )
    p.add_argument(
        "--resume", action="store_true", help="Reuse an existing trials.jsonl in --out-dir."
    )
    p.add_argument(
        "--seed-budget",
        type=int,
        default=12,
        help="Max seed candidates evaluated before the LLM takes over.",
    )
    p.add_argument(
        "--inference",
        action="store_true",
        help=(
            "Tune for inference/serving (TTFT/ITL/throughput/KV) instead of "
            "training. Overrides optimization.mode in the target-cluster YAML."
        ),
    )
    # Bringing up ops writes and runs code: the search only reports them unless asked.
    add_op_bringup_args(p, default="report")
    return p.parse_args(argv)


def _setup_op_bringup(args, agent_cfg, arch, evaluator, scratchpad, eval_mode: str):
    """Hand op bring-up to the projection agent: a preflight pass, then the runtime gap handler."""
    if args.op_bringup == "off":
        return None
    if eval_mode == "dry":
        args.op_coder = "none"
    elif args.op_coder in ("auto", "dspy") and not args.op_coder_cmd:
        try:
            from .agent import configure_dspy

            configure_dspy(agent_cfg)
        except Exception as e:
            print(f"[tuning-agent] no LLM for op bring-up ({e})")

    ob = agent_from_args(
        args, out_dir=agent_cfg.out_dir, gpu_arch=agent_cfg.target_cluster.gpu_arch
    )
    workload = Path(arch.workload_path)
    for r in ob.ensure_ops(workload, arch=arch):
        scratchpad.append(
            f"[op-bringup] {r.op_id}: {r.status} ({r.message})"
            + (f"; model {r.op_name}" if r.op_name else "")
            + (f"; context {r.context_path}" if r.status in ("context_only", "failed") else "")
        )
    evaluator.op_gap_handler = lambda gaps: ob.handle_gaps(gaps, workload, arch=arch)
    evaluator.handled_op_gaps.update(ob.gaps_seen)
    evaluator.op_bringup = ob
    return ob


def best_serving_by_objective(history: History) -> dict[str, dict]:
    """Best legal serving trial and the cap it chose, for perf, perf/W, perf/$ and perf/W/$."""
    from .inference_tuning import EFFICIENCY_OBJECTIVES, score_result

    out: dict[str, dict] = {}
    for objective in EFFICIENCY_OBJECTIVES:
        scored = [
            (score_result(t.result, objective), t) for t in history.trials if t.result.get("legal")
        ]
        scored = [(s, t) for s, t in scored if s is not None]
        if not scored:
            continue
        _, t = max(scored, key=lambda st: st[0])
        c = t.config
        out[objective] = {
            "value": t.result.get(objective),
            "cap_w": (t.result.get("power_cap_choice_w") or {}).get(objective),
            "trial": t.idx,
            "signature": (
                f"TP={c.get('tp')} PP={c.get('pp')} EP={c.get('ep')} batch={c.get('batch_size')} "
                f"w={c.get('weight_dtype')} kv={c.get('kv_cache_dtype')}"
            ),
            "config": c,
            "decode_throughput_tps_per_gpu": t.result.get("decode_throughput_tps_per_gpu"),
            "ttft_ms": t.result.get("ttft_ms"),
            "itl_ms": t.result.get("itl_ms"),
        }
    return out


def _run_inference(args, agent_cfg, arch, config_root) -> int:
    """Inference / serving tuning loop.

    Two stages (mirrors the training path):
      1. Deterministic seed sweep over the serving search space (warm start).
      2. LLM-driven RLM search that continues from the warm-started incumbent
         (skipped by ``--seed-only`` / ``--no-agent`` / when dspy is missing).
    """
    import traceback

    from .inference_tuning import (
        build_inference_seed_plan,
        derive_inference_legality,
        objective_is_minimize,
        resolve_objective,
        score_result,
    )

    objective = resolve_objective(agent_cfg.optimization.objective)
    minimize = objective_is_minimize(objective)
    direction = "minimize" if minimize else "maximize"

    agent_cfg.out_dir.mkdir(parents=True, exist_ok=True)
    history_path = agent_cfg.out_dir / "inference_trials.jsonl"
    scratchpad_path = agent_cfg.out_dir / "inference_scratchpad.txt"
    history = History.load(history_path)
    scratchpad = Scratchpad(scratchpad_path)
    eval_mode = "dry" if args.dry_run else args.mode
    evaluator = Evaluator(agent_cfg, arch, config_root, mode=eval_mode)
    op_bringup = _setup_op_bringup(args, agent_cfg, arch, evaluator, scratchpad, eval_mode)

    leg = derive_inference_legality(arch, agent_cfg.target_cluster)
    print(f"[tuning-agent] MODE: inference  objective={objective} ({direction})")
    print(
        f"[tuning-agent] legal serving axes: TP={leg.tp} PP={leg.pp} EP={leg.ep} "
        f"batch={leg.batch_size} kv_dtype={leg.kv_cache_dtype} "
        f"weight_dtype={leg.weight_dtype}"
    )

    # ── 1. seed sweep (warm start) ───────────────────────────────────────
    if args.agent_only:
        print(
            f"\n[tuning-agent] --agent-only: skipping seeds ({len(history.trials)} trials loaded)"
        )
    else:
        plan = build_inference_seed_plan(
            arch,
            agent_cfg.target_cluster,
            agent_cfg.optimization,
            max_candidates=args.seed_budget,
        )
        print(f"\n[tuning-agent] seed plan: {plan.rationale}")
        for cfg in plan.candidates:
            sig = cfg.signature()
            if history.already_evaluated(cfg.as_dict()):
                print(f"    [seed] skip (already evaluated): {sig}")
                continue
            idx = len(history.trials)
            tag = (
                f"inf_{idx:03d}_tp{cfg.tp}_pp{cfg.pp}_ep{cfg.ep}"
                f"_bs{cfg.batch_size}_{cfg.weight_dtype}_kv{cfg.kv_cache_dtype}"
            )
            r = evaluator.evaluate_inference(cfg, tag)
            history.add(cfg.as_dict(), r, notes="inference[seed]")
            if not r.legal:
                print(f"    [inf #{idx}] REJECT: {r.reason}")
                continue
            print(
                f"    [inf #{idx}] OK ttft={r.ttft_ms}ms itl={r.itl_ms}ms "
                f"dec_tps/gpu={r.decode_throughput_tps_per_gpu} "
                f"mem={r.memory_per_gpu_gb}GB maxconc={r.max_concurrent_sequences} cfg={sig}"
            )

    # ── 2. LLM agent stage ───────────────────────────────────────────────
    if not (args.seed_only or args.no_agent):
        try:
            from .inference_agent import run_inference_agent
        except ImportError as e:
            print(
                f"[tuning-agent] WARNING: cannot import inference agent ({e}); "
                f"skipping LLM stage. Install dspy + python-dotenv to enable.",
                file=sys.stderr,
            )
        else:
            try:
                summary = run_inference_agent(
                    agent_cfg=agent_cfg,
                    arch=arch,
                    history=history,
                    evaluator=evaluator,
                    scratchpad=scratchpad,
                    workspace=agent_cfg.out_dir,
                    objective=objective,
                )
                (agent_cfg.out_dir / "inference_summary.json").write_text(
                    json.dumps(summary, indent=2, default=str)
                )
            except Exception as e:
                print(f"[tuning-agent] inference agent stage failed: {e}", file=sys.stderr)
                traceback.print_exc()

    # ── final report: best legal trial for the objective ─────────────────
    best = None
    best_score = None
    for t in history.trials:
        if not t.result.get("legal"):
            continue
        sc = score_result(t.result, objective)
        if sc is not None and (best_score is None or sc > best_score):
            best_score, best = sc, t

    if best is None:
        print("\n[tuning-agent] no legal serving config found.")
        return 1

    cfg = _NS(best.config)
    r = _NS(best.result)
    print("\n=== BEST SERVING CONFIGURATION ===")
    print(f"  objective: {objective} ({direction})")
    print(f"  TP={cfg.tp} PP={cfg.pp} EP={cfg.ep} CP={cfg.cp}")
    print(f"  batch={cfg.batch_size} input_len={cfg.input_len} output_len={cfg.output_len}")
    print(f"  weight_dtype={cfg.weight_dtype} kv_cache_dtype={cfg.kv_cache_dtype}")
    print(f"  chunked_prefill={cfg.chunked_prefill_size} speculative={cfg.speculative_num_tokens}")
    print(f"  → TTFT               = {r.ttft_ms} ms")
    print(f"  → ITL / TPOT         = {r.itl_ms} ms")
    print(
        f"  → decode throughput  = {r.decode_throughput_tps} tok/s "
        f"({r.decode_throughput_tps_per_gpu} tok/s/gpu)"
    )
    print(f"  → prefill throughput = {r.prefill_throughput_tps} tok/s")
    print(f"  → memory/GPU         = {r.memory_per_gpu_gb} GB (KV {r.kv_cache_gb} GB)")
    print(f"  → max concurrency    = {r.max_concurrent_sequences} sequences")

    by_objective = best_serving_by_objective(history)
    if by_objective:
        print("\n=== BEST PER OBJECTIVE ===")
        for name, rec in by_objective.items():
            print(
                f"  {name:<30s} = {rec['value']:.6g} at cap {rec['cap_w']} W  "
                f"trial #{rec['trial']} {rec['signature']}"
            )

    summary = {
        "mode": "inference",
        "objective": objective,
        "best_config": best.config,
        "best_result": best.result,
        "best_by_objective": by_objective,
        "trials_total": len(history.trials),
        **({"op_bringup": op_bringup.summary()} if op_bringup else {}),
    }
    (agent_cfg.out_dir / "inference_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    print(
        f"\n[tuning-agent] artifacts in {agent_cfg.out_dir}/ "
        f"(inference_trials.jsonl, inference_summary.json, trials/*.yaml)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])

    workload_yaml = args.workload.resolve()
    target_cluster_yaml = args.target_cluster.resolve()

    if not workload_yaml.is_file():
        print(f"ERROR: workload not found: {workload_yaml}", file=sys.stderr)
        return 2
    if not target_cluster_yaml.is_file():
        print(f"ERROR: target cluster YAML not found: {target_cluster_yaml}", file=sys.stderr)
        return 2

    agent_cfg = load_config(target_cluster_yaml, workload_yaml, out_dir=args.out_dir)
    config_root = _find_config_root(workload_yaml)

    # ── resolve workload ────────────────────────────────────────────────
    print(f"[tuning-agent] workload:        {workload_yaml}")
    print(f"[tuning-agent] target cluster:  {target_cluster_yaml}")
    print(f"[tuning-agent] out dir:         {agent_cfg.out_dir}")
    print(f"[tuning-agent] repo root:       {config_root}")
    arch = resolve_workload(workload_yaml, config_root=config_root)
    print(
        f"[tuning-agent] resolved model:  {arch.model_name} "
        f"(layers={arch.num_layers}, hidden={arch.hidden_size}, "
        f"moe={arch.is_moe} experts={arch.num_experts} topk={arch.moe_router_topk})"
    )

    # ── inference / serving tuning branch ───────────────────────────────
    if args.inference:
        agent_cfg.optimization.mode = "inference"
    if agent_cfg.optimization.mode == "inference":
        return _run_inference(args, agent_cfg, arch, config_root)

    legality = derive_legality(arch, agent_cfg.target_cluster)
    print(
        f"[tuning-agent] legal axes: TP={legality.tp} PP={legality.pp} "
        f"EP={legality.ep} CP={legality.cp} MBS={legality.mbs} VPP={legality.vpp}"
    )

    # ── output dirs ─────────────────────────────────────────────────────
    agent_cfg.out_dir.mkdir(parents=True, exist_ok=True)
    history_path = agent_cfg.out_dir / "trials.jsonl"
    scratchpad_path = agent_cfg.out_dir / "scratchpad.txt"
    plot_path = agent_cfg.out_dir / "trials.png"
    summary_path = agent_cfg.out_dir / "summary.json"

    if not args.resume and history_path.exists():
        print(
            f"[tuning-agent] WARN: {history_path} exists; re-using "
            f"(pass --resume to suppress this warning)."
        )

    history = History.load(history_path)
    scratchpad = Scratchpad(scratchpad_path)
    eval_mode = "dry" if args.dry_run else args.mode
    evaluator = Evaluator(agent_cfg, arch, config_root, mode=eval_mode)
    print(f"[tuning-agent] evaluator mode:  {eval_mode}")
    print(f"[tuning-agent] profiling mode:  {args.profiling_mode}")
    if args.profiling_mode == "benchmark" and not agent_cfg.benchmark_host.has_gpu:
        print(
            "[tuning-agent] WARN: --profiling-mode benchmark but "
            "available_for_benchmark.has_gpu=false; benchmark trials will be "
            "marked illegal. Edit the target-cluster YAML to enable.",
            file=sys.stderr,
        )

    # ── seed evaluation ─────────────────────────────────────────────────
    if args.agent_only:
        print(
            f"\n[tuning-agent] --agent-only: skipping seeds ({len(history.trials)} trials loaded)"
        )
    seed = build_seed_plan(arch, agent_cfg, max_candidates=args.seed_budget)
    if not args.agent_only:
        print(f"\n[tuning-agent] seed plan: {seed.rationale}")
    for cfg in [] if args.agent_only else seed.candidates:
        sig = cfg.signature()
        if history.already_evaluated(cfg.as_dict()):
            print(f"    [seed] skip (already evaluated): {sig}")
            continue
        idx = len(history.trials)
        tag = f"seed_{idx:03d}_tp{cfg.tp}_pp{cfg.pp}_ep{cfg.ep}_cp{cfg.cp}_mbs{cfg.mbs}"
        if eval_mode == "full" and args.profiling_mode == "benchmark":
            # Benchmark mode: skip the strict simulate-mode memory pre-filter
            # and let `evaluate_benchmark` apply its advisory check (which
            # accounts for the analytic memory model NOT honouring
            # selective recompute — see evaluator.py for details). The actual
            # GPU run is the ground truth: real OOM => FAIL, real success
            # => trustworthy tps even if the analytic model said no.
            r = evaluator.evaluate_benchmark(cfg, tag)
            note = "seed[benchmark]"
        else:
            r = evaluator.evaluate_memory_only(cfg, tag)
            if not r.legal:
                history.add(cfg.as_dict(), r, notes="seed[mem-only]")
                print(f"    [seed #{idx}] REJECT: {r.reason}")
                continue
            r = evaluator.evaluate_simulate(cfg, tag)
            note = "seed[simulate]"
        history.add(cfg.as_dict(), r, notes=note)
        tps = r.tokens_per_s_per_gpu
        tflops = getattr(r, "tflops_per_s_per_gpu", None)
        mem = r.memory_per_gpu_gb
        ok = "OK" if r.legal else "FAIL"
        warn = (" WARN: " + r.memory_warning) if getattr(r, "memory_warning", None) else ""
        tflops_str = f" tflops={tflops}" if tflops is not None else ""
        print(f"    [seed #{idx}] {ok} tps={tps}{tflops_str} mem={mem} cfg={sig}{warn}")

    # ── LLM agent stage ─────────────────────────────────────────────────
    if not (args.seed_only or args.no_agent):
        try:
            from .agent import run_agent
        except ImportError as e:
            print(
                f"[tuning-agent] WARNING: cannot import agent ({e}); skipping LLM stage. "
                f"Install dspy + python-dotenv to enable.",
                file=sys.stderr,
            )
        else:
            try:
                summary = run_agent(
                    agent_cfg=agent_cfg,
                    arch=arch,
                    history=history,
                    evaluator=evaluator,
                    scratchpad=scratchpad,
                    workspace=agent_cfg.out_dir,
                )
                summary_path.write_text(json.dumps(summary, indent=2, default=str))
            except Exception as e:
                print(f"[tuning-agent] agent stage failed: {e}", file=sys.stderr)
                traceback.print_exc()

    # ── final report ────────────────────────────────────────────────────
    plot = plot_history(history, plot_path, agent_cfg.optimization.objective)
    if plot:
        print(f"\n[tuning-agent] wrote plot: {plot}")

    best = history.best(agent_cfg.optimization.objective)
    if best is None:
        print("\n[tuning-agent] no legal trial found.")
        return 1

    print("\n=== BEST CONFIGURATION ===")
    print(f"  trial #{best.idx}  source={best.source}")
    cfg = best.config
    print(f"  TP={cfg.get('tp')} PP={cfg.get('pp')} EP={cfg.get('ep')} CP={cfg.get('cp')}")
    print(
        f"  MBS={cfg.get('mbs')} GBS={cfg.get('gbs')} VPP={cfg.get('vpp')} schedule={cfg.get('pp_schedule')}"
    )
    print(f"  recompute={cfg.get('recompute_granularity')}/{cfg.get('recompute_num_layers')}")
    print(f"  → tokens/s/GPU = {best.result.get('tokens_per_s_per_gpu')}")
    if best.result.get("tflops_per_s_per_gpu") is not None:
        print(f"  → TFLOPs/s/GPU = {best.result.get('tflops_per_s_per_gpu')}")
    if best.result.get("mfu") is not None:
        print(f"  → MFU          = {best.result.get('mfu')}")
    print(f"  → memory/GPU   = {best.result.get('memory_per_gpu_gb')} GB")

    print("\n=== EXPORTS for inferasim ===")
    print(f"  export INFERASIM_TP={cfg.get('tp')}")
    print(f"  export INFERASIM_PP={cfg.get('pp')}")
    print(f"  export INFERASIM_EP={cfg.get('ep')}")
    if cfg.get("cp"):
        print(f"  export INFERASIM_CP={cfg.get('cp')}   # not all configs honour this")
    print(f"  # then pass --micro-batch-size {cfg.get('mbs')} --global-batch-size {cfg.get('gbs')}")

    if not summary_path.exists():
        summary_path.write_text(
            json.dumps(
                {
                    "best": best.as_dict(),
                    "trials_total": len(history.trials),
                },
                indent=2,
                default=str,
            )
        )

    print(f"\n[tuning-agent] artifacts in {agent_cfg.out_dir}/")
    print("  trials.jsonl  trials.png  scratchpad.txt  summary.json  trials/*.yaml")
    return 0
