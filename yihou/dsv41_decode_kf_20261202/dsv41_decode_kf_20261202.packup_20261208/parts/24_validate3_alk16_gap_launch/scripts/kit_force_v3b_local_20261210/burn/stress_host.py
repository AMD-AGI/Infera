#!/usr/bin/env python3
"""Dispatch and observe timed GPU stress experiments on AMD GPU hosts."""

import argparse
import base64
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

LABEL = "yihou.gpu-stress"
LEGACY_LABEL = "yihou-gpuburn"
IMAGE = "yihou-torch-rocm:7.14"
LEGACY_IMAGE = "yihou-gpuburn:rocm7.14"
MI300X_IMAGE = "rocm/atom:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0_atom0.1.4_20260612"
MI300X_IMAGE_ID = "sha256:e29878993a20a441ece4cb6b2a7f60fb370cdb559fdb275893885274f0ae4823"
LOCAL_SCRATCH = Path("/data/yihou_inference_study/gpu-stress-runtime")
ORIGINAL_LOADS = ("gemm_bf16", "gemm_fp64", "hbm_stream", "attention", "gather_scatter")
# Qualified with 180-second runs on the MI300X ATOM image identified above.
MI300X_QUALIFIED_LOADS = ORIGINAL_LOADS + (
    "gemm_fp32",
    "gemm_fp8",
    "gemm_int8",
    "bmm_bf16",
    "fft_c64",
    "sort_fp32",
    "conv2d_bf16",
    "layer_norm_bf16",
    "softmax_bf16",
    "digamma_fp32",
)
FORWARDED = (
    "GPU_STRESS_DIR",
    "GPU_STRESS_LOAD",
    "GPU_STRESS_IMAGE",
    "GPU_STRESS_DURATION",
    "GPU_STRESS_SCRATCH_DIR",
    "BURN_LOAD",
    "BURN_N",
    "BURN_BURST_MS",
    "BURN_POLL_S",
    "GPUBURN_IMAGE",
)


def call(*command, capture=True, timeout=30, **options):
    return subprocess.run(
        command, check=True, text=True, capture_output=capture, timeout=timeout, **options
    ).stdout


def encode(payload):
    return base64.b64encode(payload.encode()).decode()


def dispatch(target, argv, workload, dockerfile):
    source = f"WORKLOAD = {workload!r}\nDOCKERFILE = {dockerfile!r}\n" + Path(__file__).read_text()
    env = ["env", *(f"{key}={os.environ[key]}" for key in FORWARDED if key in os.environ)]
    if target.startswith("ssh:"):
        host = target.removeprefix("ssh:")
        if not host or host.startswith("-") or any(c.isspace() for c in host):
            raise ValueError("expected ssh:<host>")
        command = [*env, "python3", "-B", "-", "local", *argv]
        return subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "--", host, shlex.join(command)], input=source, text=True
        ).returncode
    if target.startswith("crusoe:"):
        job = target.removeprefix("crusoe:")
        if not re.fullmatch(r"[1-9][0-9]*", job):
            raise ValueError("expected crusoe:<jobid>")
        launcher = os.environ.get(
            "SPUR_REMOTE", "~/.claude/skills/machine-pool/scripts/spur_remote.sh"
        )
        bootstrap = f"import base64; exec(compile(base64.b64decode({encode(source)!r}), '<gpu-stress>', 'exec'))"
        command = ["spur", "exec", job, *env, "python3", "-B", "-c", bootstrap, "local", *argv]
        return subprocess.run([str(Path(launcher).expanduser()), shlex.join(command)]).returncode
    raise ValueError("target must be local, ssh:<host>, or crusoe:<jobid>")


def artifact_dir():
    base = Path(os.environ.get("GPU_STRESS_DIR", "~/.local/state/yihou-gpu-stress")).expanduser()
    root = (base / socket.gethostname()).resolve()
    if "yihou" not in str(root):
        raise ValueError("GPU_STRESS_DIR must resolve to a path that contains yihou")
    ancestor = next(path for path in (root, *root.parents) if path.exists())
    filesystem, mount = call("findmnt", "-n", "-T", str(ancestor), "-o", "FSTYPE,TARGET").split(
        maxsplit=1
    )
    if filesystem in {"tmpfs", "overlay", "rootfs"} or mount.strip() == "/":
        raise ValueError(
            f"GPU_STRESS_DIR requires an NFS or data mount, found {mount.strip()} ({filesystem})"
        )
    if shutil.disk_usage(ancestor).free < 64 * 2**20:
        raise ValueError(f"insufficient space for telemetry under {ancestor}")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def scratch_dir(run_id):
    override = os.environ.get("GPU_STRESS_SCRATCH_DIR")
    if override:
        parent = Path(override).expanduser().resolve()
    elif LOCAL_SCRATCH.is_dir():
        parent = LOCAL_SCRATCH.resolve()
    else:
        return None
    if not parent.is_dir() or "yihou" not in str(parent):
        raise ValueError(
            "GPU_STRESS_SCRATCH_DIR must be an existing data directory with yihou in its path"
        )
    filesystem = call("findmnt", "-n", "-T", str(parent), "-o", "FSTYPE").strip()
    if filesystem in {"tmpfs", "overlay", "rootfs"} or shutil.disk_usage(parent).free < 2**30:
        raise ValueError(
            f"GPU stress scratch requires a disk mount with at least 1 GiB free: {parent}"
        )
    scratch = parent / run_id
    scratch.mkdir()
    return scratch


def gpu_snapshot():
    output = call(
        "rocm-smi",
        "--showbus",
        "--showuse",
        "--showpower",
        "--showmeminfo",
        "vram",
        "--csv",
        timeout=12,
    )
    gpus = {}
    for row in csv.DictReader(output.splitlines()):
        card = re.fullmatch(r"card(\d+)", row.get("device", ""))
        if card is None:
            continue
        bus = (row.get("PCI Bus") or "").lower()
        if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bus):
            raise ValueError("rocm-smi did not report a valid PCI bus for " + row["device"])
        try:
            busy = int(row["GPU use (%)"])
            used = int(row["VRAM Total Used Memory (B)"])
            total = int(row["VRAM Total Memory (B)"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"incomplete GPU telemetry for {row['device']}") from error
        if not 0 <= busy <= 100 or total <= 0 or not 0 <= used <= total:
            raise ValueError(f"invalid GPU telemetry for {row['device']}")
        power = next(
            (value for key, value in row.items() if key and key.endswith("Power (W)")), None
        )
        gpus[int(card[1])] = dict(
            bus=bus, busy_pct=busy, vram_used_bytes=used, vram_total_bytes=total, power_w=power
        )
    if not gpus:
        raise ValueError("rocm-smi did not provide per-GPU telemetry")
    return gpus


def parse_gpus(selection):
    if selection == "all":
        return None
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", selection):
        raise ValueError("use GPU indices such as 0,3,7 or all")
    return list(dict.fromkeys(map(int, selection.split(","))))


def running():
    output = call(
        "docker",
        "ps",
        "--format",
        '{{.ID}}|{{.Names}}|{{.Label "yihou.gpu-index"}}|{{.Label "'
        + LABEL
        + '"}}|{{.Label "'
        + LEGACY_LABEL
        + '"}}',
    )
    for line in output.splitlines():
        ident, name, index, current, legacy = line.split("|")
        if current == "1" and index.isdigit():
            yield int(index), ident, name
        elif legacy == "1" and (match := re.fullmatch(r"yihou-gpuburn-g(\d+)", name)):
            yield int(match[1]), ident, name


def select_image(explicit, prefer_mi300x):
    output = call("docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}")
    installed = output.splitlines()
    if explicit:
        call("docker", "image", "inspect", explicit)
        return explicit
    candidates = (
        (MI300X_IMAGE, IMAGE, *installed, LEGACY_IMAGE)
        if prefer_mi300x
        else (IMAGE, *installed, LEGACY_IMAGE)
    )
    for image in candidates:
        if image not in installed:
            continue
        if (
            image in (IMAGE, LEGACY_IMAGE)
            or re.match(
                r"^(rocm/(atom|sgl-dev|vllm|pytorch|primus)|lmsysorg/sglang|vllm/vllm-openai-rocm)",
                image,
            )
            and "<none>" not in image
        ):
            return image
    raise ValueError("no local ROCm PyTorch image found; specify an image or use build")


def records(path):
    items = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith('{"event": "gpu_stress.'):
            try:
                items.append(json.loads(line))
            except ValueError:
                continue  # A concurrent write can leave the final line incomplete.
    return items


def verify_free(index, snapshot):
    device = Path("/sys/bus/pci/devices") / snapshot["bus"]
    busy = max(snapshot["busy_pct"], int((device / "gpu_busy_percent").read_text()))
    used = max(snapshot["vram_used_bytes"], int((device / "mem_info_vram_used").read_text()))
    if busy > 1 or used > snapshot["vram_total_bytes"] * 0.01:
        raise RuntimeError(f"GPU {index} already has activity or allocated VRAM")
    bus = snapshot["bus"]
    paths = list((device / "drm").glob("renderD*"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one DRM render node for GPU {index} at {bus}")
    return Path("/dev/dri") / paths[0].name


def start_one(index, snapshot, args, load, image, image_id, root, workload):
    with (root / f"gpu-{index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for active_index, _, name in running():
            if active_index == index:
                if args.load and f"-{args.load}-" not in name:
                    raise RuntimeError(f"GPU {index} already has a different experiment: {name}")
                print(f"GPU {index} already has an experiment running: {name}", flush=True)
                return None
        render = verify_free(index, snapshot)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        run_id = f"{stamp}-{uuid.uuid4().hex[:8]}-{load}-g{index}"
        name = f"yihou-gpu-stress-{run_id}"
        path = root / f"{run_id}.jsonl"
        device_groups = {node.stat().st_gid for node in (Path("/dev/kfd"), render)}
        identity = [item for group in sorted(device_groups) for item in ("--group-add", str(group))]
        purpose = (
            args.purpose
            or f"Measure sustained GPU utilization, power, temperature and throughput for {load}"
        )
        scratch = scratch_dir(run_id)
        scratch_options = []
        if scratch:
            scratch_options = [
                "--mount",
                f"type=bind,src={scratch},dst=/run/yihou-gpu-stress",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-e",
                "HOME=/run/yihou-gpu-stress",
                "-e",
                "TMPDIR=/run/yihou-gpu-stress",
                "-e",
                "XDG_CACHE_HOME=/run/yihou-gpu-stress",
            ]
        command = [
            "docker",
            "run",
            "--pull",
            "never",
            "--name",
            name,
            "--log-driver",
            "none",
            "--network",
            "none",
            "--read-only",
            "--cpus",
            "1",
            "--memory",
            "4g",
            *scratch_options,
            "--stop-timeout",
            "30",
            "--device",
            "/dev/kfd",
            "--device",
            str(render),
            *identity,
            "--label",
            f"{LABEL}=1",
            "--label",
            f"yihou.gpu-index={index}",
            "--label",
            f"yihou.gpu-pci={snapshot['bus']}",
            "--label",
            f"yihou.gpu-load={load}",
            "--label",
            f"yihou.experiment-purpose={purpose}",
            "--label",
            f"yihou.experiment-duration-s={args.duration}",
            "--label",
            f"yihou.experiment-report={path}",
            "--label",
            f"yihou.experiment-source-sha256={hashlib.sha256(workload.encode()).hexdigest()}",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "MIOPEN_DISABLE_CACHE=1",
            "--entrypoint",
            "python3",
            image_id,
            "-u",
            "-c",
            workload,
            "--load",
            load,
            "--gpu-index",
            str(index),
            "--bus",
            snapshot["bus"],
            "--run-id",
            run_id,
            "--purpose",
            purpose,
            "--duration",
            str(args.duration),
            "--image",
            image,
            "--image-id",
            image_id,
            "--seed",
            str(args.seed),
            "--interval",
            str(args.interval),
            "--matrix-size",
            str(args.matrix_size),
            "--burst-ms",
            str(args.burst_ms),
            "--poll-s",
            str(args.poll_s),
        ]
        with path.open("xb") as log:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        # Wait for Docker to claim the card before releasing the host-side lock.
        for _ in range(50):
            if process.poll() is not None or any(item[2] == name for item in running()):
                break
            time.sleep(0.1)
        return name, path, process


def wait_for_ready(name, path, process, deadline):
    while time.monotonic() < deadline:
        entries = records(path)
        if any(entry["event"] == "gpu_stress.failed" for entry in entries):
            break
        ready = next((entry for entry in entries if entry["event"] == "gpu_stress.ready"), None)
        if ready and (
            process.poll() is None or any(e["event"] == "gpu_stress.summary" for e in entries)
        ):
            print(json.dumps({**ready, "container": name, "report": str(path)}), flush=True)
            return
        if process.poll() is not None:
            break
        time.sleep(0.25)
    if process.poll() is None and any(item[2] == name for item in running()):
        call("docker", "stop", name, timeout=45)
    raise RuntimeError(f"{name} did not reach readiness; see {path}")


def qualified_names(gpu, image_id):
    if gpu["product"] == "0x74a1" and image_id == MI300X_IMAGE_ID:
        return MI300X_QUALIFIED_LOADS
    return ORIGINAL_LOADS


def helper_environment():
    namespace = {"__name__": "gpu_stress_workload"}
    exec(compile(WORKLOAD, "gpu_stress_experiment.py", "exec"), namespace)
    return namespace["LOADS"]


def parse_args(argv, loads):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    actions = parser.add_subparsers(dest="action", required=True)
    start = actions.add_parser("start")
    start.add_argument("gpus")
    start.add_argument(
        "image", nargs="?", default=os.getenv("GPU_STRESS_IMAGE") or os.getenv("GPUBURN_IMAGE")
    )
    start.add_argument(
        "--load", choices=loads, default=os.getenv("GPU_STRESS_LOAD") or os.getenv("BURN_LOAD")
    )
    start.add_argument("--duration", type=float, default=os.getenv("GPU_STRESS_DURATION", "86400"))
    start.add_argument("--sample-interval", dest="interval", type=float, default=2)
    start.add_argument("--purpose")
    start.add_argument("--seed", type=int, default=0)
    start.add_argument("--matrix-size", type=int, default=os.getenv("BURN_N", "20480"))
    start.add_argument("--burst-ms", type=float, default=os.getenv("BURN_BURST_MS", "200"))
    start.add_argument("--poll-s", type=float, default=os.getenv("BURN_POLL_S", "0.025"))
    actions.add_parser("stop").add_argument("gpus")
    actions.add_parser("report").add_argument("gpus", nargs="?", default="all")
    actions.add_parser("status")
    actions.add_parser("build")
    actions.add_parser("loads")
    return parser.parse_args(argv)


def handle_start(args, loads):
    if args.load is not None and args.load not in loads:
        raise ValueError(f"unknown GPU stress load: {args.load}")
    if not (
        1 <= args.interval < args.duration < math.inf
        and args.matrix_size > 0
        and 1 <= args.burst_ms <= 1000
        and 0.001 <= args.poll_s <= 0.2
    ):
        raise ValueError(
            "require 1 <= sample interval < duration, a positive matrix size, "
            "burst 1–1000 ms, and poll 0.001–0.2 s"
        )
    if args.purpose is not None and not args.purpose.strip():
        raise ValueError("experiment purpose must contain text")
    gpus = gpu_snapshot()
    selection = parse_gpus(args.gpus)
    indices = sorted(gpus) if selection is None else selection
    unknown = set(indices) - gpus.keys()
    if unknown:
        raise ValueError(f"unknown GPU indices: {sorted(unknown)}")
    for index in indices:
        gpu = gpus[index]
        gpu["product"] = (Path("/sys/bus/pci/devices") / gpu["bus"] / "device").read_text().strip()
    image = select_image(args.image, all(gpus[index]["product"] == "0x74a1" for index in indices))
    image_id = call("docker", "image", "inspect", "--format", "{{.Id}}", image).strip()
    root = artifact_dir()
    active = {item[0] for item in running()}
    for index in indices:
        if index not in active:
            verify_free(index, gpus[index])
    pending = []
    errors = []
    for index in indices:
        gpu = gpus[index]
        load = args.load or random.SystemRandom().choice(qualified_names(gpu, image_id))
        try:
            experiment = start_one(index, gpu, args, load, image, image_id, root, WORKLOAD)
            if experiment:
                pending.append(experiment)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            errors.append(str(error))
    deadline = time.monotonic() + 120
    for name, path, process in pending:
        try:
            wait_for_ready(name, path, process, deadline)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            errors.append(str(error))
    if errors:
        raise RuntimeError("\n".join(errors))


def main(argv):
    loads = helper_environment()
    args = parse_args(argv, loads)
    if args.target != "local":
        return dispatch(args.target, argv[1:], WORKLOAD, DOCKERFILE)
    if args.action == "loads":
        for name, purpose in loads.items():
            print(f"{name}\t{purpose}")
    elif args.action == "build":
        call("docker", "build", "-t", IMAGE, "-", input=DOCKERFILE, capture=False, timeout=1800)
    elif args.action == "start":
        handle_start(args, loads)
    elif args.action == "status":
        print(f"host={socket.gethostname()}", flush=True)
        for index, ident, name in running():
            print(f"GPU {index} experiment={name} container={ident}", flush=True)
        for index, gpu in gpu_snapshot().items():
            print(json.dumps({"gpu_index": index, **gpu}))
    elif args.action == "stop":
        indices = parse_gpus(args.gpus)
        failures = []
        selected = [item for item in running() if indices is None or item[0] in indices]
        if not selected:
            print("No running hardware stress experiments on the requested GPUs")
        for index, ident, name in selected:
            try:
                call("docker", "stop", ident, timeout=45)
                if name.startswith("yihou-gpu-stress-"):
                    code = call(
                        "docker", "inspect", "--format", "{{.State.ExitCode}}", ident
                    ).strip()
                    if code != "0":
                        failures.append(f"{name} stopped with exit code {code}; check its report")
                        continue
                print(f"GPU {index} stopped experiment={name}")
            except subprocess.SubprocessError as error:
                failures.append(f"{name}: {getattr(error, 'stderr', None) or error}")
        if failures:
            raise RuntimeError("\n".join(failures))
    elif args.action == "report":
        indices = parse_gpus(args.gpus)
        root = artifact_dir()
        latest = {}
        for path in sorted(root.glob("*.jsonl")):
            if (match := re.search(r"-g(\d+)\.jsonl$", path.name)) and (
                indices is None or int(match[1]) in indices
            ):
                latest[int(match[1])] = path
        if not latest or (indices is not None and set(indices) - latest.keys()):
            raise RuntimeError("no experiment report for one or more requested GPUs")
        failed = False
        active = {name.removeprefix("yihou-gpu-stress-") for _, _, name in running()}
        for path in latest.values():
            entries = records(path)
            for entry in entries:
                print(json.dumps(entry))
            if any(entry["event"] == "gpu_stress.failed" for entry in entries):
                failed = True
            elif path.stem not in active and not any(
                entry["event"] == "gpu_stress.summary" for entry in entries
            ):
                print(f"Incomplete experiment report: {path}", file=sys.stderr)
                failed = True
        return int(failed)
    return 0


if __name__ == "__main__":
    if "WORKLOAD" not in globals():
        location = Path(__file__).resolve().parent
        WORKLOAD = (location / "gpuburn.py").read_text()
        DOCKERFILE = (location / "Dockerfile").read_text()
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"GPU stress error: {getattr(error, 'stderr', None) or error}", file=sys.stderr)
        sys.exit(1)
