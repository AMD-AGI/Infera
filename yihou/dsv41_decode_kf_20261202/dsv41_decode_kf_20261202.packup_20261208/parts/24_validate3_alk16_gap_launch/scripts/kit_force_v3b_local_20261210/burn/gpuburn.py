#!/usr/bin/env python3
"""Run a timed, instrumented synthetic AMD GPU hardware stress experiment."""

import argparse
import json
import math
import os
import resource
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

LOADS = {
    "gemm_bf16": "BF16 matrix-core stress",
    "gemm_fp64": "FP64 matrix pipeline stress",
    "hbm_stream": "Large working-set streaming reduction",
    "attention": "BF16 scaled dot-product attention",
    "gather_scatter": "Random gathers and atomic scatter-adds",
    "gemm_fp32": "FP32 matrix pipeline stress",
    "gemm_fp8": "FP8 scaled matrix multiplication",
    "gemm_int8": "INT8 matrix multiplication with INT32 accumulation",
    "bmm_bf16": "Batched BF16 matrix multiplication",
    "fft_c64": "Batched complex64 FFT",
    "sort_fp32": "Large FP32 sort with indices",
    "conv2d_bf16": "BF16 two-dimensional convolution",
    "layer_norm_bf16": "Wide-row BF16 layer normalization",
    "softmax_bf16": "Wide-row BF16 softmax",
    "digamma_fp32": "Large FP32 digamma special-function evaluation",
}
DEVICE = "cuda:0"


def matmul(torch, size, dtype):
    left = torch.randn(size, size, device=DEVICE, dtype=dtype)
    right = torch.randn_like(left)
    out = torch.empty_like(left)
    return lambda: torch.mm(left, right, out=out)


def make_load(torch, name, matrix_size):
    if name == "gemm_bf16":
        return matmul(torch, matrix_size, torch.bfloat16)
    if name == "gemm_fp64":
        return matmul(torch, 8192, torch.float64)
    if name == "gemm_fp32":
        return matmul(torch, 12288, torch.float32)
    if name == "gemm_fp8":
        dtype = (
            torch.float8_e4m3fnuz
            if torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942")
            else torch.float8_e4m3fn
        )
        size = 20480
        left = torch.randn(size, size, device=DEVICE).to(dtype)
        right = torch.randn(size, size, device=DEVICE).to(dtype).t()
        scale = torch.ones((), device=DEVICE)
        return lambda: torch._scaled_mm(
            left, right, scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16
        )
    if name == "gemm_int8":
        shape = (16384, 16384)
        left = torch.randint(-64, 64, shape, device=DEVICE, dtype=torch.int8)
        right = torch.randint_like(left, -64, 64)
        return lambda: torch._int_mm(left, right)
    if name == "hbm_stream":
        src = torch.randn(8192, 8192, device=DEVICE, dtype=torch.complex128).expand(31, -1, -1)
        out = torch.empty(31, 8192, device=DEVICE, dtype=torch.complex128)
        return lambda: torch.sum(src, dim=-1, out=out)
    if name == "attention":
        q = torch.randn(16, 32, 8192, 128, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        return lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v)
    if name == "gather_scatter":
        count = 1 << 29
        src = torch.rand(1 << 28, device=DEVICE)
        indices = torch.randint(src.numel(), (count,), device=DEVICE, dtype=torch.int32)
        bins = torch.randint(1 << 20, (count,), device=DEVICE, dtype=torch.int32)
        values = torch.empty(count, device=DEVICE)
        totals = torch.zeros(1 << 20, device=DEVICE)

        def gather_scatter():
            torch.index_select(src, 0, indices, out=values)
            totals.index_add_(0, bins, values)

        return gather_scatter
    if name == "bmm_bf16":
        left = torch.randn(16384, 256, 256, device=DEVICE, dtype=torch.bfloat16)
        right = torch.randn_like(left)
        out = torch.empty_like(left)
        return lambda: torch.bmm(left, right, out=out)
    if name == "fft_c64":
        src = torch.randn(256, 1 << 20, device=DEVICE, dtype=torch.complex64)
        out = torch.empty_like(src)
        return lambda: torch.fft.fft(src, out=out)
    if name == "sort_fp32":
        src = torch.rand(1 << 28, device=DEVICE)
        values = torch.empty_like(src)
        indices = torch.empty_like(src, dtype=torch.int64)
        return lambda: torch.sort(src, out=(values, indices))
    if name == "conv2d_bf16":
        src = torch.randn(128, 256, 112, 112, device=DEVICE, dtype=torch.bfloat16)
        weights = torch.randn(256, 256, 3, 3, device=DEVICE, dtype=torch.bfloat16)
        return lambda: torch.nn.functional.conv2d(src, weights, padding=1)
    if name == "digamma_fp32":
        src = torch.rand(1 << 30, device=DEVICE).add_(0.1)
        out = torch.empty_like(src)
        return lambda: torch.digamma(src, out=out)

    src = torch.randn(1 << 19, 8192, device=DEVICE, dtype=torch.bfloat16)
    if name == "layer_norm_bf16":
        return lambda: torch.nn.functional.layer_norm(src, (8192,))
    return lambda: torch.softmax(src, dim=-1)


def emit(event, **fields):
    print(
        json.dumps({"event": event, "utc": datetime.now(timezone.utc).isoformat(), **fields}),
        flush=True,
    )


def sensor_value(path, divisor=1):
    try:
        return int(path.read_text()) / divisor
    except (OSError, ValueError):
        return None


class Sensors:
    def __init__(self, bus):
        self.device = Path("/sys/bus/pci/devices") / bus
        hwmon = sorted(self.device.glob("hwmon/hwmon*"))
        self.power = next(
            (
                p
                for hw in hwmon
                for name in ("power1_average", "power1_input")
                if (p := hw / name).exists()
            ),
            None,
        )
        self.temperature = next(
            (
                p
                for hw in hwmon
                for name in ("temp2_input", "temp1_input")
                if (p := hw / name).exists()
            ),
            None,
        )

    def sample(self):
        busy = sensor_value(self.device / "gpu_busy_percent")
        if busy is None or not 0 <= busy <= 100:
            raise RuntimeError("GPU busy telemetry unavailable for " + self.device.name)
        return {
            "busy_pct": busy,
            "power_w": sensor_value(self.power, 1_000_000) if self.power else None,
            "temperature_c": sensor_value(self.temperature, 1000) if self.temperature else None,
            "temperature_sensor": self.temperature.name if self.temperature else None,
            "vram_used_mib": sensor_value(self.device / "mem_info_vram_used", 2**20),
            "process_peak_rss_mib": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
            ),
        }


def run(args):
    os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")
    os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one visible AMD ROCm GPU")
    sensors = Sensors(args.bus)
    initial = sensors.sample()
    experiment = dict(
        run_id=args.run_id,
        gpu_index=args.gpu_index,
        pci_bus=args.bus,
        gpu=torch.cuda.get_device_name(),
        arch=torch.cuda.get_device_properties(0).gcnArchName,
        load=args.load,
        workload=LOADS[args.load],
        purpose=args.purpose,
        duration_s=args.duration,
        sample_interval_s=args.interval,
        image=args.image,
        image_id=args.image_id,
        seed=args.seed,
        torch_version=str(torch.__version__),
        rocm_version=torch.version.hip,
    )
    emit("gpu_stress.initializing", **experiment, baseline=initial)
    requested_stop = False

    def stop(_signum, _frame):
        nonlocal requested_stop
        requested_stop = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    torch.manual_seed(args.seed)
    with torch.inference_mode():
        op = make_load(torch, args.load, args.matrix_size)
        op()
        torch.cuda.synchronize()
        calibration_start = time.perf_counter()
        for _ in range(3):
            op()
        torch.cuda.synchronize()
        op_ms = (time.perf_counter() - calibration_start) / 3 * 1000
        per_burst = max(1, min(512, round(args.burst_ms / op_ms)))
        events = [torch.cuda.Event(), torch.cuda.Event()]

        def enqueue(index):
            for _ in range(per_burst):
                op()
            events[index].record()

        enqueue(0)
        enqueue(1)
        start = previous = time.monotonic()
        previous_cpu = time.process_time()
        deadline = start + args.duration
        next_sample = start + args.interval
        done = previous_done = 0
        index = 0
        ready = False
        samples = []
        while True:
            while not events[index].query():
                time.sleep(args.poll_s)
            done += per_burst
            now = time.monotonic()
            if requested_stop or now >= deadline:
                break
            enqueue(index)
            index = 1 - index
            if not ready:
                emit(
                    "gpu_stress.ready", **experiment, op_ms=round(op_ms, 3), ops_per_burst=per_burst
                )
                ready = True
            if now >= next_sample:
                cpu = time.process_time()
                sample = sensors.sample()
                sample.update(
                    elapsed_s=round(now - start, 3),
                    total_ops=done,
                    ops_per_s=round((done - previous_done) / (now - previous), 3),
                    process_cpu_pct=round((cpu - previous_cpu) / (now - previous) * 100, 2),
                )
                samples.append(sample)
                emit(
                    "gpu_stress.sample",
                    run_id=args.run_id,
                    gpu_index=args.gpu_index,
                    load=args.load,
                    **sample,
                )
                previous, previous_cpu, previous_done = now, cpu, done
                next_sample += (math.floor((now - next_sample) / args.interval) + 1) * args.interval

        torch.cuda.synchronize()
        done += per_burst  # The other queued burst completed during the drain.
        elapsed = time.monotonic() - start
        busy_values = [sample["busy_pct"] for sample in samples]
        above_80 = sum(value > 80 for value in busy_values)
        metrics = {}
        for field in (
            "busy_pct",
            "power_w",
            "temperature_c",
            "vram_used_mib",
            "process_cpu_pct",
            "process_peak_rss_mib",
        ):
            values = [sample[field] for sample in samples if sample[field] is not None]
            if values:
                metrics[field] = dict(
                    min=round(min(values), 3),
                    max=round(max(values), 3),
                    mean=round(fmean(values), 3),
                )
        emit(
            "gpu_stress.summary",
            **experiment,
            reason="stopped" if requested_stop else "duration_elapsed",
            elapsed_s=round(elapsed, 3),
            completed_ops=done,
            mean_ops_per_s=round(done / elapsed, 3),
            samples=len(busy_values),
            busy_mean_pct=round(sum(busy_values) / len(busy_values), 2) if busy_values else None,
            busy_min_pct=min(busy_values, default=None),
            samples_above_80_pct=above_80,
            busy_threshold_pct=80,
            complete_window=bool(samples) and not requested_stop,
            metrics=metrics,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", required=True, choices=LOADS)
    parser.add_argument("--image", default="unspecified")
    parser.add_argument("--image-id", default="unspecified")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-index", required=True, type=int)
    parser.add_argument("--bus", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--purpose", required=True)
    parser.add_argument("--duration", required=True, type=float)
    parser.add_argument("--interval", required=True, type=float)
    parser.add_argument("--matrix-size", type=int, default=20480)
    parser.add_argument("--burst-ms", type=float, default=200)
    parser.add_argument("--poll-s", type=float, default=0.025)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        emit(
            "gpu_stress.failed",
            run_id=args.run_id,
            gpu_index=args.gpu_index,
            load=args.load,
            error=repr(error),
        )
        raise


if __name__ == "__main__":
    main()
