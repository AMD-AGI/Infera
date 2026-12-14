"""Check the archived evidence or compare two live dma-buf allocation paths."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

PROBE = Path(__file__).with_name("kfd_pin_repro.py")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def read_pipe_row(path, label):
    row, = [line for line in path.read_text().splitlines() if line.startswith(f"| {label} |")]
    return [cell.strip() for cell in row.strip("|").split("|")]


def verify(results):
    summary = json.loads((results / "summary.json").read_text())
    score = read_pipe_row(results / "c208-score.txt", "C208")
    observed = summary["observed_score"]
    require(int(score[1].replace(",", "")) == observed["reported_total_tok_s_per_gpu"],
            "Archived C208 score disagrees with summary.")
    require([int(n.replace(",", "")) for n in score[4].split("/")] ==
            [observed["completed"], observed["dropped"]], "Archived request counts disagree with summary.")
    gate = (results / "c208-gate.txt").read_text()
    for line in ("6/6 checks passed", "correct=195/200", "bad_start=0", "garbled=0",
                 "needle: n=32 correct=32", "gsm8k: n=32 correct=31", "mean 3.62"):
        require(line in gate, f"Missing archived gate evidence: {line}")
    rails = (results / "c208-ionic.txt").read_text()
    for field in ("tx_rdma_ucast_bytes", "rx_rdma_ucast_bytes"):
        line, = [value for value in rails.splitlines() if value.strip().startswith(field + ":")]
        active = {int(index) for index, gigabytes in re.findall(r"(\d+)=(\d+)G", line) if int(gigabytes) > 0}
        require(active == set(range(8)), f"Expected traffic on all 8 rails in {field}.")
    expected = [
        ("kfd-vram.md", "g0-kfd-dmabuf-40", "207.25", "exit 0"),
        ("kfd-vram.md", "g2-kfd-dmabuf-150", "0.0", "exit 139"),
        ("gem-vram.md", "g4-gem-dmabuf-40", "247.0", "exit 0"),
        ("gem-vram.md", "g5-gem-dmabuf-150", "137.0", "exit 0"),
    ]
    for name, label, headroom, outcome in expected:
        row = read_pipe_row(results / name, label)
        require((row[4], row[-1]) == (headroom, outcome), f"Unexpected headroom or process outcome for {label}.")
    print("PASS: archived 40/150 GiB headroom, C208 gate and score row, and eight-rail traffic.")


def run_case(gpu, nic, gib, allocator):
    args = [sys.executable, str(PROBE), "--gpu", str(gpu), "--nics", nic, "--gib", str(gib),
            "--alloc", allocator, "--reg", "dmabuf", "--headroom", "0"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=90)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    require(result.returncode == 0, f"{allocator} probe exited {result.returncode}:\n{result.stdout}")
    events = {row["step"]: row for row in map(json.loads, result.stdout.splitlines())}
    after = events["after"]["stream"]
    require(after.count("memset ok") == 4 and "hipMalloc 2 MiB ok" in after, f"{allocator} HIP liveness failed: {after}")
    if allocator == "gem":
        require(events["gem_rw"]["ok"], "GEM GPU copy check failed.")
    def free(event):
        return float(events[event]["rep_free_gib"])

    charge = free("before") - free("registered")
    registration_drop = free("allocated") - free("registered")
    print(f"{allocator}: total charge {charge:.2f} GiB, additional charge on full registration "
          f"{registration_drop:.2f} GiB, HIP liveness passed.")
    return charge, registration_drop


def probe(gpu, nic, gib):
    require(gpu >= 0 and 1 <= gib <= 8, "Use one idle GPU and an integer probe size from 1 to 8 GiB.")
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", nic), "Pass one local RDMA device name.")
    kfd_charge, kfd_registration = run_case(gpu, nic, gib, "kfd")
    gem_charge, gem_registration = run_case(gpu, nic, gib, "gem")

    def near(number, expected):
        return abs(number - expected) <= 0.5

    require(near(gem_charge, gib) and near(gem_registration, 0), "Unexpected GEM accounting on this node.")
    if near(kfd_charge, 2 * gib) and near(kfd_registration, gib):
        print("PASS: reproduced KFD double charge and verified GEM single charge.")
    elif near(kfd_charge, gib) and near(kfd_registration, 0):
        print("PASS: GEM single charge verified. This KFD registration did not reproduce the double charge.")
    else:
        raise SystemExit("INCONCLUSIVE: KFD counter movement differs from both expected patterns.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    offline = subparsers.add_parser("verify")
    offline.add_argument("results", type=Path)
    live = subparsers.add_parser("probe")
    live.add_argument("gpu", type=int)
    live.add_argument("nic")
    live.add_argument("gib", nargs="?", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.results)
    else:
        probe(args.gpu, args.nic, args.gib)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, subprocess.TimeoutExpired) as error:
        raise SystemExit(f"Could not complete the check: {error}") from error
