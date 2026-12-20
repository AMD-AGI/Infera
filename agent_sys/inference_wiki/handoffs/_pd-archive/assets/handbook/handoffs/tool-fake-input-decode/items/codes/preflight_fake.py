#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Concurrent fake-decode health/capacity preflight (NOT a throughput benchmark).

Run against an UNFORCED (no SIMULATE env) fake decode server before the formal sim run:
    python3 -B preflight_fake.py --out ${WORK}/rounds/r01 --isl 289652 --conc 16 --osl 32 --port 31816

Sends `conc` concurrent raw /generate requests with input_ids=[1000]*isl, the fake bootstrap sentinel and
ignore_eos, polls /metrics every 0.25 s, and fails unless every request returns exactly isl prompt tokens and
osl completion tokens. Also records num_retractions (client concurrency != server batch when KV is short).
Desensitized copy of the GLM-5.2 02-experiment preflight; the sentinel is imported, not hard-coded.
Added here (not in the original, which always sent bootstrap_room=0 on a non-DPA server): --port and
--room-per-request, for DP-attention servers where a constant room collapses all requests onto one rank.
"""

import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

try:  # the sentinel host the fake receiver recognises; it is never connected to
    from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
except ImportError as e:  # run inside the server container (PYTHONPATH=/sglang/python)
    raise SystemExit(f"cannot import FAKE_BOOTSTRAP_HOST: {e}") from e

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--isl", type=int, default=289652)
p.add_argument("--conc", type=int, default=16)
p.add_argument("--osl", type=int, default=32)
p.add_argument("--port", type=int, default=31816)
p.add_argument(
    "--room-per-request", action="store_true", help="distinct bootstrap_room (needed under DPA)"
)
a = p.parse_args()
OUT = Path(a.out) / f"preflight-c{a.conc}-i{a.isl}-o{a.osl}"
OUT.mkdir(parents=True, exist_ok=True)
BASE = f"http://127.0.0.1:{a.port}"
stop = threading.Event()


def monitor():
    keys = ["running_req", "queue", "retract", "token_usage", "accept"]
    with (OUT / "metrics.jsonl").open("w") as f:
        while not stop.is_set():
            try:
                with urllib.request.urlopen(f"{BASE}/metrics", timeout=5) as r:
                    lines = [
                        x
                        for x in r.read().decode().splitlines()
                        if not x.startswith("#") and any(k in x for k in keys)
                    ]
                f.write(json.dumps({"time": time.time(), "metrics": lines}) + "\n")
            except Exception as e:  # noqa: BLE001
                f.write(json.dumps({"time": time.time(), "error": str(e)}) + "\n")
            f.flush()
            stop.wait(0.25)


def run(i):
    body = {
        "input_ids": [1000] * a.isl,
        "bootstrap_host": FAKE_BOOTSTRAP_HOST,
        "bootstrap_room": i if a.room_per_request else 0,
        "sampling_params": {"temperature": 0, "max_new_tokens": a.osl, "ignore_eos": True},
    }
    req = urllib.request.Request(
        f"{BASE}/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return {"index": i, "elapsed": time.time() - t, "response": json.load(r)}
    except Exception as e:  # noqa: BLE001
        return {"index": i, "elapsed": time.time() - t, "error": str(e)}


th = threading.Thread(target=monitor)
th.start()
try:
    with ThreadPoolExecutor(max_workers=a.conc) as pool:
        res = list(pool.map(run, range(a.conc)))
finally:
    stop.set()
    th.join()
(OUT / "responses.json").write_text(json.dumps(res, indent=2) + "\n")
mi = [r.get("response", {}).get("meta_info", {}) for r in res]
summary = {
    "time": datetime.now(timezone.utc).isoformat(),
    "requests": len(res),
    "errors": sum("error" in r for r in res),
    "prompt_lengths": [m.get("prompt_tokens") for m in mi],
    "output_lengths": [m.get("completion_tokens") for m in mi],
    "retractions": [m.get("num_retractions") for m in mi],
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
bad = (
    summary["errors"]
    or any(n != a.isl for n in summary["prompt_lengths"])
    or any(n != a.osl for n in summary["output_lengths"])
)
raise SystemExit(1 if bad else 0)
