#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Gate a round's headline against its raw data, not against the console summary.

    python3 gate_round.py <workspace>/rounds/<round>

Checks the client's `benchmark.jsonl` and the server's `server-final.log` and refuses to bless a
round unless every assertion holds. Written after a DPA C=64 headline (r21) had been quoted from the
console summary alone.

Two traps this encodes, both paid for on r21:

* `errors` in `benchmark.jsonl` is a **list of per-request error strings**, not a count. The
  no-error condition is "every entry is empty", not "== 0".
* `max_concurrent_requests` (printed as "Peak concurrent requests") is **not** instantaneous
  concurrency and can legitimately exceed `--max-concurrency`. `serving.py:1192-1200` buckets by
  second and counts every request whose [start, end] interval *touches* that second, so a request
  finishing and its replacement starting in the same second are both counted. The instantaneous
  figure is `concurrency` (total request-time / duration). The authoritative check is server-side:
  the per-DP-rank `#running-req` peaks must sum to the global limit.
"""

import collections
import json
import pathlib
import re
import sys


def main(round_dir: pathlib.Path) -> int:
    failures = []

    def chk(name, cond, detail):
        print(("PASS  " if cond else "FAIL  ") + f"{name} :: {detail}")
        if not cond:
            failures.append(name)

    plain, packed = round_dir / "benchmark.jsonl", round_dir / "benchmark.jsonl.gz"
    if plain.exists():
        raw = plain.read_text()
    elif packed.exists():
        # Long-OSL rounds produce tens of MB of per-token detail; packed deliverables gzip them.
        import gzip

        raw = gzip.decompress(packed.read_bytes()).decode()
    else:
        raise SystemExit(f"no benchmark.jsonl or benchmark.jsonl.gz in {round_dir}")
    o = json.loads(raw.strip())
    ilens, olens = o["input_lens"], o["output_lens"]
    n = len(ilens)

    chk("completed == requests issued", o["completed"] == n, f"completed={o['completed']} n={n}")
    errs = [e for e in o["errors"] if e]
    chk("no request reported an error", not errs, f"non-empty error strings={len(errs)}")
    chk(
        "every request has the requested ISL",
        len(set(ilens)) == 1,
        f"distinct input_lens={sorted(set(ilens))}",
    )
    chk(
        "every request has the requested OSL",
        len(set(olens)) == 1,
        f"distinct output_lens={sorted(set(olens))}",
    )
    chk(
        "mean concurrency within the limit",
        o["concurrency"] <= o["max_concurrency"] + 1e-6,
        f"concurrency={o['concurrency']:.2f} limit={o['max_concurrency']}",
    )
    chk(
        "accept length in EAGLE range (1, num_draft_tokens]",
        1 < o["accept_length"] <= 6,
        f"accept_length={o['accept_length']:.4f}",
    )
    recomputed = sum(olens) / o["duration"]
    chk(
        "reported output tok/s matches the raw data",
        abs(recomputed - o["output_throughput"]) / o["output_throughput"] < 1e-3,
        f"recomputed={recomputed:.2f} reported={o['output_throughput']:.2f}",
    )

    log = round_dir / "server-final.log"
    if log.exists():
        pat = re.compile(
            r"\[.*? (DP\d+) TP\d+ EP\d+\] Decode batch, #running-req: (\d+).*?"
            r"#retracted-req: (\d+).*?cuda graph: (\w+)"
        )
        per = collections.defaultdict(list)
        retracted = 0
        graph = collections.Counter()
        for dp, running, rr, g in pat.findall(log.read_text(errors="replace")):
            per[dp].append(int(running))
            retracted += int(rr)
            graph[g] += 1
        if per:
            peaks = sum(max(v) for v in per.values())
            chk(
                "per-rank running-req peaks sum to the global limit",
                peaks == o["max_concurrency"],
                f"sum_of_peaks={peaks} limit={o['max_concurrency']}",
            )
            chk("no retractions", retracted == 0, f"retracted total={retracted}")
            chk(
                "every decode batch ran on a CUDA graph",
                set(graph) == {"True"},
                f"cuda graph flags={dict(graph)}",
            )
        else:
            print("NOTE  server log present but no 'Decode batch' lines matched")
    else:
        print("NOTE  no server-final.log; server-side checks skipped")

    print(
        f"\nheadline from raw data: {o['completed']}/{n} requests, {sum(olens)} output tokens in "
        f"{o['duration']:.2f} s -> {recomputed:.2f} tok/s, accept {o['accept_length']:.2f}, "
        f"median TPOT {o['median_tpot_ms']:.2f} ms"
    )
    print("\nVERDICT:", "ALL GATES PASS" if not failures else f"FAILED: {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(pathlib.Path(sys.argv[1])))
