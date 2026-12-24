#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# argdiff - diff the effective SGLang server_args of two server logs (our run vs a reference kit).
# Purpose : list every key whose value differs, defaults included, from the server_args=ServerArgs(...) or
#           server_args={...} line each SGLang server prints at start (handoff:analysis-toolkit,
#           handoff:gap-analysis-vs-reference).
# Inputs  : argv[1], argv[2] = server logs A and B (same leg); optional argv[3], argv[4] = labels.
# Outputs : stdout: key counts, then one line per differing key (values truncated to 70 chars).
# Origin  : pack-up llrepro-c96-bottleneck (2026-10-26), scripts/argdiff (written 10-24 to compare against the
#           teammate's kit); logic unchanged.
"""usage: python3 -I argdiff.py <log A> <log B> [labelA labelB]"""

import re
import sys


def args(path):
    with open(path, errors="replace") as f:
        for line in f:
            i = line.find("server_args=ServerArgs(")
            j = line.find("server_args={")
            if i >= 0 or j >= 0:
                body = line[(i if i >= 0 else j) :]
                # key=value (ServerArgs repr) or 'key': value (dict repr)
                kv = re.findall(
                    r"'?(\w+)'?\s*[=:]\s*('(?:[^'\\]|\\.)*'|\[[^\]]*\]|\{[^{}]*\}|[^,)}]+)", body
                )
                return {k: v.strip() for k, v in kv}
    return {}


a, b = args(sys.argv[1]), args(sys.argv[2])
la, lb = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
print(f"# {la}: {len(a)} keys, {lb}: {len(b)} keys")
for k in sorted(set(a) | set(b)):
    if a.get(k) != b.get(k):
        print(f"{k:45} {la}={str(a.get(k))[:70]:72} {lb}={str(b.get(k))[:70]}")
