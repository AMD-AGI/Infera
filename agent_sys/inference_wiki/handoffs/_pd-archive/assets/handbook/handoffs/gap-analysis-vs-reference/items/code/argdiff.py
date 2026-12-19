#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""argdiff: diff the SGLang server_args line of two server logs (e.g. yours vs the reference kit's).

Usage: python3 -I argdiff.py <log A> <log B> [labelA labelB]
Prints every key whose value differs (or exists on one side only).
"""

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
