#!/usr/bin/env python3
"""trace_summary.py <server.log> [PR contract ids, comma list] [PR schema names, comma list]: AKLR_TRACE lines of one
engine log, counted. Served kernels are split per schema (kernel_ref = <language>:<schema name>:<hash12>) and tagged PR
(a schema this PR adds) or main (any other schema, i.e. already on AKLR main).
[aklr op] lines (one per distinct call per process): per contract, distinct (pid, scenario, point) served vs fallback,
fallback reasons, kernels served. [aklr plugin] lines: per hooked target, served vs fallback and reasons.
Counts are DISTINCT points/calls (the trace logs each once per process; CUDA graph replays log nothing), not call counts."""

import re
import sys
from collections import Counter, defaultdict

OP = re.compile(r"\[aklr op\] pid=(\d+) contract=(\S+) scenario=(\S+) point=(.*?) result=(\w+) kernel=(\S+) reason=(\S+)")
PL = re.compile(r"\[aklr plugin\] pid=(\d+) framework=(\S+) target=(\S+) route=(\S+) result=(\w+) reason=(\S+)")


def main(path, want, new):
    per_schema = Counter()
    ops, plugin, pids, hooks = defaultdict(Counter), defaultdict(Counter), set(), set()
    reasons, kernels = defaultdict(Counter), defaultdict(Counter)
    for line in open(path, errors="replace"):
        if "aklr hooks" in line:
            hooks.add(line.strip()[-160:])
        m = OP.search(line)
        if m:
            pid, c, scen, point, res, kern, why = m.groups()
            pids.add(pid)
            ops[c][res] += 1
            if res == "served":
                name = kern.split(":")[1] if kern.count(":") >= 2 else kern
                kernels[c][name] += 1
                per_schema[(c, name, kern.split(":")[0])] += 1
            else:
                reasons[c][why] += 1
            continue
        m = PL.search(line)
        if m:
            pid, fw, target, route, res, why = m.groups()
            plugin[target.rsplit(".", 1)[-1]][f"{res}:{why}" if res != "served" else "served"] += 1
    print(f"## {path}\nprocesses with [aklr op] lines: {len(pids)}")
    for h in sorted(hooks)[:4]:
        print(f"  hook line: ...{h}")
    print("\n| contract | served points | fallback points | fallback reasons | kernels served |\n|---|---|---|---|---|")
    for c in sorted(set(ops) | set(want)):
        print(f"| {c}{' (PR)' if c in want else ''} | {ops[c]['served']} | {ops[c]['fallback']} | "
              f"{', '.join(f'{k} {v}' for k, v in reasons[c].most_common(4)) or '-'} | "
              f"{', '.join(f'{k} {v}' for k, v in kernels[c].most_common(3)) or '-'} |")
    print("\n| served schema | contract | language | origin | served points |\n|---|---|---|---|---|")
    for (c, name, lang), n in sorted(per_schema.items(), key=lambda x: (x[0][0], -x[1])):
        print(f"| {name} | {c} | {lang} | {'PR' if name in new else 'main'} | {n} |")
    mains = sorted({name for (c, name, _), n in per_schema.items() if name not in new})
    print(f"\nmain (non-PR) schemas served: {len(mains)}{' -> run arm main' if mains and new else ''}")
    print("\n| plugin target | results |\n|---|---|")
    for t in sorted(plugin):
        print(f"| {t} | {', '.join(f'{k} {v}' for k, v in plugin[t].most_common(5))} |")
    missing = [c for c in want if ops[c]["served"] == 0]
    print(f"\nPR contracts with NO served point: {', '.join(missing) or 'none'}")


if __name__ == "__main__":
    arg = lambda i: [x for x in (sys.argv[i] if len(sys.argv) > i else "").split(",") if x and x != "none"]
    main(sys.argv[1], arg(2), set(arg(3)))
