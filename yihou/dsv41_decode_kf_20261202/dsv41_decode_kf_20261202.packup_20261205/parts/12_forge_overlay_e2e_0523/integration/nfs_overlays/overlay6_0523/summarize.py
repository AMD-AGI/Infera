"""summarize.py <kfov dir>: per-process overlay state of a run (stdlib only; forge2 12-05). Reads kfov_<pid>.json
(activation / exit reports) and kfov_state_<pid>.json (periodic dumps). Prints, per pid: activated, ops, entries + HEADs,
compat additions, isolation, and the hit counters; then the hit totals over all processes. Read-only."""
import glob, json, os, sys
d = sys.argv[1]
rep = {}
for f in sorted(glob.glob(os.path.join(d, "kfov_*.json"))):
    try:
        j = json.load(open(f))
    except Exception as e:
        print(f"{os.path.basename(f)}: unreadable ({e})"); continue
    pid = j.get("pid"); kind = "state" if os.path.basename(f).startswith("kfov_state_") else "report"
    rep.setdefault(pid, {})[kind] = j
tot = {}
print(f"{'pid':>7} {'argv0':30} activated ops / entries (head) / compat / isolation / hits")
for pid, r in sorted(rep.items(), key=lambda x: str(x[0])):
    s, a = r.get("state", {}), r.get("report", {})
    argv0 = os.path.basename((s.get("argv") or ["?"])[0])[:30]
    act = bool(s.get("done")) or bool(a)
    hits = a.get("hits") or s.get("hits") or {}
    for k, v in hits.items():
        tot[k] = tot.get(k, 0) + v
    ent = a.get("entries") or {}
    heads = {k: (v.get("commit", "") or "")[:7] for k, v in ent.items()} if isinstance(ent, dict) else ent
    iso = (a.get("isolation") or {}).get("ok") if isinstance(a.get("isolation"), dict) else a.get("isolation")
    print(f"{pid!s:>7} {argv0:30} {act!s:5} {s.get('ops') or a.get('ops')} / {heads} / {a.get('compat')} / {iso} / "
          f"{dict(sorted(hits.items()))}")
print("hit totals:", dict(sorted(tot.items())))
print("activated processes:", sum(1 for r in rep.values() if r.get("report") or (r.get("state") or {}).get("done")),
      "of", len(rep))
