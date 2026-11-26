"""Rank tool-2 operator_shapes rows by ms/step and print the arg/weight shapes (step D, 2026-11-25)."""
import json, sys
p = sys.argv[1]
d = json.load(open(p))
rows = sorted(d["rows"], key=lambda r: -(r.get("ms_per_step") or 0))
tot = sum(r.get("ms_per_step") or 0 for r in d["rows"])
print(f"# {p}\n# rows={len(rows)} sum ms/step={tot:.3f}")
for r in rows[: int(sys.argv[2]) if len(sys.argv) > 2 else 25]:
    sh = [tuple(a["shape"]) for a in r.get("args", []) if isinstance(a, dict) and "shape" in a]
    w = {k: tuple(v["shape"]) + (v["dtype"],) for k, v in (r.get("weights") or {}).items() if isinstance(v, dict) and "shape" in v}
    k = r.get("kernels") or []
    top = max(k, key=lambda x: x.get("kineto_ms_per_call") or 0)["kernel"][:60] if k else ""
    print(f"{r.get('ms_per_step',0):8.3f} {100*(r.get('ms_per_step') or 0)/tot:5.1f}% {r['row'][:38]:38} calls={r.get('calls_per_step')} layers={str(r.get('layers'))[:20]} args={sh[:3]} w={list(w.values())[:2]} k0={top}")
