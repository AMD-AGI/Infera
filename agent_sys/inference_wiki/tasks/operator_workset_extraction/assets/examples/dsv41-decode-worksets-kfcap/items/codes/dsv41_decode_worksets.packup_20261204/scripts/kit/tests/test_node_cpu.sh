#!/bin/bash
# CPU-only checks of the node-side logic (forge2, 2026-12-02): seal + verify, engine checkout (git + the skill's
# prepare_forge_workspace.py), protected-file diff after a simulated Forge edit, kfkit anchor PASS/FAIL, kfkit compare,
# kfkit status. Works in a fresh dir under kit/local_test/ (maintainer path). Deletes nothing.
# usage: bash tests/test_node_cpu.sh
set -uo pipefail
KIT=$(cd "$(dirname "$0")/.." && pwd)
T=$KIT/local_test/node_test_$(date -u +%Y%m%dT%H%M%S)
mkdir -p "$T"
PFW=$HOME/.claude/skills/agent-sys-kernel-forge/scripts/workset/prepare_forge_workspace.py
fails=0
ok() { if [ "$1" = 0 ]; then echo "PASS $2"; else echo "FAIL $2"; fails=$((fails + 1)); fi; }
OP=dsv41_mhc_boundary_decode
cp -a "$KIT/stage/ws_$OP" "$T/ws"
python3 "$KIT/build/make_ws.py" seal "$T/ws" --gate 28.48 --anchor test >/dev/null; ok $? "seal"
python3 "$KIT/build/make_ws.py" verify "$T/ws" >/dev/null; ok $? "verify after seal"
grep -q '"gate_db": 28.48' "$T/ws/operators/$OP/scripts/gate.json"; ok $? "gate.json written"
bash "$KIT/node/prep_engine.sh" "$KIT/stage/engine_$OP" "$T/ws" "$T/engine" "$OP" "$PFW" 28.48 >/dev/null; ok $? "prep_engine"
[ "$(git -C "$T/engine" rev-parse --abbrev-ref HEAD)" = "forge/$OP" ]; ok $? "engine on branch forge/$OP"
grep -q '^/forge_experiments/$' "$T/engine/.git/info/exclude"; ok $? "forge_experiments excluded"
[ -z "$(git -C "$T/engine" status --porcelain)" ]; ok $? "engine clean after baseline commit"
git -C "$T/engine" ls-files | grep -q "^.infera_forge_workset/operators/$OP/scripts/invocation_spec.json$"; ok $? "driver-adjacent spec tracked"
bash "$KIT/node/prep_engine.sh" "$KIT/stage/engine_$OP" "$T/ws" "$T/engine" "$OP" "$PFW" 28.48 >/dev/null 2>&1
[ $? != 0 ]; ok $? "prep_engine refuses an existing engine"
# simulated Forge KEEP: edit the entry and (N17) the protected driver; protected diff must flag the driver
echo "# candidate edit" >> "$T/engine/mhc_decode.py"
echo "# prepass rewrite" >> "$T/engine/.infera_forge_workset/operators/$OP/scripts/forge_driver.py"
git -C "$T/engine" commit -qam "KEEP sim"
sha=$(git -C "$T/engine" rev-parse HEAD); base=$(git -C "$T/engine" rev-list --max-parents=0 HEAD)
[ "$(git -C "$T/engine" rev-list HEAD "^$base" | wc -l)" = 1 ]; ok $? "remeasure sees one new commit"
mkdir -p "$T/rm/src"; git -C "$T/engine" archive "$sha" | tar -x -C "$T/rm/src"
out=$(FR=x NS=x OPS=x bash -c "source <(sed -n '/^protected_diff()/,/^}/p' '$KIT/node/ctr_role.sh'); protected_diff '$T/ws' '$T/rm/src/.infera_forge_workset'")
grep -q "PROTECTED-CHANGED operators/$OP/scripts/forge_driver.py" <<<"$out"; ok $? "protected diff flags driver rewrite ($out)"
# kfkit anchor / compare on synthetic JSON built from the case list and the in-model table
python3 - "$KIT" "$T" <<'PY'
import json, pathlib, sys
kit, t = map(pathlib.Path, sys.argv[1:])
ref = json.loads((kit / "anchor/inmodel_us.json").read_text())["ops"]
for op in ("dsv41_mhc_boundary_decode", "dsv41_mxfp8_gemm_decode"):
    cases = json.loads((kit / f"stage/ws_{op}/operators/{op}/tests/cases.json").read_text())
    for tag, scale in (("ok", 1.04), ("slow", 1.30)):
        for run, jit in ((1, 1.0), (2, 1.01)):
            rows = []
            for c in cases:
                us = ref[op].get(c["case_id"])
                if us is None and c["case_id"].startswith(("gate_up", "down")):
                    pair = ref[op].get("shared_pair_M%d" % c["M"], 20.0)
                    us = pair * (0.6 if c["case_id"].startswith("gate_up") else 0.4)
                us = us if us is not None else 10.0
                rows.append({"case_id": c["case_id"], "bin": c["bin"], "B": c["B"], "weight": c["weight"],
                             "weighted_mean_ms": us * scale * jit / 1000, "rsd": 0.01})
            (t / f"{op}_{tag}_perf{run}.json").write_text(json.dumps({"operators": [{"shapes": rows}]}))
            fast = [dict(r, weighted_mean_ms=r["weighted_mean_ms"] / 2.2) for r in rows]
            (t / f"{op}_{tag}_cand{run}.json").write_text(json.dumps({"operators": [{"shapes": fast}]}))
        corr = [{"case_id": c["case_id"], "bin": c["bin"], "snr_db": 31.5, "allclose": True} for c in cases]
        (t / f"{op}_corr.json").write_text(json.dumps({"passed": True, "gate_db": 28.5, "operators": [{"shapes": corr}]}))
PY
for op in dsv41_mhc_boundary_decode dsv41_mxfp8_gemm_decode; do
  python3 "$KIT/node/kfkit.py" anchor $op "$T/${op}_corr.json" "$T/${op}_ok_perf1.json" "$T/${op}_ok_perf2.json" \
    "$KIT/anchor/inmodel_us.json" 30 0.10 "$T/${op}_anchor_ok.json" > "$T/${op}_anchor_ok.log"; ok $? "$op anchor PASS at +4% ($(cut -c1-140 "$T/${op}_anchor_ok.log"))"
  python3 "$KIT/node/kfkit.py" anchor $op "$T/${op}_corr.json" "$T/${op}_slow_perf1.json" "$T/${op}_slow_perf2.json" \
    "$KIT/anchor/inmodel_us.json" 30 0.10 "$T/${op}_anchor_slow.json" > /dev/null
  [ $? = 1 ]; ok $? "$op anchor FAIL at +30%"
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert abs(d['gate_db']-28.5)<1e-6, d['gate_db']" "$T/${op}_anchor_ok.json"; ok $? "$op gate = min(30, 31.5-3)"
  python3 "$KIT/node/kfkit.py" compare "$T/${op}_ok_perf1.json" "$T/${op}_ok_cand1.json" "$T/${op}_ok_perf2.json" \
    "$T/${op}_corr.json" "$T/${op}_cmp.json" > "$T/${op}_cmp.log"
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert all(v['verdict'].startswith('TARGET') for v in d['bins'].values()), d['bins']" "$T/${op}_cmp.json"; ok $? "$op compare 2.2x -> TARGET ($(cut -c1-120 "$T/${op}_cmp.log"))"
done
grep -q '"shared_pair_M240"' "$T/dsv41_mxfp8_gemm_decode_anchor_ok.json"; ok $? "gemm shared pair anchored"
mkdir -p "$T/fr/runs/$OP" "$T/fr/remeasure/$OP/$sha" "$T/fr/state"
cp "$T/${OP}_anchor_ok.json" "$T/fr/runs/$OP/anchor.json"; echo "2026-12-03 FORGE fresh" > "$T/fr/runs/$OP/phase.txt"
cp "$T/${OP}_cmp.json" "$T/fr/remeasure/$OP/$sha/compare.json"
python3 "$KIT/node/kfkit.py" status "$T/fr" "$T/ns_maintainer" && grep -q "TARGET" "$T/ns_maintainer/STATUS.md"; ok $? "status writes STATUS.md"
echo; echo "$fails failure(s); scratch $T"
exit $fails
