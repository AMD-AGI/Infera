# Reproduce part 26

1. **Run the pass.** See `../25_smla_audit_phase0_rid18/REPRODUCE.md` (rid 18):
   `GAP_ARMS="on ovl2 ovl4 ovl3" ROUNDS=2 launch.sh <job> gap_pass.sh <job> 18`.
2. **Get the run dirs.** Fetch each arm's run dir and bench dir from crusoe NFS:
   - `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-<tag>-2p1d4-stickyp2-mr1024-m085d084` and `...-c320`
   - tags gn18, k218, k418, k318
   - about 2 GB per arm with traces
3. **Run the offline analysis.** Use CPU python with torch. T is the `tools/` of the gap kit (local aklr_gap_20261209/tools).
```bash
r(){ echo $D/s16-$1-2p1d4-stickyp2-mr1024-m085d084; }
python3 -I $T/gap_attrib.py --match graphmax --bs 21-40 --arm on=$(r gn18)/calib --arm ovl4=$(r k418)/calib --arm ovl3=$(r k318)/calib \
  --arm ovl2=$(r k218)/calib --run on=$(r gn18) --run ovl4=$(r k418) --run ovl3=$(r k318) --run ovl2=$(r k218) \
  --pairs on:ovl4,ovl4:ovl2,ovl3:ovl4 --allow-other --out gap_r18r1
python3 -I $T/moe_load.py --arm on=$(r gn18) --arm ovl2=$(r k218) --arm ovl4=$(r k418) --arm ovl3=$(r k318) --ep 4 --out moe_r18r1
python3 -I scripts/eff_experts.py $D on=s16-gn18-... ovl2=s16-k218-... ovl4=s16-k418-... ovl3=s16-k318-...
```
