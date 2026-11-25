# Patches

No patch is applied to the serving image. Fixes live inline in the scripts:
- `scripts/pd/configs/dp2_engine_v3.sh`: `INFERA_VLLM_DP_ENGINE_LB=1` on decode only (notes N1).
- `scripts/pd/configs/pd_mooncake_common.sh`, `scripts/pd/scripts/{env.sh,lib.sh}`: crusoe = Mooncake TCP, no RDMA container setup (notes N2).
- `scripts/kf/forge/prep_campaign.sh`: workset at `engine/.infera_forge_workset` + git excludes (notes N3).
- `workset/build/make_workset.py` + `baseline_zero_copy.py.txt`: zero-copy workset baseline (notes N4).
- Profiler hook: `scripts/kf/calib/hook/sitecustomize.py` via PYTHONPATH (no engine edit).
