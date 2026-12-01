cd /sgl-workspace/aiter
git log -1 --format='%H %cd' 2>/dev/null
grep -n "AITER_CONFIG\|tuned_fmoe\|untuned_fmoe\|def get_2stage_cfgs\|using 2stage default\|def resolve_activation_dtype\|cfg_2stages\|AITER_.*A4W4\|a4w4" aiter/fused_moe.py | head -80
echo ----JIT_CORE
grep -rn "AITER_CONFIG_FMOE\|tuned_fmoe\|AITER_CONFIGS\|def update_config_files\|merge" aiter/jit/core.py | head -40
echo ----CONFIGS
ls aiter/configs | head -80
ls aiter/configs/model_configs 2>/dev/null | head -80
echo ----TUNERS
ls csrc/ck_gemm_moe_2stages_codegen 2>/dev/null; find . -name "*tune*.py" -path "*moe*" | head; find . -iname "*flydsl*" -maxdepth 4 | head -20
