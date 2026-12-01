# aiter fused-MoE tuning for the DSv4.1-Flash prefill shape (SGLang, MI355X gfx950)

Source: image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`, aiter @ 285579b62 (2026-10-17), read in a
GPU-less throwaway container on v3-073 (2026-11-28). Raw greps: `research/aiter_read/out*.txt`. Paths below are
`aiter/...` = `/sgl-workspace/aiter/aiter/...`, `sglang/...` = `/sgl-workspace/sglang/python/sglang/...`.

## 1. Where the tuned config is looked up
- File resolution: `aiter/jit/core.py:160-163` `AITER_CONFIG_FMOE` env, default `aiter/configs/tuned_fmoe.csv`;
  property `AITER_CONFIG_FMOE_FILE` (`core.py:326-329`) -> `get_config_file` (`core.py:666-705`). Env unset: merges
  `configs/tuned_fmoe.csv` + every `configs/model_configs/*tuned_fmoe*.csv` (non-untuned) into
  `/tmp/aiter_configs/tuned_fmoe.csv`. Env set: ONLY the listed path(s) are used (`os.pathsep`-separated list is merged,
  `core.py:562-660`); the model_configs auto-merge is skipped.
- Duplicate keys across merged files: auto-dedup by lowest `us`, and aiter tries to REWRITE the source CSVs
  (`core.py:506-530`). Do not ship rows that duplicate existing keys.
- Lookup: `aiter/fused_moe.py:get_2stage_cfgs` (3350). Key cols `_INDEX_COLS` (3428): gfx, cu_num, token, model_dim,
  inter_dim, expert, topk, act_type, dtype, q_dtype_a, q_dtype_w, q_type, use_g1u1, doweight_stage1; key tuple at 3530.
  Our log tuple maps 1:1: (gfx950, 256, token=32768, 5120, 2304, expert=96, topk=6, Silu, bf16, fp8, fp4x2, per_1x32,
  use_g1u1=True, doweight_stage1=False). Log line itself: `fused_moe.py:3941` ("default" == cfg is None).
- Token bucketing: `get_padded_M` (2273): M<32768 -> next pow2; `_PADDED_M_TIERS=[32768,131072]` (2270), so ONE row
  token=32768 serves M in 16385..131071, and 131072 serves >=131072. 65536 is not a lookup key (tuning it is useless).
  Tier fallback (3596) only steps DOWN between tiers (131072 -> 32768); 32768 never falls back to 16384.
  (Call site passing get_padded_M(M) as token: not read, consistent with the log showing 32768.)
- Existing rows for this exact a8w4 shape: `configs/model_configs/dsv41_fp8_tuned_fmoe.csv` (aiter #6125 / #5967),
  expert=96 topk=6 fp8: tokens 1,4,16,...,16384 (13 rows, no 2, 8, 32768). `dsv41_fp8_untuned_fmoe.csv` DOES list
  32768 for it, so it was in the tuning input but has no tuned row (why: unverified).
- No env var needed if we go through SGLang's in-tree mechanism (section 5B); `AITER_CONFIG_FMOE` also works (5A).

## 2. Tuning script
- `csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py` (7684 lines; README in same dir). `FmoeTuner` (590) is the
  default; `--mxfp4-flydsl` selects `Mxfp4FlydslTuner` (6582, a4w4 SEPARATED port only, 6881-6895).
  a8w4 is tuned by the default tuner (a8w4 weight prep with gate/up interleave: 1937-1941; candidates include FlyDSL
  `flydsl_moe1_afp8_wfp4_*_gui_*` kernels, as the shipped dsv41_fp8 rows show).
- Args (`aiter/utility/base_tuner.py:105-245` + tuner 609-640): `-i untuned.csv -o tuned.csv [-o2 profile.csv]
  --mp N` (default = all visible GPUs), `--errRatio` (fmoe default 0.1, tuner:599), `--warmup 5 --iters 101`,
  `--timeout 1800` s per task, `--all` (re-tune existing keys), `--run_config` (production fused_moe check),
  `--compare`. `-o` defaults to `AITER_CONFIG_FMOE` (tuner:596) -> always pass `-o` into our workspace.
- Untuned CSV header (12 cols, same as `fused_moe.py:3570`):
  `token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1`
- Swiglu clamp for the tuner reference: `AITER_MXFP4_TUNE_SWIGLU_LIMIT` (tuner 4763, 7035, 7273). Whether the default
  tuner's main search (not run_config) honours it for a8w4, and DSv4.1's limit value: unverified.
- Runtime and multi-GPU scaling for 1-2 shapes: unverified (no data in code). Online alternative:
  `AITER_ONLINE_TUNE=1` (3616) runs the same tuner from inside fused_moe on a miss and writes into the active
  config file -- not suitable for a served config.

## 3. Decode shapes
Same lookup (no prefill/decode split in code). For expert=96 topk=6 a8w4, tokens 1..16384 are tuned except 2 and 8.
Across ALL shipped `*tuned_fmoe*.csv`, rows with model_dim=5120 inter=2304 exist only for expert 32/96 (fp4 act)
and 96 (fp8 act). If the decode tuple really has expert=256 (or model_dim 8192), it has NO tuned row and runs
default; confirm from the decode log's exact tuple (`using 2stage default for (...)` vs `(kernelName1=...)`).

## 4. a4w4 (fp4 activation)
- `resolve_activation_dtype` (999), per_1x32 + fp4x2 weight: Situv2 -> AITER_SITUV2_A8W4/A4W4 env (1047-1061, Situv2
  only, not our Silu); Swiglu+SEPARATED -> bf16/fp4 by M; Swiglu or INTERLEAVE -> gfx950: bf16 if
  M<`AITER_BF16_FP8_MOE_BOUND`(256) else fp8 (1067-1071); else (Silu + SEPARATED) -> fp4x2 = a4w4 (1079).
  Our fp8 with Silu is only reachable via the INTERLEAVE branch, i.e. SGLang runs gate_mode INTERLEAVE.
- SGLang picks INTERLEAVE when swiglu_limit>0 and gfx95 and `runner_config.gate_up_interleaved` and
  `SGLANG_USE_AITER_MOE_GU_ITLV` (default True, `sglang/srt/environ.py:1094`) -- `moe_runner/aiter.py:236-246`.
  a4w4 kernels need the SEPARATED weight layout (`fused_moe.py:3302-3310`, tuner 6881-6895), so a4w4 needs
  SGLANG_USE_AITER_MOE_GU_ITLV=0 AND weights shuffled separated at load; whether DSv4.1's mxfp4 weight loader does
  that under =0, and swiglu_limit correctness on that path: unverified.
- Tuned a4w4 rows ALREADY exist for this exact shape: `dsv41_fp4_tuned_fmoe.csv` expert=96 topk=6, tokens 1..32768,
  e.g. 16384 = 2469 us (`flydsl_moe1_afp4_wfp4_..._t64x128x256_w4_bnt0_xcd4_fp4`), 32768 = 4632 us. Tuner-recorded
  a8w4 16384 = 3114 us. These are the CSVs' numbers, not our measurements.

## 5. Plan: tune M=32768 (+131072) a8w4 and load it in SGLang
1. On a node with free GPUs (NOT v3-073 while s3v runs): `docker run -d --name yihou-dsv41-moetune --device /dev/kfd
   --device /dev/dri --group-add video --ipc host -e HIP_VISIBLE_DEVICES=0,1,2,3 -v <ws>/moetune:/ws <image> sleep inf`
   (crusoe: runtime dirs on /mnt/m2m_nobackup, ws dir must contain "yihou").
2. `/ws/untuned.csv`: header above + rows
   `32768,5120,2304,96,6,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0`
   and the same with 131072 (add 2 and 8 if decode uses expert=96).
3. `cd /sgl-workspace/aiter && python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py -i /ws/untuned.csv
   -o /ws/dsv41_prefill_tuned_fmoe.csv -o2 /ws/profile_fmoe.csv --mp 4 2>&1 | tee /ws/tune.log`; then the same with
   `--run_config` on the output to check fused_moe end to end.
4. Load in SGLang, pick one:
   A. `AITER_CONFIG_FMOE=<configs/tuned_fmoe.csv>:<model_configs/dsv41_fp8_tuned_fmoe.csv>:<dsv41_fp4...>:...:/ws/out.csv`
      -- must list every model_configs table still wanted (env disables the auto-merge); SGLang then logs
      "user AITER_CONFIG_FMOE" and skips its own in-tree rows (`sglang/srt/utils/aiter_tuned_tables.py:~305`).
   B. (preferred, no env) bind-mount the CSV read-only to
      `sglang/srt/utils/aiter_tuned_configs/fmoe/dsv41_prefill.csv`. `install_aiter_tuned_tables`
      (`aiter_tuned_tables.py:290`, called `model_executor/model_runner.py:1358`, gated by
      `SGLANG_AITER_INTREE_GEMM_TUNE`=1 default) adds rows whose key (FMOE key_cols, no gfx, ~line 86) aiter lacks,
      writes `/tmp/sglang_aiter_intree_<uid>/fmoe.<sha>.csv` and sets AITER_CONFIG_FMOE to it.
5. Verify in the P log: `[fused_moe] using 2stage (kernelName1='flydsl_...', kernelName2=...) for (..., 32768, ...)`
   instead of `default`, plus `aiter in-tree tables: {... 'fmoe': ({... 'added': N ...` for 5B. Then e2e A/B at c768.
