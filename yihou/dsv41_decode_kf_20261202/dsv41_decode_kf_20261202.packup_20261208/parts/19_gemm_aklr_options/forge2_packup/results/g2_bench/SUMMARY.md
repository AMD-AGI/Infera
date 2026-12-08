# GEMM preshuffle bench summary

- image: `lmsysorg/sglang@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`
- image_id: `sha256:11714c7927d09447d6ab32b2566f2a4ea71638ede255d06f97fb9435fee8e245`
- host: `smci355-ccs-aus-n04-29`
- device: `AMD Instinct MI355X`
- gcn_arch: `gfx950:sramecc+:xnack-`
- torch: `2.11.0+rocm10.0.0`
- hip: `7.15.26333`
- amd_aiter_version: `0.1.26.dev144+g285579b62.d20261030`
- aiter_file: `/sgl-workspace/aiter/aiter/__init__.py`
- bpreshuffle_csv: `/cache/tmp/aiter_configs/a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`
- group32_csv: `/cache/tmp/aiter_configs/a8w8_blockscale_group32_tuned_gemm.csv`
- aiter_plain_gemm_afp8wfp8_file: `/sgl-workspace/aiter/aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py`
- forge_gemm_afp8wfp8_file: `/kit/forge_src/dsv41_mxfp8_gemm_decode/aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py`
- forge_commit: `02f7f9d`
- compat_added: `['aiter.ops.triton.utils.gemm_config_utils.clamp_num_buffers', 'aiter.utility.graph_alloc.capture_scoped_cache']`
- trials: `3`
- arms: `['forge', 'aiter_ps', 'aiter_plain', 'aklr_port', 'forge_ps']`

## Aggregates (geomean of per-row speedup; rows with every arm accurate)

| (N,K) | set | pair | rows | geomean | min (M) | max (M) | rows >= 1.05 | rows < 1.00 |
|---|---|---|---|---|---|---|---|---|
| 1792,5120 | schema rows | forge/aiter_ps | 16 | 1.003 | 0.775 (192) | 1.164 (12) | 9 | 5 |
| 1792,5120 | schema rows | forge/aiter_plain | 16 | 1.138 | 0.909 (240) | 1.361 (12) | 12 | 4 |
| 1792,5120 | schema rows | aiter_plain/aiter_ps | 16 | 0.882 | 0.804 (108) | 0.968 (48) | 0 | 16 |
| 1792,5120 | schema rows | aklr_port/aiter_ps | 16 | 1.003 | 0.774 (192) | 1.165 (12) | 9 | 5 |
| 1792,5120 | schema rows | forge_ps/aiter_ps | 16 | 0.824 | 0.653 (180) | 1.007 (24) | 0 | 13 |
| 1792,5120 | schema rows | forge_ps/aklr_port | 16 | 0.821 | 0.647 (156) | 0.956 (60) | 0 | 16 |
| 1792,5120 | traced served | forge/aiter_ps | 13 | 1.043 | 0.781 (180) | 1.164 (12) | 9 | 2 |
| 1792,5120 | traced served | forge/aiter_plain | 13 | 1.177 | 0.956 (180) | 1.361 (12) | 11 | 2 |
| 1792,5120 | traced served | aiter_plain/aiter_ps | 13 | 0.886 | 0.804 (108) | 0.968 (48) | 0 | 13 |
| 1792,5120 | traced served | aklr_port/aiter_ps | 13 | 1.043 | 0.781 (180) | 1.165 (12) | 9 | 2 |
| 1792,5120 | traced served | forge_ps/aiter_ps | 13 | 0.844 | 0.653 (180) | 1.007 (24) | 0 | 10 |
| 1792,5120 | traced served | forge_ps/aklr_port | 13 | 0.810 | 0.647 (156) | 0.956 (60) | 0 | 13 |
| 1792,5120 | all rows M<=256 | forge/aiter_ps | 21 | 0.996 | 0.775 (192) | 1.164 (12) | 10 | 9 |
| 1792,5120 | all rows M<=256 | forge/aiter_plain | 21 | 1.100 | 0.888 (96) | 1.361 (12) | 12 | 6 |
| 1792,5120 | all rows M<=256 | aiter_plain/aiter_ps | 21 | 0.906 | 0.804 (108) | 1.052 (96) | 1 | 18 |
| 1792,5120 | all rows M<=256 | aklr_port/aiter_ps | 21 | 0.996 | 0.774 (192) | 1.165 (12) | 10 | 9 |
| 1792,5120 | all rows M<=256 | forge_ps/aiter_ps | 21 | 0.815 | 0.653 (180) | 1.007 (24) | 0 | 18 |
| 1792,5120 | all rows M<=256 | forge_ps/aklr_port | 21 | 0.818 | 0.647 (156) | 0.963 (36) | 0 | 21 |
| 1792,5120 | all rows | forge/aiter_ps | 21 | 0.996 | 0.775 (192) | 1.164 (12) | 10 | 9 |
| 1792,5120 | all rows | forge/aiter_plain | 21 | 1.100 | 0.888 (96) | 1.361 (12) | 12 | 6 |
| 1792,5120 | all rows | aiter_plain/aiter_ps | 21 | 0.906 | 0.804 (108) | 1.052 (96) | 1 | 18 |
| 1792,5120 | all rows | aklr_port/aiter_ps | 21 | 0.996 | 0.774 (192) | 1.165 (12) | 10 | 9 |
| 1792,5120 | all rows | forge_ps/aiter_ps | 21 | 0.815 | 0.653 (180) | 1.007 (24) | 0 | 18 |
| 1792,5120 | all rows | forge_ps/aklr_port | 21 | 0.818 | 0.647 (156) | 0.963 (36) | 0 | 21 |
| 4608,5120 | schema rows | forge/aiter_ps | 26 | 0.899 | 0.751 (10) | 1.040 (60) | 0 | 23 |
| 4608,5120 | schema rows | forge/aiter_plain | 26 | 1.091 | 0.994 (10) | 1.234 (48) | 17 | 5 |
| 4608,5120 | schema rows | aiter_plain/aiter_ps | 26 | 0.824 | 0.755 (10) | 0.868 (60) | 0 | 26 |
| 4608,5120 | schema rows | aklr_port/aiter_ps | 26 | 0.935 | 0.816 (15) | 1.039 (60) | 0 | 23 |
| 4608,5120 | schema rows | forge_ps/aiter_ps | 26 | 0.750 | 0.577 (18) | 0.893 (240) | 0 | 26 |
| 4608,5120 | schema rows | forge_ps/aklr_port | 26 | 0.802 | 0.640 (18) | 0.966 (15) | 0 | 26 |
| 4608,5120 | traced served | forge/aiter_ps | 12 | 0.943 | 0.863 (12) | 1.012 (48) | 0 | 10 |
| 4608,5120 | traced served | forge/aiter_plain | 12 | 1.146 | 1.082 (24) | 1.234 (48) | 12 | 0 |
| 4608,5120 | traced served | aiter_plain/aiter_ps | 12 | 0.823 | 0.780 (12) | 0.857 (30) | 0 | 12 |
| 4608,5120 | traced served | aklr_port/aiter_ps | 12 | 0.941 | 0.859 (12) | 1.008 (48) | 0 | 10 |
| 4608,5120 | traced served | forge_ps/aiter_ps | 12 | 0.764 | 0.611 (24) | 0.893 (240) | 0 | 12 |
| 4608,5120 | traced served | forge_ps/aklr_port | 12 | 0.812 | 0.670 (30) | 0.931 (240) | 0 | 12 |
| 4608,5120 | all rows M<=256 | forge/aiter_ps | 40 | 0.889 | 0.751 (10) | 1.040 (60) | 0 | 37 |
| 4608,5120 | all rows M<=256 | forge/aiter_plain | 40 | 1.079 | 0.994 (10) | 1.234 (48) | 24 | 7 |
| 4608,5120 | all rows M<=256 | aiter_plain/aiter_ps | 40 | 0.824 | 0.753 (70) | 0.908 (192) | 0 | 40 |
| 4608,5120 | all rows M<=256 | aklr_port/aiter_ps | 26 | 0.935 | 0.816 (15) | 1.039 (60) | 0 | 23 |
| 4608,5120 | all rows M<=256 | forge_ps/aiter_ps | 26 | 0.750 | 0.577 (18) | 0.893 (240) | 0 | 26 |
| 4608,5120 | all rows M<=256 | forge_ps/aklr_port | 26 | 0.802 | 0.640 (18) | 0.966 (15) | 0 | 26 |
| 4608,5120 | all rows | forge/aiter_ps | 40 | 0.889 | 0.751 (10) | 1.040 (60) | 0 | 37 |
| 4608,5120 | all rows | forge/aiter_plain | 40 | 1.079 | 0.994 (10) | 1.234 (48) | 24 | 7 |
| 4608,5120 | all rows | aiter_plain/aiter_ps | 40 | 0.824 | 0.753 (70) | 0.908 (192) | 0 | 40 |
| 4608,5120 | all rows | aklr_port/aiter_ps | 26 | 0.935 | 0.816 (15) | 1.039 (60) | 0 | 23 |
| 4608,5120 | all rows | forge_ps/aiter_ps | 26 | 0.750 | 0.577 (18) | 0.893 (240) | 0 | 26 |
| 4608,5120 | all rows | forge_ps/aklr_port | 26 | 0.802 | 0.640 (18) | 0.966 (15) | 0 | 26 |
| 5120,2304 | schema rows | forge/aiter_ps | 38 | 0.924 | 0.661 (90) | 1.102 (24) | 8 | 21 |
| 5120,2304 | schema rows | forge/aiter_plain | 38 | 1.208 | 0.993 (5) | 1.779 (84) | 27 | 6 |
| 5120,2304 | schema rows | aiter_plain/aiter_ps | 38 | 0.765 | 0.586 (84) | 0.877 (150) | 0 | 38 |
| 5120,2304 | schema rows | aklr_port/aiter_ps | 38 | 1.039 | 0.955 (12) | 1.101 (24) | 13 | 8 |
| 5120,2304 | schema rows | forge_ps/aiter_ps | 38 | 0.853 | 0.730 (35) | 0.953 (150) | 0 | 38 |
| 5120,2304 | schema rows | forge_ps/aklr_port | 38 | 0.821 | 0.678 (20) | 0.913 (12) | 0 | 38 |
| 5120,2304 | traced served | forge/aiter_ps | 21 | 1.042 | 0.955 (12) | 1.102 (24) | 8 | 4 |
| 5120,2304 | traced served | forge/aiter_plain | 21 | 1.360 | 1.211 (12) | 1.779 (84) | 21 | 0 |
| 5120,2304 | traced served | aiter_plain/aiter_ps | 21 | 0.766 | 0.586 (84) | 0.869 (156) | 0 | 21 |
| 5120,2304 | traced served | aklr_port/aiter_ps | 21 | 1.042 | 0.955 (12) | 1.101 (24) | 8 | 4 |
| 5120,2304 | traced served | forge_ps/aiter_ps | 21 | 0.854 | 0.731 (36) | 0.947 (168) | 0 | 21 |
| 5120,2304 | traced served | forge_ps/aklr_port | 21 | 0.820 | 0.680 (24) | 0.913 (12) | 0 | 21 |
| 5120,2304 | all rows M<=256 | forge/aiter_ps | 40 | 0.919 | 0.661 (90) | 1.102 (24) | 8 | 23 |
| 5120,2304 | all rows M<=256 | forge/aiter_plain | 40 | 1.197 | 0.993 (5) | 1.779 (84) | 27 | 7 |
| 5120,2304 | all rows M<=256 | aiter_plain/aiter_ps | 40 | 0.768 | 0.586 (84) | 0.877 (150) | 0 | 40 |
| 5120,2304 | all rows M<=256 | aklr_port/aiter_ps | 38 | 1.039 | 0.955 (12) | 1.101 (24) | 13 | 8 |
| 5120,2304 | all rows M<=256 | forge_ps/aiter_ps | 38 | 0.853 | 0.730 (35) | 0.953 (150) | 0 | 38 |
| 5120,2304 | all rows M<=256 | forge_ps/aklr_port | 38 | 0.821 | 0.678 (20) | 0.913 (12) | 0 | 38 |
| 5120,2304 | all rows | forge/aiter_ps | 40 | 0.919 | 0.661 (90) | 1.102 (24) | 8 | 23 |
| 5120,2304 | all rows | forge/aiter_plain | 40 | 1.197 | 0.993 (5) | 1.779 (84) | 27 | 7 |
| 5120,2304 | all rows | aiter_plain/aiter_ps | 40 | 0.768 | 0.586 (84) | 0.877 (150) | 0 | 40 |
| 5120,2304 | all rows | aklr_port/aiter_ps | 38 | 1.039 | 0.955 (12) | 1.101 (24) | 13 | 8 |
| 5120,2304 | all rows | forge_ps/aiter_ps | 38 | 0.853 | 0.730 (35) | 0.953 (150) | 0 | 38 |
| 5120,2304 | all rows | forge_ps/aklr_port | 38 | 0.821 | 0.678 (20) | 0.913 (12) | 0 | 38 |
| 5120,8192 | schema rows | forge/aiter_ps | 6 | 0.961 | 0.866 (150) | 1.058 (144) | 1 | 3 |
| 5120,8192 | schema rows | forge/aiter_plain | 6 | 1.091 | 0.999 (140) | 1.218 (144) | 3 | 3 |
| 5120,8192 | schema rows | aiter_plain/aiter_ps | 6 | 0.881 | 0.862 (156) | 0.901 (130) | 0 | 6 |
| 5120,8192 | schema rows | aklr_port/aiter_ps | 6 | 1.046 | 1.033 (132) | 1.058 (144) | 2 | 0 |
| 5120,8192 | schema rows | forge_ps/aiter_ps | 6 | 0.890 | 0.887 (150) | 0.891 (132) | 0 | 6 |
| 5120,8192 | schema rows | forge_ps/aklr_port | 6 | 0.850 | 0.841 (144) | 0.863 (132) | 0 | 6 |
| 5120,8192 | traced served | forge/aiter_ps | 3 | 1.043 | 1.032 (132) | 1.058 (144) | 1 | 0 |
| 5120,8192 | traced served | forge/aiter_plain | 3 | 1.191 | 1.151 (132) | 1.218 (144) | 3 | 0 |
| 5120,8192 | traced served | aiter_plain/aiter_ps | 3 | 0.876 | 0.862 (156) | 0.897 (132) | 0 | 3 |
| 5120,8192 | traced served | aklr_port/aiter_ps | 3 | 1.043 | 1.033 (132) | 1.058 (144) | 1 | 0 |
| 5120,8192 | traced served | forge_ps/aiter_ps | 3 | 0.891 | 0.890 (144) | 0.891 (132) | 0 | 3 |
| 5120,8192 | traced served | forge_ps/aklr_port | 3 | 0.854 | 0.841 (144) | 0.863 (132) | 0 | 3 |
| 5120,8192 | all rows M<=256 | forge/aiter_ps | 40 | 0.984 | 0.827 (10) | 1.197 (36) | 10 | 19 |
| 5120,8192 | all rows M<=256 | forge/aiter_plain | 40 | 1.081 | 0.993 (15) | 1.264 (36) | 26 | 5 |
| 5120,8192 | all rows M<=256 | aiter_plain/aiter_ps | 40 | 0.911 | 0.830 (10) | 1.044 (18) | 0 | 36 |
| 5120,8192 | all rows M<=256 | aklr_port/aiter_ps | 8 | 1.047 | 1.033 (132) | 1.063 (168) | 3 | 0 |
| 5120,8192 | all rows M<=256 | forge_ps/aiter_ps | 8 | 0.894 | 0.887 (150) | 0.922 (180) | 0 | 8 |
| 5120,8192 | all rows M<=256 | forge_ps/aklr_port | 8 | 0.854 | 0.839 (168) | 0.893 (180) | 0 | 8 |
| 5120,8192 | all rows | forge/aiter_ps | 40 | 0.984 | 0.827 (10) | 1.197 (36) | 10 | 19 |
| 5120,8192 | all rows | forge/aiter_plain | 40 | 1.081 | 0.993 (15) | 1.264 (36) | 26 | 5 |
| 5120,8192 | all rows | aiter_plain/aiter_ps | 40 | 0.911 | 0.830 (10) | 1.044 (18) | 0 | 36 |
| 5120,8192 | all rows | aklr_port/aiter_ps | 8 | 1.047 | 1.033 (132) | 1.063 (168) | 3 | 0 |
| 5120,8192 | all rows | forge_ps/aiter_ps | 8 | 0.894 | 0.887 (150) | 0.922 (180) | 0 | 8 |
| 5120,8192 | all rows | forge_ps/aklr_port | 8 | 0.854 | 0.839 (168) | 0.893 (180) | 0 | 8 |
| 32768,1280 | schema rows | forge/aiter_ps | 32 | 0.950 | 0.802 (70) | 1.105 (132) | 4 | 18 |
| 32768,1280 | schema rows | forge/aiter_plain | 32 | 1.105 | 0.999 (5) | 1.348 (144) | 16 | 7 |
| 32768,1280 | schema rows | aiter_plain/aiter_ps | 32 | 0.860 | 0.777 (192) | 0.981 (40) | 0 | 32 |
| 32768,1280 | schema rows | aklr_port/aiter_ps | 32 | 1.028 | 0.978 (15) | 1.105 (132) | 7 | 9 |
| 32768,1280 | schema rows | forge_ps/aiter_ps | 32 | 0.945 | 0.906 (120) | 1.013 (20) | 0 | 28 |
| 32768,1280 | schema rows | forge_ps/aklr_port | 32 | 0.919 | 0.875 (130) | 0.971 (25) | 0 | 32 |
| 32768,1280 | traced served | forge/aiter_ps | 17 | 1.032 | 0.986 (72) | 1.105 (132) | 4 | 3 |
| 32768,1280 | traced served | forge/aiter_plain | 17 | 1.206 | 1.049 (48) | 1.348 (144) | 16 | 0 |
| 32768,1280 | traced served | aiter_plain/aiter_ps | 17 | 0.856 | 0.777 (192) | 0.967 (24) | 0 | 17 |
| 32768,1280 | traced served | aklr_port/aiter_ps | 17 | 1.031 | 0.984 (72) | 1.105 (132) | 4 | 3 |
| 32768,1280 | traced served | forge_ps/aiter_ps | 17 | 0.947 | 0.906 (120) | 1.011 (24) | 0 | 15 |
| 32768,1280 | traced served | forge_ps/aklr_port | 17 | 0.919 | 0.876 (132) | 0.967 (30) | 0 | 17 |
| 32768,1280 | all rows M<=256 | forge/aiter_ps | 40 | 0.954 | 0.802 (70) | 1.105 (132) | 4 | 25 |
| 32768,1280 | all rows M<=256 | forge/aiter_plain | 40 | 1.087 | 0.998 (50) | 1.348 (144) | 16 | 9 |
| 32768,1280 | all rows M<=256 | aiter_plain/aiter_ps | 40 | 0.878 | 0.777 (192) | 0.991 (18) | 0 | 40 |
| 32768,1280 | all rows M<=256 | aklr_port/aiter_ps | 36 | 1.025 | 0.978 (15) | 1.105 (132) | 7 | 12 |
| 32768,1280 | all rows M<=256 | forge_ps/aiter_ps | 36 | 0.947 | 0.906 (120) | 1.013 (20) | 0 | 32 |
| 32768,1280 | all rows M<=256 | forge_ps/aklr_port | 36 | 0.924 | 0.875 (130) | 0.971 (25) | 0 | 36 |
| 32768,1280 | all rows | forge/aiter_ps | 40 | 0.954 | 0.802 (70) | 1.105 (132) | 4 | 25 |
| 32768,1280 | all rows | forge/aiter_plain | 40 | 1.087 | 0.998 (50) | 1.348 (144) | 16 | 9 |
| 32768,1280 | all rows | aiter_plain/aiter_ps | 40 | 0.878 | 0.777 (192) | 0.991 (18) | 0 | 40 |
| 32768,1280 | all rows | aklr_port/aiter_ps | 36 | 1.025 | 0.978 (15) | 1.105 (132) | 7 | 12 |
| 32768,1280 | all rows | forge_ps/aiter_ps | 36 | 0.947 | 0.906 (120) | 1.013 (20) | 0 | 32 |
| 32768,1280 | all rows | forge_ps/aklr_port | 36 | 0.924 | 0.875 (130) | 0.971 (25) | 0 | 36 |
| all 5 | all rows | aiter_plain/aiter_ps | 181 | 0.851 | 0.586 | 1.052 | 1 | 174 |
| all 5 | all rows | aklr_port/aiter_ps | 129 | 1.007 | 0.774 | 1.165 | 33 | 52 |
| all 5 | all rows | forge/aiter_plain | 181 | 1.108 | 0.888 | 1.779 | 105 | 34 |
| all 5 | all rows | forge/aiter_ps | 181 | 0.943 | 0.661 | 1.197 | 32 | 113 |
| all 5 | all rows | forge_ps/aiter_ps | 129 | 0.852 | 0.577 | 1.013 | 0 | 122 |
| all 5 | all rows | forge_ps/aklr_port | 129 | 0.846 | 0.640 | 0.971 | 0 | 129 |
| all 5 | all rows M<=256 | aiter_plain/aiter_ps | 181 | 0.851 | 0.586 | 1.052 | 1 | 174 |
| all 5 | all rows M<=256 | aklr_port/aiter_ps | 129 | 1.007 | 0.774 | 1.165 | 33 | 52 |
| all 5 | all rows M<=256 | forge/aiter_plain | 181 | 1.108 | 0.888 | 1.779 | 105 | 34 |
| all 5 | all rows M<=256 | forge/aiter_ps | 181 | 0.943 | 0.661 | 1.197 | 32 | 113 |
| all 5 | all rows M<=256 | forge_ps/aiter_ps | 129 | 0.852 | 0.577 | 1.013 | 0 | 122 |
| all 5 | all rows M<=256 | forge_ps/aklr_port | 129 | 0.846 | 0.640 | 0.971 | 0 | 129 |
| all 5 | schema rows | aiter_plain/aiter_ps | 118 | 0.824 | 0.586 | 0.981 | 0 | 118 |
| all 5 | schema rows | aklr_port/aiter_ps | 118 | 1.008 | 0.774 | 1.165 | 31 | 45 |
| all 5 | schema rows | forge/aiter_plain | 118 | 1.138 | 0.909 | 1.779 | 75 | 25 |
| all 5 | schema rows | forge/aiter_ps | 118 | 0.938 | 0.661 | 1.164 | 22 | 70 |
| all 5 | schema rows | forge_ps/aiter_ps | 118 | 0.850 | 0.577 | 1.013 | 0 | 111 |
| all 5 | schema rows | forge_ps/aklr_port | 118 | 0.844 | 0.640 | 0.971 | 0 | 118 |
| all 5 | traced served | aiter_plain/aiter_ps | 66 | 0.827 | 0.586 | 0.968 | 0 | 66 |
| all 5 | traced served | aklr_port/aiter_ps | 66 | 1.020 | 0.781 | 1.165 | 22 | 19 |
| all 5 | traced served | forge/aiter_plain | 66 | 1.235 | 0.956 | 1.779 | 63 | 2 |
| all 5 | traced served | forge/aiter_ps | 66 | 1.021 | 0.781 | 1.164 | 22 | 19 |
| all 5 | traced served | forge_ps/aiter_ps | 66 | 0.859 | 0.611 | 1.011 | 0 | 61 |
| all 5 | traced served | forge_ps/aklr_port | 66 | 0.842 | 0.647 | 0.967 | 0 | 66 |

## Per row

| N,K | M | schema | trace | forge path | forge us | aiter_ps us | aiter_plain us | forge/ps | forge/plain | plain/ps | ps tuned row | min SNR dB (f/ps/pl) | checks | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1792,5120 | 6 | y | not_qualified | ring | 4.91 | 4.70 | 5.60 | 0.965 | 1.143 | 0.844 | bmm | 72.8/72.8/72.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 12 | y | served | ring | 4.83 | 5.61 | 6.56 | 1.164 | 1.361 | 0.855 | bmm | 72.2/72.2/72.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 18 | y | served | ring | 5.82 | 6.05 | 6.70 | 1.035 | 1.153 | 0.897 | bmm | 72.0/72.0/72.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 24 | y | served | ring | 5.76 | 6.14 | 6.85 | 1.065 | 1.184 | 0.899 | bmm | 73.9/73.9/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 30 | y | served | ring | 5.86 | 6.19 | 6.96 | 1.058 | 1.185 | 0.893 | bmm | 71.9/71.9/71.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 36 | - | not_qualified | ring | 7.18 | 6.92 | 7.43 | 0.968 | 1.028 | 0.941 | bmm | 72.9/72.7/72.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 42 | y | served | ring | 6.24 | 7.01 | 7.44 | 1.132 | 1.194 | 0.948 | bmm | 73.2/73.2/73.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 48 | y | served | ring | 6.32 | 7.27 | 7.48 | 1.146 | 1.185 | 0.968 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 60 | y | served | ring | 7.16 | 7.38 | 7.68 | 1.026 | 1.074 | 0.955 | bmm | 73.1/73.1/73.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 72 | - | not_qualified | ring | 7.81 | 8.30 | 8.26 | 1.057 | 1.048 | 1.008 | bmm | 73.6/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 84 | - | no_workload | ring | 9.06 | 8.59 | 8.36 | 0.955 | 0.934 | 1.023 | bmm | 73.2/73.1/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 96 | - | no_workload | ring | 9.44 | 8.82 | 8.38 | 0.935 | 0.888 | 1.052 | bmm | 73.4/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 108 | y | served | ring | 7.98 | 8.44 | 10.52 | 1.061 | 1.320 | 0.804 | bmm | 73.3/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 120 | - | not_qualified | ring | 9.65 | 9.22 | 10.02 | 0.958 | 1.040 | 0.920 | bmm | 73.3/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 132 | y | served | ring | 9.29 | 10.41 | 11.70 | 1.122 | 1.264 | 0.887 | bmm | 73.9/73.9/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 144 | y | served | ring | 9.32 | 10.44 | 11.64 | 1.121 | 1.249 | 0.898 | bmm | 73.4/73.7/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 156 | y | served | ring | 9.35 | 10.51 | 11.75 | 1.123 | 1.250 | 0.899 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 168 | y | served | ring | 11.96 | 9.74 | 11.89 | 0.819 | 0.996 | 0.822 | bmm | 73.5/73.4/73.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 180 | y | served | ring | 12.64 | 9.89 | 12.11 | 0.781 | 0.956 | 0.817 | bmm | 72.7/72.7/72.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 192 | y | not_qualified | ring | 13.26 | 10.28 | 12.15 | 0.775 | 0.917 | 0.845 | bmm | 73.5/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 1792,5120 | 240 | y | not_qualified | ring | 13.43 | 11.03 | 12.22 | 0.816 | 0.909 | 0.898 | bmm | 73.3/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 5 | y | no_workload | json | 7.46 | 6.38 | 8.11 | 0.857 | 1.083 | 0.792 | bmm | 71.9/71.9/71.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 6 | y | served | ring | 7.37 | 6.49 | 8.15 | 0.874 | 1.099 | 0.795 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 10 | y | no_workload | json | 8.72 | 6.48 | 8.66 | 0.751 | 0.994 | 0.755 | bmm | 74.8/73.8/74.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 12 | y | served | ring | 7.76 | 6.69 | 8.62 | 0.863 | 1.106 | 0.780 | bmm | 72.2/72.2/72.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 15 | y | no_workload | json | 8.59 | 6.81 | 8.56 | 0.798 | 0.995 | 0.802 | bmm | 73.2/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 18 | y | no_workload | ring | 8.32 | 7.38 | 9.13 | 0.903 | 1.108 | 0.815 | bmm | 74.0/74.0/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 20 | y | no_workload | json | 8.82 | 7.68 | 9.23 | 0.872 | 1.050 | 0.831 | bmm | 74.0/74.0/74.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 24 | y | served | ring | 8.74 | 7.99 | 9.46 | 0.912 | 1.082 | 0.843 | bmm | 73.4/73.4/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 25 | y | no_workload | json | 9.21 | 8.08 | 9.55 | 0.881 | 1.038 | 0.849 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 30 | y | served | ring | 8.39 | 8.43 | 9.85 | 1.007 | 1.175 | 0.857 | bmm | 73.3/73.3/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 35 | y | no_workload | json | 11.11 | 9.63 | 12.04 | 0.868 | 1.082 | 0.802 | bmm | 73.1/73.1/73.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 36 | y | served | ring | 9.88 | 9.62 | 12.07 | 0.978 | 1.223 | 0.799 | bmm | 74.1/74.0/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 40 | y | no_workload | json | 11.29 | 9.83 | 12.16 | 0.869 | 1.076 | 0.807 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 42 | y | served | ring | 10.01 | 9.90 | 12.18 | 0.992 | 1.222 | 0.811 | bmm | 73.5/73.5/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 48 | y | served | ring | 9.99 | 10.12 | 12.34 | 1.012 | 1.234 | 0.820 | bmm | 73.7/73.8/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 50 | y | no_workload | json | 11.76 | 10.66 | 12.35 | 0.909 | 1.049 | 0.866 | bmm | 72.8/72.8/72.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 60 | y | no_workload | ring | 10.52 | 10.98 | 12.66 | 1.040 | 1.198 | 0.868 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 70 | - | no_workload | json | 13.67 | 11.61 | 15.43 | 0.851 | 1.129 | 0.753 | bmm | 73.7/73.6/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 70; forge_ps: KeyError: 70 |
| 4608,5120 | 72 | - | no_workload | row | 13.15 | 11.69 | 15.49 | 0.887 | 1.173 | 0.756 | bmm | 73.5/73.4/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 72; forge_ps: KeyError: 72 |
| 4608,5120 | 80 | - | no_workload | json | 13.85 | 11.90 | 15.40 | 0.859 | 1.112 | 0.772 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 80; forge_ps: KeyError: 80 |
| 4608,5120 | 84 | - | no_workload | row | 13.89 | 12.32 | 15.42 | 0.887 | 1.109 | 0.800 | bmm | 73.4/73.4/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 84; forge_ps: KeyError: 84 |
| 4608,5120 | 90 | - | no_workload | json | 14.31 | 12.58 | 15.48 | 0.878 | 1.080 | 0.813 | bmm | 73.4/73.4/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 90; forge_ps: KeyError: 90 |
| 4608,5120 | 96 | - | no_workload | row | 14.55 | 12.80 | 15.50 | 0.882 | 1.068 | 0.826 | bmm | 73.1/73.1/73.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 96; forge_ps: KeyError: 96 |
| 4608,5120 | 100 | - | no_workload | json | 14.74 | 13.17 | 15.63 | 0.894 | 1.062 | 0.842 | bmm | 73.0/72.8/73.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 100; forge_ps: KeyError: 100 |
| 4608,5120 | 108 | - | no_workload | row | 15.37 | 13.15 | 15.70 | 0.855 | 1.023 | 0.836 | bmm | 73.2/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 108; forge_ps: KeyError: 108 |
| 4608,5120 | 110 | - | no_workload | json | 15.17 | 13.12 | 15.75 | 0.864 | 1.039 | 0.832 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 110; forge_ps: KeyError: 110 |
| 4608,5120 | 120 | - | no_workload | row | 15.94 | 13.10 | 16.06 | 0.824 | 1.008 | 0.817 | bmm | 73.6/73.7/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 120; forge_ps: KeyError: 120 |
| 4608,5120 | 130 | y | no_workload | json | 16.04 | 13.22 | 16.01 | 0.826 | 0.998 | 0.828 | bmm | 73.4/73.4/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 132 | y | served | ring | 14.78 | 13.32 | 16.05 | 0.903 | 1.085 | 0.832 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 140 | y | no_workload | json | 16.24 | 13.81 | 16.19 | 0.852 | 0.999 | 0.853 | bmm | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 144 | y | served | ring | 14.86 | 14.01 | 16.50 | 0.942 | 1.110 | 0.849 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 150 | y | no_workload | json | 16.54 | 14.07 | 16.55 | 0.854 | 1.000 | 0.854 | bmm | 73.1/73.1/73.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 156 | y | served | ring | 14.86 | 14.12 | 16.67 | 0.954 | 1.127 | 0.847 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 160 | y | no_workload | json | 16.98 | 14.21 | 17.00 | 0.836 | 1.001 | 0.836 | bmm | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 168 | y | served | ring | 15.33 | 14.28 | 17.21 | 0.929 | 1.121 | 0.829 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 4608,5120 | 180 | - | no_workload | json | 16.38 | 14.55 | 16.37 | 0.891 | 1.000 | 0.891 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 180; forge_ps: KeyError: 180 |
| 4608,5120 | 192 | - | no_workload | json | 16.71 | 15.21 | 16.73 | 0.909 | 1.001 | 0.908 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 192; forge_ps: KeyError: 192 |
| 4608,5120 | 200 | - | no_workload | json | 20.34 | 17.46 | 20.33 | 0.859 | 1.000 | 0.859 | mxfp8 | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 200; forge_ps: KeyError: 200 |
| 4608,5120 | 220 | - | no_workload | json | 20.62 | 17.78 | 20.61 | 0.861 | 0.999 | 0.862 | mxfp8 | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 220; forge_ps: KeyError: 220 |
| 4608,5120 | 240 | y | served | ragged | 18.73 | 18.02 | 22.14 | 0.961 | 1.182 | 0.813 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 5 | y | no_workload | json | 5.40 | 4.22 | 5.38 | 0.779 | 0.993 | 0.784 | bmm | 75.3/75.3/75.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 6 | y | served | ring | 4.24 | 4.20 | 5.42 | 0.998 | 1.281 | 0.779 | bmm | 71.4/71.4/71.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 10 | y | no_workload | json | 5.45 | 4.40 | 5.47 | 0.801 | 0.999 | 0.801 | bmm | 72.8/72.8/72.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 12 | y | served | ring | 4.54 | 4.36 | 5.51 | 0.955 | 1.211 | 0.788 | bmm | 73.9/73.9/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 15 | y | no_workload | json | 5.60 | 4.41 | 5.60 | 0.785 | 1.001 | 0.784 | bmm | 74.3/74.3/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 18 | y | served | ring | 4.81 | 5.17 | 6.78 | 1.077 | 1.406 | 0.766 | bmm | 74.6/74.6/74.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 20 | y | no_workload | json | 6.00 | 5.20 | 6.78 | 0.868 | 1.128 | 0.769 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 24 | y | served | ring | 4.76 | 5.29 | 6.79 | 1.102 | 1.416 | 0.779 | bmm | 72.8/72.8/72.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 25 | y | no_workload | json | 6.37 | 5.35 | 6.78 | 0.841 | 1.066 | 0.789 | bmm | 73.9/73.9/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 30 | y | served | ring | 5.00 | 5.40 | 6.83 | 1.077 | 1.371 | 0.786 | bmm | 73.0/73.0/73.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 35 | y | no_workload | json | 6.88 | 5.60 | 8.10 | 0.816 | 1.184 | 0.689 | bmm | 74.2/74.2/74.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 36 | y | served | ring | 5.68 | 5.65 | 8.11 | 0.994 | 1.435 | 0.693 | bmm | 73.1/73.1/73.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 40 | y | no_workload | json | 7.11 | 5.80 | 8.17 | 0.818 | 1.150 | 0.711 | bmm | 73.6/73.7/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 42 | y | served | ring | 5.71 | 5.88 | 8.21 | 1.026 | 1.437 | 0.714 | bmm | 73.4/73.4/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 48 | y | served | ring | 5.76 | 6.16 | 8.30 | 1.065 | 1.445 | 0.737 | bmm | 74.1/74.1/74.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 50 | y | no_workload | json | 7.48 | 6.34 | 8.28 | 0.849 | 1.108 | 0.766 | bmm | 73.5/73.6/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 60 | y | served | ring | 5.94 | 6.46 | 8.42 | 1.084 | 1.417 | 0.765 | bmm | 74.2/74.2/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 70 | y | no_workload | json | 9.54 | 6.71 | 9.70 | 0.703 | 1.015 | 0.692 | bmm | 74.1/74.1/74.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 72 | y | served | ring | 6.42 | 6.75 | 9.67 | 1.046 | 1.514 | 0.691 | bmm | 74.2/74.2/74.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 80 | y | no_workload | json | 9.62 | 6.81 | 9.69 | 0.698 | 1.007 | 0.693 | bmm | 73.7/73.6/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 84 | y | served | ring | 6.60 | 6.89 | 11.72 | 1.043 | 1.779 | 0.586 | bmm | 74.0/74.0/74.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 90 | y | no_workload | json | 10.48 | 6.95 | 11.80 | 0.661 | 1.121 | 0.590 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 96 | y | served | ring | 6.85 | 7.13 | 11.81 | 1.045 | 1.723 | 0.607 | bmm | 73.7/73.7/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 100 | y | no_workload | json | 9.43 | 7.27 | 9.43 | 0.770 | 1.000 | 0.770 | bmm | 74.5/74.5/74.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 108 | y | served | ragged | 7.22 | 7.42 | 9.46 | 1.021 | 1.307 | 0.781 | bmm | 73.9/73.9/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 110 | y | no_workload | json | 9.48 | 7.38 | 9.48 | 0.781 | 0.999 | 0.781 | bmm | 74.5/74.5/74.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 120 | y | served | ragged | 7.20 | 7.63 | 9.70 | 1.062 | 1.349 | 0.787 | bmm | 74.3/74.3/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 130 | y | no_workload | json | 9.40 | 7.87 | 9.40 | 0.836 | 1.000 | 0.836 | bmm | 74.1/74.1/74.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 132 | y | served | ring | 7.68 | 7.85 | 9.45 | 1.027 | 1.236 | 0.830 | bmm | 73.3/73.3/73.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 140 | y | no_workload | json | 9.49 | 7.92 | 9.48 | 0.834 | 1.000 | 0.834 | bmm | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 144 | y | served | ring | 7.71 | 7.99 | 9.45 | 1.034 | 1.225 | 0.844 | bmm | 74.2/74.2/74.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 150 | y | no_workload | json | 9.53 | 8.36 | 9.53 | 0.877 | 1.000 | 0.877 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 156 | y | served | ring | 7.56 | 8.33 | 9.54 | 1.097 | 1.262 | 0.869 | bmm | 74.1/74.1/74.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 160 | y | no_workload | json | 9.50 | 8.26 | 9.51 | 0.868 | 1.001 | 0.868 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 168 | y | served | ring | 7.75 | 8.34 | 9.61 | 1.076 | 1.240 | 0.868 | bmm | 74.0/74.0/74.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 180 | y | served | ring | 8.04 | 8.28 | 9.79 | 1.032 | 1.220 | 0.846 | bmm | 74.4/74.4/74.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 192 | y | served | ring | 8.19 | 8.60 | 9.93 | 1.045 | 1.212 | 0.862 | bmm | 73.9/73.9/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,2304 | 200 | - | no_workload | json | 11.17 | 9.30 | 11.17 | 0.833 | 1.000 | 0.833 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 200; forge_ps: KeyError: 200 |
| 5120,2304 | 220 | - | no_workload | json | 11.38 | 9.45 | 11.39 | 0.828 | 1.000 | 0.828 | bmm | 74.1/74.1/74.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 220; forge_ps: KeyError: 220 |
| 5120,2304 | 240 | y | served | ragged | 9.39 | 9.32 | 11.76 | 0.996 | 1.252 | 0.796 | bmm | 74.0/74.0/74.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,8192 | 5 | - | no_workload | json | 10.24 | 9.52 | 10.36 | 0.910 | 1.011 | 0.900 | bmm | 71.7/71.7/71.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 5; forge_ps: KeyError: 5 |
| 5120,8192 | 6 | - | no_workload | ring | 9.92 | 9.01 | 10.72 | 0.936 | 1.087 | 0.861 | bmm | 72.6/72.6/72.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 6; forge_ps: KeyError: 6 |
| 5120,8192 | 10 | - | no_workload | json | 11.30 | 9.48 | 11.27 | 0.827 | 0.997 | 0.830 | bmm | 72.7/72.8/72.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 10; forge_ps: KeyError: 10 |
| 5120,8192 | 12 | - | no_workload | ring | 10.10 | 9.66 | 11.31 | 0.948 | 1.125 | 0.843 | bmm | 72.5/72.0/72.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 12; forge_ps: KeyError: 12 |
| 5120,8192 | 15 | - | no_workload | json | 11.60 | 10.14 | 11.52 | 0.865 | 0.993 | 0.871 | bmm | 73.3/73.3/73.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 15; forge_ps: KeyError: 15 |
| 5120,8192 | 18 | - | no_workload | ring | 10.62 | 12.12 | 11.51 | 1.122 | 1.076 | 1.044 | bmm | 73.6/73.7/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 18; forge_ps: KeyError: 18 |
| 5120,8192 | 20 | - | no_workload | json | 11.57 | 12.07 | 11.66 | 1.038 | 1.009 | 1.028 | bmm | 73.4/73.4/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 20; forge_ps: KeyError: 20 |
| 5120,8192 | 24 | - | no_workload | ring | 10.89 | 12.03 | 11.90 | 1.099 | 1.084 | 1.013 | bmm | 73.6/73.6/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 24; forge_ps: KeyError: 24 |
| 5120,8192 | 25 | - | no_workload | json | 11.96 | 12.02 | 11.95 | 1.008 | 1.002 | 1.006 | bmm | 72.5/72.5/72.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 25; forge_ps: KeyError: 25 |
| 5120,8192 | 30 | - | no_workload | ring | 11.13 | 12.18 | 12.26 | 1.089 | 1.096 | 0.994 | bmm | 73.2/73.1/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 30; forge_ps: KeyError: 30 |
| 5120,8192 | 35 | - | no_workload | json | 14.03 | 14.24 | 14.87 | 1.012 | 1.062 | 0.952 | bmm | 73.2/73.3/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 35; forge_ps: KeyError: 35 |
| 5120,8192 | 36 | - | no_workload | ring | 11.87 | 14.27 | 14.96 | 1.197 | 1.264 | 0.948 | bmm | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 36; forge_ps: KeyError: 36 |
| 5120,8192 | 40 | - | no_workload | json | 14.26 | 14.38 | 15.01 | 1.001 | 1.055 | 0.949 | bmm | 73.9/73.9/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 40; forge_ps: KeyError: 40 |
| 5120,8192 | 42 | - | no_workload | ring | 12.20 | 14.44 | 15.07 | 1.180 | 1.242 | 0.950 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 42; forge_ps: KeyError: 42 |
| 5120,8192 | 48 | - | no_workload | ring | 12.82 | 14.54 | 15.26 | 1.138 | 1.200 | 0.948 | bmm | 72.8/72.9/72.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 48; forge_ps: KeyError: 48 |
| 5120,8192 | 50 | - | no_workload | json | 14.76 | 14.66 | 15.34 | 0.982 | 1.038 | 0.946 | bmm | 73.4/73.5/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 50; forge_ps: KeyError: 50 |
| 5120,8192 | 60 | - | no_workload | ring | 13.74 | 14.87 | 15.59 | 1.085 | 1.144 | 0.949 | bmm | 73.3/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 60; forge_ps: KeyError: 60 |
| 5120,8192 | 70 | - | no_workload | json | 17.79 | 16.65 | 19.67 | 0.925 | 1.106 | 0.836 | bmm | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 70; forge_ps: KeyError: 70 |
| 5120,8192 | 72 | - | no_workload | row | 16.53 | 16.75 | 19.82 | 1.003 | 1.199 | 0.837 | bmm | 73.6/73.5/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 72; forge_ps: KeyError: 72 |
| 5120,8192 | 80 | - | no_workload | json | 18.11 | 16.96 | 20.02 | 0.916 | 1.102 | 0.832 | bmm | 73.2/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 80; forge_ps: KeyError: 80 |
| 5120,8192 | 84 | - | no_workload | row | 18.91 | 17.14 | 20.17 | 0.890 | 1.065 | 0.836 | bmm | 73.0/73.0/73.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 84; forge_ps: KeyError: 84 |
| 5120,8192 | 90 | - | no_workload | json | 18.83 | 17.44 | 20.33 | 0.906 | 1.079 | 0.840 | bmm | 73.2/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 90; forge_ps: KeyError: 90 |
| 5120,8192 | 96 | - | no_workload | row | 18.92 | 17.70 | 20.44 | 0.915 | 1.078 | 0.849 | bmm | 73.6/73.5/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 96; forge_ps: KeyError: 96 |
| 5120,8192 | 100 | - | no_workload | json | 19.27 | 20.01 | 20.52 | 1.036 | 1.060 | 0.977 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 100; forge_ps: KeyError: 100 |
| 5120,8192 | 108 | - | no_workload | row | 18.84 | 20.18 | 20.87 | 1.075 | 1.106 | 0.972 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 108; forge_ps: KeyError: 108 |
| 5120,8192 | 110 | - | no_workload | json | 19.98 | 20.17 | 20.75 | 1.006 | 1.035 | 0.971 | bmm | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 110; forge_ps: KeyError: 110 |
| 5120,8192 | 120 | - | no_workload | row | 19.56 | 20.40 | 21.07 | 1.043 | 1.074 | 0.971 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 120; forge_ps: KeyError: 120 |
| 5120,8192 | 130 | y | no_workload | json | 23.52 | 21.20 | 23.52 | 0.901 | 1.000 | 0.901 | bmm | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,8192 | 132 | y | served | ring | 20.50 | 21.12 | 23.56 | 1.032 | 1.151 | 0.897 | bmm | 73.0/73.0/73.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,8192 | 140 | y | no_workload | json | 23.89 | 21.20 | 23.88 | 0.889 | 0.999 | 0.889 | bmm | 73.2/73.2/73.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,8192 | 144 | y | served | ring | 20.05 | 21.23 | 24.38 | 1.058 | 1.218 | 0.869 | bmm | 73.0/73.0/73.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,8192 | 150 | y | no_workload | json | 24.46 | 21.13 | 24.42 | 0.866 | 1.000 | 0.867 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,8192 | 156 | y | served | ring | 20.49 | 21.22 | 24.67 | 1.040 | 1.206 | 0.862 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,8192 | 160 | - | no_workload | json | 25.17 | 21.06 | 25.19 | 0.839 | 1.001 | 0.838 | bmm | 73.3/73.3/73.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 160; forge_ps: KeyError: 160 |
| 5120,8192 | 168 | - | no_workload | ring | 20.11 | 21.34 | 22.84 | 1.063 | 1.136 | 0.936 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,8192 | 180 | - | no_workload | ring | 21.81 | 22.40 | 23.68 | 1.033 | 1.087 | 0.950 | bmm | 73.4/73.4/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 5120,8192 | 192 | - | no_workload | json | 24.12 | 22.99 | 24.11 | 0.954 | 1.000 | 0.954 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 192; forge_ps: KeyError: 192 |
| 5120,8192 | 200 | - | no_workload | json | 30.74 | 28.00 | 30.82 | 0.894 | 1.001 | 0.893 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 200; forge_ps: KeyError: 200 |
| 5120,8192 | 220 | - | no_workload | json | 31.92 | 27.66 | 31.85 | 0.869 | 1.000 | 0.869 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 220; forge_ps: KeyError: 220 |
| 5120,8192 | 240 | - | no_workload | row | 28.93 | 28.05 | 33.30 | 0.962 | 1.141 | 0.843 | bmm | 73.4/73.4/73.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 240; forge_ps: KeyError: 240 |
| 32768,1280 | 5 | y | no_workload | json | 9.65 | 8.17 | 9.64 | 0.861 | 0.999 | 0.862 | bmm | 72.8/72.8/72.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 6 | y | served | ring | 8.42 | 8.60 | 9.67 | 1.004 | 1.147 | 0.876 | bmm | 73.0/73.0/73.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 10 | y | no_workload | json | 9.13 | 8.20 | 9.15 | 0.918 | 1.002 | 0.916 | bmm | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 12 | y | served | ring | 8.62 | 8.76 | 9.13 | 0.996 | 1.061 | 0.939 | bmm | 73.6/73.6/73.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 15 | y | no_workload | json | 9.20 | 8.24 | 9.18 | 0.914 | 0.999 | 0.914 | bmm | 73.9/73.9/73.9 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 18 | - | not_qualified | ring | 8.86 | 9.25 | 9.29 | 1.038 | 1.047 | 0.991 | bmm | 74.1/74.1/74.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 20 | y | no_workload | json | 9.38 | 9.14 | 9.40 | 0.980 | 1.002 | 0.978 | bmm | 74.4/74.4/74.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 24 | y | served | ragged | 8.78 | 9.33 | 9.62 | 1.056 | 1.091 | 0.967 | bmm | 73.7/73.7/73.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 25 | y | no_workload | json | 9.68 | 9.22 | 9.67 | 0.955 | 1.000 | 0.955 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 30 | y | served | ragged | 8.93 | 9.38 | 9.98 | 1.044 | 1.115 | 0.937 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 35 | - | no_workload | json | 9.87 | 9.46 | 9.86 | 0.956 | 1.000 | 0.956 | bmm | 73.5/73.5/73.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 35; forge_ps: KeyError: 35 |
| 32768,1280 | 36 | - | no_workload | ragged | 9.55 | 9.49 | 9.78 | 0.985 | 1.014 | 0.971 | bmm | 73.8/73.8/73.8 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 40 | y | no_workload | json | 9.90 | 9.79 | 9.89 | 0.981 | 0.999 | 0.981 | bmm | 74.2/74.2/74.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 42 | - | no_workload | ragged | 9.64 | 9.54 | 9.97 | 0.994 | 1.031 | 0.964 | bmm | 74.7/74.7/74.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 48 | y | served | ragged | 9.77 | 9.89 | 10.31 | 0.999 | 1.049 | 0.952 | bmm | 74.7/74.7/74.7 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 50 | - | no_workload | json | 10.23 | 9.69 | 10.22 | 0.955 | 0.998 | 0.956 | bmm | 74.3/74.3/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 50; forge_ps: KeyError: 50 |
| 32768,1280 | 60 | - | no_workload | ragged | 10.12 | 10.00 | 10.55 | 0.992 | 1.044 | 0.950 | bmm | 74.0/74.0/74.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 70 | y | no_workload | json | 13.60 | 10.92 | 13.60 | 0.802 | 1.000 | 0.802 | bmm | 74.6/74.6/74.6 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 72 | y | served | ragged | 11.03 | 10.87 | 13.67 | 0.986 | 1.239 | 0.796 | bmm | 74.3/74.3/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 80 | y | no_workload | json | 13.83 | 11.12 | 13.83 | 0.807 | 1.000 | 0.806 | bmm | 74.4/74.4/74.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 84 | y | served | ragged | 11.24 | 11.33 | 14.04 | 1.008 | 1.248 | 0.808 | bmm | 74.2/74.2/74.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 90 | y | no_workload | json | 14.24 | 11.39 | 14.25 | 0.804 | 1.000 | 0.803 | bmm | 74.1/74.1/74.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 96 | y | served | ragged | 11.64 | 11.71 | 14.39 | 1.002 | 1.231 | 0.814 | bmm | 74.1/74.1/74.1 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 100 | y | no_workload | json | 14.59 | 12.04 | 14.60 | 0.822 | 1.000 | 0.822 | bmm | 74.2/74.2/74.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 108 | y | served | ragged | 11.90 | 12.11 | 14.84 | 1.016 | 1.248 | 0.814 | bmm | 74.4/74.4/74.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 110 | y | no_workload | json | 14.96 | 12.26 | 14.96 | 0.814 | 1.000 | 0.814 | bmm | 74.2/74.2/74.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 120 | y | served | ragged | 12.12 | 12.32 | 13.75 | 1.025 | 1.135 | 0.903 | bmm | 74.4/74.4/74.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 130 | y | no_workload | json | 17.60 | 14.67 | 17.58 | 0.833 | 0.999 | 0.834 | bmm | 74.4/74.4/74.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 132 | y | served | ragged | 13.25 | 14.72 | 17.79 | 1.105 | 1.342 | 0.823 | bmm | 74.3/74.3/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 140 | y | no_workload | json | 18.27 | 14.89 | 18.25 | 0.811 | 1.001 | 0.810 | bmm | 74.2/74.2/74.2 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 144 | y | served | ragged | 13.66 | 14.96 | 18.48 | 1.085 | 1.348 | 0.805 | bmm | 74.3/74.3/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 150 | y | no_workload | json | 17.65 | 15.06 | 17.65 | 0.855 | 1.001 | 0.854 | bmm | 74.3/74.3/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 156 | y | served | ragged | 14.08 | 15.22 | 17.68 | 1.075 | 1.255 | 0.857 | bmm | 74.0/74.0/74.0 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 160 | y | no_workload | json | 17.94 | 15.22 | 17.93 | 0.845 | 0.999 | 0.845 | bmm | 74.3/74.3/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 168 | y | served | ragged | 14.82 | 15.58 | 19.52 | 1.043 | 1.312 | 0.795 | bmm | 74.5/74.5/74.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 180 | y | served | ragged | 15.19 | 15.87 | 20.03 | 1.039 | 1.318 | 0.788 | bmm | 74.4/74.4/74.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 192 | y | served | ragged | 15.55 | 15.80 | 20.47 | 1.022 | 1.316 | 0.777 | bmm | 74.4/74.4/74.4 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
| 32768,1280 | 200 | - | no_workload | json | 18.65 | 17.49 | 18.68 | 0.933 | 1.001 | 0.932 | bmm | 74.5/74.5/74.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 200; forge_ps: KeyError: 200 |
| 32768,1280 | 220 | - | no_workload | json | 19.21 | 18.34 | 19.23 | 0.944 | 1.001 | 0.943 | bmm | 74.3/74.3/74.3 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:FAIL,forge_ps:FAIL | aklr_port: KeyError: 220; forge_ps: KeyError: 220 |
| 32768,1280 | 240 | y | served | ragged | 17.90 | 18.72 | 20.00 | 1.041 | 1.115 | 0.934 | bmm | 74.5/74.5/74.5 | forge:ok,aiter_ps:ok,aiter_plain:ok,aklr_port:ok,forge_ps:ok | - |
