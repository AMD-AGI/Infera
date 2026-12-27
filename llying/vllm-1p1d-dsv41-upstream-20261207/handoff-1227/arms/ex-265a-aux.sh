# ex-265a-aux (12-25): arms/ex-265a.sh (the 12-18 example image) plus vllm#72381's VLLM_AUX_STREAM_HIGH_PRIORITY=1 on both legs,
# the one launch setting u16 / T4R had and the example did not. The entry mounts the two patched files (EXTRA_MOUNTS,
# overlay/aux72381-ex: the PR's diff on the image's own tree 69e35f4604f6).
IMAGE=infera-vllm-dsv41:265a27ab5f87-n44d15cc4-m44d15cc4-p44d1ff7c
IMAGE_TAR_X=/shared_nfs/liyingli/images/${IMAGE//[:\/]/_}.tar
SP=/usr/local/lib/python3.14/dist-packages
P_ENV_X+=(VLLM_AUX_STREAM_HIGH_PRIORITY=1) D_ENV_X+=(VLLM_AUX_STREAM_HIGH_PRIORITY=1)
