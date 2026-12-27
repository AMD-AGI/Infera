# Null control for a same-GPU ABA (12-14 18:50, pr_aba2.sh): all three phases run the image as shipped (no files, no
# switches), so its "B vs mean A" is what the machine alone does to the b phase. Run on the other pair of GPUs of an
# anomaly rerun: the PR's shift minus this one separates the PR from machine-wide changes that hit both pairs at once
# (both pairs' b phases run at the same time). OVL is only read for overlay.md5.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72389-44d
PR_FILES=()
