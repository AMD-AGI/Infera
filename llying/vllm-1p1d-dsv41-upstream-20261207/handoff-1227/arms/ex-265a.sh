# ex (12-18): the Infera example kit (kit-ex 265a27ab5, branch llying/ex-dsv41-upstream): engine/leg.sh RECIPE=agentx
# (default) carries every flag and opt-in of the recipe, so the arm only names the image: nightly-44d15cc43 + vLLM
# 44d15cc43 + vllm-prs.txt (30 PR commits, the PRs' heads of 12-14..12-17), built by build_image.sh (scripts/build_ex_image.sbatch).
# Run with pipeline_ex.sh (QL_PIPELINE), which leaves the UMBP pool to the kit.
IMAGE=infera-vllm-dsv41:265a27ab5f87-n44d15cc4-m44d15cc4-p44d1ff7c
IMAGE_TAR_X=/shared_nfs/liyingli/images/${IMAGE//[:\/]/_}.tar
SP=/usr/local/lib/python3.14/dist-packages
