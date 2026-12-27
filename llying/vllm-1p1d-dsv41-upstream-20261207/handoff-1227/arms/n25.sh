# n25 (12-25): the Infera example kit on vLLM main 22b45754a (kit-n1225 fe674eb79f68, branch llying/ex-dsv41-n1225): the 12-25 nightly,
# the recipe's PRs re-based on it (14 commits), 4 GiB amd-kernels serving transient, no _unsorted MoE kernels. Every flag is in
# the kit's engine/leg.sh (RECIPE=agentx); the arm only names the image (scripts/build_n1225_image.sbatch).
IMAGE=infera-vllm-dsv41:fe674eb79f68-n22b45754-m22b45754-p97ee63ac
IMAGE_TAR_X=/shared_nfs/liyingli/images/${IMAGE//[:\/]/_}.tar
SP=/usr/local/lib/python3.14/dist-packages
