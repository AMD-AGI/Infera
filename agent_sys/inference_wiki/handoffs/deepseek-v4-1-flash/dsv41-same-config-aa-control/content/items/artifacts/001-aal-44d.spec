# A/A control on nightly 44d15cc43 (12-14, cluster A, pr_ab5.sh): both arms run the image as shipped (no PR files); the
# second arm starts 90 s later, as in every PR round. Measures the arm bias and the spread of each workload.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=${WIKI_PATH_001}
PR_FILES=()
WORKLOADS="prefill decode decode512 gsm8k"
