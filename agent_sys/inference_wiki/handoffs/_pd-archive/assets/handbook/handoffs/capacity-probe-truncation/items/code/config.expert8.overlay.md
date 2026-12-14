# Overlay config.json key diffs (model config.json -> overlay), GLM-5.2-MXFP4

expert8 (mounted over ${MODEL_DIR}/config.json on the reduced leg only):

    ep_size : 1 -> 4
    n_routed_experts : 256 -> 8
    synthetic_expert8 : <absent> -> true

The model already has num_experts_per_tok 8, n_group 1, topk_group 1, scoring_func sigmoid (asserted by the patch).
The 2026-09 standalone kit also set index_share_for_mtp_iteration=false in its overlay; in the 2026-10 runs that was
passed via --json-model-override-args on the launch line instead.

expert128 (prefill leg only):

    n_routed_experts : 256 -> 128
    synthetic_keep_experts : <absent> -> 128
