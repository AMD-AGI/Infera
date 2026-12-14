# items/code

## ckpt_inventory.py
What: header-only safetensors inventory (bytes and dtypes per weight category, target vs draft, per-rank estimate
at a given EP). Why: intake steps C2/C3 without loading weights or holding a GPU. How:
`python3 ckpt_inventory.py ${MODEL_DIR} --ep 4 --json ${WORK}/intake/ckpt.json`; edit CATEGORIES for the new model's
tensor names. Generalized from the campaign's GLM-5.2 accounting script (bytes only); the dtype column and the
per-rank line are additions (the per-rank line assumes routed experts split by EP and everything else replicated, as
under attention-DP). Output is checkpoint bytes, not VRAM. Tested only on a synthetic header in this write-up.

## nextn-shared-experts-fusion.patch
What: one class attribute so the GLM-5.2 NextN draft gets shared-experts fusion like the target. Why: SGLang's model
config rewrites the draft's `architectures[0]` to `GlmMoeDsaForCausalLMNextN`; the class inherited
`DeepseekV3ForCausalLMNextN`'s `fused_shared_experts_architecture`, so the name compare in
`deepseek_v2.py::shared_experts_fusion_disable_reason` never matched and the gate returned a reason string (one log
line, no error). How it was applied: an idempotent in-container applier that anchors on the class statement via a
regex, exits non-zero if the marker line is missing afterwards, baked into a thin image layer; verified by importing
the class with a GPU attached (a build-time import fails without a GPU because a kernel module probes the device at
import) and by the decode log: `Shared experts fusion optimization enabled` x2, `Config does not support fused shared
expert(s)` x0, draft weights 6.90 -> 6.92 GB. Measured effect: none established (see README runs table).
For a new model the transferable part is the check, not the patch: diff target vs draft startup lines.
