"""Write the kernel-less fused_moe@1.0 schema of DSv4.1-Flash's EP4 decode experts (run from the AKLR checkout)."""
import sys
from pathlib import Path

from aklr.core.contract import spec
from aklr.core.contract.spec import PointSpec
from aklr.core.platform.device import DeviceTarget
from aklr.plugins.aiter.provider.fused_moe.contract import FUSED_MOE

# 0.5.23 decode CUDA-graph buckets with speculative decoding, B <= 40 (cuda_graph_hook.py:518-525),
# x 6 DSpark verify rows (block 5 + 1) x 4 DP-attention ranks gathered at the bucket (MAX_LEN padding)
BUCKETS = list(range(1, 9)) + list(range(10, 33, 2)) + [40]
ROWS = [4 * 6 * b for b in BUCKETS]

point = PointSpec(
    contract_id="fused_moe@1.0",
    axes={"n_tokens": ROWS[0], "model_dim": 5120, "n_experts": 96, "topk": 6, "inter_dim": 2304,
          "global_experts": 384},
    dtypes={"hidden_states": "bfloat16", "w1": "float4_e2m1", "w2": "float4_e2m1", "topk_weights": "float32",
            "topk_ids": "int32", "w1_scale": "float8_e8m0", "w2_scale": "float8_e8m0", "expert_mask": "int32",
            "num_local_tokens": None, "out": "bfloat16"},
    attrs={"activation": "silu", "quant_type": "per_1x32", "doweight_stage1": False, "gate_mode": "interleave",
           "has_expert_mask": True, "has_num_local_tokens": False, "has_swiglu_limit": True, "act_quant": 4},
    layout_variant_name="gate_up_interleaved",
)
FUSED_MOE.check_point(point)
workloads = [FUSED_MOE.workload_for(point.model_copy(update={"axes": {**point.axes, "n_tokens": r}}),
                                    {"swiglu_limit": 10.0}) for r in ROWS]
kernel = spec.KernelSpec(language="flydsl", targets=DeviceTarget.normalize_targets(
    [DeviceTarget(arch="gfx950", hardware="MI355X")]), entry_point="kernel.py::run", sources=())
narrowed = FUSED_MOE.narrow(point, workloads=workloads, kernel=kernel)
root = Path("aklr/plugins/aiter/provider/fused_moe")
path = root / narrowed.relative_path()
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(narrowed.schema_text())
print(path, len(ROWS), ROWS)
