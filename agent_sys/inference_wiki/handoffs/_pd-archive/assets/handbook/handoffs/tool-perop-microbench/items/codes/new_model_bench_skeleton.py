# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Skeleton of the PER-MODEL parts of a tool-2 port (<new>/model_bench.py).

OURS, NOT RUN. Derived by code-read from the teammate's glm52 and deepseekv4 ports
(AKLR main 33689332). Start by copying glm52/model_bench.py and replacing exactly the
pieces below; keep sglang_bench.py / kernel_breakdown.py / main.py shared.

Order of work for a new model (each step names the check that tells you it is right):
  1. layer_kind()       -> Layers.describe() counts match the HF config (and any per-layer
                           variant: indexer on/off, compression ratio, linear vs full attention).
  2. TREE / _ATTR       -> Coverage section lists only modules you expect fused kernels to bypass.
  3. ambient state      -> replaying `attn` and `mlp` alone gives no phantom collective
                           (compare parent row vs the full forward / layer count).
  4. randomize_kv()     -> every KV / state sub-pool is filled; sparse top-k selects on content.
  5. memory section     -> the bench refuses a CONC x ISL that the pools cannot hold, naming the pool.
  6. external check     -> step time vs server median ITL at the same shape (+5..7 % prior).
"""

import torch

# ---- 1. layer kinds: read them off the built model, never hard-code layer ids ----


def layer_kind(layer) -> str:
    """Group layers whose per-layer cost is the same; one representative per kind is timed.

    GLM-5.2: "moe"/"dense" + "+indexer" when not self_attn.skip_topk (3 kinds over 78 layers).
    DeepSeek-V4: "moe" + "+hash" + f"+c{compress_ratio}" + "+indexer" on c4.
    Kimi-K3: "moe+kda" / "moe+mla" / "dense+kda"; plus a per-residual-depth `layer` row,
    because a residual snapshot every 12 layers makes cost depend on position.
    """
    attn, mlp = layer.self_attn, layer.mlp
    kind = "moe" if hasattr(mlp, "experts") else "dense"
    # Replace with the new model's real per-layer variants (attention type, sparse selector, window).
    if getattr(
        attn, "has_sparse_selector", False
    ):  # placeholder attribute name: read the model code
        kind += "+selector"
    return kind


class Layers:
    def __init__(self, model_runner):
        self.layers = model_runner.model.model.layers
        # Excludes any nextn / MTP draft layer past the end of the stack.
        self.n_all = model_runner.model_config.hf_config.num_hidden_layers
        self.kinds: dict[str, list[int]] = {}
        for i in range(self.n_all):
            self.kinds.setdefault(layer_kind(self.layers[i]), []).append(i)

    @property
    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.kinds.items()}


# ---- 2. op tree: attribute paths of the modules to hook, by depth ----
# Depth-2 rows are leaves; each depth-1 parent also gets a `<rest>` row = parent - children.
TREE = [
    ("layer", 0),
    ("input_layernorm", 1),
    ("attn", 1),
    ("attn.q_proj", 2),  # replace with the new model's projection module names
    ("attn.o_proj", 2),
    ("attn.<rest>", 2),
    ("post_attention_layernorm", 1),
    ("mlp", 1),
    ("mlp.gate", 2),
    ("mlp.experts", 2),
    ("mlp.shared_experts", 2),
    ("mlp.<rest>", 2),
    ("layer.<rest>", 1),
]
_ATTR = {"attn": "self_attn"}
# Hook the logits processor, not lm_head (it reads the head weight directly).
GLOBAL_OPS = ("embed_tokens", "norm", "logits")

# ---- 3. ambient forward state the ops read without taking it as an argument ----
# GLM-5.2 / DeepSeek-V4: AttentionInputs (re-built fresh per call: it caches the qkv latent)
# and the scoped MLP flags (fuse_mlp_allreduce, mlp_reduce_scatter).
# Kimi-K3 also stashes per-module attributes and residual banks. Grep the decoder layer's
# forward for reads of module attributes, context vars and forward-context fields.
MLP_FLAGS = ("fuse_mlp_allreduce", "mlp_reduce_scatter")

# ---- 4. fake state: valid random content in every pool, no prefill forward ----


def _fill(buf: torch.Tensor) -> None:
    """Random bytes below 0x7C: no fp8 Inf/NaN (the teammate's rule for fp8_e4m3 KV)."""
    raw = buf.view(torch.uint8)
    raw.copy_(torch.randint(0, 0x7C, raw.shape, dtype=torch.uint8, device=raw.device))


def randomize_kv(model_runner) -> None:
    """Fill every KV/state sub-pool the new model allocates.

    GLM-5.2: latent KV + DSA index K (+ fp32 scales uniform(0.5, 2.0)).
    DeepSeek-V4: swa_kv_pool, c4_kv_pool, c128_kv_pool, c4_indexer_kv_pool.
    Kimi-K3: MLA KV pool + KDA recurrent-state pool.
    """
    pool = model_runner.token_to_kv_pool
    for name in dir(pool):  # replace with the explicit buffer list of the new pool class
        buf = getattr(pool, name, None)
        if isinstance(buf, torch.Tensor) and buf.is_cuda and buf.numel() > 0:
            _fill(buf)
