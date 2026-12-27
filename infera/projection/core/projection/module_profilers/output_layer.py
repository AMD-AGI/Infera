###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################


from infera.projection.core.projection.base_module_profiler import BaseModuleProfiler


class OutputLayerProfiler(BaseModuleProfiler):
    def __init__(self, config, sub_profilers=None):
        super().__init__(config, sub_profilers)
        self.module = None  # Will be set during benchmarking
        self._cached_results = None  # Cache for (forward_time, activation_memory)
        self._cache_key = None  # Cache key (batch_size, seq_len)
        self._gemm_backend = None  # Optional: GEMM simulation backend

    def set_module(self, module):
        """Set the actual module for benchmarking."""
        self.module = module
        # Invalidate cache when module changes
        self._cached_results = None
        self._cache_key = None

    def set_gemm_backend(self, backend):
        """Set a GEMM simulation backend for simulated profiling."""
        self._gemm_backend = backend
        self._cached_results = None
        self._cache_key = None

    def estimated_num_params(self, rank: int | None = None) -> int:
        return self.config.model_config.padded_vocab_size * self.config.model_config.hidden_size

    def estimated_activation_memory(self, batch_size: int, seq_len: int) -> int:
        return (
            batch_size
            * seq_len
            // self.config.model_parallel_config.tensor_model_parallel_size
            // self.config.model_parallel_config.context_model_parallel_size
            * self.config.model_config.padded_vocab_size
            * 2
        )  # bf16

    def _get_simulated_results(self, batch_size: int, seq_len: int) -> tuple[float, int]:
        """Simulate output layer using GEMM backend (vocab projection GEMM)."""
        tp_size = self.config.model_parallel_config.tensor_model_parallel_size
        cp_size = self.config.model_parallel_config.context_model_parallel_size
        batch_tokens = max(1, batch_size * seq_len // tp_size // cp_size)
        hidden_size = self.config.model_config.hidden_size
        vocab_size = self.config.model_config.padded_vocab_size
        if getattr(self.config.model_config, "lm_head_vocab_parallel", False):
            # The head is sharded over the vocabulary, not the rows: a rank
            # projects every row onto its ``vocab / tp`` slice of the weights.
            batch_tokens = max(1, batch_size * seq_len // cp_size)
            vocab_size = max(1, vocab_size // max(1, tp_size))

        # Output projection GEMM fwd: [batch_tokens, hidden_size] x [hidden_size, vocab_size]
        fwd_result = self._gemm_backend.simulate_gemm(
            m=batch_tokens,
            n=vocab_size,
            k=hidden_size,
            dtype="bf16",
        )
        fwd_time = fwd_result.forward_time_ms

        activation_memory = self.estimated_activation_memory(batch_size, seq_len)
        return (fwd_time, activation_memory)

    def _get_benchmark_results(self, batch_size: int, seq_len: int) -> tuple[float, int]:
        """Get or compute benchmark results (cached)."""
        cache_key = (batch_size, seq_len)

        if self._cached_results is None or self._cache_key != cache_key:
            if self._gemm_backend is not None:
                self._cached_results = self._get_simulated_results(batch_size, seq_len)
            else:
                # Context parallel / Sequence parallel adjustment
                cp_size = self.config.model_parallel_config.context_model_parallel_size
                # Effective sequence length per rank if CP is used
                slen_per_cp = seq_len // cp_size

                # Imported here, not at module scope: this pulls in torch, which costs
                # ~0.66 s and is only needed to benchmark on a real GPU. A simulate-only
                # projection should not pay for it -- Hyperloom spawns one process per
                # config, where that import dwarfed the ~28 ms the projection takes.
                from .utils import benchmark_layer

                self._cached_results = benchmark_layer(
                    self.module,
                    [
                        (slen_per_cp, batch_size, self.config.model_config.hidden_size),
                    ],
                )
            self._cache_key = cache_key
        return self._cached_results

    def measured_forward_time(self, batch_size: int, seq_len: int) -> float:
        forward_time, _ = self._get_benchmark_results(batch_size, seq_len)
        return forward_time

    def measured_activation_memory(self, batch_size: int, seq_len: int) -> int:
        _, activation_memory = self._get_benchmark_results(batch_size, seq_len)
        return activation_memory
