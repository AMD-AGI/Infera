"""Profiles for host and device timing within a serving round."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PrefillStepProfile:
    """Measured dispatch cadence and non-collective GPU compute correction.

    The host issues successive layers while the device executes previous
    layers. Each layer waits for its submission and the preceding device
    work, which includes its blocking collectives. The dispatch term is the
    cadence of the limiting rank. Time a peer spends waiting for that rank
    is therefore never added again as collective service time.
    """

    launches_per_layer: float
    host_us_per_launch: float
    compute_scale: float
    attention_ns_per_score: float = 0.0

    def __post_init__(self):
        for field in ("launches_per_layer", "host_us_per_launch", "compute_scale"):
            value = getattr(self, field)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"prefill step profile {field} must be positive and finite")
        coeff = self.attention_ns_per_score
        if type(coeff) not in (int, float) or not math.isfinite(coeff) or coeff < 0:
            raise ValueError("prefill step profile attention_ns_per_score must be nonnegative and finite")

    def device_ms(
        self, compute_ms: float, collective_ms: float, attention_work: float = 0.0
    ) -> float:
        return compute_ms * self.compute_scale + collective_ms + attention_work * self.attention_ns_per_score / 1e6

    def wall_ms(
        self,
        layers: int,
        compute_ms: float,
        collective_ms: float,
        other_device_ms: float = 0.0,
        attention_work: float = 0.0,
    ) -> float:
        """Finish time for a two-stage pipeline of equal-cost layers."""
        device = self.device_ms(compute_ms, collective_ms, attention_work) + other_device_ms
        return self.wall_from_device_ms(layers, device)

    def wall_from_device_ms(self, layers: int, device_ms: float) -> float:
        host_layer = self.launches_per_layer * self.host_us_per_launch / 1000.0
        device_layer = device_ms / layers
        return host_layer + device_layer + (layers - 1) * max(host_layer, device_layer)


@dataclass
class EagerDispatchQueue:
    """Two in-flight batches sharing one host submitter and one GPU stream."""

    host_end_ms: float | None = None
    previous_gpu_start_ms: float = 0.0
    initial_lead_ms: float = 0.0

    def host_lead_ms(self, gpu_ready_ms: float, handoff_ms: float) -> float:
        if self.host_end_ms is None:
            return self.initial_lead_ms
        # Submitting the next batch needs the outputs two slots back.
        return gpu_ready_ms - (max(self.host_end_ms, self.previous_gpu_start_ms) + handoff_ms)

    def step_ms(
        self, gpu_ready_ms: float, host_ms: float, device_ms: float, layers: int, *, handoff_ms: float = 0.0
    ) -> float:
        host_start = gpu_ready_ms - self.host_lead_ms(gpu_ready_ms, handoff_ms)
        self.host_end_ms = host_start + host_ms
        self.previous_gpu_start_ms = gpu_ready_ms
        # The layers are in order on both resources. The last layer completes
        # when both the GPU workload and its host submission chain have drained.
        fill_ms = min(host_ms, device_ms) / layers
        end_ms = max(gpu_ready_ms + device_ms, host_start + max(host_ms, device_ms) + fill_ms)
        return end_ms - gpu_ready_ms

    def reset(self, graph_lead_ms: float = 0.0) -> None:
        self.host_end_ms = None
        self.initial_lead_ms = graph_lead_ms


@dataclass(frozen=True)
class GraphRoundProfile:
    """Runtime costs for colocated serving with full decode graphs and eager prefill.

    Capture sizes are per rank. The EP term is per doubling above EP2.
    """

    capture_sizes: tuple[int, ...]
    decode_padding_fraction: float = 0.0
    decode_dp_context_floor_tokens: int = 0
    decode_ms: float = 0.0
    decode_ep_ms: float = 0.0
    mixed_ms: float = 0.0
    mixed_prefill_token_us: float = 0.0
    mixed_remote_token_us: float = 0.0
    mixed_extra_prefill_ms: float = 0.0
    mixed_tp_dp_host_us_per_launch: dict[int, float] | None = None
    eager_host_scale: float = 1.0
    eager_device_scale: float | None = None
    eager_after_graph_lead_ms: float = 0.0
    eager_handoff_ms: float = 0.0
    eager_tp_dp_device_us_per_token: dict[int, float] | None = None
    one_token_prefill_decode_graph: bool = False
    post_mixed_ms: float = 0.0

    def __post_init__(self):
        sizes = tuple(self.capture_sizes)
        if not sizes or any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError("graph round capture sizes must be positive integers")
        if tuple(sorted(set(sizes))) != sizes:
            raise ValueError("graph round capture sizes must be strictly increasing")
        object.__setattr__(self, "capture_sizes", sizes)
        if type(self.decode_dp_context_floor_tokens) is not int or self.decode_dp_context_floor_tokens < 0:
            raise ValueError("graph round context floor must be a nonnegative token count")
        for field in (
            "decode_padding_fraction", "decode_ms", "decode_ep_ms", "mixed_ms",
            "mixed_prefill_token_us", "mixed_remote_token_us", "mixed_extra_prefill_ms", "post_mixed_ms",
        ):
            value = getattr(self, field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"graph round profile {field} must be finite")
        if not 0 <= self.decode_padding_fraction <= 1 or self.post_mixed_ms < 0:
            raise ValueError("graph round padding fraction must be in [0, 1] and post-mixed time nonnegative")
        for field in ("eager_host_scale", "eager_device_scale"):
            value = getattr(self, field)
            if field == "eager_device_scale" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"graph round {field} must be positive and finite")
        for field in ("eager_after_graph_lead_ms", "eager_handoff_ms"):
            value = getattr(self, field)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"graph round {field} must be nonnegative and finite")
        for field in ("mixed_tp_dp_host_us_per_launch", "eager_tp_dp_device_us_per_token"):
            by_ep = getattr(self, field)
            if by_ep is None:
                continue
            rates = {int(ep): rate for ep, rate in by_ep.items()}
            if any(
                ep <= 1 or type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
                for ep, rate in rates.items()
            ):
                raise ValueError(f"{field} needs an EP degree and a positive finite time")
            object.__setattr__(self, field, rates)

    def padded_batch(self, rank_batch: list[int]) -> int | None:
        largest = max(rank_batch)
        # DP agrees on a common graph size. Padding on a lone engine has
        # different work: this profile models the shared EP padding increment.
        count = next((size for size in self.capture_sizes if size >= largest), None)
        if count is None:
            return None
        return len(rank_batch) * count if len(rank_batch) > 1 else largest

    def decode_round_ms(
        self, regular_ms: float, padded_ms: float, ep_doublings: float, after_mixed: bool
    ) -> float:
        pad_ms = self.decode_padding_fraction * max(0.0, padded_ms - regular_ms)
        runtime_ms = self.decode_ms + self.decode_ep_ms * ep_doublings
        reentry_ms = self.post_mixed_ms if after_mixed else 0.0
        return max(0.0, regular_ms + pad_ms + runtime_ms + reentry_ms)

    def mixed_round_ms(
        self, regular_ms: float, prefill_tokens: int, max_rank_tokens: int,
        shared_prefill_rank: bool,
    ) -> float:
        remote_tokens = prefill_tokens - max_rank_tokens
        eager_ms = (
            self.mixed_ms
            + (self.mixed_prefill_token_us * max_rank_tokens + self.mixed_remote_token_us * remote_tokens) / 1000.0
        )
        if shared_prefill_rank:
            eager_ms += self.mixed_extra_prefill_ms
        return max(0.0, regular_ms + eager_ms)
