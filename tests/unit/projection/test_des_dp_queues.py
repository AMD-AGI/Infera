"""Rank-local admission with one shared expert-parallel round."""
from types import SimpleNamespace

from infera.projection.core.projection.inference_projection import des
from infera.projection.core.projection.training_config import InferenceRequestConfig


def test_dp_round_cannot_use_other_rank_slots_or_tokens():
    resident = des._Req(0, 0, 1024, 2, prefill_done=True, dp_rank=0)
    blocked = des._Req(1, 0, 1024, 2, dp_rank=0)
    admitted = des._Req(2, 0, 1024, 2, dp_rank=1)

    batch, new = des._schedule_dp_round(
        [blocked, admitted],
        [resident],
        ranks=2,
        max_running=2,
        rank_limit=1,
        previous_retired=[],
        rank_budget=1024,
        rank_kv_limit=None,
        admit_cap=2,
        schedule_tokens=lambda request, budget: min(1 if request.prefill_done else 1024, budget),
    )
    assert new == {2}
    assert [(r.idx, tokens) for r, tokens, _, _ in batch] == [(0, 1), (2, 1024)]


def test_dp_lookahead_admission_cannot_see_unprocessed_output():
    retired = des._Req(0, 0, 128, 2, prefill_done=True, dp_rank=0)
    waits_on_output = des._Req(1, 0, 128, 2, dp_rank=0)
    other_rank = des._Req(2, 0, 128, 2, dp_rank=1)

    batch, new = des._schedule_dp_round(
        [waits_on_output, other_rank],
        [],
        ranks=2,
        max_running=2,
        rank_limit=1,
        previous_retired=[retired],
        rank_budget=128,
        rank_kv_limit=None,
        admit_cap=2,
        schedule_tokens=lambda request, budget: min(request.prompt_len, budget),
    )
    assert new == {2}
    assert [r.idx for r, _, _, _ in batch] == [2]


class _Cost:
    def __init__(self, cfg):
        self.cfg = cfg

    def decode_step_latency_ms(self, *args):
        return 1.0

    def mixed_step_latency_ms(self, *args, **kwargs):
        return 2.0


def test_des_uses_rank_caps_for_open_replay(tmp_path):
    path = tmp_path / "arrivals.csv"
    path.write_text("arrival,isl,osl\n0,128,2\n0,128,2\n")
    cfg = SimpleNamespace(
        request_config=InferenceRequestConfig(
            input_seq_len=128, output_seq_len=2, max_concurrency=2,
            max_num_seqs=1, max_num_batched_tokens=128,
        ),
        model_parallel_config=SimpleNamespace(
            attention_data_parallel_size=2, expert_model_parallel_size=2,
        ),
    )
    result = des.run_des(
        cfg, _Cost(cfg), arrival_model="deterministic", rate_per_s=0, workload_file=str(path),
        dp_local_queues=True, record_steps=True, warmup_frac=0,
    )["point"]

    assert result.num_requests == 2
    assert result.steps[0]["num_prefill_reqs"] == 2
    assert {r["dp_rank"] for r in result.steps[0]["requests"]} == {0, 1}


def test_dummy_rank_sees_arrivals_from_the_previous_shared_round(monkeypatch):
    class RecordedRouter(des._DPRouter):
        def enqueue(self, request, arrival_ms):
            rank = (0, 1, 0)[request.idx]
            request.dp_rank = rank
            request.dp_ready_ms = arrival_ms
            self.counts[rank] += 1
            self.own[0][rank] += 1
            self.assignments[request.idx] = 0

    monkeypatch.setattr(des, "_DPRouter", RecordedRouter)
    cfg = SimpleNamespace(
        request_config=InferenceRequestConfig(
            input_seq_len=128, output_seq_len=4, max_concurrency=4,
            max_num_seqs=2, max_num_batched_tokens=256,
        ),
        model_parallel_config=SimpleNamespace(
            attention_data_parallel_size=2, expert_model_parallel_size=2,
        ),
    )
    result = des.simulate_once(
        cfg, _Cost(cfg), rate_per_s=0, arrivals=[0, 1, 1.1],
        dp_local_queues=True, record_steps=True, warmup_frac=0,
    )
    batch = result.steps[1]["requests"]
    assert {(r["request_id"], r["phase"]) for r in batch} == {(0, "decode"), (1, "prefill")}
    assert any(r["request_id"] == 2 and r["phase"] == "prefill" for r in result.steps[2]["requests"])
