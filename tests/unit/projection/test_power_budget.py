"""Serving deployments planned against a power budget."""

import math

from infera.projection.core.projection.power.budget import (
    PoolPoint,
    evaluate,
    it_power_w,
    plan,
    ttft_at,
    ttft_utilization_limit,
    uniform_cap_for,
)
from infera.projection.core.projection.power.cost import CostModel
from infera.projection.core.projection.power.infrastructure import InfraConfig

INFRA = InfraConfig()


def prefill(cap, rate=50_000.0, latency=100.0, busy=None):
    return PoolPoint(
        "prefill", "tp8", 8, cap, rate, latency, busy if busy is not None else cap, 150.0
    )


def decode(cap, rate=2_000.0, latency=30.0, busy=None):
    return PoolPoint(
        "decode",
        "tp8b64",
        8,
        cap,
        rate,
        latency,
        busy if busy is not None else min(cap, 700.0),
        150.0,
    )


def test_the_utilization_limit_meets_the_ttft_objective_exactly():
    u = ttft_utilization_limit(100.0, 400.0, 0.99)
    assert math.isclose(ttft_at(100.0, u), 400.0)
    assert ttft_utilization_limit(500.0, 400.0, 0.9) == 0.0
    assert ttft_utilization_limit(1.0, 400.0, 0.9) == 0.9


def test_the_output_rate_is_set_by_the_weaker_pool():
    dep = evaluate(
        prefill(1400),
        decode(1400),
        1,
        1,
        isl=1024,
        osl=1024,
        ttft_slo_ms=2000,
        tpot_slo_ms=50,
        infra=INFRA,
    )
    assert dep.feasible and math.isclose(dep.goodput_tps, 2000.0)
    assert 0 < dep.prefill_utilization < 1


def test_a_deployment_over_the_budget_or_the_tpot_objective_has_no_goodput():
    over = evaluate(
        prefill(1400),
        decode(1400),
        1,
        1,
        isl=1024,
        osl=1024,
        ttft_slo_ms=2000,
        tpot_slo_ms=50,
        infra=INFRA,
        budget_w=1000.0,
    )
    slow = evaluate(
        prefill(1400),
        decode(1400, latency=80.0),
        1,
        1,
        isl=1024,
        osl=1024,
        ttft_slo_ms=2000,
        tpot_slo_ms=50,
        infra=INFRA,
    )
    assert not over.feasible and over.goodput_tps == 0 and "budget" in over.reason
    assert not slow.feasible and "TPOT" in slow.reason


def test_capping_the_decode_pool_where_it_costs_nothing_buys_more_replicas():
    budget = it_power_w([(64, 1400.0)], INFRA)
    uncapped = plan(
        [prefill(1400)],
        [decode(1400)],
        isl=1024,
        osl=1024,
        ttft_slo_ms=2000,
        tpot_slo_ms=50,
        budget_w=budget,
        infra=INFRA,
    )
    shifted = plan(
        [prefill(1400)],
        [decode(1400), decode(700)],
        isl=1024,
        osl=1024,
        ttft_slo_ms=2000,
        tpot_slo_ms=50,
        budget_w=budget,
        infra=INFRA,
    )
    assert shifted.decode.cap_w == 700
    assert shifted.goodput_tps > uncapped.goodput_tps
    assert shifted.provisioned_it_w <= budget


def test_a_cap_that_buys_nothing_is_not_taken():
    budget = it_power_w([(64, 1400.0)], INFRA)
    dep = plan(
        [prefill(700), prefill(1400)],
        [decode(700), decode(1400)],
        isl=1024,
        osl=1024,
        ttft_slo_ms=2000,
        tpot_slo_ms=50,
        budget_w=budget,
        infra=INFRA,
        max_gpus=64,
    )
    assert dep.decode.cap_w == 1400 and dep.prefill.cap_w == 1400


def test_the_fleet_bounds_the_plan():
    budget = it_power_w([(512, 1400.0)], INFRA)
    dep = plan(
        [prefill(1400)],
        [decode(700)],
        isl=1024,
        osl=1024,
        ttft_slo_ms=2000,
        tpot_slo_ms=50,
        budget_w=budget,
        infra=INFRA,
        max_gpus=64,
    )
    assert dep.gpus <= 64


def test_tokens_per_dollar_needs_a_cost_model_and_prefers_fewer_gpus():
    budget = it_power_w([(512, 1400.0)], INFRA)
    kw = dict(isl=1024, osl=1024, ttft_slo_ms=2000, tpot_slo_ms=50, budget_w=budget, infra=INFRA)
    try:
        plan([prefill(1400)], [decode(700)], objective="tokens_per_usd", **kw)
        raise AssertionError("expected a ValueError")
    except ValueError:
        pass
    cost = CostModel.from_dict({"gpu_hour_usd": 2.0, "electricity_usd_per_kwh": 0.1}, pue=1.3)
    fast = plan([prefill(1400)], [decode(700)], cost=cost, **kw)
    cheap = plan(
        [prefill(1400)],
        [decode(700, rate=2_000.0), decode(700, rate=1_000.0, latency=10.0)],
        objective="tokens_per_usd",
        cost=cost,
        **kw,
    )
    assert fast.tokens_per_usd > 0 and cheap.tokens_per_usd >= fast.tokens_per_usd


def test_the_uniform_cap_spends_the_budget():
    budget = it_power_w([(64, 1000.0)], INFRA)
    cap = uniform_cap_for(budget, 64, INFRA, 400.0, 1400.0)
    assert math.isclose(cap, 1000.0, rel_tol=1e-6)


def test_the_plan_matches_an_exhaustive_search_over_replica_counts():
    pre = [
        PoolPoint("prefill", "tp2", 2, 1000.0, 9_000.0, 120.0, 1000.0, 150.0),
        PoolPoint("prefill", "tp8", 8, 1400.0, 52_000.0, 60.0, 1400.0, 150.0),
    ]
    dec = [
        PoolPoint("decode", "tp1b64", 1, 700.0, 1_300.0, 40.0, 650.0, 150.0),
        PoolPoint("decode", "tp4b128", 4, 900.0, 6_100.0, 35.0, 800.0, 150.0),
    ]
    kw = dict(isl=2048, osl=512, ttft_slo_ms=1500, tpot_slo_ms=50, infra=INFRA)
    for fraction in (1.0, 0.7, 0.45):
        budget = it_power_w([(64, 1400.0)], INFRA) * fraction
        best = 0.0
        for p in pre:
            for d in dec:
                for npr in range(1, 64 // p.gpus + 1):
                    for nd in range(1, (64 - npr * p.gpus) // d.gpus + 1):
                        dep = evaluate(p, d, npr, nd, budget_w=budget, **kw)
                        best = max(best, dep.goodput_tps)
        got = plan(pre, dec, budget_w=budget, max_gpus=64, **kw)
        assert math.isclose(got.goodput_tps, best, rel_tol=1e-9)
