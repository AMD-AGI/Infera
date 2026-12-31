"""Queue-metric rules: bucket quantiles, measured zero counts and vLLM crossing rates."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

from metrics_sampler import VLLM_LABELED, sample_metrics  # noqa: E402
from vllm_metrics import analyze, histogram_quantiles  # noqa: E402

GAUGE_HEADER = "Endpoint,Type,Metric,engine,avg\n"
HISTOGRAM_HEADER = "Endpoint,Type,Metric,engine,count,sum,count_rate,buckets\n"
MAPPING = {
    "boundary": {"window": "test"},
    "endpoints": {
        "P": {"role": "p", "ranks": ["0", "1"]},
        "D": {"role": "d", "ranks": ["0", "1"]},
    },
}


def signals(report):
    return {row["signal"]: row for row in report["observations"]}


def export(tmp_path, histograms, gauges=""):
    source = tmp_path / "server_metrics_export.csv"
    source.write_text((GAUGE_HEADER + gauges if gauges else "") + HISTOGRAM_HEADER + histograms)
    return source


def buckets(layout, count):
    return ("P/0", {"buckets": layout, "count": str(count)})


def test_zero_count_rank_is_a_measured_zero(tmp_path):
    """AIPerf leaves sum and rate empty when a rank's count is 0."""
    source = export(
        tmp_path,
        "D,histogram,vllm:request_queue_time_seconds,0,200,400,2,1=100;+Inf=200\n"
        "D,histogram,vllm:request_queue_time_seconds,1,0,,,1=0;+Inf=0\n"
        "D,histogram,vllm:mooncake_xfer_time_seconds,0,0,,,+Inf=0\n"
        "D,histogram,vllm:mooncake_xfer_time_seconds,1,0,,,+Inf=0\n"
        "P,histogram,vllm:request_queue_time_seconds,0,5,,1,+Inf=5\n"
        "P,histogram,vllm:request_queue_time_seconds,1,,,,+Inf=0\n",
        "D,gauge,vllm:num_requests_waiting,0,4\nD,gauge,vllm:num_requests_waiting,1,0\n",
    )
    report = signals(analyze(source, MAPPING))
    queue = report["d.vllm:request_queue_time_seconds"]
    assert queue["rank_values"]["D/1"] == {"count": 0.0, "sum": 0.0, "count_rate": 0.0}
    assert queue["complete_rank_coverage"]
    assert (queue["count"], queue["crossing_rate_per_second"], queue["mean"]) == (200, 2, 2)
    # An idle rank adds no crossings, so the pooled rate still closes Little's law.
    assert report["d.waiting_residence"]["estimated_residence_seconds"] == 2
    idle = report["d.vllm:mooncake_xfer_time_seconds"]
    assert idle["complete_rank_coverage"] and idle["count"] == 0
    assert idle["crossing_rate_per_second"] == 0 and idle["mean"] is None
    assert not [key for key in idle if key.endswith("_estimate")]
    # A positive count with an empty sum, or an empty count, stays unavailable.
    prefill = report["p.vllm:request_queue_time_seconds"]
    assert prefill["rank_values"]["P/0"]["sum"] is None
    assert prefill["rank_values"]["P/1"]["count"] is None
    assert not prefill["complete_rank_coverage"] and prefill["count"] is None


def test_exact_sum_takes_precedence_over_bucket_interpolation():
    """Every observation is 0 when the sum is 0, whatever the first bucket's width."""
    rows = [buckets("0.3=100;+Inf=100", 100)]
    assert histogram_quantiles(rows) == pytest.approx(
        {"p50_estimate": 0.15, "p90_estimate": 0.27, "p99_estimate": 0.297}
    )
    assert histogram_quantiles(rows, 0.0) == {
        "p50_estimate": 0.0,
        "p90_estimate": 0.0,
        "p99_estimate": 0.0,
    }
    # Mean 0.1: Markov bounds p50 by 0.2 and p90 by 1, both below the interpolation.
    rows = [buckets("10=100;+Inf=100", 100)]
    assert histogram_quantiles(rows, 10.0) == {
        "p50_estimate": None,
        "p90_estimate": None,
        "p99_estimate": pytest.approx(9.9),
    }


def test_pooled_quantiles_interpolate_inside_the_matching_bucket():
    rows = [
        ("P/0", {"buckets": "1=40;3=90;+Inf=100", "count": "100"}),
        ("P/1", {"buckets": "1=10;3=60;+Inf=100", "count": "100"}),
    ]
    # Pooled 1=50, 3=150, +Inf=200: p50 lies halfway through (1, 3].
    result = histogram_quantiles(rows, 400.0)
    assert result["p50_estimate"] == pytest.approx(2.0)
    assert result["p90_estimate"] is None and result["p99_estimate"] is None


@pytest.mark.parametrize(
    "layout,count",
    [
        ("1=5;2=8", 8),  # no +Inf bucket
        ("1=5;2=4;+Inf=8", 8),  # not cumulative
        ("1=5;+Inf=8", 9),  # +Inf differs from the exported count
        ("1=5;1=6;+Inf=8", 8),  # repeated bound
        ("-1=5;+Inf=8", 8),  # negative bound
    ],
)
def test_invalid_bucket_layouts_give_no_quantiles(layout, count):
    assert histogram_quantiles([buckets(layout, count)]) == {}


def test_ranks_with_different_bucket_layouts_are_not_pooled():
    rows = [buckets("1=5;+Inf=8", 8), ("P/1", {"buckets": "2=5;+Inf=8", "count": "8"})]
    assert histogram_quantiles(rows) == {}


def test_incomplete_or_invalid_ranks_publish_no_pooled_values(tmp_path):
    source = export(
        tmp_path,
        "P,histogram,vllm:request_queue_time_seconds,0,8,16,2,1=4;+Inf=8\n"
        "D,histogram,vllm:request_queue_time_seconds,0,-8,16,2,1=4;+Inf=8\n"
        "D,histogram,vllm:request_queue_time_seconds,1,8,16,2,1=4;+Inf=8\n",
        "P,gauge,vllm:kv_cache_usage_perc,0,0.5\nP,gauge,vllm:kv_cache_usage_perc,1,0.7\n",
    )
    report = signals(analyze(source, MAPPING))
    missing = report["p.vllm:request_queue_time_seconds"]
    assert not missing["complete_rank_coverage"] and "p50_estimate" not in missing
    negative = report["d.vllm:request_queue_time_seconds"]
    assert negative["rank_values"]["D/0"]["count"] is None and negative["count"] is None
    usage = report["p.vllm:kv_cache_usage_perc"]
    assert usage["unit"] == "ratio" and "mean_sum" not in usage


def test_header_router_and_prompt_source_contracts(tmp_path):
    source = tmp_path / "server_metrics_export.csv"
    source.write_text("Endpoint,Type,Metric,engine,avg,avg\nP,gauge,m,0,1,1\n")
    with pytest.raises(ValueError, match="duplicate columns"):
        analyze(source, MAPPING)
    source.write_text(GAUGE_HEADER + "R,gauge,infera_router_requests,,1\n")
    router = {"role": "router", "ranks": ["a", "b"]}
    with pytest.raises(ValueError, match="rank mapping"):
        analyze(source, {"boundary": {"window": "test"}, "endpoints": {"R": router}})
    source.write_text(
        "Endpoint,Type,Metric,engine,source,total\n"
        "P,counter,vllm:prompt_tokens_by_source,0,local_compute,30\n"
        "P,counter,vllm:prompt_tokens_by_source,1,local_compute,10\n"
        "P,counter,vllm:prompt_tokens_by_source,0,,5\n"
    )
    prompt = signals(analyze(source, MAPPING))["p.prompt_tokens_by_source"]
    # A row without its source label leaves the source shares undetermined.
    assert prompt["source_totals"] == {"local_compute": 40}
    assert prompt["total"] is None and prompt["source_shares"] is None


def test_sampler_keeps_labelled_vllm_states_and_ignores_other_engines():
    body = (
        'sglang:num_requests_running{engine="0"} 5\n'
        'vllm:num_requests_running{engine="0"} 3\n'
        'vllm:num_requests_kv_fetch_by_stage{engine="0",stage="in_progress"} 2\n'
    )
    assert sample_metrics(body, "engine", "vllm") == {
        ("0", "num_requests_running"): 3.0,
        ("0", 'num_requests_kv_fetch_by_stage[stage="in_progress"]'): 2.0,
    }
    assert VLLM_LABELED["num_requests_kv_fetch_by_stage"] == "stage"


def write_tsv(path, rows):
    path.write_text("".join("\t".join(map(str, row)) + "\n" for row in rows))


def run_residence(tmp_path, source, *args, check=True):
    output = tmp_path / "residence.json"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            str(WIKI / "utils/residence.py"),
            str(source),
            "1970-01-01",
            "00:01:40",
            "00:02:00",
            *map(str, args),
            "--json",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if check:
        assert result.returncode == 0, result.stderr
    return result, signals(json.loads(output.read_text())) if output.exists() else {}


def vllm_rows(times=(100, 110, 120), decode_counter=False):
    rows = []
    for step, t in enumerate(times):
        rows += [
            (t, "prefill", 0, "num_requests_waiting", 4),
            (t, "prefill", 0, "num_requests_running", 2),
            (t, "prefill", 0, "request_queue_time_seconds_count", 20 * step),
            (t, "prefill", 0, "request_queue_time_seconds_sum", 40 * step),
            (t, "prefill", 0, "request_prefill_time_seconds_count", 20 * step),
            (t, "prefill", 0, "request_prefill_time_seconds_sum", 10 * step),
            (t, "decode", 0, "num_requests_waiting", 3),
            (t, "decode", 0, "num_requests_running", 10),
            (t, "decode", 0, "request_queue_time_seconds_count", 10 * step),
            (t, "decode", 0, "request_queue_time_seconds_sum", 5 * step),
            (t, "decode", 0, 'num_requests_waiting_by_reason[reason="capacity"]', 1),
        ]
        if decode_counter:
            rows.append((t, "decode", 0, "request_decode_time_seconds_count", 5 * step))
    return rows


def test_vllm_main_queues_use_their_own_role_finished_request_rate(tmp_path):
    source = tmp_path / "metrics.tsv"
    write_tsv(source, vllm_rows())
    _, report = run_residence(tmp_path, source, 5, "--engine", "vllm")
    running = report["prefill.num_requests_running"]
    assert running["crossing_rate_per_second"] == 2 and running["residence_seconds"] == 1
    assert running["crossing_rate_source"] == "prefill.request_prefill_time_seconds_count.delta"
    waiting = report["prefill.num_requests_waiting"]
    assert waiting["crossing_rate_source"] == "prefill.request_queue_time_seconds_count.delta"
    # Without a decode-time counter, D running uses D's own queue-time count, not 5/s.
    decode = report["decode.num_requests_running"]
    assert decode["crossing_rate_per_second"] == 1 and decode["residence_seconds"] == 10
    assert decode["crossing_rate_source"] == "decode.request_queue_time_seconds_count.delta"
    assert report["prefill.prefill_histogram_mean"]["mean"] == 0.5
    assert "decode.decode_histogram_mean" not in report
    # A nested state has no rate of its own unless one is declared.
    nested = report['decode.num_requests_waiting_by_reason[reason="capacity"]']
    assert nested["residence_seconds"] is None and nested["crossing_rate_source"] is None
    _, report = run_residence(
        tmp_path, source, 5, "--engine", "vllm", "--rate", "prefill.num_requests_running=4"
    )
    declared = report["prefill.num_requests_running"]
    assert (
        declared["crossing_rate_per_second"] == 4 and declared["crossing_rate_source"] == "--rate"
    )


def test_vllm_counter_spanning_a_different_window_establishes_no_rate(tmp_path):
    rows = vllm_rows(decode_counter=True)
    # The decode-time counter misses the last scrape and the queue-time sum the first.
    rows = [
        row
        for row in rows
        if not (row[0] == 120 and row[3] == "request_decode_time_seconds_count")
        and not (row[0] == 100 and row[3] == "request_queue_time_seconds_sum")
    ]
    source = tmp_path / "metrics.tsv"
    write_tsv(source, rows)
    _, report = run_residence(tmp_path, source, 5, "--engine", "vllm")
    decode = report["decode.num_requests_running"]
    assert decode["crossing_rate_per_second"] is None and decode["residence_seconds"] is None
    assert decode["crossing_rate_source"] == "decode.request_decode_time_seconds_count.delta"
    # Count and sum deltas over different spans give no histogram mean.
    assert "prefill.queue_histogram_mean" not in report
    assert "decode.queue_histogram_mean" not in report


def test_declared_ranks_finite_samples_and_rank_cv(tmp_path):
    source = tmp_path / "metrics.tsv"
    write_tsv(
        source,
        [
            (100, "decode", 0, "num_running_reqs", 2),
            (100, "decode", 1, "num_running_reqs", 6),
            (110, "decode", 0, "num_running_reqs", 0),
            (110, "decode", 1, "num_running_reqs", 0),
            (120, "decode", 0, "num_running_reqs", "nan"),
            (120, "decode", 1, "num_running_reqs", 4),
        ],
    )
    _, report = run_residence(tmp_path, source, 2, "--expect-ranks", "decode=0,1")
    running = report["decode.num_running_reqs"]
    assert (running["complete_scrapes"], running["total_scrapes"]) == (2, 3)
    assert running["mean_occupancy_requests"] == 4
    assert running["crossing_rate_source"] == "visits_per_second"
    # CV 2/4 for (2, 6) and 0 for the all-zero snapshot.
    assert running["mean_snapshot_rank_cv"] == pytest.approx(0.25)
    result, _ = run_residence(tmp_path, source, 2, "--expect-ranks", "decode=0,0", check=False)
    assert result.returncode == 2 and "--expect-ranks" in result.stderr


def test_declared_vllm_rank_missing_from_every_scrape_stays_visible(tmp_path):
    source = tmp_path / "metrics.tsv"
    write_tsv(source, [row for row in vllm_rows() if row[1] == "decode"])
    result, report = run_residence(
        tmp_path, source, 5, "--engine", "vllm", "--expect-ranks", "decode=0,1", check=False
    )
    assert result.returncode == 2
    running = report["decode.num_requests_running"]
    assert running["ranks"] == ["0", "1"] and running["complete_scrapes"] == 0
    assert running["residence_seconds"] is None
