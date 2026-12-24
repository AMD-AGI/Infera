"""CPU regression tests for the inference guide's SGLang queue tools."""

import http.client
import math
import runpy
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "inference_wiki" / "utils"
sampler = runpy.run_path(str(TOOLS / "metrics_sampler.py"))
sample_metrics = sampler["sample_metrics"]
residence = runpy.run_path(str(TOOLS / "residence.py"))


def test_single_tp_metric_without_dp_identity_is_retained():
    assert sample_metrics('sglang:num_running_reqs{tp_rank="0"} 12', "auto") == {
        ("0", "num_running_reqs"): 12,
    }


def test_tp_replicas_need_an_explicit_rank_policy():
    body = 'sglang:num_running_reqs{tp_rank="0"} 12\nsglang:num_running_reqs{tp_rank="1"} 12'
    with pytest.raises(ValueError, match="multiple series"):
        sample_metrics(body, "auto")
    assert sample_metrics(body, "single") == {("0", "num_running_reqs"): 12}
    assert sum(sample_metrics(body, "tp_rank").values()) == 24
    with pytest.raises(ValueError, match="conflicting samples"):
        sample_metrics(body.replace('"1"} 12', '"1"} 4'), "single")


def test_attention_dp_groups_require_the_exact_label():
    body = "\n".join(
        f'sglang:num_running_reqs{{attn_dp_rank="{tp // 2}",tp_rank="{tp}",model_name="x,dp_rank=7"}} {5 + tp // 2}'
        for tp in range(4)
    )
    assert sample_metrics(body, "attn_dp_rank") == {
        ("0", "num_running_reqs"): 5,
        ("1", "num_running_reqs"): 6,
    }
    with pytest.raises(ValueError, match="invalid dp_rank"):
        sample_metrics(body, "dp_rank")


def test_partial_rank_snapshots_do_not_lower_residence(tmp_path, capsys):
    tsv = tmp_path / "metrics.tsv"
    tsv.write_text(
        "100\tdecode\t0\tnum_running_reqs\t4\n"
        "100\tdecode\t1\tnum_running_reqs\t8\n"
        "105\tdecode\t0\tnum_running_reqs\t4\n"
        "110\tdecode\t-\t_error\tTimeoutError\n"
    )
    samples, scrapes, unknown = residence["read_window"](tsv, 100, 110)
    assert not unknown
    assert residence["print_estimates"](samples, scrapes, 2) == {"decode"}
    report = capsys.readouterr().out
    assert "residence=  6.00 s" in report
    assert "complete=1/3" in report
    assert "D transfer queue" in report and "unavailable" in report


def test_missing_rank_data_cannot_look_like_a_successful_estimate(tmp_path, monkeypatch, capsys):
    tsv = tmp_path / "legacy.tsv"
    tsv.write_text("100\tdecode\t-\tnum_running_reqs\t12\n")
    monkeypatch.setattr(
        "sys.argv", ["residence.py", str(tsv), "1970-01-01", "00:01:00", "00:02:00", "2"]
    )

    assert residence["main"]() == 2
    result = capsys.readouterr()
    assert "unknown rank identity" in result.err
    assert "no usable prefill or decode queue samples" in result.err
    assert "residence=" not in result.out


def test_sglang_priority_totals_are_separate_from_subdivisions():
    body = "\n".join(
        f'sglang:num_running_reqs{{dp_rank="0",priority="{label}"}} {value}'
        for label, value in [("1", 7), ("", 12), ("2", 5)]
    )
    assert sample_metrics(body, "auto") == {("0", "num_running_reqs"): 12}


def test_nonfinite_series_preserves_its_identity_before_rank_selection():
    body = 'sglang:num_running_reqs{tp_rank="0"} NaN\nsglang:num_running_reqs{tp_rank="1"} 12'

    with pytest.raises(ValueError, match="multiple series"):
        sample_metrics(body, "auto")
    result = sample_metrics(body, "tp_rank")
    assert math.isnan(result[("0", "num_running_reqs")])
    assert result[("1", "num_running_reqs")] == 12


def test_sampler_continues_after_bad_scrapes(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from io import BytesIO

    out = tmp_path / "metrics.tsv"
    replies = iter(
        [
            b"not a supported metric",
            b"\xff",
            http.client.IncompleteRead(b"partial"),
            b'sglang:num_running_reqs{dp_rank="0"} 4',
        ]
    )

    def open_url(*args, **kwargs):
        value = next(replies)
        if isinstance(value, Exception):
            raise value
        return nullcontext(BytesIO(value))

    monkeypatch.setattr("urllib.request.urlopen", open_url)
    clock = iter(range(10))
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(
        "sys.argv", ["metrics_sampler.py", str(out), "8", "1", "decode=http://example.invalid"]
    )
    assert sampler["main"]() == 0
    rows = out.read_text().splitlines()
    assert len(rows) == 4
    assert all("\t_error\t" in row for row in rows[:3])
    assert rows[-1].endswith("\t0\tnum_running_reqs\t4.0")


def test_permanently_absent_gauge_rank_is_not_complete(tmp_path, capsys):
    tsv = tmp_path / "metrics.tsv"
    tsv.write_text(
        "100\tdecode\t0\tnum_running_reqs\t4\n"
        "100\tdecode\t0\tnum_queue_reqs\t1\n"
        "100\tdecode\t1\tnum_queue_reqs\t2\n"
    )
    samples, scrapes, _ = residence["read_window"](tsv, 100, 110)
    assert residence["print_estimates"](samples, scrapes, 2) == {"decode"}
    report = capsys.readouterr().out
    running = next(line for line in report.splitlines() if "D running" in line)
    assert "unavailable" in running and "complete=0/1" in running
    assert "expected_ranks=0,1" in running


@pytest.mark.parametrize("decode_value", ["NaN", "4"])
def test_declared_populations_require_all_finite_rank_values(tmp_path, capsys, decode_value):
    tsv = tmp_path / "metrics.tsv"
    tsv.write_text(f"100\tdecode\t0\tnum_running_reqs\t{decode_value}\n")
    samples, scrapes, _ = residence["read_window"](tsv, 100, 110)
    assert not residence["print_estimates"](samples, scrapes, 2, {"decode": {"0", "1"}})
    assert "complete=0/1  expected_ranks=0,1" in capsys.readouterr().out


def test_role_known_only_outside_window_remains_unavailable(tmp_path, monkeypatch, capsys):
    tsv = tmp_path / "metrics.tsv"
    tsv.write_text("90\tprefill\t0\tnum_running_reqs\t8\n110\tdecode\t0\tnum_running_reqs\t12\n")
    monkeypatch.setattr(
        "sys.argv", ["residence.py", str(tsv), "1970-01-01", "00:01:40", "00:03:20", "2"]
    )

    assert residence["main"]() == 2
    result = capsys.readouterr()
    assert "no usable queue samples for: prefill" in result.err
    assert "complete=0/0" in result.out and "residence=  6.00 s" in result.out
