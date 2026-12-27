# SPDX-License-Identifier: Apache-2.0
"""Validate measured process identity and backward-compatible profiler fixtures."""

import importlib.util
import json
import runpy
import shutil
import tempfile
import unittest
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
FIXTURE = ASSETS / "examples/dsv41-calibprof-c320-decode"
VALIDATOR_SPEC = importlib.util.spec_from_file_location(
    "check_calibprof_evidence",
    ASSETS / "check_calibprof_evidence.validator/check.py",
)
VALIDATOR = importlib.util.module_from_spec(VALIDATOR_SPEC)
VALIDATOR_SPEC.loader.exec_module(VALIDATOR)
SUMMARIZE = runpy.run_path(str(ASSETS / "calibprof_profile.task/kit/analysis/calib_summary.py"))[
    "summarize"
]


class RankIdentityTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="calibprof-ranks-")
        self.addCleanup(scratch.cleanup)
        self.handoff = Path(scratch.name) / "content"
        shutil.copytree(FIXTURE, self.handoff)
        self.result = self.handoff / "items/result"
        self.table_file = self.result / "table.json"
        self.summary_file = self.result / "summary.json"
        self.table = json.loads(self.table_file.read_text(encoding="utf-8"))
        self.summary = json.loads(self.summary_file.read_text(encoding="utf-8"))
        self.config_file = self.handoff / "items/kit/config" / self.summary["config"]
        self.config = json.loads(self.config_file.read_text(encoding="utf-8"))
        self.smoke = json.loads(
            (self.result / "smoke/validate-window.json").read_text(encoding="utf-8")
        )

    def set_tp_ranks(self, labels):
        for row, summary_row, rank in zip(
            self.table, self.summary["per_rank"], labels, strict=True
        ):
            row["tp_rank"] = rank
            summary_row["tp_rank"] = rank
            sidecar = self.result / "steps" / f"steps-{row['pid']}.json"
            steps = json.loads(sidecar.read_text(encoding="utf-8"))
            steps["tp_rank"] = rank
            sidecar.write_text(json.dumps(steps), encoding="utf-8")
        self.table_file.write_text(json.dumps(self.table), encoding="utf-8")
        self.summary_file.write_text(json.dumps(self.summary), encoding="utf-8")

    def test_archived_legacy_window_passes_without_tp_labels(self):
        self.assertEqual(VALIDATOR.check(self.handoff, {}), [])

    def test_complete_tp_labels_pass(self):
        self.set_tp_ranks([0, 1, 2, 3])
        self.assertEqual(VALIDATOR.check(self.handoff, {}), [])

    def test_copying_one_process_four_times_fails(self):
        row = self.table[0]
        self.table_file.write_text(json.dumps([row] * len(self.table)), encoding="utf-8")
        self.summary["rank_pids"] = [row["pid"]] * len(self.table)
        self.summary["per_rank"] = [self.summary["per_rank"][0]] * len(self.table)
        self.summary_file.write_text(json.dumps(self.summary), encoding="utf-8")
        self.assertRegex("\n".join(VALIDATOR.check(self.handoff, {})), "repeats a PID")

    def test_wrong_tp_population_fails_even_when_table_and_sidecars_agree(self):
        for labels in ([0, 1, 1, 3], [0, 1, 2, 4], [0, 1, None, 3]):
            with self.subTest(labels=labels):
                self.set_tp_ranks(labels)
                self.assertRegex(
                    "\n".join(VALIDATOR.check(self.handoff, {})), "TP ranks must cover"
                )

    def test_summary_with_different_pid_fails(self):
        self.summary["per_rank"][0]["pid"] = self.summary["per_rank"][1]["pid"]
        self.summary_file.write_text(json.dumps(self.summary), encoding="utf-8")
        self.assertRegex(
            "\n".join(VALIDATOR.check(self.handoff, {})), "summary.per_rank identities disagree"
        )

    def test_sidecar_from_other_process_fails(self):
        pid = self.table[0]["pid"]
        sidecar_file = self.result / "steps" / f"steps-{pid}.json"
        sidecar = json.loads(sidecar_file.read_text(encoding="utf-8"))
        sidecar["pid"] = self.table[1]["pid"]
        sidecar_file.write_text(json.dumps(sidecar), encoding="utf-8")
        self.assertRegex(
            "\n".join(VALIDATOR.check(self.handoff, {})), "process or TP rank does not match"
        )

    def test_duplicate_trace_digest_for_one_process_fails(self):
        manifest = self.result / "traces.sha256"
        first_entry = manifest.read_text(encoding="utf-8").splitlines()[0]
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write(first_entry + "\n")
        self.assertRegex("\n".join(VALIDATOR.check(self.handoff, {})), "requires one SHA-256 entry")

    def test_verify_counter_without_recorded_forward_events_fails(self):
        sidecar = self.result / "steps" / f"steps-{self.table[0]['pid']}.json"
        doc = json.loads(sidecar.read_text(encoding="utf-8"))
        doc["steps"] = []
        sidecar.write_text(json.dumps(doc), encoding="utf-8")
        self.assertRegex("\n".join(VALIDATOR.check(self.handoff, {})), "no recorded forward events")

    def test_invalid_forward_intervals_fail(self):
        sidecar = self.result / "steps" / f"steps-{self.table[0]['pid']}.json"
        archived = sidecar.read_text(encoding="utf-8")
        for case in ("outside", "duplicate"):
            with self.subTest(case=case):
                doc = json.loads(archived)
                if case == "outside":
                    doc["steps"][0]["t0"] = doc["window_start_ns"] - 2
                    doc["steps"][0]["t1"] = doc["window_start_ns"] - 1
                    error = "must lie inside the capture window"
                else:
                    doc["steps"].append(doc["steps"][0])
                    error = "repeats a recorded interval"
                sidecar.write_text(json.dumps(doc), encoding="utf-8")
                self.assertRegex("\n".join(VALIDATOR.check(self.handoff, {})), error)

    def test_verify_count_must_match_actual_target_steps(self):
        sidecar = self.result / "steps" / f"steps-{self.table[0]['pid']}.json"
        doc = json.loads(sidecar.read_text(encoding="utf-8"))
        doc["steps"].remove(next(step for step in doc["steps"] if step["stage"] == "VERIFY"))
        sidecar.write_text(json.dumps(doc), encoding="utf-8")
        self.assertRegex(
            "\n".join(VALIDATOR.check(self.handoff, {})),
            "VERIFY count does not match the recorded forward events",
        )

    def test_window_and_count_must_match_table_and_summary(self):
        self.table[0]["window_ms"] += 10
        self.table_file.write_text(json.dumps(self.table), encoding="utf-8")
        self.summary["per_rank"][0]["verify_steps"] += 1
        self.summary_file.write_text(json.dumps(self.summary), encoding="utf-8")
        problems = "\n".join(VALIDATOR.check(self.handoff, {}))
        self.assertIn("recorded window duration does not match table.json", problems)
        self.assertIn("recorded window or VERIFY count does not match summary.per_rank", problems)

    def test_missing_symbols_and_provisional_summary_fail(self):
        self.table[0]["missing_symbol_in_window"] = 1
        self.table_file.write_text(json.dumps(self.table), encoding="utf-8")
        summary = SUMMARIZE(self.table, self.smoke, self.config, self.config_file.name)
        self.assertTrue(summary["provisional"])
        self.summary_file.write_text(json.dumps(summary), encoding="utf-8")
        problems = "\n".join(VALIDATOR.check(self.handoff, {}))
        self.assertIn("window dispatches without kernel symbols", problems)
        self.assertIn("summary.provisional must be false", problems)

        summary.update(provisional=False, missing_symbol_total=0)
        self.summary_file.write_text(json.dumps(summary), encoding="utf-8")
        problems = "\n".join(VALIDATOR.check(self.handoff, {}))
        self.assertIn("window dispatches without kernel symbols", problems)
        self.assertIn("summary.missing_symbol_total disagrees with table.json", problems)

    def test_unsupported_worker_topologies_are_rejected_by_summary_and_validator(self):
        for overrides, message in (
            ({"pp_size": 2}, "pipeline parallelism"),
            ({"data-parallel-size": 4, "enable_dp_attention": True}, "shared-TP DP attention"),
        ):
            with self.subTest(overrides=overrides):
                args = {**self.config["args"], **overrides}
                config = {**self.config, "args": args}
                self.config_file.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    SUMMARIZE(self.table, self.smoke, config, self.config_file.name)
                self.assertRegex("\n".join(VALIDATOR.check(self.handoff, {})), message)

    def test_two_independent_dp_replicas_with_two_tp_indices_pass(self):
        config = {**self.config, "args": {"tp_size": 2, "dp_size": 2}}
        self.config_file.write_text(json.dumps(config), encoding="utf-8")
        self.set_tp_ranks([0, 1, 0, 1])
        summary = SUMMARIZE(self.table, self.smoke, config, self.config_file.name)
        self.summary_file.write_text(json.dumps(summary), encoding="utf-8")
        self.assertEqual(VALIDATOR.check(self.handoff, {}), [])
