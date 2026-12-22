# SPDX-License-Identifier: Apache-2.0
"""Exercise the native CPU gate with archived evidence and explicit synthetic controls."""

import copy
import importlib.util
import json
import unittest
from pathlib import Path
from unittest import mock

FLOW = Path(__file__).resolve().parents[1]
WIKI = FLOW.parents[1]
ARCHIVE = WIKI / "handoffs/deepseek-v4-1-flash/dsv41-c320-workset-parity/content/items/text.json"
MODULE = FLOW / "assets/check_recomputed_parity.validator/check.py"
SPEC = importlib.util.spec_from_file_location("parity", MODULE)
assert SPEC is not None and SPEC.loader is not None
PARITY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PARITY)


class WorksetParityTests(unittest.TestCase):
    def setUp(self):
        self.archive = json.loads(ARCHIVE.read_text())
        self.evidence = self.archive.pop("evidence")
        self.archive.pop("publication_scope", None)

    def test_archived_scope_is_only_b40(self):
        PARITY.validate(ARCHIVE.parents[1])
        result = PARITY.evaluate(self.evidence)
        self.assertEqual(result, self.archive)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["forge_scope"]["bins"], {"M": [40]})

    def test_validator_rejects_altered_computed_scope(self):
        record = json.loads(ARCHIVE.read_text())
        record["forge_scope"]["bins"]["M"].append(32)
        with mock.patch.object(PARITY, "read", return_value=record):
            with self.assertRaisesRegex(ValueError, "parity receipt differs"):
                PARITY.validate(ARCHIVE.parents[1])

    def test_consistent_labels_cannot_move_the_measured_window(self):
        for name, bucket, error in (
            ("S", 8, "outside named bin"),
            ("M", 32, "padded VERIFY maximum"),
        ):
            with self.subTest(bin=name, bucket=bucket):
                self.evidence["served"]["measurements"][0].update(bin=name, bucket=bucket)
                self.evidence["workset"]["comparisons"][0]["bucket"] = bucket
                with self.assertRaisesRegex(ValueError, error):
                    PARITY.evaluate(self.evidence)

    def test_whole_verify_range_must_pad_to_the_declared_bucket(self):
        point = self.evidence["served"]["measurements"][0]
        for verify_bs in ([33, 40], [34, 38]):
            point["verify_bs"] = verify_bs
            self.assertEqual(PARITY.evaluate(self.evidence)["forge_scope"]["bins"], {"M": [40]})
        # Steps below 33 replay graph 32 or smaller, so the window ran several buckets.
        for verify_bs in ([28, 38], [32, 40], [23, 33]):
            with self.subTest(verify_bs=verify_bs):
                point["verify_bs"] = verify_bs
                with self.assertRaisesRegex(ValueError, "spans several graph buckets"):
                    PARITY.evaluate(self.evidence)

    def test_controls_reject_unmatched_tools_and_shapes(self):
        def change_bucket(record):
            record["workset"]["comparisons"][0]["bucket"] = 32

        def remove_tool2(record):
            record["workset"]["comparisons"][0]["tool2_anchors"] = []

        def remove_shapes(record):
            record["workset"]["gemm_shapes"] = {}

        def move_step_time(record):
            record["workset"]["comparisons"][0]["kernel_ms"] = 39.0

        for control, expected in (
            (change_bucket, "graph bucket differs"),
            (remove_tool2, "missing Tool 2"),
            (remove_shapes, "missing Tool 2 GEMM shape"),
            (move_step_time, "step differs"),
        ):
            with self.subTest(control=control.__name__):
                fixture = copy.deepcopy(self.evidence)
                control(fixture)
                with self.assertRaisesRegex(ValueError, expected):
                    PARITY.evaluate(fixture)

    def test_two_buckets_can_qualify_independently(self):
        load, served, workset = (self.evidence[key] for key in ("load", "served", "workset"))
        load["bins"] = [
            {"id": "S", "min_running": 20, "max_running": 20},
            {"id": "M", "min_running": 34, "max_running": 40},
        ]
        load["graph_buckets"] = [20, 40]
        for name in workset["exact_rows"]:
            factor = 24 if "moe_experts" in name else 6
            workset["exact_rows"][name] = [20 * factor, 40 * factor]
        served["measurements"].append(
            dict(
                served["measurements"][0], id="synthetic-20", bin="S", bucket=20, verify_bs=[20, 20]
            )
        )
        workset["comparisons"].append(
            dict(workset["comparisons"][0], served_id="synthetic-20", bucket=20)
        )
        workset["bin_gaps"] = {}
        result = PARITY.evaluate(self.evidence)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["forge_scope"]["bins"], {"M": [40], "S": [20]})
        # Full coverage reads no gap reason, so only the type check refuses these.
        for gaps in ([], None):
            with self.subTest(bin_gaps=gaps):
                workset["bin_gaps"] = gaps
                with self.assertRaisesRegex(ValueError, "bin_gaps must map bins"):
                    PARITY.evaluate(self.evidence)
        workset.pop("bin_gaps")
        with self.assertRaisesRegex(ValueError, "bin_gaps must map bins"):
            PARITY.evaluate(self.evidence)
