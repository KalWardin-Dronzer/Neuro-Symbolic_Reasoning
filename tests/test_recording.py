"""Check the shipped predictions without loading a model or contacting a service."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from traceqa.experiment import (
    DEFAULT_CASES, DEFAULT_RESULTS, ROOT, checked_rows, engine_signature, evidence, load_recording, methods_for,
)
from traceqa.export import export_html
from traceqa.graph import execute
from traceqa.model import build_request
from traceqa.server import Demo


class PublishedRecordingTests(unittest.TestCase):
    def test_offline_demo_matches_current_data_and_interface(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "inspector.html"
            export_html(Demo(*load_recording(DEFAULT_CASES, DEFAULT_RESULTS)), output)
            self.assertEqual(output.read_text(encoding="utf-8"),
                             (ROOT / "docs/index.html").read_text(encoding="utf-8"))

    def test_every_recorded_proof_replays_on_its_exact_visible_facts(self):
        for cases_path, results_path in ((DEFAULT_CASES, DEFAULT_RESULTS),
                                         (ROOT / "data/eval.json", ROOT / "results/benchmark.json")):
            cases, report = load_recording(cases_path, results_path)
            self.assertEqual(report["engine_sha256"], engine_signature())
            if report["schema"] == 2:
                self.assertEqual(report["planner_v2_sha256"], engine_signature(improved=True))
            self.check_proofs(cases, report)

    def check_proofs(self, cases, report):
        rows = checked_rows(cases, report)
        for case in cases:
            for condition in ("full", "withheld"):
                with self.subTest(case=case["id"], condition=condition):
                    visible, _ = evidence(case, condition)
                    row = rows[(case["id"], condition)]
                    requests = [build_request(case["question"], visible, m) for m in ("direct", "hybrid")]
                    self.assertEqual(requests[0]["messages"][-1], requests[1]["messages"][-1])
                    for method in methods_for(report):
                        result = row[method]
                        improved = report["schema"] == 2 and method == "hybrid"
                        self.assertEqual(result["model"], report["model"])
                        version_key = "planner_v2_version" if improved else "prompt_version"
                        self.assertEqual(result["prompt_version"], report[version_key])
                        if method == "direct":
                            continue
                        if improved and result["plan"] is None:
                            self.assertEqual(result["status"], "abstained")
                            self.assertIsNone(result["answer"])
                            self.assertFalse(result["trace"])
                            self.assertTrue(result["reason"])
                            continue
                        replayed = execute(result["plan"], visible)
                        for key in replayed:
                            self.assertEqual(result[key], replayed[key])
