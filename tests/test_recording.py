"""Check the shipped predictions without loading a model or contacting a service."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from traceqa.experiment import DEFAULT_CASES, DEFAULT_RESULTS, ROOT, checked_rows, evidence, load_recording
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
        cases, report = load_recording(DEFAULT_CASES, DEFAULT_RESULTS)
        rows = checked_rows(cases, report)
        for case in cases:
            for condition in ("full", "withheld"):
                with self.subTest(case=case["id"], condition=condition):
                    visible, _ = evidence(case, condition)
                    row = rows[(case["id"], condition)]
                    hybrid = row["hybrid"]
                    replayed = execute(hybrid["plan"], visible)
                    for key in replayed:
                        self.assertEqual(hybrid[key], replayed[key])
                    requests = [build_request(case["question"], visible, m) for m in ("direct", "hybrid")]
                    self.assertEqual(requests[0]["messages"][-1], requests[1]["messages"][-1])
                    for method in ("direct", "hybrid"):
                        self.assertEqual(row[method]["model"], report["model"])
                        self.assertEqual(row[method]["prompt_version"], report["prompt_version"])
