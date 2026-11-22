import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from traceqa import experiment as ex
from traceqa.server import Demo


def sample():
    return {"id": "tiny", "question": "Who wrote Book?", "hops": 1, "answer": "Ada",
            "facts": [{"id": "f1", "subject": "Book", "relation": "author", "object": "Ada"},
                      {"id": "f2", "subject": "Book", "relation": "editor", "object": "Eve"}],
            "gold_plan": {"start": "Book", "steps": [{"relation": "author", "direction": "forward"}]},
            "support_ids": ["f1"]}


def recording(case):
    rows = []
    for condition in ex.CONDITIONS:
        visible, _ = ex.evidence(case, condition)
        output = {"status": "answered", "answer": "ADA"} if condition == "full" else {"status": "abstained", "answer": None}
        rows.append({"case_id": case["id"], "condition": condition, "evidence_sha256": ex.digest(visible),
                     "direct": output, "hybrid": output})
    return {"schema": 1, "model": "fixture", "model_digest": "fixture", "dataset": "unit test",
            "dataset_sha256": ex.digest([case]), "conditions": list(ex.CONDITIONS), "rows": rows}


class ExperimentTests(unittest.TestCase):
    def test_counterfactual_changes_one_fact_and_preserves_order(self):
        case = sample()
        original = copy.deepcopy(case)
        case["facts"][0]["oracle_annotation"] = "private"
        full, _ = ex.evidence(case, "full")
        withheld, missing = ex.evidence(case, "withheld")
        self.assertEqual(full, original["facts"])
        self.assertEqual(withheld, full[1:])
        self.assertEqual(missing, full[0])
        self.assertEqual(len(case["facts"]), 2)

    def test_wrong_case_evidence_or_truncated_recording_rejected(self):
        case = sample()
        for change in ("question", "row", "duplicate", "hash"):
            with self.subTest(change=change):
                cases = [copy.deepcopy(case)]
                report = recording(case)
                if change == "question":
                    cases[0]["question"] += "?"
                elif change == "row":
                    report["rows"].pop()
                elif change == "duplicate":
                    report["rows"].append(report["rows"][0])
                else:
                    report["rows"][0]["evidence_sha256"] = "different pack"
                with self.assertRaises(ValueError):
                    ex.checked_rows(cases, report)

    def test_score_counts_wrong_answers_abstentions_and_ambiguous_separately(self):
        case = sample()
        report = recording(case)
        report["rows"][0]["direct"] = {"status": "answered", "answer": "Eve"}
        report["rows"][1]["direct"] = {"status": "ambiguous", "answer": None}
        scores = ex.metrics([case], report, ex.checked_rows([case], report))["splits"][0]
        self.assertEqual(scores, {"hops": 1, "n": 1, "direct_correct": 0, "hybrid_correct": 1,
                                  "direct_abstained": 0, "hybrid_abstained": 1})

    def test_demo_replays_matching_record_and_separates_hidden_fact(self):
        case = sample()
        demo = Demo([case], recording(case))
        result = demo.run("tiny", "withheld")
        self.assertEqual(result["provenance"]["evidence_sha256"], ex.digest(result["facts"]))
        self.assertEqual(result["hidden_fact"]["id"], "f1")
        self.assertNotIn("gold_plan", result["case"])
        self.assertEqual(demo.catalog()["cases"], [result["case"]])

    def test_resume_reuses_only_identical_inputs(self):
        case = sample()
        model_info = {"model": "fixture", "model_digest": "abc", "ollama_version": "1"}
        def respond(question, facts, method, **kwargs):
            self.assertEqual(question, case["question"])
            self.assertEqual(facts, case["facts"])
            return {"status": "abstained", "answer": None}
        with tempfile.TemporaryDirectory() as tmp, patch.object(ex, "model_identity", return_value=model_info), \
                patch.object(ex.inference, "predict", side_effect=respond) as predict:
            args = dict(model="fixture", base_url="unused", conditions=["full"], split="dev", cache_dir=tmp,
                        progress=lambda message: None)
            report = ex.run_suite([case], **args)
            self.assertEqual(report, ex.run_suite([case], **args))
            self.assertEqual(predict.call_count, 2)
            case["question"] = "A different question"
            ex.run_suite([case], **args)
            self.assertEqual(predict.call_count, 4)

    def test_limited_recording_round_trip(self):
        cases = [sample(), {**sample(), "id": "second"}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ex.write_json(root / "cases.json", cases)
            report = {**recording(cases[0]), "case_limit": 1}
            ex.write_json(root / "run.json", report)
            group, loaded = ex.load_recording(root / "cases.json", root / "run.json")
            self.assertEqual(len(ex.checked_rows(group, loaded)), 2)

    def test_three_system_run_reuses_frozen_comparators_and_isolates_v2(self):
        case = sample()
        model_info = {"model": "fixture", "model_digest": "abc", "ollama_version": "1"}
        no_answer = {"status": "abstained", "answer": None, "plan": None, "trace": []}
        answer = {**no_answer, "status": "answered", "answer": "Ada"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(ex, "model_identity", return_value=model_info), \
                patch.object(ex.inference, "predict", return_value=no_answer) as old, \
                patch.object(ex.planner_v2, "predict", return_value=answer) as new:
            args = dict(model="fixture", base_url="unused", conditions=ex.CONDITIONS, split="dev",
                        cache_dir=tmp, progress=lambda _: None)
            historical = ex.run_suite([case], **args)
            report = ex.run_suite([case], **args, compare_planners=True)
            self.assertEqual((old.call_count, new.call_count), (4, 2))
            for i, condition in enumerate(ex.CONDITIONS):
                visible, _ = ex.evidence(case, condition)
                self.assertEqual(new.call_args_list[i].args, (case["question"], visible))
                self.assertEqual(report["rows"][i]["planner_v1"], historical["rows"][i]["hybrid"])
            scores = ex.metrics([case], report, ex.checked_rows([case], report))
            self.assertEqual(scores["splits"][0]["planner_v1_correct"], 0)
            self.assertEqual(scores["splits"][0]["hybrid_correct"], 1)
            self.assertEqual(scores["withheld_label_matches"]["hybrid"], 1)
            comparison = scores["paired_full_vs_improved"]["direct"]
            self.assertEqual(comparison, {"improved_only": 1, "comparator_only": 0, "exact_mcnemar_p": 1.0})
            self.assertEqual(Demo([case], report).run("tiny", "full")["planner_v1"], no_answer)
            del report["rows"][0]["planner_v1"]
            with self.assertRaisesRegex(ValueError, "Missing system prediction"):
                ex.checked_rows([case], report)
