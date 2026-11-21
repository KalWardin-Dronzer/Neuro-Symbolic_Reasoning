import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from traceqa.graph import execute
from traceqa.model import ModelError, build_request, predict


def fact(label, subject, relation, obj):
    return {"id": label, "subject": subject, "relation": relation, "object": obj}


def plan(start, *steps):
    return {"start": start, "steps": [
        {"relation": relation, "direction": direction} for relation, direction in steps
    ]}


QUESTION = "Who employs Nola's father?"
FACTS = [
    fact("f1", "Nola", "father", "Daro"),
    fact("f2", "Solis", "employee", "Daro"),
    fact("f3", "Amal", "employee", "Nola"),
]
PLAN = plan("Nola", ("father", "forward"), ("employee", "backward"))


class ExecutorTests(unittest.TestCase):
    def test_reverse_edge_cited_in_its_traversal_direction(self):
        result = execute(PLAN, FACTS)
        self.assertEqual(result["answer"], "Solis")
        self.assertEqual([hop["fact_id"] for hop in result["trace"]], ["f1", "f2"])
        self.assertEqual(result["trace"][-1], {
            "from": "Daro", "relation": "employee", "direction": "backward",
            "to": "Solis", "fact_id": "f2",
        })

    def test_missing_edge_preserves_partial_proof_and_abstains(self):
        result = execute(PLAN, [FACTS[0], FACTS[2]])
        self.assertEqual(result["status"], "abstained")
        self.assertIsNone(result["answer"])
        self.assertEqual([hop["fact_id"] for hop in result["trace"]], ["f1", None])
        self.assertEqual(result["trace"][-1]["from"], "Daro")
        self.assertIsNone(result["trace"][-1]["to"])

    def test_wrong_direction_and_unknown_start_do_not_match(self):
        for candidate in (plan("Nola", ("father", "backward")),
                          plan("Nolan", ("father", "forward"))):
            self.assertEqual(execute(candidate, FACTS)["status"], "abstained")

    def test_duplicate_destinations_are_one_answer(self):
        facts = FACTS + [fact("f0", "Solis", "employee", "Daro")]
        for order in (facts, list(reversed(facts))):
            result = execute(PLAN, order)
            self.assertEqual(result["answer"], "Solis")
            self.assertEqual(result["trace"][-1]["fact_id"], "f0")

    def test_unresolved_branches_abstain(self):
        result = execute(PLAN, [*FACTS, fact("f4", "Amal", "employee", "Daro")])
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["answer"])
        self.assertEqual(result["candidates"], ["Amal", "Solis"])

    def test_intermediate_branches_can_reconverge(self):
        forks = [fact("f4", "Nola", "father", "Des"), fact("f5", "Solis", "employee", "Des")]
        self.assertEqual(execute(PLAN, FACTS + forks)["answer"], "Solis")

    def test_malformed_plans_fail_closed(self):
        invalid = [None, [], {}, plan("Nola"), plan("", ("father", "forward")),
                   plan("Nola", ("father", "instead")),
                   plan("Nola", ("father", "forward"), ("employee", "backward"),
                        ("manager", "forward"))]
        for candidate in invalid:
            with self.subTest(candidate=candidate):
                self.assertEqual(execute(candidate, FACTS), {
                    "status": "invalid_plan", "answer": None, "trace": [],
                })


class ModelTests(unittest.TestCase):
    def test_both_arms_share_exactly_the_same_visible_context(self):
        facts = [{**FACTS[0], "gold": "hidden annotation"}]
        direct = build_request(QUESTION, facts, "direct")
        hybrid = build_request(QUESTION, facts, "hybrid")
        self.assertEqual([m for m in direct["messages"] if m["role"] == "user"],
                         [m for m in hybrid["messages"] if m["role"] == "user"])
        self.assertEqual(json.loads(direct["messages"][-1]["content"]),
                         {"question": QUESTION, "facts": [["Nola", "father", "Daro"]]})
        self.assertEqual(direct["model"], hybrid["model"])
        self.assertEqual(direct["options"], hybrid["options"])
        self.assertNotIn("hidden annotation", json.dumps(hybrid))

    @patch("traceqa.model.urlopen")
    def test_valid_model_plan_executes_and_removal_changes_result(self, urlopen):
        response = json.dumps({"done": True, "message": {"content": json.dumps(PLAN)}}).encode()
        urlopen.side_effect = [io.BytesIO(response), io.BytesIO(response)]
        intact = predict(QUESTION, FACTS, "hybrid")
        missing = predict(QUESTION, [FACTS[0], FACTS[2]], "hybrid")
        self.assertEqual((intact["status"], missing["status"]), ("answered", "abstained"))
        self.assertEqual(intact["plan"], PLAN)

    @patch("traceqa.model.urlopen")
    def test_explicit_direct_abstention(self, urlopen):
        urlopen.return_value = io.BytesIO(b'{"done":true,"message":{"content":"{\\"answer\\":null}"}}')
        result = predict(QUESTION, [], "direct")
        self.assertEqual(result["status"], "abstained")
        self.assertIsNone(result["answer"])

    @patch("traceqa.model.urlopen")
    def test_infrastructure_or_malformed_output_is_never_an_abstention(self, urlopen):
        for bad in (
            URLError("connection refused"), io.BytesIO(b"no response"),
            io.BytesIO(b'{"done":false}'), io.BytesIO(b'{"done":true,"done_reason":"length"}'),
            io.BytesIO(b'{"done":true,"message":{"content":"{}"}}'),
        ):
            with self.subTest(bad=bad):
                urlopen.side_effect = [bad]
                with self.assertRaises(ModelError):
                    predict(QUESTION, FACTS, "direct")


if __name__ == "__main__":
    unittest.main()
