import json
import unittest
from unittest.mock import patch

from traceqa.graph import execute
from traceqa.model import ModelError
from traceqa.planner_v2 import predict


def fact(key, subject, relation, obj):
    return {"id": key, "subject": subject, "relation": relation, "object": obj}


FACTS = [
    fact("a", "Wren", "author", "Arlo"),
    fact("b", "Wren", "publisher", "Lark House"),
    fact("c", "Other Book", "publisher", "Other House"),
]
QUESTION = "Which publisher represents a book whose author is Arlo?"


class ConstrainedPlannerTests(unittest.TestCase):
    @patch("traceqa.planner_v2._generate", return_value={"start": "Arlo", "relations": ["publisher"]})
    def test_named_predicates_repair_a_truncated_plan_and_cite_a_reverse_edge(self, generate):
        result = predict(QUESTION, FACTS)
        self.assertEqual(result["answer"], "Lark House")
        self.assertEqual([step["direction"] for step in result["trace"]], ["backward", "forward"])
        self.assertEqual([step["fact_id"] for step in result["trace"]], ["a", "b"])
        self.assertEqual(execute(result["plan"], FACTS)["trace"], result["trace"])
        self.assertEqual(result["neural_relations"], ["publisher"])
        self.assertCountEqual(result["selected_relations"], ["publisher", "author"])
        generate.assert_called_once()

    @patch("traceqa.planner_v2._generate", return_value={"start": "Arlo", "relations": ["publisher"]})
    def test_disconnected_property_abstains_with_an_explicit_reason(self, generate):
        result = predict(QUESTION, [FACTS[0], FACTS[2]])
        self.assertEqual(result["status"], "abstained")
        self.assertEqual((result["answer"], result["plan"], result["trace"]), (None, None, []))
        self.assertTrue(result["reason"])

    @patch("traceqa.planner_v2._generate")
    def test_no_question_anchor_avoids_filling_in_an_entity(self, generate):
        result = predict("Which publisher represents Arlowa?", FACTS)
        self.assertEqual(result["status"], "abstained")
        generate.assert_not_called()

    @patch("traceqa.planner_v2._generate", return_value={"start": "Arlo Park", "relations": ["author"]})
    def test_longest_anchor_and_request_isolation(self, generate):
        facts = [
            {**FACTS[0], "oracle_note": "private label"},
            fact("z", "New Book", "author", "Arlo Park"),
        ]
        result = predict("Who names Arlo Park as author?", facts)
        self.assertEqual(result["answer"], "New Book")
        request = generate.call_args.args[0]
        self.assertEqual(json.loads(request["messages"][-1]["content"]), {
            "question": "Who names Arlo Park as author?", "anchors": ["Arlo Park"], "relations": ["author"],
        })
        self.assertNotIn("private label", json.dumps(request))
        self.assertNotIn("New Book", json.dumps(request))

    @patch("traceqa.planner_v2._generate")
    def test_neural_selection_resolves_a_paraphrase_without_a_literal_mention(self, generate):
        facts = [fact("a", "Lyra", "serial number", "XA"), fact("b", "Lyra", "logo", "star")]
        generate.side_effect = [{"start": "Lyra", "relations": ["serial number"]},
                                {"start": "Lyra", "relations": ["logo"]}]
        answers = [predict("Which symbol identifies Lyra?", facts)["answer"] for _ in range(2)]
        self.assertEqual(answers, ["XA", "star"])

    @patch("traceqa.planner_v2._generate", return_value={"start": "Arlo", "relations": ["employer"]})
    def test_invalid_neural_selection_is_an_error(self, generate):
        with self.assertRaises(ModelError):
            predict(QUESTION, FACTS)

    @patch("traceqa.planner_v2._generate", return_value={"start": "Arlo", "relations": ["author"]})
    def test_multiple_reachable_answers_abstain(self, generate):
        facts = [*FACTS, fact("d", "Second Book", "author", "Arlo")]
        result = predict("What has Arlo as an author?", facts)
        self.assertEqual(result["status"], "abstained")
        self.assertIsNone(result["answer"])
