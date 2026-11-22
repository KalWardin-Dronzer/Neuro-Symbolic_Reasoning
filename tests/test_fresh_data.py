"""Check the frozen second evaluation set independently of its sampler."""

import hashlib
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from traceqa.graph import execute


DATA = Path(__file__).resolve().parents[1] / "data"
FRESH_SHA256 = "58da0bb6076f47c9a7c086a1b162f4bcb4c843527df39cc11520e60bc1535432"


def canonical(text):
    return " ".join(text.casefold().split())


def program(case):
    plan = case["gold_plan"]
    return canonical(plan["start"]), tuple(
        (canonical(step["relation"]), step["direction"]) for step in plan["steps"]
    )


class FreshEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fresh = json.loads((DATA / "fresh.json").read_text(encoding="utf-8"))
        cls.previous = []
        for filename in ("dev.json", "eval.json"):
            cls.previous.extend(json.loads((DATA / filename).read_text(encoding="utf-8")))

    def test_fingerprint_hop_balance_and_distinct_queries(self):
        serialized = (DATA / "fresh.json").read_text(encoding="utf-8").encode("utf-8")
        self.assertEqual(hashlib.sha256(serialized).hexdigest(), FRESH_SHA256)
        self.assertEqual(Counter(row["hops"] for row in self.fresh), {1: 50, 2: 50})
        for row in self.fresh:
            self.assertRegex(row["id"], r"^kqa-val-[0-9]{5}$")
        for key in (lambda c: c["id"], lambda c: canonical(c["question"]), program):
            fresh_keys = {key(c) for c in self.fresh}
            self.assertEqual(len(fresh_keys), len(self.fresh))
            self.assertTrue(fresh_keys.isdisjoint(key(c) for c in self.previous))

    def test_gold_citations_and_withheld_evidence(self):
        for case in self.fresh:
            with self.subTest(case=case["id"]):
                plan, facts, support = case["gold_plan"], case["facts"], case["support_ids"]
                self.assertEqual(len(facts), 8)
                self.assertEqual(len(set(f["id"] for f in facts)), 8)
                full = execute(plan, facts)
                self.assertEqual(full["answer"], case["answer"])
                self.assertEqual([step["fact_id"] for step in full["trace"]], support)

                masked = [fact for fact in facts if fact["id"] != support[-1]]
                self.assertEqual(len(masked), 7)
                self.assertEqual(execute(plan, masked)["status"], "abstained")
                # Treat all relations as interchangeable and bidirectional to
                # catch surviving reciprocal edges or two-hop alternate routes.
                neighbors = defaultdict(set)
                for fact in masked:
                    a, b = canonical(fact["subject"]), canonical(fact["object"])
                    neighbors[a].add(b)
                    neighbors[b].add(a)
                start, target = canonical(plan["start"]), canonical(case["answer"])
                self.assertNotIn(target, neighbors[start])
                self.assertTrue(neighbors[start].isdisjoint(neighbors[target]))
