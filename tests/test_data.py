"""Validate the published evidence independently from the production executor."""

import hashlib
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from scripts.prepare_kqa import literal


DATA = Path(__file__).resolve().parents[1] / "data"
SNAPSHOTS = {
    "dev": ("train", 10, "c30b7590e4e4daa01687ab792c79cb3837d67e7e410b77b31a7078501e025e81"),
    "eval": ("val", 50, "240d169a0fad2b338e1ed485672c0240e8ab4cb8e682190c1097a97f13a58470"),
}


def normalized(value):
    return " ".join(value.casefold().split())


def connected_in_two_steps(facts, start, target):
    adjacent = defaultdict(set)
    for fact in facts:
        source, dest = normalized(fact["subject"]), normalized(fact["object"])
        adjacent[source].add(dest)
        adjacent[dest].add(source)
    start, target = normalized(start), normalized(target)
    return target in adjacent[start] or bool(adjacent[start] & adjacent[target])


class FixedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packs = {
            name: json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
            for name in SNAPSHOTS
        }

    def test_split_origin_balance_and_snapshot(self):
        for name, (source, per_hop, digest) in SNAPSHOTS.items():
            with self.subTest(name=name):
                cases = self.packs[name]
                self.assertEqual(Counter(c["hops"] for c in cases), {1: per_hop, 2: per_hop})
                for case in cases:
                    self.assertRegex(case["id"], rf"^kqa-{source}-[0-9]{{5}}$")
                # Newlines can be converted by Git on Windows.
                raw = (DATA / f"{name}.json").read_text(encoding="utf-8").encode("utf-8")
                self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)

    def test_question_and_query_instances_are_disjoint(self):
        rows = self.packs["dev"] + self.packs["eval"]
        self.assertEqual(len(rows), len({c["id"] for c in rows}))
        self.assertEqual(len(rows), len({normalized(c["question"]) for c in rows}))
        plans = {json.dumps(c["gold_plan"], sort_keys=True) for c in rows}
        self.assertEqual(len(plans), len(rows))

    def test_gold_path_reaches_only_labeled_answer(self):
        for cases in self.packs.values():
            for c in cases:
                with self.subTest(case=c["id"]):
                    start = c["gold_plan"]["start"]
                    steps = c["gold_plan"]["steps"]
                    self.assertEqual(len(steps), c["hops"])
                    self.assertEqual(len(c["support_ids"]), c["hops"])
                    self.assertEqual(len(c["facts"]), 8)
                    facts = {(f["subject"], f["relation"], f["object"]) for f in c["facts"]}
                    self.assertEqual(len(facts), 8)
                    self.assertEqual([f["id"] for f in c["facts"]], [f"F{i}" for i in range(1, 9)])
                    for step, expected_id in zip(steps, c["support_ids"]):
                        self.assertIn(step["direction"], ("forward", "backward"))
                        anchor, target = (("subject", "object") if step["direction"] == "forward"
                                          else ("object", "subject"))
                        hits = [f for f in c["facts"]
                                if normalized(f[anchor]) == normalized(start)
                                and normalized(f["relation"]) == normalized(step["relation"])]
                        self.assertEqual([f["id"] for f in hits], [expected_id])
                        start = hits[0][target]
                    self.assertEqual(start, c["answer"])

    def test_withholding_breaks_even_an_undirected_path(self):
        for cases in self.packs.values():
            for c in cases:
                with self.subTest(case=c["id"]):
                    start, answer = c["gold_plan"]["start"], c["answer"]
                    self.assertTrue(connected_in_two_steps(c["facts"], start, answer))
                    masked = [f for f in c["facts"] if f["id"] != c["support_ids"][-1]]
                    self.assertFalse(connected_in_two_steps(masked, start, answer))

    def test_canonical_attribute_values(self):
        self.assertEqual(literal({"type": "date", "value": "2000/2/3"}), "2000-02-03")
        self.assertEqual(literal({"type": "quantity", "value": 8.0, "unit": "1"}), "8")
        self.assertEqual(literal({"type": "quantity", "value": 1.5, "unit": "metre"}), "1.5 metre")
        self.assertEqual(literal({"type": "string", "value": "0023"}), "0023")


if __name__ == "__main__":
    unittest.main()
