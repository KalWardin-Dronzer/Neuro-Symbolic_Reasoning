"""Build reproducible one- and two-hop evidence packs from KQA Pro."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import urllib.request
from collections import defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
REVISION = "0b26da66cec9a4d1e42bde3560aeae9f89f6433b"
BASE_URL = f"https://huggingface.co/datasets/drt/kqa_pro/resolve/{REVISION}"
HASHES = {
    "kb.json": "04da7408320c5cb7023c44372cce32846d56d369d8865d2e61a18c3956661a7c",
    "train.json": "e9fbe4c1cdf207aac83ae0d5e4a1a53a9965a2b13b403de699ca6d5dae6e4510",
    "val.json": "b4aed6ab3d7ad071722064fe3bb02bc028cfbeb15da5f7115d57a1e2d198f3bb",
}
PACK_SIZE = 8
SEED = "traceqa-kqa-v1"
PRIOR_PACKS = {
    "dev": "c30b7590e4e4daa01687ab792c79cb3837d67e7e410b77b31a7078501e025e81",
    "eval": "240d169a0fad2b338e1ed485672c0240e8ab4cb8e682190c1097a97f13a58470",
}


class Edge(NamedTuple):
    subject: str
    relation: str
    object: str


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_files(folder: Path, download: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        path = folder / name
        if not path.exists() and download:
            partial = folder / (name + ".part")
            try:
                print(f"Downloading {name} ...", flush=True)
                urllib.request.urlretrieve(f"{BASE_URL}/{name}?download=true", partial)
                if fingerprint(partial) != expected:
                    raise ValueError(f"Unexpected download checksum for {name}")
                os.replace(partial, path)
            finally:
                partial.unlink(missing_ok=True)
        if not path.is_file() or fingerprint(path) != expected:
            raise ValueError(f"Expected {name} with SHA-256 {expected} in {folder}. "
                             "Supply the pinned release or use --download in an empty directory.")


def literal(value: dict) -> str:
    raw = value["value"]
    if value["type"] == "date":
        year, month, day = map(int, raw.split("/"))
        return date(year, month, day).isoformat()
    if value["type"] == "quantity":
        number = int(raw) if float(raw).is_integer() else raw
        unit = value["unit"]
        return str(number) if unit == "1" else f"{number} {unit}"
    return str(raw)


class Snapshot:
    def __init__(self, kb: dict):
        self.entities = kb["entities"]
        self.concepts = kb["concepts"]
        self.names = {key: item["name"] for key, item in self.entities.items()}
        self.by_name = defaultdict(list)
        for key, name in self.names.items():
            self.by_name[name.casefold()].append(key)
        self.lookup = defaultdict(set)
        self.near = defaultdict(set)
        self.by_relation = defaultdict(set)
        for key, entity in self.entities.items():
            for relation in entity["relations"]:
                target = relation["object"]
                if target not in self.names:
                    continue
                head, tail = (key, target) if relation["direction"] == "forward" else (target, key)
                self.add(head, relation["predicate"], tail, attribute=False)
            for attr in entity["attributes"]:
                self.add(key, attr["key"], literal(attr["value"]), attribute=True)
        # Materialize a stable order once. Sampling from sets depends on PYTHONHASHSEED.
        self.by_relation = {key: sorted(edges) for key, edges in self.by_relation.items()}

    def add(self, head: str, relation: str, tail: str, attribute: bool) -> None:
        function = "QueryAttr" if attribute else "Relate"
        self.lookup[(head, function, relation, "forward")].add(tail)
        if not attribute:
            self.lookup[(tail, function, relation, "backward")].add(head)
        end = tail if attribute else self.names[tail]
        edge = Edge(self.names[head], relation, end)
        if not all(0 < len(part) <= 120 for part in edge) or head == tail:
            return
        self.near[edge.subject].add(edge)
        if not attribute:
            self.near[edge.object].add(edge)
        self.by_relation[relation].add(edge)

    @lru_cache(maxsize=None)
    def types(self, node: str) -> set[str]:
        queue = list(self.entities[node]["instanceOf"])
        visited = set()
        while queue:
            concept = queue.pop()
            if concept not in visited:
                visited.add(concept)
                queue.extend(self.concepts[concept]["instanceOf"])
        return {self.concepts[c]["name"] for c in visited}

    def path(self, row: dict) -> tuple[dict, list[Edge]] | None:
        ops = row["program"]
        pattern = tuple(op["function"] for op in ops)
        if pattern not in {
            ("Find", "QueryAttr"), ("Find", "Relate", "FilterConcept", "What"),
            ("Find", "Relate", "FilterConcept", "QueryAttr"),
            ("Find", "Relate", "FilterConcept", "Relate", "FilterConcept", "What"),
        }:
            return None
        if any(op["dependencies"] != ([i - 1] if i else []) for i, op in enumerate(ops)):
            return None
        [start] = ops[0]["inputs"]
        matches = self.by_name[start.casefold()]
        if len(matches) != 1:
            return None
        key = matches[0]
        if self.names[key] != start:
            return None
        current = start
        visited = {start.casefold()}
        chain, steps = [], []
        for op in ops[1:]:
            function = op["function"]
            if function == "What":
                continue
            if function == "FilterConcept":
                if op["inputs"][0] not in self.types(key):
                    return None
                continue
            relation = op["inputs"][0]
            direction = op["inputs"][1] if function == "Relate" else "forward"
            matches = self.lookup.get((key, function, relation, direction), set())
            if len(matches) != 1:
                return None
            key = next(iter(matches))
            end = self.names[key] if function == "Relate" else key
            if end.casefold() in visited or (function == "Relate" and len(self.by_name[end.casefold()]) != 1):
                return None
            visited.add(end.casefold())
            edge = Edge(current, relation, end) if direction == "forward" else Edge(end, relation, current)
            if edge not in self.near.get(current, ()):
                return None
            steps.append({"relation": relation, "direction": direction})
            chain.append(edge)
            current = end
        if current != row["answer"]:
            return None
        return {"start": start, "steps": steps}, chain


def evidence(snapshot: Snapshot, plan: dict, chain: list[Edge], case_id: str) -> tuple[list[dict], list[str]]:
    rng = random.Random(f"{SEED}/{case_id}")
    selected = list(chain)
    # A distractor must not introduce a second endpoint for a gold hop after
    # entities and literal values have both been projected into display strings.
    slots = []
    origins = []
    current = plan["start"]
    for step, edge in zip(plan["steps"], chain):
        side = 0 if step["direction"] == "forward" else 2
        origins.append(current)
        slots.append((current.casefold(), step["relation"].casefold(), side))
        current = edge[2 - side]

    def choose(pool):
        # Treat every remaining edge as bidirectional and ignore its predicate.
        # This conservative test also catches reciprocal facts with different
        # names, e.g. "father" and "child", when the support edge is withheld.
        start, answer = plan["start"].casefold(), current.casefold()
        neighbors = {start: {start}, answer: {answer}}
        for edge in selected:
            if edge == chain[-1]:
                continue
            a, b = edge.subject.casefold(), edge.object.casefold()
            for anchor in (start, answer):
                if a == anchor:
                    neighbors[anchor].add(b)
                if b == anchor:
                    neighbors[anchor].add(a)

        def allowed(edge):
            a, b = edge.subject.casefold(), edge.object.casefold()
            for anchor, opposite in ((start, answer), (answer, start)):
                if ((a == anchor and b in neighbors[opposite]) or
                        (b == anchor and a in neighbors[opposite])):
                    return False
            return not any(edge[side].casefold() == entity and edge.relation.casefold() == rel
                           for entity, rel, side in slots)

        candidates = [e for e in pool if e not in selected and allowed(e)]
        if candidates and len(selected) < PACK_SIZE:
            selected.append(rng.choice(candidates))

    for edge in chain:
        choose(snapshot.by_relation[edge.relation])
    for label in origins:
        # Pick a different fact anchored at each hop's origin.
        choose(sorted(snapshot.near[label]))
    # A distractor about the answer can keep the target visible after its proof is hidden.
    choose(sorted(snapshot.near.get(current, ())))
    nearby = sorted(set().union(*(snapshot.near.get(v, set()) for e in chain for v in (e.subject, e.object))))
    while len(selected) < PACK_SIZE:
        previous = len(selected)
        choose(nearby)
        if len(selected) == previous:
            break
    relations = sorted(snapshot.by_relation)
    while len(selected) < PACK_SIZE:
        choose(snapshot.by_relation[rng.choice(relations)])

    rng.shuffle(selected)
    ids = {e: f"F{i}" for i, e in enumerate(selected, start=1)}
    facts = [{"id": ids[e], **e._asdict()} for e in selected]
    return facts, [ids[e] for e in chain]


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def query_key(plan: dict) -> tuple:
    return (normalize(plan["start"]), tuple((normalize(s["relation"]), s["direction"])
                                           for s in plan["steps"]))


def build_split(snapshot: Snapshot, source: list[dict], split: str, per_hop: int,
                excluded: set[str], *, held_out_from: list[dict] | None = None) -> list[dict]:
    buckets = defaultdict(list)
    seen = set(excluded)
    prior = held_out_from or []
    seen.update(normalize(c["question"]) for c in prior)
    excluded_ids = {c["id"] for c in prior}
    seen_queries = {query_key(c["gold_plan"]) for c in prior}
    seed = f"{SEED}/fresh" if held_out_from is not None else SEED
    indices = list(range(len(source)))
    random.Random(f"{seed}/{split}").shuffle(indices)
    for index in indices:
        row = source[index]
        question = normalize(row["question"])
        if question in seen or f"kqa-{split}-{index:05}" in excluded_ids:
            continue
        result = snapshot.path(row)
        if result is None:
            continue
        plan, chain = result
        if held_out_from is not None:
            key = query_key(plan)
            if key in seen_queries:
                continue
            seen_queries.add(key)
        seen.add(question)
        kind = "attribute" if row["program"][-1]["function"] == "QueryAttr" else "entity"
        buckets[len(chain), kind].append((index, plan, chain))
    selected = []
    for hops in (1, 2):
        entities = buckets[hops, "entity"]
        attributes = buckets[hops, "attribute"]
        # Try for an even mix of terminal entity and terminal literal lookups.
        n_entities = min(len(entities), max(per_hop - len(attributes), (per_hop + 1) // 2))
        group = entities[:n_entities] + attributes[:per_hop - n_entities]
        if len(group) != per_hop:
            raise ValueError(f"Only {len(group)} eligible {hops}-hop records in {split}")
        selected.extend(group)
    random.Random(f"{seed}/order/{split}").shuffle(selected)
    cases = []
    for index, plan, chain in selected:
        row = source[index]
        case_id = f"kqa-{split}-{index:05}"
        facts, supports = evidence(snapshot, plan, chain, case_id)
        cases.append({"id": case_id, "question": row["question"], "answer": row["answer"],
                      "hops": len(chain), "facts": facts, "gold_plan": plan, "support_ids": supports})
    print(f"{split}: {dict(sorted((str(k), len(v)) for k, v in buckets.items()))} eligible; {len(cases)} selected")
    return cases


def read_prior_packs() -> list[dict]:
    prior = []
    for filename, expected in PRIOR_PACKS.items():
        text = (ROOT / "data" / f"{filename}.json").read_text(encoding="utf-8")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != expected:
            raise ValueError(f"The prior {filename} pack differs from the published fingerprint")
        prior.extend(json.loads(text))
    return prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / ".cache/kqa-pro")
    parser.add_argument("--download", action="store_true", help="Fetch missing files from a pinned mirror")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--fresh", action="store_true",
                        help="Write only fresh.json, excluding the published dev and eval samples")
    args = parser.parse_args()
    source_files(args.source_dir, args.download)
    with (args.source_dir / "kb.json").open(encoding="utf-8") as stream:
        snapshot = Snapshot(json.load(stream))
    excluded = set()
    previous = read_prior_packs() if args.fresh else None
    splits = (("fresh", "val", 50),) if args.fresh else (("dev", "train", 10), ("eval", "val", 50))
    for filename, split, per_hop in splits:
        with (args.source_dir / f"{split}.json").open(encoding="utf-8") as stream:
            rows = json.load(stream)
        cases = build_split(snapshot, rows, split, per_hop, excluded, held_out_from=previous)
        del rows
        excluded.update(normalize(r["question"]) for r in cases)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / f"{filename}.json"
        path.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
