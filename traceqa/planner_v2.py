"""Ground language-model relation selection in the supplied evidence graph."""

import itertools
import json
import re
import time
import unicodedata
from difflib import SequenceMatcher

from .graph import execute
from .model import DEFAULT_BASE_URL, DEFAULT_MODEL, ModelError, _generate


PROMPT_VERSION = "traceqa-constrained-v2"
_ABSENT = "[relationship unavailable]"
_INSTRUCTION = (
    "Identify the graph relationships needed to answer the question. Pick the named starting "
    "entity from anchors. Pick only the one or two relationships the question actually asks "
    "about. A single property needs one relation. A property of a related entity needs two. "
    "List the relationships in traversal order starting at the anchor. The program will find "
    "the edge directions. If a necessary relationship is absent from the vocabulary, select "
    f"{_ABSENT}. Do not substitute a loosely related property for a missing one."
)

# These demonstrations are synthetic. The selector sees relation vocabulary,
# not example answers or the graph endpoints it could return.
_EXAMPLES = [
    ("Which company employs the author of Mira?", ["Mira"],
     ["author", "genre", "employer", "title"], "Mira", ["author", "employer"]),
    ("When was Ora published?", ["Ora"], ["author", "language", "publication date"],
     "Ora", ["publication date"]),
    ("Which nation uses Suma as its capital?", ["Suma"], ["continent", "capital", "mayor"],
     "Suma", ["capital"]),
    ("What is the birthplace of Zab's author?", ["Zab"], ["author", "date of birth", "genre"],
     "Zab", ["author", _ABSENT]),
]


def _tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _anchors(question, facts):
    """Match whole token spans, suppressing shorter names nested in a longer mention."""
    words = _tokens(question)
    labels = {f[key] for f in facts for key in ("subject", "object")}
    spans = []
    for label in sorted(labels):
        tokens = _tokens(label)
        if not tokens:
            continue
        for i in range(len(words) - len(tokens) + 1):
            end = i + len(tokens)
            if words[i:end] == tokens:
                spans.append((i, end, label))
    return sorted({label for i, j, label in spans if not any(
        a <= i and j <= b and (a < i or j < b) for a, b, _ in spans
    )})


# Normalize common English inflections and paraphrases before comparing a
# question to KG predicate labels. These groups contain no entities or answers.
_FUNCTION_WORDS = set("a an the of and or in on at by for to from with as is are was were has have".split())
_WORD_GROUPS = (
    "birth born", "death die died", "when date year", "where place location",
    "own owner owns owned", "educate educated education", "publication publish published",
    "found founder founded", "write wrote written writer", "employ employs employer employed",
    "work career", "begin began start", "speak speaks spoken", "count many number",
)
_LEMMA = {word: group.split()[0] for group in _WORD_GROUPS for word in group.split()}


def _terms(tokens):
    terms = []
    for word in tokens:
        if word in _FUNCTION_WORDS:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        terms.append(_LEMMA.get(word, word))
    return terms


def _word_match(left, right):
    if left == right:
        return 1.0
    if min(len(left), len(right)) < 3 or left[:2] != right[:2]:
        return 0.0
    similarity = SequenceMatcher(None, left, right).ratio()
    return similarity if similarity >= 0.78 else 0.0


def _mentions(question, start, relations):
    """Find distinct predicate mentions, independent of whether their edges connect."""
    anchor_words = set(_tokens(start))
    words = _terms([w for w in _tokens(question) if w not in anchor_words])
    matches = []
    vocabulary = {r: _terms(_tokens(r)) for r in relations}
    for relation, terms in vocabulary.items():
        matched = {}
        for term in terms:
            scores = [_word_match(term, w) for w in words]
            if scores and max(scores) > 0:
                i = scores.index(max(scores))
                matched[i] = max(scores[i], matched.get(i, 0))
        strength = sum(matched.values())
        # Some labels expand a distinctive head ("headquarters location" or
        # "languages spoken, written or signed"). Accept that head alone only
        # when it distinguishes this relation from other predicate heads.
        distinct_head = terms and all(
            not other or other[0] != terms[0] for r, other in vocabulary.items() if r != relation
        )
        head_mentioned = distinct_head and any(_word_match(terms[0], w) >= 0.88 for w in words)
        if terms and (strength / len(terms) >= 0.65 or head_mentioned):
            matches.append((strength, frozenset(matched), relation))
    # A single mention such as "username" must not imply two different
    # predicates. Equal alternatives are left to the neural selector.
    found = []
    used = set()
    for strength, positions, relation in sorted(matches, key=lambda m: (-m[0], m[2])):
        tied = any(s == strength and p == positions and r != relation for s, p, r in matches)
        if not tied and positions.isdisjoint(used):
            found.append(relation)
            used.update(positions)
    return found[:2]


def _input(question, anchors, relations):
    return json.dumps({"question": question, "anchors": anchors, "relations": relations},
                      ensure_ascii=False)


def _request(question, anchors, relations, model):
    messages = [{"role": "system", "content": _INSTRUCTION}]
    for q, names, vocab, start, selected in _EXAMPLES:
        messages.extend([
            {"role": "user", "content": _input(q, names, vocab)},
            {"role": "assistant", "content": json.dumps({"start": start, "relations": selected})},
        ])
    messages.append({"role": "user", "content": _input(question, anchors, relations)})
    return {
        "model": model,
        "messages": messages,
        "format": {
            "type": "object",
            "properties": {
                "start": {"enum": anchors},
                "relations": {"type": "array", "minItems": 1, "maxItems": 2,
                              "items": {"enum": [*relations, _ABSENT]}},
            },
            "required": ["start", "relations"],
            "additionalProperties": False,
        },
        "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 192},
    }


def _abstain(reason):
    return {"status": "abstained", "answer": None, "plan": None, "trace": [], "reason": reason}


def _ground(start, selected, facts):
    """Search both edge directions and both possible orders for the selected relations."""
    if _ABSENT in selected:
        return _abstain("A requested relation is missing from the evidence vocabulary.")
    viable = []
    for order in dict.fromkeys(itertools.permutations(selected)):
        for directions in itertools.product(("forward", "backward"), repeat=len(order)):
            steps = [{"relation": r, "direction": d} for r, d in zip(order, directions)]
            plan = {"start": start, "steps": steps}
            result = execute(plan, facts)
            # Walking one fact out and back is not evidence of a second hop.
            if result["status"] == "answered" and any(
                step["to"] == start for step in result["trace"]
            ):
                continue
            if result["status"] in ("answered", "ambiguous"):
                viable.append({**result, "plan": plan})
    if not viable:
        return _abstain("No path from the named entity connects all selected relations.")
    endpoints = {r["answer"] for r in viable}
    if len(endpoints) != 1 or None in endpoints:
        return _abstain("The selected relations admit multiple endpoints.")
    return viable[0]


def predict(question, facts, *, model=DEFAULT_MODEL, base_url=DEFAULT_BASE_URL):
    """Select relation labels neurally and execute a uniquely grounded path."""
    started = time.perf_counter()
    anchors = _anchors(question, facts)
    selected = []
    if anchors:
        relations = sorted({f["relation"] for f in facts})
        hints = _mentions(question, anchors[0], relations) if len(anchors) == 1 else []
        relations = hints + [r for r in relations if r not in hints]
        selection = _generate(_request(question, anchors, relations, model), base_url)
        if not isinstance(selection, dict) or selection.get("start") not in anchors:
            raise ModelError("Planner selected an unknown starting entity.")
        selected = selection.get("relations")
        if (not isinstance(selected, list) or not 1 <= len(selected) <= 2
                or not all(r in [*relations, _ABSENT] for r in selected)):
            raise ModelError("Planner selected relations outside its schema.")
        mentioned = _mentions(question, selection["start"], relations)
        neural_relations = selected
        if mentioned and _ABSENT not in selected:
            # Use literal mentions to constrain a small model that sometimes
            # adds a distractor or omits an explicitly requested predicate.
            selected = mentioned
            if len(mentioned) == 1:
                combined = list(dict.fromkeys([*mentioned, *neural_relations]))
                single = _ground(selection["start"], mentioned, facts)
                if len(combined) == 2 and single["status"] != "answered":
                    selected = combined
        result = _ground(selection["start"], selected, facts)
    else:
        result = _abstain("The question does not name an entity in the visible evidence.")
    return {**result, "neural_relations": neural_relations if anchors else [],
            "selected_relations": selected, "latency_ms": round(
        (time.perf_counter() - started) * 1000), "model": model, "prompt_version": PROMPT_VERSION}
