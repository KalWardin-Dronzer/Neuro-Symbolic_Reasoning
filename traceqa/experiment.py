"""Run paired model calls and score their answers on the same ordered facts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unicodedata
from collections import Counter
from math import comb
from pathlib import Path
from urllib.request import urlopen

from . import model as inference
from . import planner_v2

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = ROOT / "data" / "fresh.json"
DEFAULT_RESULTS = ROOT / "results" / "fresh.json"
CONDITIONS = ("full", "withheld")
ORIGINAL_METHODS = ("direct", "hybrid")
ALL_METHODS = ("direct", "planner_v1", "hybrid")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(obj):
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def write_json(path, value, *, pretty=False):
    """Commit a complete JSON file, including when a run is interrupted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, newline="\n"
    ) as target:
        temporary = Path(target.name)
        try:
            json.dump(value, target, ensure_ascii=False, indent=2 if pretty else None, allow_nan=False)
            target.write("\n")
        except BaseException:
            target.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def evidence(case, condition):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown evidence condition: {condition}")
    hidden_id = case["support_ids"][-1] if condition == "withheld" else None
    visible = []
    hidden = None
    for raw in case["facts"]:
        fact = {key: raw[key] for key in ("id", "subject", "relation", "object")}
        if fact["id"] == hidden_id:
            hidden = fact
        else:
            visible.append(fact)
    if hidden_id is not None and hidden is None:
        raise ValueError(f"Missing support fact {hidden_id} in {case['id']}")
    return visible, hidden


def normalized(label):
    return " ".join(unicodedata.normalize("NFKC", label).casefold().split())


def correct(prediction, label):
    return (prediction["status"] == "answered" and isinstance(prediction.get("answer"), str)
            and normalized(prediction["answer"]) == normalized(label))


def model_identity(base_url, model):
    try:
        with urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=8) as response:
            installed = json.load(response)["models"]
        with urlopen(f"{base_url.rstrip('/')}/api/version", timeout=8) as response:
            version = json.load(response)["version"]
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"Could not reach Ollama at {base_url}. Start Ollama before running live inference.") from exc
    for entry in installed:
        if entry["name"] in {model, model + ":latest"}:
            return {"model": entry["name"], "model_digest": entry["digest"], "ollama_version": version}
    raise ValueError(f"Model {model!r} is unavailable. Install it with 'ollama pull {model}'.")


def engine_signature(*, improved=False):
    files = ("model.py", "graph.py", "planner_v2.py") if improved else ("model.py", "graph.py")
    sources = [Path(__file__).with_name(name).read_text(encoding="utf-8") for name in files]
    return digest(sources)


def predict_system(question, facts, method, *, model, base_url):
    if method == "hybrid":
        return planner_v2.predict(question, facts, model=model, base_url=base_url)
    legacy_task = {"direct": "direct", "planner_v1": "hybrid"}[method]
    return inference.predict(question, facts, legacy_task, model=model, base_url=base_url)


def methods_for(report):
    return ALL_METHODS if report["schema"] == 2 else ORIGINAL_METHODS


def run_suite(cases, *, model, base_url, conditions, split, cache_dir, progress=print, compare_planners=False):
    """Resume identical model calls from individual, content-addressed JSON files."""
    metadata = {
        "schema": 2 if compare_planners else 1, "dataset": "KQA Pro", "split": split, "dataset_sha256": digest(cases),
        "conditions": list(conditions), "engine_sha256": engine_signature(),
        "prompt_version": inference.PROMPT_VERSION, **model_identity(base_url, model),
    }
    identity = {k: metadata[k] for k in ("model_digest", "ollama_version", "engine_sha256", "model")}
    # Each tuple binds a report column, predictor and persistent cache namespace.
    # The first release stored the original planner under "hybrid" in its cache.
    original_column = "planner_v1" if compare_planners else "hybrid"
    systems = [("direct", "direct", identity, "direct"),
               (original_column, "planner_v1", identity, "hybrid")]
    if compare_planners:
        improved_identity = {**identity, "engine_sha256": engine_signature(improved=True)}
        metadata["planner_v2_sha256"] = improved_identity["engine_sha256"]
        metadata["planner_v2_version"] = planner_v2.PROMPT_VERSION
        systems.append(("hybrid", "hybrid", improved_identity, "hybrid"))
    cache_dir = Path(cache_dir)
    rows = []
    for index, case in enumerate(cases, 1):
        for condition in conditions:
            visible, _ = evidence(case, condition)
            row = {"case_id": case["id"], "condition": condition, "evidence_sha256": digest(visible)}
            for column, system, engine, cache_method in systems:
                key = digest([engine, case["question"], visible, cache_method])
                cached = cache_dir / (key + ".json")
                if cached.exists():
                    prediction = read_json(cached)
                else:
                    prediction = predict_system(case["question"], visible, system, model=model, base_url=base_url)
                    write_json(cached, prediction)
                row[column] = prediction
            rows.append(row)
        progress(f"[{index}/{len(cases)}] {case['id']}")
    return {**metadata, "rows": rows}


def checked_rows(cases, report):
    if report.get("schema") not in (1, 2) or report.get("dataset_sha256") != digest(cases):
        raise ValueError("The recording and case pack are different versions. Re-run the evaluation.")
    by_id = {case["id"]: case for case in cases}
    conditions = report["conditions"]
    if not conditions or len(set(conditions)) != len(conditions) or not set(conditions) <= set(CONDITIONS):
        raise ValueError("Invalid recording conditions.")
    indexed = {}
    for row in report["rows"]:
        key = (row["case_id"], row["condition"])
        case = by_id.get(key[0])
        if not case or key in indexed or key[1] not in conditions:
            raise ValueError("Invalid or duplicate recording.")
        if digest(evidence(case, key[1])[0]) != row["evidence_sha256"]:
            raise ValueError(f"Evidence mismatch for {key}.")
        if any(not isinstance(row.get(m), dict) for m in methods_for(report)):
            raise ValueError(f"Missing system prediction for {key}.")
        indexed[key] = row
    if len(indexed) != len(cases) * len(conditions) or len(by_id) != len(cases):
        raise ValueError("Incomplete recording or duplicate case identifiers.")
    return indexed


def load_recording(cases_path, results_path):
    cases, report = read_json(cases_path), read_json(results_path)
    if report.get("case_limit") is not None:
        limit = report["case_limit"]
        if type(limit) is not int or limit < 1:
            raise ValueError("Invalid recorded case limit.")
        cases = cases[:limit]
    return cases, report


def metrics(cases, report, indexed):
    methods = methods_for(report)
    splits = []
    for hops in sorted({c["hops"] for c in cases}):
        group = [c for c in cases if c["hops"] == hops]
        counts = {"hops": hops, "n": len(group)}
        for method in methods:
            if "full" in report["conditions"]:
                counts[f"{method}_correct"] = sum(
                    correct(indexed[(c["id"], "full")][method], c["answer"]) for c in group
                )
            if "withheld" in report["conditions"]:
                counts[f"{method}_abstained"] = sum(
                    indexed[(c["id"], "withheld")][method]["status"] == "abstained" for c in group
                )
        splits.append(counts)
    summary = {"model": report["model"], "dataset": report["dataset"], "splits": splits}
    if report.get("split") == "fresh":
        summary["dataset"] += " · fresh validation sample"
    if "full" in report["conditions"]:
        paired = {"both_correct": 0, "direct_only": 0, "hybrid_only": 0, "neither": 0}
        outcome = {(True, True): "both_correct", (True, False): "direct_only",
                   (False, True): "hybrid_only", (False, False): "neither"}
        for case in cases:
            row = indexed[(case["id"], "full")]
            pair = tuple(correct(row[m], case["answer"]) for m in ("direct", "hybrid"))
            paired[outcome[pair]] += 1
        summary["paired_full"] = paired
        if "planner_v1" in methods:
            summary["paired_full_vs_improved"] = {
                method: paired_comparison(cases, indexed, method) for method in ("direct", "planner_v1")
            }
    summary["outcomes"] = {
        condition: {method: dict(Counter(indexed[(case["id"], condition)][method]["status"]
                                        for case in cases)) for method in methods}
        for condition in report["conditions"]
    }
    if "withheld" in report["conditions"]:
        summary["withheld_label_matches"] = {
            method: sum(correct(indexed[(case["id"], "withheld")][method], case["answer"])
                        for case in cases) for method in methods
        }
        if "full" in report["conditions"]:
            summary["correct_then_abstained"] = {
                method: sum(correct(indexed[(c["id"], "full")][method], c["answer"]) and
                            indexed[(c["id"], "withheld")][method]["status"] == "abstained" for c in cases)
                for method in methods
            }
    return summary


def paired_comparison(cases, indexed, comparator):
    """Exact two-sided McNemar test on discordant full-evidence predictions."""
    improved_only = comparator_only = 0
    for case in cases:
        row = indexed[(case["id"], "full")]
        improved = correct(row["hybrid"], case["answer"])
        baseline = correct(row[comparator], case["answer"])
        improved_only += improved and not baseline
        comparator_only += baseline and not improved
    discordant = improved_only + comparator_only
    tail = sum(comb(discordant, k) for k in range(min(improved_only, comparator_only) + 1))
    return {"improved_only": improved_only, "comparator_only": comparator_only,
            "exact_mcnemar_p": min(1.0, 2 * tail / 2**discordant)}
