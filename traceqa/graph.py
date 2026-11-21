"""Execute short relation paths over the exact labels in an evidence pack."""


def _valid_plan(plan):
    if not isinstance(plan, dict) or set(plan) != {"start", "steps"}:
        return False
    steps = plan["steps"]
    if not isinstance(plan["start"], str) or not plan["start"].strip():
        return False
    if not isinstance(steps, list) or not 1 <= len(steps) <= 2:
        return False
    return all(
        isinstance(step, dict)
        and set(step) == {"relation", "direction"}
        and isinstance(step["relation"], str)
        and bool(step["relation"].strip())
        and step["direction"] in ("forward", "backward")
        for step in steps
    )


def execute(plan, facts):
    """Return a unique reachable endpoint and one supporting path, if available.

    Intermediate branching is allowed. If multiple paths converge, retain one
    deterministic witness. Distinct final endpoints make the answer ambiguous.
    """
    if not _valid_plan(plan):
        return {"status": "invalid_plan", "answer": None, "trace": []}

    # Sort by citation so reordering facts cannot change which proof we display.
    ordered_facts = sorted(facts, key=lambda fact: fact["id"])
    paths = {plan["start"].strip(): []}
    for step in plan["steps"]:
        relation = step["relation"].strip()
        direction = step["direction"]
        source, target = ("subject", "object") if direction == "forward" else ("object", "subject")
        next_paths = {}
        for node, path in paths.items():
            for fact in ordered_facts:
                if fact[source] != node or fact["relation"] != relation:
                    continue
                end = fact[target]
                if end not in next_paths:
                    hop = {"from": node, "relation": relation, "direction": direction,
                           "to": end, "fact_id": fact["id"]}
                    next_paths[end] = [*path, hop]
        if not next_paths:
            # Return a maximal partial witness and the exact operation that failed.
            node, path = next(iter(paths.items()))
            missing = {"from": node, "relation": relation, "direction": direction,
                       "to": None, "fact_id": None}
            return {"status": "abstained", "answer": None, "trace": [*path, missing]}
        paths = next_paths

    if len(paths) > 1:
        return {"status": "ambiguous", "answer": None, "trace": [], "candidates": sorted(paths)}
    answer, trace = next(iter(paths.items()))
    return {"status": "answered", "answer": answer, "trace": trace}
