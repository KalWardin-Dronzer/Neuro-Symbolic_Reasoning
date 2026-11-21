"""One local language model, two output tasks, and identical visible evidence."""

import json
import time
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .graph import execute


DEFAULT_MODEL = "gemma3:1b"
DEFAULT_BASE_URL = "http://127.0.0.1:11434"
PROMPT_VERSION = "traceqa-v1"

_COMMON = (
    "Answer a knowledge graph question using only the supplied facts. "
    "Each fact is [subject, relation, object]. Read the exact entity and relation names. "
    "A question can require one or two linked facts."
)
_DIRECT = (
    'Follow the links mentally and return {"answer":"exact entity or value from the facts"}. '
    'If the facts do not establish a unique answer, return {"answer":null}. '
    "Never fill in a missing fact from memory."
)
_HYBRID = (
    "Translate the question to a path for a graph executor. Start with the entity named in "
    "the question. Write one step per requested relationship, in traversal order, even if "
    "a supporting fact is missing. Copy relation names from the facts when available. "
    "Use forward to go from subject to object, backward to go from object to subject. "
    "A single requested property takes exactly one step. Stop at the requested entity or value. "
    "Return a start entity and an ordered list of steps."
)

# Handwritten demonstrations shared across both tasks. No benchmark examples
# or reference programs are used to build or select prompts at run time.
_EXAMPLES = [
    (
        "What is the hometown of the author of Mira?",
        [["Mira", "author", "Ada"], ["Ada", "hometown", "Linden"], ["Mira", "genre", "ballad"]],
        "Linden", "Mira", [("author", "forward"), ("hometown", "forward")],
    ),
    (
        "What year was Ora published?",
        [["Ora", "publication year", "1984"], ["Ora", "genre", "pop"]],
        "1984", "Ora", [("publication year", "forward")],
    ),
    (
        "Which continent contains the country whose capital is Suma?",
        [["Vale", "capital", "Suma"], ["Vale", "continent", "Maru"]],
        "Maru", "Suma", [("capital", "backward"), ("continent", "forward")],
    ),
    (
        "What is the birthplace of Zab?",
        [["Zab", "occupation", "poet"]], None, "Zab", [("birthplace", "forward")],
    ),
]

_STEP_SCHEMA = {
    "type": "object",
    "properties": {"relation": {"type": "string"}, "direction": {"enum": ["forward", "backward"]}},
    "required": ["relation", "direction"],
    "additionalProperties": False,
}
_SCHEMAS = {
    "direct": {
        "type": "object",
        "properties": {"answer": {"type": ["string", "null"]}},
        "required": ["answer"],
        "additionalProperties": False,
    },
    "hybrid": {
        "type": "object",
        "properties": {
            "start": {"type": "string"},
            "steps": {"type": "array", "items": _STEP_SCHEMA, "minItems": 1, "maxItems": 2},
        },
        "required": ["start", "steps"],
        "additionalProperties": False,
    },
}


class ModelError(RuntimeError):
    """An inference request failed to produce a usable model completion."""


def build_request(question, facts, method, *, model=DEFAULT_MODEL):
    """Construct both prompts from the same example inputs and candidate facts."""
    if method not in _SCHEMAS:
        raise ValueError(f"Unknown method: {method!r}")
    triples = [[f["subject"], f["relation"], f["object"]] for f in facts]
    evidence = json.dumps({"question": question, "facts": triples}, ensure_ascii=False)
    instruction = _DIRECT if method == "direct" else _HYBRID
    messages = [{"role": "system", "content": f"{_COMMON} {instruction}"}]
    for q, example_facts, answer, start, path in _EXAMPLES:
        example_input = {"question": q, "facts": example_facts}
        if method == "direct":
            example_output = {"answer": answer}
        else:
            steps = [{"relation": rel, "direction": direction} for rel, direction in path]
            example_output = {"start": start, "steps": steps}
        messages.extend([
            {"role": "user", "content": json.dumps(example_input)},
            {"role": "assistant", "content": json.dumps(example_output)},
        ])
    messages.append({"role": "user", "content": evidence})
    return {
        "model": model,
        "messages": messages,
        "format": _SCHEMAS[method],
        "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_predict": 192, "num_ctx": 4096},
    }


def _generate(request_body, base_url):
    request = Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            payload = json.load(response)
        if not isinstance(payload, dict) or payload.get("done") is not True:
            raise ModelError("Ollama returned an incomplete response.")
        if payload.get("done_reason") == "length":
            raise ModelError("Ollama reached the generation limit.")
        return json.loads(payload["message"]["content"])
    except HTTPError as exc:
        raise ModelError(f"Ollama returned HTTP {exc.code} for model {request_body['model']!r}.") from exc
    except (URLError, OSError, HTTPException) as exc:
        raise ModelError(f"Could not complete the Ollama request at {base_url}.") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise ModelError("Ollama returned an unreadable structured response.") from exc


def predict(question, facts, method, *, model=DEFAULT_MODEL, base_url=DEFAULT_BASE_URL):
    """Run direct QA or neural planning with symbolic execution over the same facts."""
    started = time.perf_counter()
    body = build_request(question, facts, method, model=model)
    output = _generate(body, base_url)
    if method == "hybrid":
        result = execute(output, facts)
        result["plan"] = output
    else:
        if not isinstance(output, dict) or set(output) != {"answer"}:
            raise ModelError("Direct completion did not match the answer schema.")
        answer = output["answer"]
        if answer is not None and not isinstance(answer, str):
            raise ModelError("Direct answer must be a string or null.")
        if isinstance(answer, str):
            answer = answer.strip() or None
        result = {"status": "answered" if answer else "abstained",
                  "answer": answer, "trace": [], "plan": None}
    return {
        **result,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "model": model,
        "prompt_version": PROMPT_VERSION,
    }
