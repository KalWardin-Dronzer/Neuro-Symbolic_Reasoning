import argparse
import json
from pathlib import Path

from . import model as inference
from .experiment import (
    ALL_METHODS, CONDITIONS, DEFAULT_CASES, DEFAULT_RESULTS, ROOT, checked_rows, evidence,
    load_recording, metrics, predict_system, read_json, run_suite, write_json,
)
from .export import export_html
from .server import Demo, serve


def add_model_args(parser):
    parser.add_argument("--model", default="gemma3:1b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434", help="Ollama service URL")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m traceqa", description="Evidence-grounded question answering")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("serve", help="Open the recorded experiment on a local web server")
    demo.add_argument("--port", type=int, default=8765)
    export = sub.add_parser("export", help="Build a self-contained interactive HTML demo")
    export.add_argument("--output", type=Path, default=ROOT / "docs" / "index.html")
    for p in (demo, export, sub.add_parser("score", help="Verify and score a recorded experiment")):
        p.add_argument("--cases", type=Path, default=DEFAULT_CASES)
        p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)

    evaluate = sub.add_parser("evaluate", help="Run the paired live experiment with Ollama")
    evaluate.add_argument("--split", choices=("dev", "eval", "fresh"), default="fresh")
    evaluate.add_argument("--systems", choices=("all", "original"), default="all",
                          help="Compare all three systems or reproduce the original two-system benchmark")
    evaluate.add_argument("--limit", type=int, help="Use only the first N cases for a smoke run")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--cache", type=Path, default=ROOT / ".cache" / "predictions")
    evaluate.add_argument("--condition", choices=(*CONDITIONS, "both"), default="both")
    add_model_args(evaluate)
    ask = sub.add_parser("ask", help="Ask a new question over a case's evidence using the live model")
    ask.add_argument("case_id")
    ask.add_argument("question")
    ask.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    ask.add_argument("--condition", choices=CONDITIONS, default="full")
    add_model_args(ask)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            serve(args.cases, args.results, args.port)
        elif args.command == "export":
            export_html(Demo(*load_recording(args.cases, args.results)), args.output)
            print(f"Saved the offline inspector to {args.output}.")
        elif args.command == "score":
            cases, report = load_recording(args.cases, args.results)
            result = metrics(cases, report, checked_rows(cases, report))
            print(json.dumps(result, indent=2))
        elif args.command == "ask":
            case = next((c for c in read_json(args.cases) if c["id"] == args.case_id), None)
            if case is None:
                parser.error(f"case {args.case_id!r} is absent from the chosen pack")
            visible, _ = evidence(case, args.condition)
            result = {method: predict_system(args.question, visible, method, model=args.model, base_url=args.base_url)
                      for method in ALL_METHODS}
            print(json.dumps(result, indent=2))
        else:
            cases = read_json(ROOT / "data" / (args.split + ".json"))
            if args.limit is not None:
                if args.limit < 1:
                    parser.error("--limit must be positive")
                cases = cases[:args.limit]
            conditions = CONDITIONS if args.condition == "both" else (args.condition,)
            report = run_suite(cases, model=args.model, base_url=args.base_url, conditions=conditions,
                               split=args.split, cache_dir=args.cache, progress=lambda s: print(s, flush=True),
                               compare_planners=args.systems == "all")
            report["case_limit"] = args.limit
            checked_rows(cases, report)
            write_json(args.output, report, pretty=True)
            print(f"Saved {len(report['rows'])} paired runs to {args.output}.")
    except (OSError, ValueError, inference.ModelError) as exc:
        parser.exit(1, f"TraceQA: {exc}\n")


if __name__ == "__main__":
    main()
