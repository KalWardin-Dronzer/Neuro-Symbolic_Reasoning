"""Read-only local demo backed by paired, verifiable experiment recordings."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .experiment import CONDITIONS, checked_rows, evidence, load_recording, metrics

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
    "/static/style.css": ("style.css", "text/css"), "/static/app.js": ("app.js", "text/javascript"),
}
# Keep the original walkthrough first for the historical diagnostic recording.
WALKTHROUGH_ID = "kqa-val-09398"
FEATURED_CASE_IDS = (
    "kqa-val-08891",  # Elevation of Fiji's capital.
    "kqa-val-04600",  # Archive code for the university in Southampton.
    "kqa-val-09283",  # ISO subdivision code for Rhineland-Palatinate.
    "kqa-val-04932",  # ISNI for the university in Bath.
    "kqa-val-00911",  # The revised planner finds the wrong attribute for Palermo.
)


class Demo:
    def __init__(self, cases, report):
        self.rows = checked_rows(cases, report)
        if set(report["conditions"]) != set(CONDITIONS):
            raise ValueError("The demo needs recordings for both full and withheld evidence.")
        self.cases = {case["id"]: case for case in cases}
        self.report = report
        self.scores = metrics(cases, report, self.rows)

    def catalog(self):
        featured = [self.cases[case_id] for case_id in FEATURED_CASE_IDS if case_id in self.cases]
        remaining = sorted((case for case in self.cases.values() if case["id"] not in FEATURED_CASE_IDS),
                           key=lambda case: (case["id"] != WALKTHROUGH_ID, -case["hops"]))
        return {
            "cases": [self.public_case(case) for case in (*featured, *remaining)],
            "featured_case_ids": [case["id"] for case in featured],
            "model": self.report["model"],
        }

    @staticmethod
    def public_case(case):
        return {k: case[k] for k in ("id", "question", "hops")}

    def run(self, case_id, condition):
        case = self.cases[case_id]
        row = self.rows[(case_id, condition)]
        visible, hidden = evidence(case, condition)
        return {
            "case": self.public_case(case), "facts": visible, "hidden_fact": hidden,
            "direct": row["direct"], "hybrid": row["hybrid"], "expected": case["answer"],
            **({"planner_v1": row["planner_v1"]} if "planner_v1" in row else {}),
            "provenance": {"mode": "recorded", "model": self.report["model"],
                           "evidence_sha256": row["evidence_sha256"],
                           "model_digest": self.report["model_digest"]},
        }


def handler_for(demo):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, data, content_type="application/json"):
            if content_type == "application/json":
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ASSETS:
                filename, mime = ASSETS[path]
                self.send(200, (STATIC / filename).read_bytes(), mime)
            elif path == "/api/cases":
                self.send(200, demo.catalog())
            elif path == "/api/metrics":
                self.send(200, demo.scores)
            else:
                self.send(404, {"error": "Unknown resource."})

        def do_POST(self):
            if urlsplit(self.path).path != "/api/run":
                return self.send(404, {"error": "Unknown resource."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 4096:
                    return self.send(400, {"error": "Expected a small JSON request."})
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or body.get("condition") not in CONDITIONS:
                    return self.send(400, {"error": "Choose full or withheld evidence."})
                case_id = body.get("case_id")
                if not isinstance(case_id, str) or case_id not in demo.cases:
                    return self.send(404, {"error": "Unknown case."})
            except (ValueError, UnicodeError):
                return self.send(400, {"error": "Expected a valid JSON object."})
            self.send(200, demo.run(case_id, body["condition"]))

    return Handler


def serve(cases_path, results_path, port):
    demo = Demo(*load_recording(cases_path, results_path))
    with ThreadingHTTPServer(("127.0.0.1", port), handler_for(demo)) as server:
        print(f"TraceQA is running at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopped TraceQA.", file=sys.stderr)
