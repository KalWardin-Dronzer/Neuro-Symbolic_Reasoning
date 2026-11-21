"""Package the same inspector and its recordings in one offline HTML file."""

import json
from pathlib import Path

from .experiment import CONDITIONS
from .server import STATIC, Demo


def export_html(demo: Demo, destination: Path):
    bundle = {
        "catalog": demo.catalog(),
        "metrics": demo.scores,
        "runs": {f"{case_id}:{condition}": demo.run(case_id, condition)
                 for case_id in demo.cases for condition in CONDITIONS},
    }
    # A dataset label can contain HTML. Keep it inside the script's JSON string.
    serialized = json.dumps(bundle, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="/static/style.css">', f"<style>{css}</style>")
    html = html.replace('  <script src="/static/app.js" defer></script>\n', "")
    html = html.replace("</body>", f"<script>window.TRACEQA_BUNDLE={serialized};</script>\n"
                                 f"<script>{script}</script>\n</body>")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8", newline="\n")
