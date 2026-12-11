"""Render results/ct2_<version>.json to HTML via template.html (deterministic).

    python report.py results/ct2_4.9.1.json      # writes results/ct2_4.9.1.html
"""
import html
import json
import sys
from pathlib import Path
from string import Template

TEMPLATE = Path(__file__).resolve().parent / "template.html"


def render(json_path):
    json_path = Path(json_path)
    rows = sorted(json.loads(json_path.read_text()),
                  key=lambda r: (r["model"], r["quant"], r["device"]))
    cells = []
    for r in rows:
        if r["status"] == "ERROR":
            metric, score = "-", f"ERROR (convert={r['convert']}, infer={r['infer']})"
        else:
            metric = r["metric"]
            score = f"{r['score']:.2f}" + ("" if r["status"] == "PASS" else " FAIL")
        cells.append("<tr><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(f"{r['model']} ({r['quant']}, {r['device']})"),
            html.escape(metric), html.escape(score)))
    out = json_path.with_suffix(".html")
    out.write_text(Template(TEMPLATE.read_text()).substitute(
        title=html.escape(json_path.stem), rows="\n".join(cells)))
    return out


def render_problems(json_path="problems.json"):
    """problems.json -> problems.html via problems_template.html (open first)."""
    json_path = Path(__file__).resolve().parent / json_path
    order = {"open": 0, "fixed": 1, "note": 2}
    rows = sorted(json.loads(json_path.read_text()), key=lambda p: order[p["status"]])
    cells = ["<tr>" + "".join(f"<td>{html.escape(p[k])}</td>"
             for k in ("status", "area", "device", "compute_type", "title", "detail", "commit")) + "</tr>"
             for p in rows]
    out = json_path.with_suffix(".html")
    tpl = Path(__file__).resolve().parent / "problems_template.html"
    out.write_text(Template(tpl.read_text()).substitute(
        title="Problems", rows="\n".join(cells)))
    return out


if __name__ == "__main__":
    print(render_problems() if sys.argv[1] == "--problems" else render(sys.argv[1]))
