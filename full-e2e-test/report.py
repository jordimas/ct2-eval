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
            ref = "-"
        else:
            metric = r["metric"]
            score = f"{r['score']:.2f}" + ("" if r["status"] == "PASS" else " FAIL")
            if r.get("mismatch") is not None:
                score += f" (transcripts differing from HF: {r['mismatch']:.1f}%)"
            ref = f"{r['ref']:.2f}"
        cls = "" if r["status"] == "PASS" else ' class="fail"'
        cells.append("<tr{}><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            cls, html.escape(f"{r['model']} ({r['quant']}, {r['device']})"),
            html.escape(metric), html.escape(score), html.escape(ref)))
    out = json_path.with_suffix(".html")
    out.write_text(Template(TEMPLATE.read_text()).substitute(
        title=html.escape(json_path.stem), rows="\n".join(cells)))
    return out


def recheck(json_path):
    """Recompute PASS/FAIL from stored score/ref with the current tolerances in models.json."""
    cfg = json.loads((TEMPLATE.parent / "models.json").read_text())
    TOLERANCE = cfg["tolerance"]
    json_path = Path(json_path)
    rows = json.loads(json_path.read_text())
    for r in rows:
        if r["status"] == "ERROR":
            continue
        tol = TOLERANCE[r["quant"]]
        ok = r["score"] >= r["ref"] * (1 - tol) if r["higher"] else r["score"] <= r["ref"] * (1 + tol)
        max_score = cfg["models"].get(r["model"], {}).get("max_score")
        if max_score is not None:
            ok = r["score"] <= max_score
        max_mm = cfg["models"].get(r["model"], {}).get("max_mismatch")
        if max_mm is not None and not r["quant"].startswith("int8"):
            ok = ok and r.get("mismatch") is not None and r["mismatch"] <= max_mm
        r["status"] = "PASS" if ok else "FAIL"
    json_path.write_text(json.dumps(rows, indent=2))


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
    if sys.argv[1] == "--problems":
        print(render_problems())
    else:
        if sys.argv[1] == "--recheck":
            recheck(sys.argv[2])
            sys.argv.pop(1)
        print(render(sys.argv[1]))
