"""Render results/ct2_<version>.json to HTML via template.html (deterministic).

    python report.py results/ct2_4.9.1.json      # writes results/ct2_4.9.1.html
"""
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from string import Template

TEMPLATE = Path(__file__).resolve().parent / "template.html"


def skipped_models(json_path, rows):
    """Use recorded skip reasons, and list configured models absent from the report."""
    metadata = json_path.with_suffix(".meta.json")
    skipped = json.loads(metadata.read_text()).get("skipped", []) if metadata.exists() else []
    # A later merged run may have completed a previously skipped case.
    skipped = [s for s in skipped if not any(
        r["model"] == s["model"]
        and all(not s.get(k) or s[k] == r[k] for k in ("device", "quant"))
        for r in rows)]
    known = {r["model"] for r in rows} | {s["model"] for s in skipped}
    cfg = json.loads((TEMPLATE.parent / "models.json").read_text())
    skipped += [dict(model=name, reason="Not included in this report")
                for name in cfg["models"] if name not in known]
    # Repeated --merge runs should not repeat omissions or hide specific reasons.
    specific = {(s["model"], s.get("device", "")) for s in skipped if s.get("quant")}
    unique = {}
    for s in skipped:
        key = (s["model"], s.get("device", ""), s.get("quant", ""))
        if not s.get("quant") and key[:2] in specific:
            continue
        unique.setdefault(key, s)
    skipped = list(unique.values())
    return sorted(skipped, key=lambda s: (s["model"], s.get("device", ""), s.get("quant", "")))


def render(json_path):
    json_path = Path(json_path)
    rows = sorted(json.loads(json_path.read_text()),
                  key=lambda r: (r["model"], r["quant"], r["device"]))
    timestamps = [datetime.fromisoformat(r["computed_at"]).astimezone(timezone.utc)
                  for r in rows if r.get("computed_at")]
    computed_at = (max(timestamps).strftime("%Y-%m-%d %H:%M:%S UTC")
                   if timestamps else "Not recorded (older report)")
    if timestamps and len(timestamps) < len(rows):
        computed_at += " (some older results have no recorded time)"
    cells = []
    for r in rows:
        if r["status"] == "ERROR":
            metric, score = "-", f"ERROR (convert={r['convert']}, infer={r['infer']})"
            ref = "-"
        else:
            metric = r["metric"]
            precision = ".6g" if metric == "vad_max_abs_error" else ".2f"
            score = format(r["score"], precision) + ("" if r["status"] == "PASS" else " FAIL")
            if r.get("mismatch") is not None:
                score += f" (transcripts differing from HF: {r['mismatch']:.1f}%)"
            ref = format(r["ref"], precision)
        cls = "" if r["status"] == "PASS" else ' class="fail"'
        cells.append("<tr{}><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            cls, html.escape(f"{r['model']} ({r['quant']}, {r['device']})"),
            html.escape(metric), html.escape(score), html.escape(ref)))
    skips = skipped_models(json_path, rows)
    skipped_cells = []
    for s in skips:
        details = ", ".join(s[k] for k in ("quant", "device") if s.get(k))
        label = s["model"] + (f" ({details})" if details else "")
        skipped_cells.append(f"<tr><td>{html.escape(label)}</td>"
                             f"<td>{html.escape(s['reason'])}</td></tr>")
    skipped_section = (
        '<table border="1" cellpadding="4">\n<tr><th>model</th><th>reason</th></tr>\n'
        + "\n".join(skipped_cells) + "\n</table>" if skips else "<p>None.</p>")
    out = json_path.with_suffix(".html")
    out.write_text(Template(TEMPLATE.read_text()).substitute(
        title=html.escape(json_path.stem), computed_at=html.escape(computed_at),
        rows="\n".join(cells), skipped=skipped_section))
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
