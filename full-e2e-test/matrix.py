"""Per-model support and quality-vs-HF matrix, as one HTML table.

Reads models.json, known_unsupported.json, results/ct2_*_ROCM.json and the CPU
results (results/ct2_*_cpu_intel.json, or run/run_cpu.log while that run is in
progress). Writes results/ct2_models_matrix.html via matrix_template.html.

    python matrix.py
"""
import glob
import html
import json
import re
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
CONFIGS = [("ROCM", "float16"), ("ROCM", "int8_float16"), ("cpu_intel", "float32"), ("cpu_intel", "int8")]
TOL = json.loads((HERE / "models.json").read_text())["tolerance"]


def load_platform(plat):
    """{(model, quant): row} from the platform JSON; for the CPU, fall back to the run log."""
    files = sorted(glob.glob(str(HERE / "results" / f"ct2_*_{plat}.json")))
    if files:
        return {(r["model"], r["quant"]): r for r in json.loads(Path(files[-1]).read_text())}
    out, log = {}, HERE / "run" / "run_cpu.log"
    if plat == "cpu_intel" and log.exists():
        for line in log.read_text().splitlines():
            m = re.match(r"(\w+)/(\w+): (PASS|FAIL) \((\w+)=([\d.]+), ref=([\d.]+)\)", line)
            if m:
                name, q, st, metric, sc, ref = m.groups()
                out[(name, q)] = dict(model=name, quant=q, status=st, metric=metric, score=float(sc),
                                      ref=float(ref), higher=metric not in ("wer",))
            m = re.match(r"(\w+)/(\w+): ERROR", line)
            if m:
                out[(m.group(1), m.group(2))] = dict(model=m.group(1), quant=m.group(2), status="ERROR")
    return out


def cell(r):
    if r is None:
        return '<td class="pending">not run yet</td>'
    if r["status"] == "ERROR":
        return '<td class="fail">ERROR</td>'
    d = (r["score"] / r["ref"] - 1) * 100 if r["ref"] else 0.0
    cls = "" if r["status"] == "PASS" else ' class="fail"'
    return f'<td{cls}>{r["score"]:.2f} ({d:+.1f}%)</td>'


def main():
    cfg = json.loads((HERE / "models.json").read_text())["models"]
    data = {p: load_platform(p) for p in ("ROCM", "cpu_intel")}
    head = ["model", "task", "HF checkpoint", "metric", "HF reference", "CT2 support"]
    head += [f"{p} {q}" for p, q in CONFIGS] + ["notes"]
    rows = []
    for name, c in cfg.items():
        cells = [data[p].get((name, q)) for p, q in CONFIGS]
        done = [r for r in cells if r and r["status"] != "ERROR"]
        refs = [r["ref"] for r in done]
        ref = f"{refs[0]:.2f}" if refs else "-"
        if not done:
            support, notes = "not run yet" if not any(cells) else "no (errors)", ""
        else:
            bad = [f"{p} {q}" for (p, q), r in zip(CONFIGS, cells) if r and r["status"] != "PASS"]
            support = "yes" if not bad else "yes, but fails on: " + ", ".join(bad)
            zero = [f"{p} {q}" for (p, q), r in zip(CONFIGS, cells) if r and r["status"] == "FAIL" and r["score"] == 0]
            notes = ("empty output on " + ", ".join(zero) + " (float16 range overflow)") if zero else ""
        if c.get("big"):
            notes = (notes + " " if notes else "") + "big model"
        rows.append("<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td>{}<td>{}</td></tr>".format(
            html.escape(name), c["task"], html.escape(c["hf"]), c["metric"], ref, html.escape(support),
            "".join(cell(r) for r in cells), html.escape(notes)))
    for u in json.loads((HERE / "known_unsupported.json").read_text()):
        rows.append('<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>-</td><td class="unsupported">{}</td>{}<td></td></tr>'.format(
            html.escape(u["model"]), u["task"], html.escape(u["hf"]), u["metric"], html.escape(u["reason"]),
            '<td class="pending">-</td>' * len(CONFIGS)))
    intro = ("<p>Quality of CTranslate2 against the Hugging Face reference (same data and decoding, HF run on the CPU in float32). "
             "Each cell is <i>score (difference to the reference)</i>. Red = worse than the reference by more than "
             f"{int(max(TOL.values()) * 100)}% (relative). For wer lower is better; for the other metrics higher is better. "
             "ROCM = CTranslate2 4.9.2 ROCm wheel on an AMD Radeon 8060S (gfx1151); cpu_intel = same wheel on the CPU, 2 threads. "
             "100 samples per case.</p>")
    notes = ("<p>\"CT2 support\" here means the model converts and runs; the quality columns say whether it is accurate. "
             "Grey cells are cases that have not run (yet). The bottom rows are checkpoints known not to convert.</p>")
    out = HERE / "results" / "ct2_models_matrix.html"
    out.write_text(Template((HERE / "matrix_template.html").read_text()).substitute(
        title="CTranslate2 vs Hugging Face: support and quality by model", intro=intro, notes=notes,
        header="".join(f"<th>{html.escape(h)}</th>" for h in head), rows="\n".join(rows)))
    print(out)


if __name__ == "__main__":
    main()
