"""Build memory.html: peak RSS of every engine, consolidated over all benchmark runs per task (gemma, t5gemma, whisper), runner (CPU) and compute type.

Usage: python memory_report.py DIR [DIR ...] [-o memory.html]
DIR holds downloaded artifacts (gh run download RUN -D DIR/RUN): any <run id>/<eval>-benchmark-report-<runner>/results/results.json is picked up.
One table per task and runner: engines side by side. Value = mean of the per-run mean RSS ± standard deviation of the per-run means (the run's own std when only one run). RSS is informational (never used to pick a winner). The last column compares CTranslate2 'new' with the PyPI release of the same run, device, compute type, model and beam.
"""
import argparse, html, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+", type=Path)
ap.add_argument("-o", "--output", type=Path, default=Path("memory.html"))
a = ap.parse_args()

rows, seen, cpus = [], set(), {}
for d in a.dirs:
    for f in sorted(d.rglob("results.json")):
        m = re.search(r"(\d{8,})/(gemma|t5gemma|whisper)-benchmark-report-([\w.-]+)/", f.as_posix())
        if not m or (m.group(1), m.group(2), m.group(3)) in seen:
            continue
        seen.add((m.group(1), m.group(2), m.group(3)))
        run, ev, runner = m.groups()
        j = json.loads(f.read_text(encoding="utf-8"))
        rs = [dict(zip(j["columns"], r)) for r in j["rows"]] if "rows" in j else j["results"]
        cpus.setdefault(runner, set()).add(re.sub(r"\s+", " ", j.get("hardware", {}).get("cpu") or "").strip())
        th = j.get("settings", {}).get("threads")
        for r in rs:
            r["engine"] = r.get("engine") or r.get("backend")
            r["time"] = r.get("avg_s") if r.get("avg_s") is not None else r.get("mean_s")
            r.update(run=run, ev=ev, runner=runner, threads=r.get("threads") or th)
            r.setdefault("beam", None)
        key = lambda r: (r["device"], r["compute"], r["model"], r["beam"], r.get("lang"))
        base = {key(r): r for r in rs if r["engine"] in ("ct2", "ct2@4.9.2")}
        for r in rs:
            b = base.get(key(r))
            r["vs"] = (r["rss_mb"] / b["rss_mb"] - 1) * 100 if r["engine"] == "ct2@new" and b and r.get("rss_mb") and b.get("rss_mb") else None
        rows += [r for r in rs if r.get("rss_mb") is not None]

import statistics as st
rows = [r for r in rows if r["threads"] != 1]  # 1 thread was the old macOS default (3 cores // 2); the default is 2 threads everywhere now
groups = {}
for r in rows:
    groups.setdefault((r["ev"], r["runner"], r["device"], r["compute"], r["model"], r["beam"], r.get("lang"), r["engine"], r["threads"]), []).append(r)
agg = []
for k, g in groups.items():
    ms = [r["rss_mb"] for r in g]
    agg.append(dict(zip(("ev", "runner", "device", "compute", "model", "beam", "lang", "engine", "threads"), k),
                    avg=st.mean(ms), time=st.mean(t) if (t := [r["time"] for r in g if r["time"] is not None]) else None, std=st.stdev(ms) if len(ms) > 1 else (g[0].get("rss_std_mb") or 0.0), n=len(ms),
                    ))
akey = lambda r: (r["ev"], r["runner"], r["device"], r["compute"], r["model"], r["beam"], r["lang"], r["threads"])
base = {akey(r): r for r in agg if r["engine"] in ("ct2", "ct2@4.9.2")}
for r in agg:
    b = base.get(akey(r))
    r["vs"] = (r["avg"] / b["avg"] - 1) * 100 if r["engine"] == "ct2@new" and b else None
    r["vs_t"] = (r["time"] / b["time"] - 1) * 100 if r["engine"] == "ct2@new" and b and r["time"] and b["time"] else None
agg.sort(key=lambda r: (r["ev"], r["runner"], r["device"], r["compute"], r["model"], str(r["beam"]), str(r["threads"]), r["engine"]))
cell = lambda v, f="{}": "" if v is None else f.format(v)
CPP = {"gemma": "llama.cpp", "t5gemma": "llama.cpp", "whisper": "whisper.cpp"}
TASK = {"gemma": "Gemma 3 generation", "t5gemma": "T5Gemma translation", "whisper": "Whisper transcription"}
ename = lambda e, ev: {"ct2": "CTranslate2 4.9.2", "ct2@4.9.2": "CTranslate2 4.9.2", "ct2@new": "CTranslate2 new", "cpp": CPP[ev], "hf": "HF transformers", "sherpa": "sherpa-onnx"}.get(e, e)
ORDER = ["ct2", "ct2@4.9.2", "ct2@new", "cpp", "hf", "sherpa"]
sections = ""
for ev in dict.fromkeys(r["ev"] for r in agg):
    sections += f"<h2>{TASK[ev]}</h2>"
    for runner, threads in dict.fromkeys((r["runner"], r["threads"]) for r in agg if r["ev"] == ev):
        rs = [r for r in agg if (r["ev"], r["runner"], r["threads"]) == (ev, runner, threads)]
        engines = sorted({r["engine"] for r in rs}, key=lambda e: ORDER.index(e) if e in ORDER else 99)
        devices = len({r["device"] for r in rs}) > 1
        head = "".join(f"<th>{ename(e, ev)}</th>" for e in engines)
        body = ""
        for k in dict.fromkeys((r["device"], r["compute"], r["model"], r["beam"]) for r in rs):
            g = {r["engine"]: r for r in rs if (r["device"], r["compute"], r["model"], r["beam"]) == k}
            cells = "".join(
                f"<td class=n title='{g[e]['n']} run(s)'>{g[e]['avg']:,.0f} <small>± {g[e]['std']:,.0f}</small></td>" if e in g else "<td></td>" for e in engines)
            new = g.get("ct2@new") or {}
            cell2 = ""
            for v in (new.get("vs"), new.get("vs_t")):  # memory change, then latency change: green = lower, red = higher
                cls = "lo" if v is not None and v < -2 else "hi" if v is not None and v > 2 else ""
                cell2 += f"<td class='n {cls}'>{cell(v, '{:+.0f}%')}</td>"
            label = f"{k[0] + ' ' if devices else ''}{k[1]}, {k[2]}" + (f", beam {k[3]}" if k[3] is not None else "")
            body += f"<tr><th class=l>{html.escape(label)}</th>{cells}{cell2}</tr>"
        cpu = " / ".join(sorted(cpus[runner]))
        runs = max(r["n"] for r in rs)
        sections += (f"<h3>{html.escape(runner)} <small>{html.escape(cpu)} &middot; {threads} thread{'s' if threads != 1 else ''} &middot; {runs} run{'s' if runs != 1 else ''}</small></h3>"
                     f"<table><tr><th></th>{head}<th>memory change, CTranslate2 new vs 4.9.2</th><th>latency change, CTranslate2 new vs 4.9.2</th></tr>{body}</table>")
a.output.write_text(f"""<!doctype html><meta charset=utf-8><title>Peak memory (RSS) and latency</title>
<meta name=color-scheme content='light dark'>
<style>body{{font:14px sans-serif;margin:2em;max-width:1200px}}table{{border-collapse:collapse;margin-bottom:1.5em}}td,th{{border:1px solid #ccc;padding:3px 10px}}
td.n{{text-align:right;white-space:nowrap}}th.l{{text-align:left;font-weight:normal}}small{{opacity:.65;font-weight:normal}}td.lo{{background:rgba(46,160,67,.35)}}td.hi{{background:rgba(248,81,73,.3)}}h3{{margin-bottom:.3em}}</style>
<h1>Peak memory (RSS, MB) and CTranslate2 new vs 4.9.2 latency</h1>
<p>Average ± standard deviation over runs ({len(rows)} measurements, {len({r['run'] for r in rows})} runs); hover a cell for the number of runs. Memory is informational and never picks a winner.
The last two columns compare CTranslate2 new with CTranslate2 4.9.2 in the same row: the change in <b>memory</b> (average RSS) and the change in <b>latency</b> (average time per run; negative = faster), e.g. +33% memory = new uses 33% more memory: <span style='background:rgba(46,160,67,.35)'>green</span> = lower by more than 2%,
<span style='background:rgba(248,81,73,.3)'>red</span> = higher by more than 2%.</p>{sections}""", encoding="utf-8")
print(f"{a.output}: {len(rows)} measurements from {len({r['run'] for r in rows})} runs -> {len(agg)} values")
