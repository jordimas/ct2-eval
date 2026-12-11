"""Build memory.html: peak RSS of every engine, consolidated over all benchmark runs per task (gemma, t5gemma, whisper), runner (CPU) and compute type.

Usage: python memory_report.py DIR [DIR ...] [-o memory.html]
DIR holds downloaded artifacts (gh run download RUN -D DIR/RUN): any <run id>/<eval>-benchmark-report-<runner>/results/results.json is picked up.
Rows are averaged over runs: avg = mean of the per-run mean RSS, std = standard deviation of the per-run means (the run's own std when only one run). RSS is informational (never used to pick a winner). The last column compares CTranslate2 'new' with the PyPI release of the same run, device, compute type, model and beam.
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
            r.update(run=run, ev=ev, runner=runner, threads=r.get("threads") or th)
            r.setdefault("beam", None)
        key = lambda r: (r["device"], r["compute"], r["model"], r["beam"], r.get("lang"))
        base = {key(r): r for r in rs if r["engine"] in ("ct2", "ct2@4.9.2")}
        for r in rs:
            b = base.get(key(r))
            r["vs"] = (r["rss_mb"] / b["rss_mb"] - 1) * 100 if r["engine"] == "ct2@new" and b and r.get("rss_mb") and b.get("rss_mb") else None
        rows += [r for r in rs if r.get("rss_mb") is not None]

import statistics as st
groups = {}
for r in rows:
    groups.setdefault((r["ev"], r["runner"], r["device"], r["compute"], r["model"], r["beam"], r.get("lang"), r["engine"], r["threads"]), []).append(r)
agg = []
for k, g in groups.items():
    ms = [r["rss_mb"] for r in g]
    agg.append(dict(zip(("ev", "runner", "device", "compute", "model", "beam", "lang", "engine", "threads"), k),
                    avg=st.mean(ms), std=st.stdev(ms) if len(ms) > 1 else (g[0].get("rss_std_mb") or 0.0), n=len(ms),
                    ))
akey = lambda r: (r["ev"], r["runner"], r["device"], r["compute"], r["model"], r["beam"], r["lang"], r["threads"])
base = {akey(r): r for r in agg if r["engine"] in ("ct2", "ct2@4.9.2")}
for r in agg:
    b = base.get(akey(r))
    r["vs"] = (r["avg"] / b["avg"] - 1) * 100 if r["engine"] == "ct2@new" and b else None
agg.sort(key=lambda r: (r["ev"], r["runner"], r["device"], r["compute"], r["model"], str(r["beam"]), str(r["threads"]), r["engine"]))
cell = lambda v, f="{}": "" if v is None else f.format(v)
body = "".join(
    f"<tr><td>{r['ev']}</td><td>{html.escape(r['runner'])}</td><td>{html.escape(' / '.join(sorted(cpus[r['runner']])))}</td><td>{r['device']}</td><td>{r['compute']}</td><td>{r['model']}</td><td>{cell(r['beam'])}</td>"
    f"<td>{html.escape(r['engine'])}</td><td>{cell(r['threads'])}</td><td class=n>{r['n']}</td><td class=n>{r['avg']:.0f}</td><td class=n>{r['std']:.0f}</td>"
    f"<td class='n {'lo' if r['vs'] is not None and r['vs'] < -2 else 'hi' if r['vs'] is not None and r['vs'] > 2 else ''}'>{cell(r['vs'], '{:+.0f}%')}</td></tr>"
    for r in agg)
a.output.write_text(f"""<!doctype html><meta charset=utf-8><title>Peak RSS per task, CPU and compute type</title>
<meta name=color-scheme content='light dark'>
<style>body{{font:14px sans-serif;margin:2em}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:3px 8px}}td.n{{text-align:right}}
td.lo{{background:rgba(46,160,67,.35)}}td.hi{{background:rgba(248,81,73,.3)}}th{{cursor:pointer}}</style>
<h1>Peak RSS per task, CPU and compute type</h1>
<p>{len(rows)} measurements from {len({r['run'] for r in rows})} runs, consolidated per task, runner, thread count, compute type, model, beam and engine into {len(agg)} rows. avg = mean of the per-run mean RSS (MB), std = standard deviation of the per-run means
(the run's own std when n = 1). RSS is informational (never used to pick a winner). Last column: avg RSS of CTranslate2 <code>new</code> vs the PyPI release for the same task, runner, threads, compute type, model and beam
(green: lower by more than 2%, red: higher by more than 2%). Click a header to sort.</p>
<table id=t><tr><th>task</th><th>runner</th><th>CPU</th><th>device</th><th>compute</th><th>model</th><th>beam</th><th>engine</th><th>threads</th><th>runs</th><th>avg RSS MB</th><th>std MB</th><th>new vs 4.9.2</th></tr>{body}</table>
<script>document.querySelectorAll('#t th').forEach((h,i)=>h.onclick=()=>{{const t=document.getElementById('t'),rs=[...t.rows].slice(1),d=h.d=-(h.d||-1);
const v=r=>{{const x=r.cells[i].textContent.replace('%','');return x!==''&&!isNaN(x)?+x:x}};rs.sort((p,q)=>(v(p)>v(q)?1:-1)*d).forEach(r=>t.tBodies[0].appendChild(r))}})</script>
""", encoding="utf-8")
print(f"{a.output}: {len(rows)} measurements from {len({r['run'] for r in rows})} runs -> {len(agg)} rows")
