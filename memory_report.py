"""Build memory.html: peak RSS of every engine in every benchmark run (gemma, t5gemma, whisper).

Usage: python memory_report.py DIR [DIR ...] [-o memory.html]
DIR holds downloaded artifacts (gh run download RUN -D DIR/RUN): any <run id>/<eval>-benchmark-report-<runner>/results/results.json is picked up.
RSS is informational (never used to pick a winner). The last column compares CTranslate2 'new' with the PyPI release of the same run, device, compute type, model and beam.
"""
import argparse, html, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+", type=Path)
ap.add_argument("-o", "--output", type=Path, default=Path("memory.html"))
a = ap.parse_args()

rows, seen = [], set()
for d in a.dirs:
    for f in sorted(d.rglob("results.json")):
        m = re.search(r"(\d{8,})/(gemma|t5gemma|whisper)-benchmark-report-([\w.-]+)/", f.as_posix())
        if not m or (m.group(1), m.group(2), m.group(3)) in seen:
            continue
        seen.add((m.group(1), m.group(2), m.group(3)))
        run, ev, runner = m.groups()
        j = json.loads(f.read_text(encoding="utf-8"))
        rs = [dict(zip(j["columns"], r)) for r in j["rows"]] if "rows" in j else j["results"]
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

rows.sort(key=lambda r: (r["ev"], r["runner"], r["run"], r["device"], r["model"], str(r["beam"]), r["compute"], r["engine"]))
cell = lambda v, f="{}": "" if v is None else f.format(v)
body = "".join(
    f"<tr><td>{r['ev']}</td><td>{html.escape(r['runner'])}</td><td><a href='https://github.com/jordimas/ct2-eval/actions/runs/{r['run']}'>{r['run']}</a></td>"
    f"<td>{r['device']}</td><td>{r['model']}</td><td>{cell(r['beam'])}</td><td>{r['compute']}</td><td>{html.escape(r['engine'])}</td><td>{cell(r['threads'])}</td>"
    f"<td class=n>{r['rss_mb']:.0f}</td><td class=n>{cell(r.get('rss_std_mb'), '{:.0f}')}</td>"
    f"<td class='n {'lo' if r['vs'] is not None and r['vs'] < -2 else 'hi' if r['vs'] is not None and r['vs'] > 2 else ''}'>{cell(r['vs'], '{:+.0f}%')}</td></tr>"
    for r in rows)
a.output.write_text(f"""<!doctype html><meta charset=utf-8><title>Peak RSS of all benchmark runs</title>
<meta name=color-scheme content='light dark'>
<style>body{{font:14px sans-serif;margin:2em}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:3px 8px}}td.n{{text-align:right}}
td.lo{{background:rgba(46,160,67,.35)}}td.hi{{background:rgba(248,81,73,.3)}}th{{position:sticky;top:0;background:Canvas;cursor:pointer}}</style>
<h1>Peak RSS of all benchmark runs</h1>
<p>{len(rows)} measurements from {len({r['run'] for r in rows})} runs. RSS is informational (never used to pick a winner). Last column: RSS of CTranslate2 <code>new</code> vs the PyPI release in the same run
(green: lower by more than 2%, red: higher by more than 2%). Click a header to sort.</p>
<table id=t><tr><th>eval</th><th>runner</th><th>run</th><th>device</th><th>model</th><th>beam</th><th>compute</th><th>engine</th><th>threads</th><th>RSS MB</th><th>RSS std MB</th><th>new vs 4.9.2</th></tr>{body}</table>
<script>document.querySelectorAll('#t th').forEach((h,i)=>h.onclick=()=>{{const t=document.getElementById('t'),rs=[...t.rows].slice(1),d=h.d=-(h.d||-1);
const v=r=>{{const x=r.cells[i].textContent.replace('%','');return x!==''&&!isNaN(x)?+x:x}};rs.sort((p,q)=>(v(p)>v(q)?1:-1)*d).forEach(r=>t.tBodies[0].appendChild(r))}})</script>
""", encoding="utf-8")
print(f"{a.output}: {len(rows)} rows from {len({r['run'] for r in rows})} runs")
