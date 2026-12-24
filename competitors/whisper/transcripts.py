"""Save CTranslate2 Whisper transcripts, and compare two such files to find where versions disagree.

  uv run transcripts.py run --out old.json --model medium --seconds 1800
  uv run transcripts.py compare old.json new.json
"""
import argparse, json
from pathlib import Path

# bench.py runs on import, so load only its definitions (fleurs, ct2, hardware, ...).
BENCH = Path(__file__).resolve().parent / "bench.py"
exec(compile(BENCH.read_text(encoding="utf-8").split("\nap = argparse.ArgumentParser()")[0], str(BENCH), "exec"))


def run(a):
    import ctranslate2
    data = fleurs("en_us", a.seconds)
    model = ct2(a.model, "cpu", a.threads, "int8")
    items = []
    for beam in map(int, a.beams.split(",")):
        for n, (path, ref) in enumerate(data, 1):
            hyp, _ = model(path, "en", beam)
            items.append({"id": path.stem, "beam": beam, "ref": ref, "hyp": hyp})
            print(f"beam={beam} {n}/{len(data)}", flush=True)
    out = {"ctranslate2": ctranslate2.__version__, "hardware": hardware(), "model": a.model, "items": items}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


def compare(a):
    import jiwer
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer
    norm = BasicTextNormalizer()
    old, new = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.old, a.new))
    print(f"CTranslate2 {old['ctranslate2']} vs {new['ctranslate2']}, {old['model']} int8, CPU: {new['hardware']['cpu']}")
    before = {(i["id"], i["beam"]): i for i in old["items"]}
    after = {(i["id"], i["beam"]): i for i in new["items"]}
    assert before.keys() == after.keys(), "the two files cover different utterances"
    for beam in sorted({k[1] for k in before}):
        keys = [k for k in before if k[1] == beam]
        refs = [norm(before[k]["ref"]) for k in keys]
        wer = [100 * jiwer.wer(refs, [norm(d[k]["hyp"]) for k in keys]) for d in (before, after)]
        diff = [k for k in keys if norm(before[k]["hyp"]) != norm(after[k]["hyp"])]
        errors = lambda d, k: jiwer.wer(norm(d[k]["ref"]), norm(d[k]["hyp"]))
        better = sum(errors(after, k) < errors(before, k) for k in diff)
        worse = sum(errors(after, k) > errors(before, k) for k in diff)
        print(f"\nbeam {beam}: WER {wer[0]:.2f}% -> {wer[1]:.2f}% over {len(keys)} utterances; "
              f"{len(diff)} differ ({better} better, {worse} worse)")
        for k in diff:
            print(f"  [{k[0]}]\n    ref: {before[k]['ref']}\n    old: {before[k]['hyp']}\n    new: {after[k]['hyp']}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(required=True)
r = sub.add_parser("run")
r.add_argument("--out", required=True)
r.add_argument("--model", default="medium")
r.add_argument("--seconds", type=int, default=1800)
r.add_argument("--beams", default="1,5")
r.add_argument("--threads", type=int, default=min(2, os.cpu_count() or 2))
r.set_defaults(func=run)
c = sub.add_parser("compare")
c.add_argument("old")
c.add_argument("new")
c.set_defaults(func=compare)
args = ap.parse_args()
args.func(args)
