"""All facebook Wav2Vec2-family checkpoints: predicted CTranslate2 support (from config) and,
for the English LibriSpeech CTC ones, a real test: conversion + WER vs Hugging Face.

    python 6_models_matrix.py            # writes models_matrix.json next to this script
Needs ctranslate2, transformers, torch, datasets, soundfile, jiwer, huggingface_hub.
"""
import io, json, re, shutil, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np, soundfile as sf, torch, jiwer, ctranslate2
from huggingface_hub import HfApi, hf_hub_download, list_repo_files

OUT = Path(__file__).with_name("models_matrix.json")
WORK = Path("/home/jordi/sc/ct2-eval/full-e2e-test/run/w2v_models"); WORK.mkdir(parents=True, exist_ok=True)
TESTED = [  # English, LibriSpeech-like: WER is meaningful
    "facebook/wav2vec2-base-100h", "facebook/wav2vec2-base-960h", "facebook/wav2vec2-large-960h",
    "facebook/wav2vec2-large-960h-lv60", "facebook/wav2vec2-large-960h-lv60-self",
    "facebook/wav2vec2-large-robust-ft-libri-960h", "facebook/wav2vec2-large-robust-ft-swbd-300h",
    "facebook/wav2vec2-base-10k-voxpopuli-ft-en",
    "facebook/wav2vec2-conformer-rel-pos-large-960h-ft", "facebook/wav2vec2-conformer-rel-pos-large-100h-ft",
    "facebook/wav2vec2-conformer-rope-large-960h-ft", "facebook/wav2vec2-conformer-rope-large-100h-ft",
]
api = HfApi()

def scan():
    ids = {}
    for q in ("wav2vec2", "xls-r", "mms-", "w2v-bert"):
        for m in api.list_models(author="facebook", search=q, limit=500):
            if "mms-tts" in m.id or "mms-lid" in m.id or m.id in ("facebook/MMS", "facebook/mms-cclms"):
                continue
            ids[m.id] = m
    rows = []
    for mid in sorted(ids):
        r = {"model": mid}
        try:
            c = json.load(open(hf_hub_download(mid, "config.json")))
            files = list_repo_files(mid)
            arch = (c.get("architectures") or ["?"])[0]
            r.update(model_type=c.get("model_type"), architecture=arch,
                     feat_extract_norm=c.get("feat_extract_norm"), do_stable_layer_norm=c.get("do_stable_layer_norm"),
                     conv_bias=c.get("conv_bias"), has_vocab=any(f in ("vocab.json", "tokenizer_config.json") for f in files))
            r["predicted"] = predict(r)
        except Exception as e:
            r["predicted"] = "unknown: " + str(e)[:60]
        rows.append(r)
    return rows

def predict(r):
    mt, arch = r["model_type"], r["architecture"]
    if mt == "wav2vec2":
        if "CTC" not in arch or not r["has_vocab"]:
            return "no: pre-trained only (no CTC head / vocabulary)"
        bad = []
        if r["feat_extract_norm"] != "layer": bad.append("group-norm front-end")
        if r["do_stable_layer_norm"] is not True: bad.append("post-norm encoder")
        if r["conv_bias"] is not True: bad.append("no conv bias")
        return "yes (predicted)" if not bad else "no (predicted): " + ", ".join(bad)
    if mt == "wav2vec2-bert":
        return "yes (predicted, Wav2Vec2-BERT loader)" if "CTC" in arch else "no: pre-trained only"
    if mt == "wav2vec2-conformer": return "no (predicted): Conformer architecture, no converter"
    return f"no (predicted): {mt} / {arch}, no converter"

_n = lambda s: re.sub(r"[^a-z' ]", "", s.lower()).strip()

def load_data(n=100):
    from datasets import Audio, load_dataset
    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split=f"validation[:{n}]").cast_column("audio", Audio(decode=False))
    return [sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")[0] for r in ds], [_n(r["text"]) for r in ds]

def evaluate(mid, audio, refs):
    from transformers import AutoProcessor, AutoModelForCTC
    res = {}
    proc = AutoProcessor.from_pretrained(mid)
    t = time.time(); hf = AutoModelForCTC.from_pretrained(mid).eval()
    hyp = []
    with torch.no_grad():
        for a in audio:
            x = proc(a, sampling_rate=16000, return_tensors="pt").input_values
            hyp.append(_n(proc.batch_decode(hf(x).logits.argmax(-1).numpy())[0]))
    res["hf_wer"] = 100 * jiwer.wer(refs, hyp); del hf
    d = WORK / mid.split("/")[1]; shutil.rmtree(d, ignore_errors=True)
    r = subprocess.run([str(Path(sys.executable).parent / "ct2-transformers-converter"), "--model", mid, "--output_dir", str(d),
                        "--quantization", "float32", "--force"], capture_output=True, text=True)
    if r.returncode:
        err = [l for l in r.stderr.splitlines() if re.search(r"Error|error", l)]
        res["conversion"] = "FAILS: " + (err[-1][:140] if err else "unknown error"); return res
    res["conversion"] = "ok"
    for dev, ct in (("cpu", "float32"), ("cuda", "float16")):
        try:
            m = ctranslate2.models.Wav2Vec2(str(d), device=dev, compute_type=ct)
            h = []
            for a in audio:
                x = proc(a, sampling_rate=16000, return_tensors="np").input_values[:, None, :]
                sv = m.encode(ctranslate2.StorageView.from_array(x))
                if sv.device != "cpu": sv = sv.to_device(ctranslate2.Device.cpu)
                h.append(_n(proc.batch_decode(np.array(sv).astype(np.float32).argmax(-1))[0]))
            res[f"ct2_{dev}_{ct}_wer"] = 100 * jiwer.wer(refs, h)
        except Exception as e:
            res[f"ct2_{dev}_{ct}_wer"] = "ERROR: " + str(e)[:100]
    shutil.rmtree(d, ignore_errors=True)
    return res

if __name__ == "__main__":
    rows = scan(); OUT.write_text(json.dumps(rows, indent=1)); print("scanned", len(rows), flush=True)
    audio, refs = load_data(); print("clips:", len(audio), flush=True)
    by = {r["model"]: r for r in rows}
    for mid in TESTED:
        if mid not in by: by[mid] = {"model": mid, "predicted": "?"}; rows.append(by[mid])
        try: by[mid].update(evaluate(mid, audio, refs)); by[mid]["clips"] = len(audio)
        except Exception as e: by[mid]["conversion"] = "ERROR: " + str(e)[:140]
        OUT.write_text(json.dumps(rows, indent=1)); print(mid, {k: v for k, v in by[mid].items() if k in ("hf_wer","conversion","ct2_cpu_float32_wer","ct2_cuda_float16_wer")}, flush=True)
    print("finished", flush=True)
