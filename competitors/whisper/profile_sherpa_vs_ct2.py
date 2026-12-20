"""Where does time go: CTranslate2 vs sherpa-onnx (Whisper medium, greedy, same chunks, same threads)?
Stages: feature extraction, encoder, decoder (= total - encoder - features). Prints a markdown table."""
import argparse, statistics, sys, time
from pathlib import Path
import numpy as np, soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="medium")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--repeats", type=int, default=2)
a = ap.parse_args()
HERE = Path(__file__).parent
WAVS = sorted((HERE / "data/en_us").glob("*.wav"))
AUDIO = [sf.read(w, dtype="float32")[0][:480000] for w in WAVS]  # <= 30 s each, like bench.py
print(f"{len(AUDIO)} chunks, {sum(len(x) for x in AUDIO) / 16000:.0f} s audio, threads={a.threads}\n")

import ctranslate2, transformers as T, sherpa_onnx, onnxruntime as ort
print("ctranslate2", ctranslate2.__version__, "| sherpa-onnx", sherpa_onnx.__version__, "| onnxruntime", ort.__version__)
proc = T.WhisperProcessor.from_pretrained(f"openai/whisper-{a.model}")
prompt = proc.tokenizer.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
feats = lambda x: proc(x, sampling_rate=16000, return_tensors="np").input_features


def clock(f):
    t = time.perf_counter(); r = f(); return time.perf_counter() - t, r


def best(f):  # lowest of N repeats: least noisy on shared runners
    return min(clock(f)[0] for _ in range(a.repeats))


rows = []
for compute in ("int8", "fp32"):
    # ---- CTranslate2
    m = ctranslate2.models.Whisper(str(HERE / f"models/ct2-{a.model}"), device="cpu", intra_threads=a.threads,
                                   compute_type={"int8": "int8", "fp32": "float32"}[compute])
    F = [feats(x) for x in AUDIO]
    sv = [ctranslate2.StorageView.from_array(f) for f in F]
    m.generate(sv[0], [prompt], beam_size=1)  # warm-up
    t_feat = best(lambda: [feats(x) for x in AUDIO])
    t_enc = best(lambda: [m.encode(s) for s in sv])
    t_all = best(lambda: [m.generate(s, [prompt], beam_size=1) for s in sv])
    ntok = sum(len(m.generate(s, [prompt], beam_size=1)[0].sequences_ids[0]) for s in sv)
    rows.append((compute, "CTranslate2", t_feat, t_enc, t_all - t_enc, t_feat + t_all, ntok))
    del m

    # ---- sherpa-onnx (whole pipeline, C++ features inside)
    d = HERE / f"models/sherpa-{a.model}"
    sfx = ".int8.onnx" if compute == "int8" else ".onnx"
    enc_p, dec_p = d / f"{a.model}-encoder{sfx}", d / f"{a.model}-decoder{sfx}"
    r = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=str(enc_p), decoder=str(dec_p), tokens=str(d / f"{a.model}-tokens.txt"),
                                                   language="en", task="transcribe", num_threads=a.threads, decoding_method="greedy_search")

    def sherpa_all():
        toks = 0
        for x in AUDIO:
            s = r.create_stream(); s.accept_waveform(16000, x); r.decode_stream(s); toks += len(s.result.tokens)
        return toks
    sherpa_all()  # warm-up
    t_s = best(sherpa_all)
    ntok_s = sherpa_all()
    # encoder alone through a plain onnxruntime session (same ONNX file, same threads; features precomputed)
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(str(enc_p), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    mel = [f.astype(np.float32) for f in F]
    sess.run(None, {name: mel[0]})
    t_e = best(lambda: [sess.run(None, {name: x}) for x in mel])
    rows.append((compute, "sherpa-onnx", None, t_e, t_s - t_e, t_s, ntok_s))

print("\n| compute | engine | features s | encoder s | decoder s (incl. features for sherpa) | total s | tokens | decoder ms/token |")
print("|---|---|---|---|---|---|---|---|")
for c, e, f, enc, dec, tot, n in rows:
    print(f"| {c} | {e} | {'%.1f' % f if f is not None else 'in decoder/total'} | {enc:.1f} | {dec:.1f} | {tot:.1f} | {n} | {1000 * dec / max(n, 1):.1f} |")
print("\nCT2 'decoder' = generate() - encode(); total adds Python/HF feature extraction. sherpa total includes its own C++ features;"
      " its encoder row is a separate onnxruntime session (pip version may differ from sherpa's bundled one).")
