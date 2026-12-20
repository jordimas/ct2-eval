"""Where does time go: CTranslate2 vs sherpa-onnx (Whisper medium, greedy, same chunks, same threads)?
Stages: feature extraction, encoder, decoder (= total - encoder - features). Prints a markdown table."""
import argparse, statistics, sys, time
from pathlib import Path
import numpy as np, soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="medium")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--compute", default="int8,fp32")
ap.add_argument("--clips", type=int, default=5)
ap.add_argument("--skip-sherpa", action="store_true")
ap.add_argument("--label", default="")
a = ap.parse_args()
HERE = Path(__file__).parent
WAVS = sorted((HERE / "data/en_us").glob("*.wav"))[:a.clips]
AUDIO = [sf.read(w, dtype="float32")[0][:480000] for w in WAVS]  # <= 30 s each, like bench.py
import os
print(f"{len(AUDIO)} chunks, {sum(len(x) for x in AUDIO) / 16000:.0f} s audio, threads={a.threads} {a.label} CT2_USE_EXPERIMENTAL_PACKED_GEMM={os.environ.get('CT2_USE_EXPERIMENTAL_PACKED_GEMM', '0')}\n")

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
for compute in a.compute.split(","):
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

    if a.skip_sherpa:
        continue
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
    # same ONNX files through plain onnxruntime sessions: encoder, then a hand-written greedy decoder loop timed on its own
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    enc = ort.InferenceSession(str(enc_p), so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(dec_p), so, providers=["CPUExecutionProvider"])
    name = enc.get_inputs()[0].name
    mel = [f.astype(np.float32) for f in F]
    outs = [enc.run(None, {name: x}) for x in mel]
    t_e = best(lambda: [enc.run(None, {name: x}) for x in mel])
    print(f"[{compute}] decoder inputs:", [(i.name, i.shape, i.type) for i in dec.get_inputs()])
    print(f"[{compute}] encoder outputs:", [(o.name, o.shape) for o in enc.get_outputs()])
    t_d, n_d = None, 0
    try:
        sig = {i.name: i for i in dec.get_inputs()}
        cache_names = [n for n in sig if "self" in n]
        cross_names = [n for n in sig if "cross" in n]
        EOT = proc.tokenizer.eos_token_id

        def decode_loop(cross):
            feeds = {n: np.zeros([x if isinstance(x, int) else 1 for x in sig[n].shape], np.float32) for n in cache_names}
            feeds.update(dict(zip(cross_names, cross)))
            toks, off, steps = np.array([prompt], np.int64), 0, 0
            while steps < 128:
                feeds["tokens"] = toks
                feeds["offset"] = np.array([off], np.int64)
                o = dec.run(None, feeds)
                for n, v in zip(cache_names, o[1:]):
                    feeds[n] = v
                off += toks.shape[1]
                nxt = int(o[0][0, -1].argmax())
                steps += 1
                if nxt == EOT:
                    break
                toks = np.array([[nxt]], np.int64)
            return steps
        decode_loop(outs[0])
        t_d = best(lambda: [decode_loop(o) for o in outs])
        n_d = sum(decode_loop(o) for o in outs)
    except Exception as e:
        print(f"[{compute}] direct decoder timing failed: {type(e).__name__}: {e}")
    rows.append((compute, "sherpa-onnx", None, t_e, t_s - t_e, t_s, ntok_s))
    if t_d is not None:
        rows.append((compute, "ORT hand loop (enc+dec)", None, t_e, t_d, t_e + t_d, n_d))

print("\n| compute | engine | features s | encoder s | decoder s (incl. features for sherpa) | total s | tokens | decoder ms/token |")
print("|---|---|---|---|---|---|---|---|")
for c, e, f, enc, dec, tot, n in rows:
    print(f"| {c} | {e} | {'%.1f' % f if f is not None else 'in decoder/total'} | {enc:.1f} | {dec:.1f} | {tot:.1f} | {n} | {1000 * dec / max(n, 1):.1f} |")
print("\nORT hand loop = same sherpa ONNX files, our own greedy loop, decoder timed directly (steps include the 4 prompt tokens in one step).")
print("CT2 'decoder' = generate() - encode(); total adds Python/HF feature extraction. sherpa total includes its own C++ features;"
      " its encoder row is a separate onnxruntime session (pip version may differ from sherpa's bundled one).")
