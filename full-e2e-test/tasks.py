"""Per-task data loading, CT2 inference, HF reference inference and scoring.

Each task exposes:
  load(cfg, n)                          -> data
  run_ct2(model_dir, cfg, data, dev, threads) -> outputs
  run_hf(cfg, data, dev)                -> outputs
  score(outputs, data, hf_outputs)      -> float
  HIGHER_IS_BETTER, METRIC
"""
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FLORES = ROOT / "release"
SEED = 1234


def _lines(path, n):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f][:n]


def _tok(cfg):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cfg["hf"])


# ---------------------------------------------------------------- translation
def translation_load(cfg, n):
    lang = cfg.get("lang", "ca")
    if lang == "ca":  # FLORES-200 eng->cat, shipped in release/
        return dict(src=_lines(FLORES / "flores200.eng", n),
                    ref=_lines(FLORES / "flores200.cat", n))
    from datasets import load_dataset
    name = {"de": "wmt/wmt14", "ro": "wmt/wmt16"}[lang]
    ds = load_dataset(name, f"{lang}-en", split=f"validation[:{n}]")
    return dict(src=[r["translation"]["en"] for r in ds],
                ref=[r["translation"][lang] for r in ds])


def _prep_translation(cfg, tok):
    if "src" in cfg and hasattr(tok, "src_lang"):
        tok.src_lang = cfg["src"]
    prefix = cfg.get("prefix", "")
    return lambda s: tok.convert_ids_to_tokens(tok.encode(prefix + s))


def _tgt_token(cfg, tok):
    if "tgt" not in cfg:
        return None
    if cfg["hf"].startswith("facebook/m2m100"):
        return tok.get_lang_token(cfg["tgt"])
    return cfg["tgt"]


def translation_run_ct2(model_dir, cfg, data, dev, threads):
    import ctranslate2
    tok = _tok(cfg)
    enc = _prep_translation(cfg, tok)
    tr = ctranslate2.Translator(model_dir, device=dev, intra_threads=threads)
    tgt = _tgt_token(cfg, tok)
    toks = [enc(s) for s in data["src"]]
    kw = dict(beam_size=4, max_batch_size=32, max_decoding_length=256)
    if tgt:
        kw["target_prefix"] = [[tgt]] * len(toks)

    def go():
        res = tr.translate_batch(toks, **kw)
        outs = []
        for r in res:
            h = r.hypotheses[0]
            if tgt and h and h[0] == tgt:
                h = h[1:]
            outs.append(tok.decode(tok.convert_tokens_to_ids(h), skip_special_tokens=True))
        return outs
    return go


def translation_run_hf(cfg, data, dev):
    import torch
    from transformers import AutoModelForSeq2SeqLM
    tok = _tok(cfg)
    if "src" in cfg and hasattr(tok, "src_lang"):
        tok.src_lang = cfg["src"]
    m = AutoModelForSeq2SeqLM.from_pretrained(cfg["hf"]).to(dev).eval()
    tgt = _tgt_token(cfg, tok)
    kw = dict(num_beams=4, max_new_tokens=256)
    if tgt:
        kw["forced_bos_token_id"] = tok.convert_tokens_to_ids(tgt)
    outs = []
    for i in range(0, len(data["src"]), 16):
        b = [cfg.get("prefix", "") + s for s in data["src"][i:i + 16]]
        x = tok(b, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            y = m.generate(**x, **kw)
        outs += tok.batch_decode(y, skip_special_tokens=True)
    return outs


def score_bleu(outs, data, hf):
    import sacrebleu
    return sacrebleu.corpus_bleu(outs, [data["ref"]]).score


def score_chrf(outs, data, hf):
    import sacrebleu
    return sacrebleu.corpus_chrf(outs, [data["ref"]]).score


# -------------------------------------------------------------- summarization
def summ_load(cfg, n):
    from datasets import load_dataset
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split=f"test[:{n}]")
    return dict(src=[r["article"] for r in ds], ref=[r["highlights"] for r in ds])


def _summ_ids(cfg, tok, text):
    """Encoder input ids. "chat" models (instruction tuned) need the chat template, otherwise
    they emit an empty summary (the template is added after truncating the article)."""
    prefix = cfg.get("prefix", "")
    if not cfg.get("chat"):
        return tok.encode(prefix + text, truncation=True, max_length=512)
    article = tok.decode(tok.encode(text, add_special_tokens=False)[:440])
    prompt = tok.apply_chat_template([{"role": "user", "content": prefix + article}],
                                     tokenize=False, add_generation_prompt=True)
    return tok.encode(prompt, add_special_tokens=False)


def summ_run_ct2(model_dir, cfg, data, dev, threads):
    import ctranslate2
    tok = _tok(cfg)
    tr = ctranslate2.Translator(model_dir, device=dev, intra_threads=threads)
    toks = [tok.convert_ids_to_tokens(_summ_ids(cfg, tok, s)) for s in data["src"]]

    def go():
        res = tr.translate_batch(toks, beam_size=4, max_batch_size=8,
                                 max_decoding_length=128)
        return [tok.decode(tok.convert_tokens_to_ids(r.hypotheses[0]),
                           skip_special_tokens=True) for r in res]
    return go


def summ_run_hf(cfg, data, dev):
    import torch
    from transformers import AutoModelForSeq2SeqLM
    tok = _tok(cfg)
    m = AutoModelForSeq2SeqLM.from_pretrained(cfg["hf"]).to(dev).eval()
    outs = []
    for i in range(0, len(data["src"]), 8):
        ids = [_summ_ids(cfg, tok, s) for s in data["src"][i:i + 8]]
        x = tok.pad({"input_ids": ids}, return_tensors="pt").to(dev)
        with torch.no_grad():
            y = m.generate(**x, num_beams=4, max_new_tokens=128)
        outs += tok.batch_decode(y, skip_special_tokens=True)
    return outs


def score_rougeL(outs, data, hf):
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return 100 * float(np.mean([sc.score(r, o)["rougeL"].fmeasure
                                for r, o in zip(data["ref"], outs)]))


# ------------------------------------------------------------------------ ASR
def _norm(s):
    return re.sub(r"[^a-z' ]", "", s.lower()).strip()


def asr_load(cfg, n):
    import io
    import soundfile as sf
    from datasets import Audio, load_dataset
    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean",
                      split=f"validation[:{n}]")
    ds = ds.cast_column("audio", Audio(decode=False))  # avoid the torchcodec dependency
    return dict(audio=[sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")[0] for r in ds],
                ref=[_norm(r["text"]) for r in ds])


def asr_run_ct2(model_dir, cfg, data, dev, threads):
    import ctranslate2
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(cfg["hf"])
    if "whisper" in cfg["hf"]:
        model = ctranslate2.models.Whisper(model_dir, device=dev, intra_threads=threads)
        prompt = proc.tokenizer.convert_tokens_to_ids(
            ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])

        def go():
            outs = []
            for a in data["audio"]:
                f = proc(a, sampling_rate=16000, return_tensors="np").input_features
                r = model.generate(ctranslate2.StorageView.from_array(f), [prompt],
                                   beam_size=4)[0]
                outs.append(_norm(proc.decode(r.sequences_ids[0], skip_special_tokens=True)))
            return outs
        return go
    if "wav2vec2-bert" in cfg["hf"]:
        model = ctranslate2.models.Wav2Vec2Bert(model_dir, device=dev, intra_threads=threads)

        def go_bert():
            outs = []
            for a in data["audio"]:
                inputs = proc(a, sampling_rate=16000, return_tensors="np")
                valid_length = int(inputs.attention_mask[0].sum())
                f = np.ascontiguousarray(inputs.input_features[:, :valid_length])
                logits = _to_np(model.encode(ctranslate2.StorageView.from_array(f)))
                outs.append(_norm(proc.decode(logits[0].argmax(-1))))
            return outs
        return go_bert
    # wav2vec2 (CTC): argmax over encoder logits, then CTC collapse via processor
    model = ctranslate2.models.Wav2Vec2(model_dir, device=dev, intra_threads=threads)

    def go():
        outs = []
        for a in data["audio"]:
            x = proc(a, sampling_rate=16000, return_tensors="np").input_values
            x = x[:, None, :]  # CT2 Wav2Vec2 expects (batch, 1, time)
            logits = _to_np(model.encode(ctranslate2.StorageView.from_array(x)))
            outs.append(_norm(proc.batch_decode(logits.argmax(-1))[0]))
        return outs
    return go


def asr_run_hf(cfg, data, dev):
    import torch
    from transformers import AutoProcessor, Wav2Vec2BertForCTC, pipeline
    if "wav2vec2-bert" in cfg["hf"]:  # same greedy CTC decode as the CT2 path: the pipeline's
        proc = AutoProcessor.from_pretrained(cfg["hf"])  # post-processing alone differs on ~4% of utterances
        m = Wav2Vec2BertForCTC.from_pretrained(cfg["hf"]).to(dev).eval()
        outs = []
        for a in data["audio"]:
            f = proc(a, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
            with torch.no_grad():
                outs.append(_norm(proc.decode(m(f).logits.argmax(-1)[0].cpu())))
        return outs
    p = pipeline("automatic-speech-recognition", model=cfg["hf"],
                 device=0 if dev == "cuda" else -1,
                 generate_kwargs={"num_beams": 4, "language": "en", "task": "transcribe"}
                 if "whisper" in cfg["hf"] else {})
    return [_norm(p({"array": a, "sampling_rate": 16000})["text"]) for a in data["audio"]]


def score_wer(outs, data, hf):
    import jiwer
    return 100 * jiwer.wer(data["ref"], outs)


# ------------------------------------------- LM: few-shot extractive QA (SQuAD)
def _qa_prompt(ctx, q):
    return f"Context: {ctx}\nQuestion: {q}\nAnswer:"


def lm_load(cfg, n):
    from datasets import load_dataset
    shots = load_dataset("rajpurkar/squad", split="train[:200]")
    shots = sorted(shots, key=lambda r: len(r["context"]))[:2]  # short, fixed
    head = "".join(_qa_prompt(r["context"], r["question"]) + " "
                   + r["answers"]["text"][0] + "\n\n" for r in shots)
    ds = load_dataset("rajpurkar/squad", split=f"validation[:{n}]")
    return dict(prompt=[head + _qa_prompt(r["context"], r["question"]) for r in ds],
                answers=[r["answers"]["text"] for r in ds])


def lm_translation_load(cfg, n):
    """FLORES eng->cat as a few-shot completion, so base (non-chat) models can do it."""
    src, ref = (_lines(FLORES / f"flores200.{x}", None) for x in ("eng", "cat"))
    pair = "English: {}\nCatalan:".format
    # shots come from the end of the file, away from the n sentences being scored
    head = "".join(f"{pair(s)} {r}\n\n" for s, r in zip(src[-2:], ref[-2:]))
    return dict(prompt=[head + pair(s) for s in src[:n]], ref=ref[:n])


def _first_line(t):
    return t.strip().split("\n")[0].strip()


def lm_run_ct2(model_dir, cfg, data, dev, threads):
    import ctranslate2
    tok = _tok(cfg)
    g = ctranslate2.Generator(model_dir, device=dev, intra_threads=threads)
    toks = [tok.convert_ids_to_tokens(tok.encode(p)[-1500:]) for p in data["prompt"]]

    def go():
        res = g.generate_batch(toks, max_length=cfg.get("max_new_tokens", 16), sampling_topk=1,
                               include_prompt_in_result=False, max_batch_size=4)
        return [_first_line(tok.decode(r.sequences_ids[0], skip_special_tokens=True))
                for r in res]
    return go


def lm_run_hf(cfg, data, dev):
    import torch
    from transformers import AutoModelForCausalLM
    tok = _tok(cfg)
    m = AutoModelForCausalLM.from_pretrained(cfg["hf"], torch_dtype=torch.float32).to(dev).eval()
    outs = []
    for p in data["prompt"]:
        x = torch.tensor([tok.encode(p)[-1500:]], device=dev)
        with torch.no_grad():
            y = m.generate(x, do_sample=False, max_new_tokens=cfg.get("max_new_tokens", 16),
                           pad_token_id=tok.eos_token_id)
        outs.append(_first_line(tok.decode(y[0, x.shape[1]:], skip_special_tokens=True)))
    return outs


def _qa_norm(s):
    import string
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return [w for w in s.split() if w not in ("a", "an", "the")]


def _f1(pred, gold):
    from collections import Counter
    p, g = _qa_norm(pred), _qa_norm(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return float(p == g)
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def score_squad_f1(outs, data, hf):
    return 100 * float(np.mean([max(_f1(o, g) for g in gs)
                                for o, gs in zip(outs, data["answers"])]))


# ------------------------------------- LM long: long-prompt greedy agreement vs HF
# Prompts are `prompt_tokens` long (set per model past its sliding window) and the
# model continues them greedily for LONG_NEW tokens; this exercises prefill chunking,
# sliding-window / local attention and the KV cache, which the short SQuAD task never does.
LONG_NEW = 64
LONG_MAX_DOCS = 6  # long prompts are slow, so cap the number of documents
LONG_SUFFIX = "\n\nSummary of the text above:"


def lm_long_load(cfg, n):
    from datasets import load_dataset
    tok = _tok(cfg)
    target = cfg["prompt_tokens"]
    ds = load_dataset("rajpurkar/squad", split="validation[:4000]")
    contexts = list(dict.fromkeys(r["context"] for r in ds))  # unique, ordered
    suffix = tok.encode(LONG_SUFFIX, add_special_tokens=False)
    ids, i = [], 0
    for d in range(min(n, LONG_MAX_DOCS)):
        text, k = "", i
        while True:  # concatenate contexts until the document is long enough
            text += contexts[k] + "\n\n"
            k += 1
            if len(tok.encode(text)) >= target - len(suffix):
                break
        i = k
        ids.append(tok.encode(text)[:target - len(suffix)] + suffix)
    return dict(ids=ids)


def lm_long_run_ct2(model_dir, cfg, data, dev, threads):
    import ctranslate2
    tok = _tok(cfg)
    g = ctranslate2.Generator(model_dir, device=dev, intra_threads=threads)
    toks = [tok.convert_ids_to_tokens(x) for x in data["ids"]]

    def go():
        res = g.generate_batch(toks, max_length=LONG_NEW, sampling_topk=1,
                               include_prompt_in_result=False, max_batch_size=1)
        return [tok.decode(r.sequences_ids[0], skip_special_tokens=True) for r in res]
    return go


def lm_long_run_hf(cfg, data, dev):
    import torch
    from transformers import AutoModelForCausalLM
    tok = _tok(cfg)
    m = AutoModelForCausalLM.from_pretrained(cfg["hf"], torch_dtype=torch.float32).to(dev).eval()
    outs = []
    for ids in data["ids"]:
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            y = m.generate(x, do_sample=False, max_new_tokens=LONG_NEW,
                           pad_token_id=tok.eos_token_id)
        outs.append(tok.decode(y[0, x.shape[1]:], skip_special_tokens=True))
    return outs


def score_token_agree(outs, data, hf):
    """% of the HF continuation reproduced by CT2 (word-level sequence match)."""
    import difflib
    return 100 * float(np.mean([
        difflib.SequenceMatcher(None, o.split(), h.split(), autojunk=False).ratio()
        if h.split() else float(not o.split())
        for o, h in zip(outs, hf)]))


# ------------------------------------------- encoder: semantic similarity (STS-B)
def enc_load(cfg, n):
    from datasets import load_dataset
    ds = load_dataset("mteb/stsbenchmark-sts", split=f"test[:{n}]")
    return dict(src=[r["sentence1"] for r in ds] + [r["sentence2"] for r in ds],
                gold=[r["score"] for r in ds])


def _to_np(sv):
    """StorageView (possibly on GPU / float16) -> float32 numpy."""
    import ctranslate2
    if sv.device != "cpu":
        sv = sv.to_device(ctranslate2.Device.cpu)
    return np.array(sv).astype(np.float32)


def _pool(h, lens):
    return np.stack([h[i, :l].mean(0) for i, l in enumerate(lens)])


def enc_run_ct2(model_dir, cfg, data, dev, threads):
    import ctranslate2
    tok = _tok(cfg)
    enc = ctranslate2.Encoder(model_dir, device=dev, intra_threads=threads)
    ids = [tok.convert_ids_to_tokens(tok.encode(s, truncation=True, max_length=128))
           for s in data["src"]]

    def go():
        outs = []
        for i in range(0, len(ids), 16):
            b = ids[i:i + 16]
            h = _to_np(enc.forward_batch(b).last_hidden_state)
            outs.append(_pool(h, [len(x) for x in b]))
        return np.concatenate(outs)
    return go


def enc_run_hf(cfg, data, dev):
    import torch
    from transformers import AutoModel
    tok = _tok(cfg)
    m = AutoModel.from_pretrained(cfg["hf"]).to(dev).eval()
    outs = []
    for s in data["src"]:
        x = tok(s, return_tensors="pt", truncation=True, max_length=128).to(dev)
        with torch.no_grad():
            outs.append(m(**x).last_hidden_state[0].mean(0).float().cpu().numpy())
    return np.stack(outs)


def score_spearman(outs, data, hf):
    from scipy.stats import spearmanr
    e = np.asarray(outs)
    k = len(data["gold"])
    a, b = e[:k], e[k:]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return 100 * float(spearmanr(cos, data["gold"]).correlation)


# ------------------------------------------- TTS: round-trip WER (Drama 3, OmniVoice)
def tts_load(cfg, n):
    return dict(ref=[_norm(s) for s in _lines(FLORES / "flores200.eng", n)],
                text=_lines(FLORES / "flores200.eng", n))


def _drama3_synth(model_dir, dev, threads):
    import ctranslate2
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    tk.no_padding(); tk.no_truncation()
    model = ctranslate2.models.Drama3(model_dir, device=dev, intra_threads=threads,
                                      compute_type="default")

    def prompt(text):
        segs = ("<|im_start|>system\n", "convert the provided text to speech", "<|im_end|>\n",
                "<|im_start|>user\n", "<|speaker:0|> " + text, "<|im_end|>\n",
                "<|im_start|>assistant\n<|voice|>")
        ids = [i for s in segs for i in tk.encode(s).ids]
        rows = np.zeros((len(ids), 11), dtype=np.int32)
        rows[:, 0] = ids
        return rows

    def synth(text):
        res = model.generate(prompt(text), max_frames=1024, seed=SEED)
        return res["audio"], res["sample_rate"]
    return synth


def tts_run_ct2(model_dir, cfg, data, dev, threads):
    """Synthesize each sentence with Drama3 or OmniVoice, then transcribe with the ASR model."""
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=cfg["asr_hf"], device=-1)
    if cfg.get("tts") == "omnivoice":
        from ctranslate2.models import OmniVoiceTTS
        tts = OmniVoiceTTS(model_dir, device=dev, intra_threads=threads)

        def synth(text):
            # OmniVoice needs a duration: ~2.5 words per second, capped at its 30 s limit
            duration = min(30.0, 1.0 + len(text.split()) / 2.5)
            audio = tts.generate(text, duration=duration, language="en", seed=SEED)
            return audio, tts.sample_rate
    else:
        synth = _drama3_synth(model_dir, dev, threads)

    def go():
        outs = []
        for text in data["text"]:
            audio, sr = synth(text)
            audio = np.asarray(audio, dtype=np.float32).squeeze()
            from math import gcd
            from scipy.signal import resample_poly
            sr = int(sr); g = gcd(sr, 16000)
            audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
            a = asr({"array": audio, "sampling_rate": 16000},
                    generate_kwargs={"language": "en", "task": "transcribe"})
            outs.append(_norm(a["text"]))
        return outs
    return go


def tts_run_hf(cfg, data, dev):
    # No HF implementation exists; the reference is the ground-truth text, so the
    # reference WER is 0 and models.json's absolute `max_score` is the pass criterion.
    return list(data["ref"])


# ------------------------------------------------------------------- Silero VAD
def vad_model_file(cfg, field):
    """Download an official model file at the immutable revision in models.json."""
    from urllib.request import urlretrieve
    cache = ROOT / "full-e2e-test/run/silero-vad-source"
    cache.mkdir(parents=True, exist_ok=True)
    url = cfg[field]
    # Include the revision in the cache key so a new checkpoint is never reused.
    import hashlib
    path = cache / (hashlib.sha256(url.encode()).hexdigest()[:16] + "-" + url.rsplit("/", 1)[1])
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".tmp")
        urlretrieve(url, temporary)
        temporary.replace(path)
    return path


def vad_load(cfg, n):
    audio = asr_load(cfg, n)["audio"]
    # Include silence, a partial chunk, and a stream spanning the 512-chunk block boundary.
    audio += [np.zeros(16000, dtype=np.float32), audio[0][:33],
              np.random.default_rng(SEED).normal(0, .01, 600 * 512 + 33).astype(np.float32)]
    return dict(audio=audio)


def vad_run_ct2(model_dir, cfg, data, dev, threads):
    import ctranslate2
    model = ctranslate2.models.SileroVAD(
        model_dir, device=dev, compute_type="float32", intra_threads=threads)
    return lambda: [model.predict(audio).tolist() for audio in data["audio"]]


def vad_run_hf(cfg, data, dev):
    """The official ONNX export is the numerical reference for this task."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(vad_model_file(cfg, "reference_url")),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    outputs = []
    for audio in data["audio"]:
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        probabilities = []
        for chunk in np.pad(audio, (0, -len(audio) % 512)).reshape(-1, 512):
            window = np.concatenate([context, chunk[None]], axis=1)
            probability, state = session.run(
                None, {"input": window, "state": state, "sr": np.array(16000, dtype=np.int64)})
            probabilities.append(float(probability.ravel()[0]))
            context = window[:, -64:]
        outputs.append(probabilities)
    return outputs


def score_vad(outs, data, hf):
    if len(outs) != len(hf):
        raise ValueError("VAD output count differs from the reference")
    maximum = 0.
    for actual, expected in zip(outs, hf):
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Invalid VAD probabilities or chunk count")
        maximum = max(maximum, float(np.max(np.abs(a - b), initial=0.)))
    return maximum


# metric name (as used in models.json) -> (scorer, higher_is_better)
METRICS = {
    "bleu": (score_bleu, True), "chrf": (score_chrf, True),
    "rougeL": (score_rougeL, True), "wer": (score_wer, False),
    "tts_wer": (score_wer, False), "squad_f1": (score_squad_f1, True), "token_agree": (score_token_agree, True), "spearman": (score_spearman, True),
    "vad_max_abs_error": (score_vad, False),
}

TASKS = {
    "translation":   dict(load=translation_load, ct2=translation_run_ct2, hf=translation_run_hf),
    "summarization": dict(load=summ_load, ct2=summ_run_ct2, hf=summ_run_hf),
    "asr":           dict(load=asr_load, ct2=asr_run_ct2, hf=asr_run_hf),
    "tts":           dict(load=tts_load, ct2=tts_run_ct2, hf=tts_run_hf),
    "lm":            dict(load=lm_load, ct2=lm_run_ct2, hf=lm_run_hf),
    "lm_translation": dict(load=lm_translation_load, ct2=lm_run_ct2, hf=lm_run_hf),
    "lm_long":       dict(load=lm_long_load, ct2=lm_long_run_ct2, hf=lm_long_run_hf),
    "encoder":       dict(load=enc_load, ct2=enc_run_ct2, hf=enc_run_hf),
    "vad":           dict(load=vad_load, ct2=vad_run_ct2, hf=vad_run_hf),
}
