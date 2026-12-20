"""Run one engine (ct2 | sherpa, fp32, 2 threads) over the 5 test clips, repeatedly, so `perf record` has enough samples."""
import sys, time
from pathlib import Path
import numpy as np, soundfile as sf
HERE = Path(__file__).parent
engine, secs = sys.argv[1], float(sys.argv[2])
AUDIO = [sf.read(w, dtype="float32")[0][:480000] for w in sorted((HERE / "data/en_us").glob("*.wav"))[:5]]
if engine == "ct2":
    import ctranslate2, transformers as T
    p = T.WhisperProcessor.from_pretrained("openai/whisper-medium")
    m = ctranslate2.models.Whisper(str(HERE / "models/ct2-medium"), device="cpu", intra_threads=2, compute_type="float32")
    prompt = p.tokenizer.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    F = [ctranslate2.StorageView.from_array(p(x, sampling_rate=16000, return_tensors="np").input_features) for x in AUDIO]
    one = lambda i: m.generate(F[i], [prompt], beam_size=1)
else:
    import sherpa_onnx
    d = HERE / "models/sherpa-medium"
    r = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=str(d / "medium-encoder.onnx"), decoder=str(d / "medium-decoder.onnx"),
        tokens=str(d / "medium-tokens.txt"), language="en", task="transcribe", num_threads=2, decoding_method="greedy_search")
    def one(i):
        s = r.create_stream(); s.accept_waveform(16000, AUDIO[i]); r.decode_stream(s)
for i in range(len(AUDIO)):   # warm-up pass, not profiled separately
    one(i)
t0, n = time.perf_counter(), 0
while time.perf_counter() - t0 < secs:
    one(n % len(AUDIO)); n += 1
print(f"{engine}: {n} clips in {time.perf_counter() - t0:.1f} s = {(time.perf_counter() - t0) / n:.2f} s/clip")
