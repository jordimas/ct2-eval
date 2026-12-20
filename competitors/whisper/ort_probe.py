"""fp32 Whisper-medium encoder on the 5 clips with whatever onnxruntime is installed (compare versions), plus the top ops from ORT's profiler."""
import json, sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort, soundfile as sf, transformers as T
HERE = Path(__file__).parent
proc = T.WhisperProcessor.from_pretrained("openai/whisper-medium")
mel = [proc(sf.read(w, dtype="float32")[0][:480000], sampling_rate=16000, return_tensors="np").input_features.astype(np.float32)
       for w in sorted((HERE / "data/en_us").glob("*.wav"))[:5]]
so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.enable_profiling = True
s = ort.InferenceSession(str(HERE / "models/sherpa-medium/medium-encoder.onnx"), so, providers=["CPUExecutionProvider"])
n = s.get_inputs()[0].name
s.run(None, {n: mel[0]})
t = time.perf_counter(); [s.run(None, {n: x}) for x in mel]; dt = time.perf_counter() - t
print(f"onnxruntime {ort.__version__}: encoder fp32 x5 clips = {dt:.1f} s")
ops = {}
for e in json.load(open(s.end_profiling())):
    if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
        k = e["args"].get("op_name", "?"); ops[k] = ops.get(k, 0) + e["dur"] / 1e6
print("top ops (s, incl. warm-up run):", ", ".join(f"{k} {v:.1f}" for k, v in sorted(ops.items(), key=lambda kv: -kv[1])[:6]))
