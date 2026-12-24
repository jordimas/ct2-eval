import io, subprocess, sys, shutil, numpy as np, torch, soundfile as sf, ctranslate2
from transformers import AutoProcessor, Wav2Vec2ForCTC
print("ctranslate2", ctranslate2.__version__)
a, sr = sf.read("/home/jordi/sc/ct2-eval/samples/parakeet/english_clip.wav", dtype="float32")
a = a if a.ndim == 1 else a.mean(1)
a = a[: 10 * sr]
if sr != 16000: a = np.interp(np.arange(0, len(a), sr / 16000), np.arange(len(a)), a).astype("float32")
for name in ("facebook/wav2vec2-large-960h-lv60-self", "facebook/wav2vec2-base-960h"):
    d = "old_" + name.split("/")[1]; shutil.rmtree(d, ignore_errors=True)
    subprocess.run([sys.executable.replace("python", "ct2-transformers-converter"), "--model", name, "--output_dir", d,
                    "--quantization", "float32", "--force"], check=True, capture_output=True)
    proc = AutoProcessor.from_pretrained(name); hf = Wav2Vec2ForCTC.from_pretrained(name).eval()
    x = proc(a, sampling_rate=16000, return_tensors="np").input_values
    m = ctranslate2.models.Wav2Vec2(d, device="cpu")
    print(f"\n== {name} (4.3.1 conversion OK)")
    with torch.no_grad():
        w = hf.wav2vec2; fe = w.feature_extractor(torch.tensor(x)).transpose(1, 2)
        h, _ = w.feature_projection(fe); enc = w.encoder
        pos = enc.pos_conv_embed(h); pre = h + pos
        hl = w(torch.tensor(x)).last_hidden_state.numpy()
    cands = {"after projection": h, "after +pos_conv": pre}
    if not w.config.do_stable_layer_norm:
        cands["after +pos_conv, layer_norm"] = enc.layer_norm(pre)
    for k, t in cands.items():
        try:
            o = np.array(m.encode(ctranslate2.StorageView.from_array(t.detach().numpy().astype("float32"))))
            print(f"  feed HF hidden {k:30}: out {o.shape}  max|hidden diff vs HF last_hidden_state|={np.abs(o - hl).max():.3f}")
        except Exception as e: print(f"  feed HF hidden {k}: ERROR {str(e)[:80]}")
