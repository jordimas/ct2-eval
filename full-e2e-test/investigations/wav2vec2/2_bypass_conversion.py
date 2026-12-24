import io, sys, numpy as np, torch, soundfile as sf, ctranslate2
from ctranslate2.converters import transformers as T
from datasets import Audio, load_dataset
from transformers import AutoProcessor, Wav2Vec2ForCTC

def patched(self, spec, fe):
    c0 = fe.conv_layers[0]
    spec.feat_layer0.conv.weight = c0.conv.weight
    if c0.conv.bias is not None: spec.feat_layer0.conv.bias = c0.conv.bias
    self.set_layer_norm(spec.feat_layer0.layer_norm, c0.layer_norm)        # GroupNorm affine only
    for sl, ml in zip(spec.feat_layer, fe.conv_layers[1:]):
        sl.conv.weight = ml.conv.weight
        if ml.conv.bias is not None: sl.conv.bias = ml.conv.bias
        n = ml.conv.weight.shape[0]
        sl.layer_norm.gamma = torch.ones(n); sl.layer_norm.beta = torch.zeros(n)   # identity affine
T.Wav2Vec2Loader.set_feature_extractor = patched

name = "facebook/wav2vec2-base-960h"
try:
    ctranslate2.converters.TransformersConverter(name).convert("o4", quantization="float32", force=True)
    print("patched conversion: OK")
except Exception as e:
    print("patched conversion FAILED:", type(e).__name__, str(e)[:200]); sys.exit()

ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation[:3]").cast_column("audio", Audio(decode=False))
proc = AutoProcessor.from_pretrained(name)
hf = Wav2Vec2ForCTC.from_pretrained(name).eval()
m = ctranslate2.models.Wav2Vec2("o4", device="cpu")
for r in ds:
    a, _ = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    x = proc(a, sampling_rate=16000, return_tensors="np").input_values
    with torch.no_grad(): hl = hf(torch.tensor(x)).logits.numpy()
    cl = np.array(m.encode(ctranslate2.StorageView.from_array(x[:, None, :])))
    print("HF :", proc.batch_decode(hl.argmax(-1))[0][:70])
    print("CT2:", proc.batch_decode(cl.argmax(-1))[0][:70], f"   max|logit diff|={np.abs(hl-cl).max():.2f}  argmax agree={(hl.argmax(-1)==cl.argmax(-1)).mean():.2f}")
