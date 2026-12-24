import itertools, json, os, shutil, subprocess, sys, numpy as np, torch, ctranslate2
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC, Wav2Vec2CTCTokenizer
vocab = {t: i for i, t in enumerate(["<pad>", "<s>", "</s>", "<unk>", "|"] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ'"))}
os.makedirs("tiny_base", exist_ok=True); json.dump(vocab, open("tiny_base/vocab.json", "w"))
tok = Wav2Vec2CTCTokenizer("tiny_base/vocab.json")
torch.manual_seed(0)
x = np.random.RandomState(0).randn(1, 16000).astype("float32")
print(f"{'feat_norm':9} {'stable_ln':9} {'conv_bias':9} | conversion / agreement with HF")
for fn, st, cb in itertools.product(["layer", "group"], [True, False], [True, False]):
    cfg = Wav2Vec2Config(vocab_size=len(vocab), hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=256, conv_dim=(64,) * 7, feat_extract_norm=fn, do_stable_layer_norm=st, conv_bias=cb,
        mask_time_prob=0.0, layerdrop=0.0, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    m = Wav2Vec2ForCTC(cfg).eval()
    for p in m.parameters():                       # make norm affines non-trivial so differences show
        if p.dim() == 1: torch.nn.init.normal_(p, 1.0 if p.abs().mean() > 0.5 else 0.0, 0.3)
    d = f"tiny_{fn}_{int(st)}_{int(cb)}"; shutil.rmtree(d, ignore_errors=True); shutil.rmtree(d + "-ct2", ignore_errors=True)
    m.save_pretrained(d); tok.save_pretrained(d)
    r = subprocess.run([sys.executable.replace("python", "ct2-transformers-converter"), "--model", d,
                        "--output_dir", d + "-ct2", "--quantization", "float32", "--force"], capture_output=True, text=True)
    if r.returncode:
        err = [l for l in r.stderr.splitlines() if "Error" in l]
        res = "CONVERSION FAILS: " + (err[-1][:70] if err else "?")
    else:
        with torch.no_grad(): hl = m(torch.tensor(x)).logits.numpy()
        cl = np.array(ctranslate2.models.Wav2Vec2(d + "-ct2", device="cpu").encode(ctranslate2.StorageView.from_array(x[:, None, :])))
        res = f"converts; max|logit diff|={np.abs(hl - cl).max():.4f} ({'MATCHES' if np.abs(hl - cl).max() < 1e-3 else 'WRONG OUTPUT'})"
    print(f"{fn:9} {str(st):9} {str(cb):9} | {res}", flush=True)
