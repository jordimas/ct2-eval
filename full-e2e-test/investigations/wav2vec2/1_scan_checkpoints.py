import subprocess, sys, shutil, transformers
from transformers import AutoConfig
models = ["facebook/wav2vec2-base", "facebook/wav2vec2-base-960h", "facebook/wav2vec2-large-960h",
          "facebook/wav2vec2-large-960h-lv60", "facebook/wav2vec2-large-960h-lv60-self",
          "facebook/wav2vec2-large-xlsr-53", "facebook/wav2vec2-large-robust-ft-swbd-300h"]
print(f"{'model':46} {'feat_norm':9} {'stable_ln':9} {'conv_bias':9} {'act':5} {'pos_conv_groups':4} convert")
for m in models:
    c = AutoConfig.from_pretrained(m)
    shutil.rmtree("/tmp/wav2vec-repro/o2", ignore_errors=True)
    r = subprocess.run([sys.executable.replace("python", "ct2-transformers-converter"), "--model", m,
                        "--output_dir", "/tmp/wav2vec-repro/o2", "--quantization", "float32", "--force"],
                       capture_output=True, text=True)
    err = [l for l in r.stderr.splitlines() if "Error" in l]
    res = "OK" if r.returncode == 0 else (err[-1][:90] if err else "FAIL")
    print(f"{m:46} {c.feat_extract_norm:9} {str(c.do_stable_layer_norm):9} {str(c.conv_bias):9} {c.feat_extract_activation:5} {c.num_conv_pos_embedding_groups:4}  {res}", flush=True)
