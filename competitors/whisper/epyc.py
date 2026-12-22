"""Matched Whisper INT8 accuracy test. Use filenames because FLEURS IDs repeat."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import urllib.request
from importlib.metadata import distribution

import ctranslate2 as ct
import jiwer
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperProcessor
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

ROOT = 'https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/en_us/'
MODEL = 'openai/whisper-medium'
REV = 'abdf7c39ab9d0397620ccaea8974cc764cd0953e'
shard = int(os.environ['SHARD'])
build = sys.argv[1]
torch.set_num_threads(2)
ct.set_random_seed(42)
processor = WhisperProcessor.from_pretrained(MODEL, revision=REV)
norm = BasicTextNormalizer()
prompt = processor.tokenizer.convert_tokens_to_ids(['<|startoftranscript|>', '<|en|>', '<|transcribe|>', '<|notimestamps|>'])

if build == 'prepare':
    ct.converters.TransformersConverter(MODEL, revision=REV).convert('model', quantization='float16')
    with urllib.request.urlopen(ROOT + 'test.tsv') as stream:
        rows = sorted((l.split('\t') for l in stream.read().decode().splitlines()), key=lambda r: r[1])
    assert len(rows) == len(set(r[1] for r in rows)) == 647
    wanted = {r[1]: (i, r[0], norm(r[3])) for i, r in enumerate(rows) if i < 13 or i == 533}
    with urllib.request.urlopen(ROOT + 'audio/test.tar.gz') as stream, tarfile.open(fileobj=stream, mode='r|gz') as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or name not in wanted:
                continue
            audio, rate = sf.read(io.BytesIO(tar.extractfile(member).read()))
            assert rate == 16000 and len(audio) <= 480000
            audio = np.clip(np.floor(audio * 32768), -32768, 32767).astype('float32') / 32768
            features = processor(audio, sampling_rate=rate, return_tensors='np').input_features
            np.save(f'{wanted[name][0]}.npy', features)
    Path('inputs.json').write_text(json.dumps(wanted))
    sys.exit(0)

url = distribution('ctranslate2').read_text('direct_url.json')
print(build, url, flush=True)
assert (url is None if build == 'pypi' else build in url)
model = ct.models.Whisper('model', device='cpu', compute_type='int8', intra_threads=2)
assert model.compute_type == 'int8_float32'
with open(f'results/{build}.jsonl', 'w', encoding='utf8') as output:
    for name, (i, group, ref) in json.loads(Path('inputs.json').read_text()).items():
        if i == 533:
            print(name, group, flush=True)
        x = np.load(f'{i}.npy')
        enc = ct.StorageView.from_array(x)
        for beam in ((1, 2, 5) if i == 533 else (1, 5)):
            ids = model.generate(enc, [prompt], beam_size=beam)[0].sequences_ids[0]
            hyp = norm(processor.decode(ids, skip_special_tokens=True).strip())
            z = jiwer.process_words(ref, hyp)
            row = dict(i=i, name=name, group=group, ref=ref, hyp=hyp, beam=beam, words=len(ref.split()),
                       errors=z.substitutions + z.deletions + z.insertions, ids=ids, features=hashlib.sha256(x.tobytes()).hexdigest())
            print(json.dumps(row), file=output, flush=True)
        if i < 13 or i % 20 == 0:
            print(i, flush=True)
