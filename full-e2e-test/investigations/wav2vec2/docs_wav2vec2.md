## Wav2Vec2

[Wav2Vec2](https://huggingface.co/docs/transformers/model_doc/wav2vec2) is a speech recognition model (CTC) published by Meta.

```{important}
Only some Wav2Vec2 checkpoints are supported. A checkpoint can be converted if its configuration has:

* `feat_extract_norm="layer"` (layer normalization in every convolutional layer of the feature extractor)
* `do_stable_layer_norm=True` (pre-norm Transformer encoder)
* `conv_bias=True` (bias in the convolutional layers)

and it has a CTC head and a vocabulary (it is fine-tuned for speech recognition).

This is the layout of the "Large (LV-60)" family, for example `facebook/wav2vec2-large-960h-lv60-self`. Checkpoints with a group-norm feature extractor, such as `facebook/wav2vec2-base-960h`, `facebook/wav2vec2-base` and `facebook/wav2vec2-large-960h`, are **not** supported. Wav2Vec2-Conformer models are not supported either.
```

The converter checks these settings and stops with an error that names the unsupported setting.

```bash
ct2-transformers-converter --model facebook/wav2vec2-large-960h-lv60-self --output_dir wav2vec2-ct2
```

The model takes the raw waveform with the shape `(batch, 1, time)` and returns the CTC logits:

```python
import ctranslate2
import librosa
import numpy as np
import transformers

# Load and resample the audio file.
audio, _ = librosa.load("audio.wav", sr=16000, mono=True)

processor = transformers.AutoProcessor.from_pretrained("facebook/wav2vec2-large-960h-lv60-self")
inputs = processor(audio, sampling_rate=16000, return_tensors="np")

# Add the channel dimension: (batch, time) -> (batch, 1, time).
features = ctranslate2.StorageView.from_array(inputs.input_values[:, None, :])

model = ctranslate2.models.Wav2Vec2("wav2vec2-ct2")
logits = model.encode(features)

# On GPU the output is on the device: copy it to the CPU before using NumPy.
if logits.device != "cpu":
    logits = logits.to_device(ctranslate2.Device.cpu)

predicted_ids = np.array(logits).argmax(axis=-1)
print(processor.batch_decode(predicted_ids)[0])
```
