# Wav2Vec2BERT ROCm transcript differences

Run from the full-e2e-test directory:

```
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/wav_rocm_probe.py
```

The probe uses CT2 4.9.3 on ROCm gfx1151, the cached Hugging Face model and
dummy dataset, and `run/hfref-wav2vec2bert-cpu-100.json` as the HF transcript
reference. It loads the same `run/wav2vec2bert-float32` model for each compute type,
quantizing at load for the INT8 runs. It compares all 73 available dummy
LibriSpeech utterances and reports effective compute types and per-frame logits.

| ROCm compute | transcripts different from HF | WER vs ground truth |
| --- | ---: | ---: |
| float32 | 3/73 | 10.609% |
| int8_float32 | 6/73 | 10.696% |
| int8_float16 | 8/73 | 10.522% |

The float baseline differs from HF at indices 20, 23 and 35. INT8/float32
changes nine transcripts versus float32, including all three of those back to
the HF transcription, leaving six mismatches. INT8/float16 changes seven
transcripts versus float32 and reverts index 20 to HF, leaving eight mismatches.
Thus mismatch count to HF measures agreement, not necessarily transcription
quality; INT8/float16 actually scores slightly better WER in this tiny sample.

The changed transcripts result from CTC frame argmax differences: each affected
utterance had 2–15 frames whose highest logit changed out of 92–735 frames.
Some are near-ties: at index 20, two of 116 frame predictions change under
INT8/float32, with median float32 top-two margin 0.253 on those frames, changing
`ruggado` to `rugado`. At index 3, `graved` changes to the ground-truth `grave`.
Some changed frames have larger margins, so near-ties alone do not explain all
changes. The measurements localize the observable mechanism to changed CTC
predictions; they do not identify which layer causes the logit perturbations or
establish accuracy on a representative speech dataset. Margins are raw logits,
not probabilities; CTC collapses repeated frame labels and blanks, so frame
changes do not map one-to-one to transcript changes. The float32 baseline
discrepancies were subsequently localized to the padding mask, below.

## Float32 discrepancy: ignored feature padding mask

On identical processor features and the same CTC decoder, HF on ROCm reproduces
all three cached HF transcripts when given its `attention_mask`. Omitting that
mask makes HF match CT2 for all three: frame argmax agrees exactly, with logit
RMSE 0.0000049, 0.0000280 and 0.0000169 for items 20, 23 and 35. Each processor
mask contains one zero-valued trailing frame. CT2 `encode` receives only the
features; the evaluation harness discards the mask. HF uses it to zero encoder
and convolution states and mask attention. The feature extractor pads and stacks
frames and returns a mask.

Trimming each input to its processor mask's valid length before CT2 inference
made all 73 ROCm float32 transcripts match HF (previously 70/73); WER changed
from 10.609% to 10.696%. With the same trimming, `int8_float32` differed from
HF on 9/73 (indices 2, 3, 4, 15, 39, 41, 44, 57, 68) with WER 10.783%, versus
6/73 and 10.696% without trimming. This verifies the approach for one-at-a-time inputs
in this dataset; it does not establish correct handling of batched or unusual
lengths, and matching HF need not improve WER. Run the separate HF and CT2
processes (needed due to a ROCm runtime interaction), then the all-sample test:

```
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/wav_float_compare.py hf
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/wav_float_compare.py ct2
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/wav_trim_probe.py
```

## Weight versus activation quantization

On the nine changed utterances from the trimmed float32-saved model run, a
separate ROCm ablation loads the existing INT8-saved checkpoint. Dequantized
weights and float32 compute change 3/9 transcripts (indices 4, 41, 68) versus
float32-saved/float32. With the same INT8-saved weights, `int8_float32` changes
6/9 (2, 3, 4, 39, 44, 57), and `int8_float16` changes 6/9 (2, 3, 4, 39, 41,
57). The changed subsets overlap but are not nested: weights and activation
quantization both influence the result, sometimes reversing another change.
This checkpoint was quantized at conversion time whereas the earlier INT8 run
quantized float32 weights at load, and their outputs differ because the saved
checkpoint also quantizes convolution weights (see below). These nine examples were selected as
failures of the earlier run, so these are not full-suite failure rates.

Artifact inspection found both model headers use format 6 and
`Wav2Vec2BertSpec` revision 1. The 745 float32 variable names and shapes all
exist in the INT8 artifact, which has 224 additional scale variables and no
other additional names. Aliases, all common same-dtype variable bytes, config
and vocabulary match. Differently typed weights were not compared for exact
quantization equivalence. There is no observed scalar metadata discrepancy.

All 74 convolution weight variables are float32 in the float artifact and
INT8 in the saved INT8 artifact. On CUDA/ROCm, `Model::set_compute_type` uses
float convolution weights: it dequantizes the INT8-saved convolutions but keeps
float-saved convolutions unquantized. A hybrid artifact with the 74 original
float convolution weights and all other INT8-saved weights produced bit-identical
logits to the float-saved, runtime-quantized INT8 model for all three tested
utterances (15, 41, 68). Ordinary INT8-saved weights differed from that baseline
by logit RMSE 0.478, 0.559 and 0.172, with 10, 10 and 4 changed frame argmaxes.
Thus convolution weight quantization explains the observed artifact differences
for these examples; it does not explain all INT8 quality loss. Retaining float
convolutions is a possible workaround for this artifact discrepancy, but it
does not necessarily improve WER. From the full-e2e-test directory, reproduce:

```
python3 investigations/int8-analysis/wav_hybrid.py
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/wav_conv_compare.py
```

The hybrid is written to `/tmp/ct2-wav-hybrid`.

With the corrected one-at-a-time harness, ROCm `int8_float32`, and all 73
utterances, the INT8-saved model (quantized convolutions) has WER 10.783% and
7/73 transcript mismatches to HF. The float-saved, runtime-quantized model
(float convolutions) has the same WER, 10.783%, and 9/73 mismatches. This
small sample does not demonstrate a WER improvement from keeping convolutions
in float.

Changed frame argmax counts range from 1 to 35. Some float32 top-two margins
on changed frames are several raw logit units, so a near-tie explanation does not
cover all cases. These measurements do not identify a defective operator versus
expected quantization error. Run `wav_ablate.py` with the ROCm venv to reproduce.
