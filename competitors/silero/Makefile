# CTranslate2 build under test: CI run of tag v4.9.5
CT2_REPO ?= OpenNMT/CTranslate2
CT2_RUN  ?= 51632443544
CT2_WHEEL ?=
# Wheel artifact of the run (python-wheels-<OS>-<arch>)
ARTIFACT ?= python-wheels-Linux-auto64
PYTAG    := $(shell uv run --no-sync python -c 'import sys;print(f"cp{sys.version_info.major}{sys.version_info.minor}")')

.DEFAULT_GOAL := help
help:
	@echo "targets: download-ct2  install-ct2  ct2-model  (CT2_WHEEL=file.whl to skip the download)"

# Wheels of the CI run; needs the run to have finished the build-python-wheels job
download-ct2:
	rm -rf ct2-artifact && mkdir ct2-artifact
	gh run download $(CT2_RUN) -R $(CT2_REPO) -p '$(ARTIFACT)' -D ct2-artifact

install-ct2:
	uv sync
	uv pip install --reinstall-package ctranslate2 $(or $(CT2_WHEEL),$(shell ls ct2-artifact/*/ctranslate2-*-$(PYTAG)-$(PYTAG)-manylinux*x86_64*.whl 2>/dev/null | head -1))

# onnxruntime runs the Silero VAD v6 ONNX bundled in faster-whisper. The CTranslate2 converter needs the
# snakers4/silero-vad file instead: v6.0 has the same weights.
SILERO_URL = https://raw.githubusercontent.com/snakers4/silero-vad/fba061dc5559f696e62171e9a0741782b0fdc23c/src/silero_vad/data/silero_vad_16k_op15.onnx
SILERO_SHA = 794ed8a51d4f37faf0555383aa34dbaeeb83e3031a1df1e0351c457e1142bd3e

ct2-model: models/silero_vad_ct2 models/silero_vad_v6.onnx

models/silero_vad_v6.onnx:
	mkdir -p models
	uv run --no-sync python -c "import faster_whisper,shutil,os;shutil.copy(os.path.join(os.path.dirname(faster_whisper.__file__),'assets','silero_vad_v6.onnx'),'$@')"

models/silero_vad_16k_op15.onnx:
	mkdir -p models
	curl -sSfL -o $@.tmp $(SILERO_URL)
	uv run --no-sync python -c "import hashlib; assert hashlib.sha256(open('$@.tmp','rb').read()).hexdigest() == '$(SILERO_SHA)', 'checksum mismatch'"
	mv $@.tmp $@

models/silero_vad_ct2: models/silero_vad_16k_op15.onnx
	uv run --no-sync ct2-silero-vad-converter --model $< --output_dir $@

.PHONY: help download-ct2 install-ct2 ct2-model
