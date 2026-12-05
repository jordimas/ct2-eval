MODELS ?= t5gemma-b-b-prefixlm-it t5gemma-2b-2b-prefixlm-it
CT2_VERSION ?= 4.9.2
CT2_WHEEL   ?=

.DEFAULT_GOAL := help

help:
	@echo "targets: install-ct2  ct2-models  clean"

# CTranslate2 from PyPI (CT2_VERSION) or from a local wheel: make install-ct2 CT2_WHEEL=path/to/ctranslate2-*.whl
install-ct2:
	uv sync
	uv pip install --reinstall-package ctranslate2 $(or $(CT2_WHEEL),ctranslate2==$(CT2_VERSION))

# CTranslate2 models (float16 weights) for bench.py. HF models are downloaded on first use.
ct2-models: $(MODELS:%=models/ct2-%)

models/ct2-%:
	uv run ct2-transformers-converter --model google/$* --output_dir $@ --quantization float16

clean:
	rm -rf models

.PHONY: help install-ct2 ct2-models clean
