REF         ?= b13024
# Models to convert (space separated); HF_ID_<name> / HF_REV_<name> give the pinned Hugging Face source of each.
MODELS      ?= gemma-3-270m gemma-3-1b-it
HF_ID_gemma-3-270m  = unsloth/gemma-3-270m
HF_REV_gemma-3-270m = edcf1fe394ee1168e7c5538afd104cfb1f7947e6
HF_ID_gemma-3-1b-it  = jordimas/gemma-3-1b-it
HF_REV_gemma-3-1b-it = dcc83ea841ab6100d6b47a070329e1ba4cf78752
JOBS        ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu)
# MSVC (Windows) is multi-config: binaries land in build/bin/Release/*.exe
BINDIR      := llama.cpp/build/bin$(if $(filter Windows_NT,$(OS)),/Release)
EXE         := $(if $(filter Windows_NT,$(OS)),.exe)
CT2_VERSION ?= 4.9.3
CT2_WHEEL   ?=

# BACKEND=cpu|cuda|hip|vulkan; auto-detected when not set.
BACKEND ?= $(or $(and $(shell command -v nvcc),cuda),$(and $(shell command -v hipcc),hip),$(and $(shell command -v glslc),vulkan),cpu)

# Linux aarch64: -mcpu=native turns SVE on; on 128-bit-SVE CPUs (Neoverse N2, e.g. GitHub's ARM runners) ggml's SVE paths are 2-3x slower than NEON
# (whisper.cpp encoder measured at 42 s vs 18 s). Build for an explicit baseline without SVE instead. Override ARM_ARCH for older CPUs.
ARM_ARCH     ?= armv8.6-a+fp16+dotprod+i8mm+bf16
ARM_LINUX    := $(and $(filter Linux,$(shell uname -s)),$(filter aarch64,$(shell uname -m)))
FLAGS_cpu    = $(if $(ARM_LINUX),-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=$(ARM_ARCH),-DGGML_NATIVE=ON) $(if $(filter Darwin,$(shell uname -s)),-DGGML_METAL=OFF)
FLAGS_cuda   = -DGGML_CUDA=1
FLAGS_hip    = -DGGML_HIP=1 -DAMDGPU_TARGETS=$(shell rocminfo | grep -o 'gfx[0-9a-f]\{4,\}' | sort -u | paste -sd';')
FLAGS_vulkan = -DGGML_VULKAN=1
# gcc 11 (ubuntu-22.04) miscompiles ggml's repacked q8_0 i8mm kernels on aarch64: int8 generates garbage (F1 = 0). gcc 12+ is correct.
ENV_cpu      = $(if $(and $(ARM_LINUX),$(shell command -v gcc-12)),CC=gcc-12 CXX=g++-12)
ENV_hip      = HIPCXX=$(shell hipconfig -l)/clang HIP_PATH=$(shell hipconfig -R)

.DEFAULT_GOAL := help

help:
	@echo "targets: build-llama-cpp  llama-cpp-models  build-tiny-gemma  tiny-gemma-models  install-ct2  ct2-models"

build-llama-cpp: $(BINDIR)/llama-completion$(EXE)

llama.cpp:
	git clone --depth 1 --branch $(REF) https://github.com/ggml-org/llama.cpp

# GGML_NATIVE=ON: ggml compiles for the build machine's CPU, so the result is only valid there (CI keys its cache on the CPU model).
$(BINDIR)/llama-completion$(EXE): llama.cpp
	@echo "backend: $(BACKEND)"
	$(ENV_$(BACKEND)) cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF $(FLAGS_$(BACKEND))
	cmake --build llama.cpp/build --config Release -j $(JOBS) --target llama-completion llama-quantize

# GGUF models: f16 weights and int8 (q8_0). Needs build-llama-cpp first.
llama-cpp-models: $(MODELS:%=models/%-q8_0.gguf)

models/%-f16.gguf: llama.cpp
	mkdir -p models
	PYTHONPATH=llama.cpp/gguf-py uv run python llama.cpp/convert_hf_to_gguf.py \
	  "$$(uv run python -c "from huggingface_hub import snapshot_download as s; print(s('$(HF_ID_$*)', revision='$(HF_REV_$*)'))")" \
	  --outfile $@ --outtype f16

models/%-q8_0.gguf: models/%-f16.gguf
	$(BINDIR)/llama-quantize$(EXE) $< $@ q8_0

# CTranslate2 from PyPI (CT2_VERSION) or from a local wheel: make install-ct2 CT2_WHEEL=path/to/ctranslate2-*.whl
install-ct2:
	uv sync
	uv pip install --reinstall-package ctranslate2 $(or $(CT2_WHEEL),ctranslate2==$(CT2_VERSION))

# CTranslate2 model (float32 weights, as in the CTranslate2 release gate). The HF model is downloaded on first use.
ct2-models: $(MODELS:%=models/ct2-%)

models/ct2-%:
	uv run ct2-transformers-converter --model $(HF_ID_$*) --revision $(HF_REV_$*) --output_dir $@ --quantization float32

.SECONDARY:  # keep the intermediate f16 GGUFs
.PHONY: help build-llama-cpp llama-cpp-models install-ct2 ct2-models

TINY_REF := fe2896392a867ee1b640a35acdcec1c3df8aa132
TINY_SIZE_gemma-3-270m := 270m
TINY_SIZE_gemma-3-1b-it := 1B

.PHONY: build-tiny-gemma tiny-gemma-models
build-tiny-gemma: tiny-gemma/build/bench
tiny-gemma-models: $(MODELS:%=models/tiny-%.bin)

tiny-gemma:
	git clone https://github.com/fattorib/tiny-gemma.git $@
	git -C $@ checkout --detach $(TINY_REF)

tiny-gemma/build/bench: tiny_bench.cpp Makefile | tiny-gemma
	mkdir -p tiny-gemma/build
	$(CXX) -std=c++20 -O3 -mavx2 -mfma -ffast-math -I tiny-gemma/csrc/include $< -o $@

models/tiny-%.bin: Makefile | tiny-gemma
	mkdir -p models
	PYTHONPATH=tiny-gemma uv run --with einops==0.8.0 python -c "from huggingface_hub import hf_hub_download; from py.convert import convert_weights; convert_weights(hf_hub_download('$(HF_ID_$*)', 'model.safetensors', revision='$(HF_REV_$*)'), '$@.tmp', '$(TINY_SIZE_$*)')"
	mv $@.tmp $@
