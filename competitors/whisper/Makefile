REF     ?= v1.9.5
MODELS  ?= medium large-v3
JOBS    ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu)
# MSVC (Windows) is multi-config: binaries land in build/bin/Release/*.exe
BINDIR  := whisper.cpp/build/bin$(if $(filter Windows_NT,$(OS)),/Release)
EXE     := $(if $(filter Windows_NT,$(OS)),.exe)
CT2_VERSION ?= 4.9.1
CT2_WHEEL   ?=

# BACKEND=cpu|cuda|hip|vulkan; auto-detected when not set.
BACKEND ?= $(or $(and $(shell command -v nvcc),cuda),$(and $(shell command -v hipcc),hip),$(and $(shell command -v glslc),vulkan),cpu)

# Metal is off for CPU runs (CI macOS VMs have no GPU)
# Linux aarch64: -mcpu=native turns SVE on; on 128-bit-SVE CPUs (Neoverse N2, e.g. GitHub's ARM runners) ggml's SVE paths are 2-3x slower than NEON
# (whisper.cpp encoder measured at 42 s vs 18 s). Build for an explicit baseline without SVE instead. Override ARM_ARCH for older CPUs.
ARM_ARCH     ?= armv8.6-a+fp16+dotprod+i8mm+bf16
ARM_LINUX    := $(and $(filter Linux,$(shell uname -s)),$(filter aarch64,$(shell uname -m)))
FLAGS_cpu    = $(if $(ARM_LINUX),-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=$(ARM_ARCH),-DGGML_NATIVE=ON) $(if $(filter Darwin,$(shell uname -s)),-DGGML_METAL=OFF)
FLAGS_cuda   = -DGGML_CUDA=1
FLAGS_hip    = -DGGML_HIP=1 -DAMDGPU_TARGETS=$(shell rocminfo | grep -o 'gfx[0-9a-f]\{4,\}' | sort -u | paste -sd';')
FLAGS_vulkan = -DGGML_VULKAN=1
# gcc 11 (ubuntu-22.04) miscompiles ggml's repacked q8_0 i8mm kernels on aarch64 (llama.cpp int8 output was garbage; whisper.cpp int8 at beam 1 gave 96% WER). gcc 12+ is correct.
ENV_cpu      = $(if $(and $(ARM_LINUX),$(shell command -v gcc-12)),CC=gcc-12 CXX=g++-12)
ENV_hip      = HIPCXX=$(shell hipconfig -l)/clang HIP_PATH=$(shell hipconfig -R)

.DEFAULT_GOAL := help

help:
	@echo "targets: build-whisper-cpp  whisper-cpp-models  install-ct2  ct2-models  clean  (opt-in: install-sherpa  sherpa-models)"

build-whisper-cpp: $(BINDIR)/whisper-cli$(EXE)

whisper-cpp-models: $(MODELS:%=models/ggml-%.bin) $(MODELS:%=models/ggml-%-q8_0.bin)

whisper.cpp:
	git clone --depth 1 --branch $(REF) https://github.com/ggml-org/whisper.cpp

# GGML_NATIVE=ON: ggml compiles for the build machine's CPU (AVX2/AVX512 on x86, NEON/dotprod/i8mm/SVE on arm).
# The result is only valid on that CPU, so CI keys its build cache on the CPU model.
$(BINDIR)/whisper-cli$(EXE): whisper.cpp
	@echo "backend: $(BACKEND)"
	$(ENV_$(BACKEND)) cmake -S whisper.cpp -B whisper.cpp/build -DCMAKE_BUILD_TYPE=Release $(FLAGS_$(BACKEND))
	cmake --build whisper.cpp/build --config Release -j $(JOBS)

$(MODELS:%=models/ggml-%.bin): models/ggml-%.bin:
	mkdir -p models
	curl -fL -o $@ https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-$*.bin

# int8 variant of a ggml model (needs build-whisper-cpp first)
$(MODELS:%=models/ggml-%-q8_0.bin): models/ggml-%-q8_0.bin: models/ggml-%.bin
	$(BINDIR)/whisper-quantize$(EXE) $< $@ q8_0

clean:
	rm -rf whisper.cpp/build

.PHONY: help build-whisper-cpp whisper-cpp-models clean

# CTranslate2 models (float16 weights) for bench.py
ct2-models: $(MODELS:%=models/ct2-%)

models/ct2-%:
	uv run ct2-transformers-converter --model openai/whisper-$* --output_dir $@ --quantization float16 --copy_files tokenizer.json preprocessor_config.json

.PHONY: ct2-models

# CTranslate2 from PyPI (CT2_VERSION) or from a local wheel: make install-ct2 CT2_WHEEL=path/to/ctranslate2-*.whl
install-ct2:
	uv sync
	uv pip install --reinstall-package ctranslate2 $(or $(CT2_WHEEL),ctranslate2==$(CT2_VERSION))

.PHONY: install-ct2

# Opt-in sherpa-onnx engine (not run by default): make install-sherpa sherpa-models; uv run bench.py --backends sherpa
install-sherpa:
	uv pip install sherpa-onnx

sherpa-models: $(MODELS:%=models/sherpa-%)

models/sherpa-%:
	mkdir -p models
	curl -fL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-$*.tar.bz2 | tar xjf - -C models
	mv models/sherpa-onnx-whisper-$* $@

.PHONY: install-sherpa sherpa-models
