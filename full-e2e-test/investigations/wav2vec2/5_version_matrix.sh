#!/bin/sh
export GLIBC_TUNABLES=glibc.rtld.execstack=2
P=/tmp/wav2vec-repro/hist/bin/python
C=/tmp/wav2vec-repro/hist/bin/ct2-transformers-converter
conv() { # model
  rm -rf /tmp/wav2vec-repro/o5; $C --model $1 --output_dir /tmp/wav2vec-repro/o5 --quantization float32 --force > /tmp/wav2vec-repro/l5.txt 2>&1 && echo OK || (grep -E "Error" /tmp/wav2vec-repro/l5.txt | tail -1 | cut -c1-90); }
run() { # ct2 version, transformers version
  uv pip install -q --python $P "transformers==$2" > /dev/null 2>&1
  uv pip install -q --python $P "ctranslate2==$1" > /dev/null 2>&1
  got=$($P -I -c "import ctranslate2;print(ctranslate2.__version__)" 2>&1 | tail -1 | cut -c1-60)
  echo "ct2=$1 (loaded: $got) tf=$2 | base-960h: $(conv facebook/wav2vec2-base-960h) | lv60-self: $(conv facebook/wav2vec2-large-960h-lv60-self)"
}
for v in 4.0.0 4.1.0 4.2.1 4.3.1 4.4.0 4.5.0 4.6.0 4.6.3 4.7.0 4.7.2; do run $v 4.38.2; done
for v in 4.8.0 4.8.5 4.9.0 4.9.2; do run $v 4.57.6; done
echo finished
