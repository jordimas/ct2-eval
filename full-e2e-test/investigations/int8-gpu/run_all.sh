#!/bin/bash
cd /home/jordi/sc/ct2-eval/full-e2e-test
for m in "$@"; do
  /home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-gpu/diagnose_int8.py $m --n 30 > investigations/int8-gpu/$m.txt 2>&1
done
