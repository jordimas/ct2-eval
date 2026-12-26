# Agent Guidelines

- Keep diffs small.
- Never sign off commits as an agent: no `Co-Authored-By` or `Signed-off-by` trailers naming Claude or any other agent.
- Branches are fine for experiments, but accepted implementations must be merged into `main`.

## How to benchmark

Follow the approach of [CTranslate2 release-gates](https://github.com/OpenNMT/CTranslate2/tree/master/tools/release-gates) as much as possible:

- Compare candidate against baseline in alternating baseline/candidate pairs, each in a fresh process.
- Warm up before measuring.
- Fix threads and workers (release-gates uses 2 CPU threads, 1 worker).
- Pin seeds, models and dataset revisions.
- Report quality (WER for ASR, BLEU for translation) and median throughput.
