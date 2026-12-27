"""Prefill and decode throughput of an int8 CTranslate2 generator. Prints one line per thread count."""
import hashlib, statistics, sys, time
import ctranslate2, transformers

model_dir, label = sys.argv[1], sys.argv[2]
threads = [int(t) for t in sys.argv[3].split(",")]
tok = transformers.AutoTokenizer.from_pretrained("jordimas/gemma-3-1b-it", revision="dcc83ea841ab6100d6b47a070329e1ba4cf78752")
text = "The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, a region in France. " * 16
prompt = tok.convert_ids_to_tokens(tok.encode(text))
NEW = 64
for n in threads:
    g = ctranslate2.Generator(model_dir, device="cpu", compute_type="int8", intra_threads=n)

    def run(length):
        t = time.perf_counter()
        r = g.generate_batch([prompt], max_length=length, min_length=length, sampling_topk=1, include_prompt_in_result=False)
        return time.perf_counter() - t, r[0].sequences_ids[0]

    run(2)
    first = statistics.median(run(1)[0] for _ in range(3))
    full = [run(NEW + 1) for _ in range(3)]
    total = statistics.median(t for t, _ in full)
    digest = hashlib.md5(str(full[0][1]).encode()).hexdigest()[:8]
    print(f"| {label} | {n} | {len(prompt) / first:.1f} | {NEW / (total - first):.2f} | {digest} |", flush=True)
