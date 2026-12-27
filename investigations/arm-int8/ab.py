"""One workload in one process: prints a JSON line with throughput, output digest and peak memory."""
import hashlib, json, resource, statistics, sys, time
import ctranslate2, transformers

model_dir, workload, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
tok = transformers.AutoTokenizer.from_pretrained("jordimas/gemma-3-1b-it", revision="dcc83ea841ab6100d6b47a070329e1ba4cf78752")
text = "The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, a region in France. " * 16
prompt = tok.convert_ids_to_tokens(tok.encode(text))
batch, beam = {"greedy": (1, 1), "batch3": (3, 1), "batch8": (8, 1), "beam4": (1, 4)}[workload]
# Different prompt starts, so the rows of a batch are not identical.
prompts = [prompt[:1] + prompt[1 + i:] for i in range(batch)]
NEW = 64 if workload == "greedy" else 32
g = ctranslate2.Generator(model_dir, device="cpu", compute_type="int8", intra_threads=threads)


def run(length):
    t = time.perf_counter()
    r = g.generate_batch(prompts, max_length=length, min_length=length, beam_size=beam, sampling_topk=1, include_prompt_in_result=False)
    return time.perf_counter() - t, [x.sequences_ids[0] for x in r]


def digest(ids):
    return hashlib.md5(str(ids).encode()).hexdigest()[:8]


run(2)
first = statistics.median(run(1)[0] for _ in range(3))
full = [run(NEW + 1) for _ in range(3)]
total = statistics.median(t for t, _ in full)
out = {"prefill": sum(map(len, prompts)) / first, "decode": batch * NEW / (total - first), "output": digest(full[0][1])}
# Weights released and loaded again must give the same output.
g.unload_model()
g.load_model()
out["reload_ok"] = digest(run(NEW + 1)[1]) == out["output"]
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
out["rss_mb"] = rss / (2**20 if sys.platform == "darwin" else 2**10)
print(json.dumps(out))
