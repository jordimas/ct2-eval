"""Experiment only: let Ruy keep the packed int8 weights (RHS) between calls, instead of repacking them each time."""
import pathlib, sys
src = pathlib.Path(sys.argv[1])

def replace(path, start, old, new):
    s = path.read_text()
    i = s.index(start)
    j = s.index(old, i)
    path.write_text(s[:j] + new + s[j + len(old):])

replace(src / "src/cpu/primitives.cc", "ruy::Matrix<std::int8_t> rhs;", "rhs.set_data(b);",
        "rhs.set_data(b);\n      rhs.set_cache_policy(ruy::CachePolicy::kAlwaysCache);")
# The default 256 MB cache is smaller than the model, so an LRU cache read in layer order would never hit.
replace(src / "third_party/ruy/ruy/prepacked_cache.h", "kDefaultMaxBuffersBytes =", "1 << 28", "0x7fffffff")
