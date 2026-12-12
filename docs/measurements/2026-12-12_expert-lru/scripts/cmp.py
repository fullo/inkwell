# where greedy runs part: common prefix (characters and words) for every pair, within a build and across builds
import itertools, pathlib
D = pathlib.Path(r"F:\Claude-Data\F--GitHub-Inference\expert-lru\greedy")
for p in (1, 2):
    t = {f"{l}{r}": (D / f"{l}_p{p}_{r}.txt").read_text(encoding="utf-8") for l in ("v072", "lru") for r in (1, 2, 3)}
    print(f"prompt {p}: length {[len(v) for v in t.values()]}")
    for a, b in itertools.combinations(t, 2):
        x, y = t[a], t[b]
        n = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
        kind = "same build" if a[:-1] == b[:-1] else "across"
        print(f"  {a} vs {b} ({kind}): same for {n} chars, {len(x[:n].split())} words{' (identical)' if x == y else ''}")
