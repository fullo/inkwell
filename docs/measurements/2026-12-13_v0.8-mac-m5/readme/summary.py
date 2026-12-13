# Medians (and ranges) of speed.jsonl, by model, engine, KV and test. usage: python3 summary.py speed.jsonl
import json, statistics, sys
from collections import defaultdict
runs = defaultdict(list)
for line in open(sys.argv[1]):
    r = json.loads(line)
    runs[(r["label"], r["test"])].append(r)
for (label, test), v in sorted(runs.items()):
    p = sorted(x["prompt_tok_s"] for x in v)
    g = sorted(x["gen_tok_s"] for x in v)
    pt = sorted({x["prompt_tokens"] for x in v})
    gn = sorted({x["gen_tokens"] for x in v})
    print(f"{label:22s} {test:7s} n={len(v)} prompt_tokens={pt} gen_tokens={gn} "
          f"prompt {statistics.median(p):7.1f} ({p[0]:.1f}-{p[-1]:.1f})  gen {statistics.median(g):6.2f} ({g[0]:.2f}-{g[-1]:.2f})")
