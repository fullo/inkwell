# read-only: count tokenizer.ggml.token_type values in a GGUF
import sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1], 'r')
f = r.fields['tokenizer.ggml.token_type']
types = [int(f.parts[i][0]) for i in f.data]
tf = r.fields['tokenizer.ggml.tokens']
toks = [bytes(tf.parts[i]).decode('utf-8', 'replace') for i in tf.data]
from collections import Counter
print("n_tokens", len(types)); print("counts by type", dict(sorted(Counter(types).items())))
for t in (3, 4):
    ids = [i for i, x in enumerate(types) if x == t]
    print(f"type {t}: {len(ids)} tokens", (f"id range {min(ids)}..{max(ids)}" if ids else ""))
    # contiguous runs
    runs=[]; 
    for i in ids:
        if runs and i == runs[-1][1]+1: runs[-1][1]=i
        else: runs.append([i,i])
    print("  runs:", runs[:40], "..." if len(runs)>40 else "")
    print("  first:", [(i, toks[i]) for i in ids[:12]])
    print("  last:", [(i, toks[i]) for i in ids[-6:]])
