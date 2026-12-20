# Quality on the same reference for both engines.
# 1. ids: the 32,768-token corpus text of `inkwell ppl` (eval::corpus), rebuilt here with the official tokenizer.json.
# 2. Strata reference file (row-selected form, see ink_main.cpp): every STRIDE-th position of the 32,767 scored ones,
#    with a synthetic logit row that has the same argmax and the same NLL of the next token as Inkwell's UD-Q8_K_XL
#    reference (ref_q8xl_32k.bin: u32 argmax[n], f32 nll[n]). Only Top-1 and dNLL of --kld-eval are meaningful then
#    (its KLD is not: the synthetic rows are not the reference distribution).
# usage: python make_ref.py <corpus dir> <tokenizer.json> <ref_q8xl_32k.bin> <out dir> [stride]
import math, os, struct, sys
import numpy as np
from tokenizers import Tokenizer
C, TOK, REF, OUT = sys.argv[1:5]; STRIDE = int(sys.argv[5]) if len(sys.argv) > 5 else 8
N = 32768; V = 200058
tk = Tokenizer.from_file(TOK)
# eval::corpus: depth-first with a stack, entries sorted, files of the listed extensions
files, stack = [], [C]
while stack:
    d = stack.pop()
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if os.path.isdir(p):
            if not name.startswith('.') and name not in ('build', 'node_modules'): stack.append(p)
        elif name.rsplit('.', 1)[-1] in ('cpp', 'h', 'md', 'py', 'c', 'cu') and '.' in name:
            files.append(p)
text, approx = "", 0
for p in files:
    try: s = open(p, encoding='utf-8').read()
    except Exception: continue
    rel = os.path.relpath(p, C).replace('\\', '/')
    piece = f"\n\n===== {rel} =====\n{s}"
    approx += len(piece.encode()) // 3; text += piece
    if approx > (N + 512) * 2: break
ids = tk.encode(text, add_special_tokens=False).ids[:N + 512]
text = tk.decode(ids, skip_special_tokens=False)
ids = tk.encode(text, add_special_tokens=False).ids[:N]
assert len(ids) == N, len(ids)
open(os.path.join(OUT, 'ids32k.txt'), 'w').write(','.join(map(str, ids)))
r = open(REF, 'rb').read(); n = len(r) // 8
am = np.frombuffer(r[:4 * n], dtype='<u4'); nll = np.frombuffer(r[4 * n:], dtype='<f4')
print('reference positions', n, 'ids', len(ids))
last = N - 2; tail = last + 1
rows = list(range(max(0, last - tail + 1), last + 1, STRIDE))
with open(os.path.join(OUT, f'ref_strata_s{STRIDE}.bin'), 'wb') as f:
    f.write(struct.pack('<4i', -N, V, tail, STRIDE)); f.write(np.asarray(ids, dtype='<i4').tobytes())
    agree_t = 0
    for i in rows:
        row = np.full(V, -1e4, dtype=np.float32)
        t, a, L = ids[i + 1], int(am[i]), float(nll[i])
        assert a < V and t < V
        if a == t:
            # row[t] = 0, the others share exp(L) - 1, each below 0 so that t stays the argmax
            agree_t += 1; row[t] = 0.0; S = math.expm1(L)
            if S > 0:
                k = min(V - 1, max(1, math.ceil(S * math.exp(1e-3))))
                fill = np.arange(V); fill = fill[fill != t][:k]; row[fill] = math.log(S / k)
        else:
            # row[a] = 0 and row[t] = x <= 0: a stays the argmax (p_t <= p_a, so L >= log 2 and x <= 0)
            row[a] = 0.0; Z = 1.0
            # log(Z + e^x) - x = L  <=>  x = log(Z) - log(e^L - 1)
            row[t] = min(math.log(Z) - math.log(max(math.expm1(L), 1e-30)), 0.0)
        f.write(row.tobytes())
print('rows', len(rows), 'stride', STRIDE, 'reference argmax == next token on these rows:', agree_t)
np.save(os.path.join(OUT, f'rows_s{STRIDE}.npy'), np.asarray(rows))
