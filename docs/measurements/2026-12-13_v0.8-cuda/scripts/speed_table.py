# Step 4: the 0.8 Inkwell numbers next to the 0.7.4 ones, from the raw files of both folders (same names).
# Speeds: prompt tok/s / generation tok/s; medians of the runs that exist (3 or 1, as in 0.7.4).
# usage: python speed_table.py
import glob, json, os, statistics as st
R = 'F:/GitHub/Inference/docs/measurements/'
OLD, NEW = R + '2026-12-12_v0.7.4-release/raw', R + '2026-12-13_v0.8-cuda/raw/speed'
def mat(base, pat):
    v = [json.loads(open(f).readline()) for f in sorted(glob.glob(f'{base}/{pat}'))]
    if not v: return None
    return (st.median(x['prefill_tok_s'] for x in v), st.median(x['decode_tok_s'] for x in v), len(v),
            st.median(x.get('host_weights_gib', 0) for x in v))
def fmt(m):
    return '—' if m is None else f'{m[0]:,.0f} / {m[1]:.1f} (n={m[2]})'
def ratio(a, b):
    return '' if a is None or b is None else f'{100*(b[0]/a[0]-1):+.1f}% / {100*(b[1]/a[1]-1):+.1f}%'
print('| case | 0.7.4 | 0.8 | change prompt / gen |\n|---|---|---|---|')
a, b = mat(OLD, 'A/ink_*.json'), mat(NEW, 'A/ink_*.json')
print(f'| precise NVFP4, q8, 32K code (A) | {fmt(a)} | {fmt(b)} | {ratio(a, b)} |')
for c in (32768, 131072, 262144):
    for kv in ('q8', 'q4', 'mix'):
        a, b = mat(OLD, f'C/ink_{kv}_{c}_*.json'), mat(NEW, f'C/ink_{kv}_{c}_*.json')
        print(f'| fast IQ3, {kv}, {c//1024}K (C) | {fmt(a)} | {fmt(b)} | {ratio(a, b)} |')
def pub(base):
    rounds = {}
    for f in sorted(glob.glob(f'{base}/B/ink_*.jsonl')):
        rows = [json.loads(x) for x in open(f, encoding='utf-8') if x.strip()]
        five = [r for r in rows if r['id'][0] in 'abdef']; c = [r for r in rows if r['id'] == 'public-c']
        rounds[f] = ((st.mean(r['prompt_tok_s'] for r in five), st.mean(r['gen_tok_s'] for r in five)),
                     (c[0]['prompt_tok_s'], c[0]['gen_tok_s']) if c else None)
    if not rounds: return None, None
    v = list(rounds.values())
    m5 = (st.median(x[0][0] for x in v), st.median(x[0][1] for x in v), len(v))
    mc = (st.median(x[1][0] for x in v if x[1]), st.median(x[1][1] for x in v if x[1]), len(v))
    return m5, mc
(a5, ac), (b5, bc) = pub(OLD), pub(NEW)
print(f'| public requests a,b,d,e,f, mean (B) | {fmt(a5)} | {fmt(b5)} | {ratio(a5, b5)} |')
print(f'| public-c, I promessi sposi (B) | {fmt(ac)} | {fmt(bc)} | {ratio(ac, bc)} |')
print()
for base, name in ((OLD, '0.7.4'), (NEW, '0.8')):
    p = f'{base}/resume/resume.jsonl'
    if not os.path.exists(p): print(name, 'resume: none'); continue
    for x in (json.loads(l) for l in open(p) if l.strip()):
        if x['step'] == 'first':
            print(f"{name} resume {x['kv']}: first request {x['r']['seconds']} s")
        else:
            print(f"{name} resume {x['kv']}: start {x['start_s']} s, answer {x['r']['seconds']} s, total {x['start_s'] + x['r']['seconds']:.1f} s,"
                  f" cache {x['cache_bytes']/1e9:.2f} GB, cached {x['r']['cached']} of {x['r']['prompt_tokens']}")
