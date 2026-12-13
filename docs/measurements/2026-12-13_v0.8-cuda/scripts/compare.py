# Step 2: numbers of the llama.cpp comparison from llama.json (llama_side.py) and Inkwell's logprobs runs.
#   (a) tokenizer: Inkwell `tokenize` against llama-server /tokenize (add_special false and true)
#   (b) greedy 128 tokens from the same ids: length of the identical prefix
#   (c) teacher-forced on llama.cpp's 128 tokens: Inkwell top-1 = llama.cpp's token; difference of log-probabilities
#       of llama.cpp's chosen token, and of its top-10 tokens (where they are in Inkwell's top-50)
# usage: python compare.py DIR
import json, statistics as st, sys
d = sys.argv[1]
L = json.load(open(f'{d}/llama.json', encoding='utf-8'))
def rows(p):
    return [json.loads(x) for x in open(p, encoding='utf-8') if x.strip()]
def q(v):
    v = sorted(v); n = len(v)
    return f'mean {st.mean(v):.4f}  median {st.median(v):.4f}  p95 {v[min(n - 1, int(0.95 * n))]:.4f}  max {v[-1]:.4f}  (n={n})'
summary = {}
for k in ('code', 'it', 'en'):
    x = L[k]; ids = x['inkwell_ids']; n = len(ids)
    print(f'== {k}: {n} prompt tokens')
    print(f'(a) tokenizer: identical without special tokens {ids == x["llama_tokenize"]} (llama {len(x["llama_tokenize"])}),'
          f' with add_special {ids == x["llama_tokenize_add_special"]} (llama {len(x["llama_tokenize_add_special"])})')
    if ids != x['llama_tokenize']:
        i = next((i for i, (a, b) in enumerate(zip(ids, x['llama_tokenize'])) if a != b), min(len(ids), len(x['llama_tokenize'])))
        print(f'    first difference at {i}: inkwell {ids[i:i+5]} llama {x["llama_tokenize"][i:i+5]}')
    lg = x['gen_tokens']
    gen = rows(f'{d}/ink_{k}_gen.jsonl')
    ig = next(r['generated'] for r in gen if 'generated' in r)
    pre = next((i for i, (a, b) in enumerate(zip(ig, lg)) if a != b), min(len(ig), len(lg)))
    print(f'(b) greedy: llama {len(lg)} tokens, inkwell {len(ig)}; identical prefix {pre}')
    if pre < min(len(ig), len(lg)):
        tl = x['probs'][pre]['top_logprobs']
        r = next(r for r in gen if r.get('pos') == n - 1 + pre)
        print(f'    at the first difference llama.cpp top-2 logprobs {tl[0]["id"]}:{tl[0]["logprob"]:.4f} {tl[1]["id"]}:{tl[1]["logprob"]:.4f};'
              f' inkwell top-2 {r["top"][0][0]}:{r["top"][0][1]:.4f} {r["top"][1][0]}:{r["top"][1][1]:.4f}')
    tf = {r['pos']: r for r in rows(f'{d}/ink_{k}_tf.jsonl') if 'pos' in r}
    probs = x['probs']
    agree = 0; dchosen = []; dtop = []; covered = 0; total = 0; llama_top_is_tok = 0
    for j, pr in enumerate(probs):
        p = n - 1 + j
        r = tf[p]
        assert r['next'] == lg[j], (k, j)
        itop = {a: b for a, b in r['top']}
        i1 = r['top'][0][0]
        tl = pr['top_logprobs']
        llama_top_is_tok += tl[0]['id'] == lg[j]
        agree += i1 == lg[j]
        dchosen.append(abs(r['next_lp'] - pr['logprob']))
        for t in tl:
            total += 1
            if t['id'] in itop:
                covered += 1; dtop.append(abs(itop[t['id']] - t['logprob']))
    m = len(probs)
    print(f'(c) teacher-forced on llama.cpp tokens, {m} positions: inkwell top-1 = llama token {agree}/{m} ({100*agree/m:.1f}%);'
          f' llama top-1 = its own token {llama_top_is_tok}/{m}')
    print(f'    |dlogprob| of llama token: {q(dchosen)}')
    print(f'    |dlogprob| of llama top-10 tokens ({covered}/{total} in inkwell top-50): {q(dtop)}')
    summary[k] = dict(prompt_tokens=n, tok_same=ids == x['llama_tokenize'], greedy_prefix=pre, positions=m, top1_agree=agree,
                      dlp_chosen_mean=st.mean(dchosen), dlp_chosen_max=max(dchosen), dlp_top10_mean=st.mean(dtop), dlp_top10_max=max(dtop))
json.dump(summary, open(f'{d}/compare.json', 'w'), indent=1)
