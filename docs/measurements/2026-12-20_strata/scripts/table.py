import json, statistics as st, collections
R=collections.defaultdict(list)
for l in open('raw/clean.jsonl'):
    r=json.loads(l); R[r['label']].append(r)
print('label | short reqs prompt med (min-max) | gen med | code-32k prompt | gen | errors | cached')
for k,v in R.items():
    ok=[r for r in v if 'error' not in r]
    sh=[r for r in ok if r['id']!='code-32k']; c=[r for r in ok if r['id']=='code-32k']
    f=lambda xs: f"{st.median(xs):.0f} ({min(xs):.0f}-{max(xs):.0f})" if xs else '-'
    g=lambda xs: f"{st.median(xs):.1f}" if xs else '-'
    print(k,'|',f([r['prompt_tok_s'] for r in sh]),'|',g([r['gen_tok_s'] for r in sh]),'|',f([r['prompt_tok_s'] for r in c]),'|',g([r['gen_tok_s'] for r in c]),'|',len(v)-len(ok),'|',sum(1 for r in ok if r['cached']))
