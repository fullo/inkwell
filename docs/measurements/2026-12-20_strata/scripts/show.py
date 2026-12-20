import json, sys
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        if 'error' in r: print(r['label'], r['run'], r['id'], 'ERROR', r['error'][:120]); continue
        print(r['label'], r['run'], r['id'], r['prompt_tokens'], r['completion_tokens'], r['cached'], round(r['prompt_tok_s'] or 0, 1), round(r['gen_tok_s'] or 0, 1), r['finish'], r['seconds'])
