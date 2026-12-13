# Step 2, llama.cpp side: for each prompt, /tokenize (without and with special tokens), then one greedy /completion of
# 128 tokens from Inkwell's token ids, with the top-10 log-probabilities of every generated position (n_probs).
# usage: python llama_side.py URL PROMPTDIR INKWELL_EXE MODEL OUT.json
import json, subprocess, sys, urllib.request
url, pdir, ink, model, out = sys.argv[1:6]
def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {'content-type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=900))
res = {}
for k in ('code', 'it', 'en'):
    text = open(f'{pdir}/{k}.txt', encoding='utf-8').read()
    ink_ids = [int(x) for x in subprocess.run([ink, 'tokenize', '--model', model, text], capture_output=True, text=True,
                                             encoding='utf-8', check=True).stdout.strip().split(',')]
    t0 = post('/tokenize', {'content': text, 'add_special': False})['tokens']
    t1 = post('/tokenize', {'content': text, 'add_special': True})['tokens']
    c = post('/completion', {'prompt': ink_ids, 'n_predict': 128, 'temperature': 0, 'top_k': 1, 'seed': 1,
                             'ignore_eos': True, 'cache_prompt': False, 'n_probs': 10, 'return_tokens': True})
    res[k] = {'inkwell_ids': ink_ids, 'llama_tokenize': t0, 'llama_tokenize_add_special': t1,
              'gen_tokens': c.get('tokens'), 'probs': c.get('completion_probabilities'),
              'tokens_evaluated': c.get('tokens_evaluated'), 'timings': c.get('timings'), 'content': c.get('content')}
    print(k, 'ink', len(ink_ids), 'llama', len(t0), len(t1), 'same', ink_ids == t0, 'gen', len(c.get('tokens') or []), 'evaluated', c.get('tokens_evaluated'))
json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
