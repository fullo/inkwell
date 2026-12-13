# Step 2: the three fixed ~500-token prompts of the llama.cpp comparison, cut at a line end from public texts:
#   code.txt  ggml/src/ggml-alloc.c of llama.cpp (MIT), corpus commit 171527522610996f5f0acf12334e185156ca8f44
#   en.txt    docs/speculative.md of the same llama.cpp commit (English documentation prose)
#   it.txt    I promessi sposi (Manzoni, 1840, public domain), opening of chapter one, from the public-c request of 0.7
# usage: python make_prompts.py INKWELL_EXE MODEL OUTDIR
import json, subprocess, sys
ink, model, out = sys.argv[1:4]
C = 'F:/Claude-Data/F--GitHub-Inference/bench-corpus/llama.cpp/'
src = {
    'code': open(C + 'ggml/src/ggml-alloc.c', encoding='utf-8').read(),
    'en': open(C + 'docs/speculative.md', encoding='utf-8').read(),
    'it': json.load(open('F:/claude/v07pre/P/requests/public-c.json', encoding='utf-8'))['messages'][0]['content'].split('CAPITOLO PRIMO.', 1)[1].lstrip('\n'),
}
def ntok(t):
    r = subprocess.run([ink, 'tokenize', '--model', model, t], capture_output=True, text=True, encoding='utf-8')
    return len(r.stdout.strip().split(','))
for k, t in src.items():
    lines = t.replace('\r\n', '\n').split('\n')
    acc = ''
    for ln in lines:
        nxt = acc + ln + '\n'
        if len(nxt) > 400 and ntok(nxt) > 500:
            break
        acc = nxt
    open(f'{out}/{k}.txt', 'w', encoding='utf-8', newline='\n').write(acc)
    print(k, len(acc), 'chars', ntok(acc), 'tokens')
