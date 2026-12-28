# cmp_lout.py <evalcb.txt> <oracle dbg> <n_prompt>: per layer, the residual streams of the first and the last prompt
# token, llama.cpp (rows of l_out) against the oracle (l_out-i_sN lines), as the largest absolute difference
import sys, re
sys.stdout.reconfigure(encoding="utf-8")
cb = open(sys.argv[1], encoding='utf-8', errors='replace').read().split('\n')
dbg = open(sys.argv[2], encoding='utf-8', errors='replace').read().split('\n')
n = int(sys.argv[3])
def llama(name):
    for i, l in enumerate(cb):
        m = re.match(r'common_debug_cb_eval:\s+(.*?) = \(', l)
        if m and m.group(1) == name:
            rows = []
            j = i + 1
            while not cb[j].startswith('common_debug_cb_eval') and len(rows) < 6:
                v = re.findall(r'-?\d+\.\d+', cb[j])
                if len(v) == 3: rows.append([float(x) for x in v])
                j += 1
            return rows
ours = {}
for l in dbg:
    m = re.match(r'\s*(l_out-\d+_s\d) \[(\S+) (\S+) (\S+) \.\.\. (\S+) (\S+) (\S+)\]', l)
    if m: ours.setdefault(m.group(1), []).append([float(x) for x in m.groups()[1:]])
for il in range(40):
    r = llama(f'l_out-{il}')
    if not r: continue
    d0 = max(abs(r[e][s] - ours[f'l_out-{il}_s{s}'][0][e]) for e in range(3) for s in range(3))
    dl = max(abs(r[3 + e][s] - ours[f'l_out-{il}_s{s}'][n - 1][3 + e]) for e in range(3) for s in range(3))
    mag = max(abs(x) for row in r[3:] for x in row)
    print(f'l_out-{il:2d}  first token {d0:.4f}   last token {dl:.4f}   (|values| up to {mag:.2f})')
