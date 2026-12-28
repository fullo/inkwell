# cb.py <evalcb.txt> <name> [row]: the printed rows of a tensor from llama-eval-callback
import sys, re
sys.stdout.reconfigure(encoding="utf-8")
lines = open(sys.argv[1], encoding='utf-8', errors='replace').read().split('\n')
name = sys.argv[2]
for i, l in enumerate(lines):
    m = re.match(r'common_debug_cb_eval:\s+(.*?) = \(', l)
    if m and m.group(1) == name:
        print(l[l.index('='):][:160])
        j = i + 1
        while j < len(lines) and not lines[j].startswith('common_debug_cb_eval'):
            if '[' in lines[j] and re.search(r'\d', lines[j]) or 'sum' in lines[j]:
                print(lines[j].strip())
            j += 1
        break
