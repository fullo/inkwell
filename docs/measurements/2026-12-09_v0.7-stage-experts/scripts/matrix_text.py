# Rebuild the text that `inkwell matrix` reads (eval::corpus, same walk order and headers), before its token trim.
import os, sys
d = sys.argv[1]; n_tokens = int(sys.argv[2]); out = sys.argv[3]
files = []; stack = [d]
while stack:
    cur = stack.pop()
    for name in sorted(os.listdir(cur)):  # Rust sorts PathBufs; same for these ASCII names
        p = os.path.join(cur, name)
        if os.path.isdir(p):
            if not name.startswith('.') and name not in ('build', 'node_modules'):
                stack.append(p)
        elif os.path.splitext(name)[1] in ('.cpp', '.h', '.md', '.py', '.c', '.cu'):
            files.append(p)
text = ''; approx = 0; used = []
for p in files:
    try: s = open(p, encoding='utf-8', newline='').read()
    except Exception: continue
    rel = os.path.relpath(p, d).replace(chr(92), '/')
    piece = f"\n\n===== {rel} =====\n{s}"
    approx += len(piece.encode('utf-8')) // 3; text += piece; used.append(rel)
    if approx > n_tokens * 2: break
open(out, 'w', encoding='utf-8', newline='').write(text)
print(len(used), 'files, first:', used[:5], 'last:', used[-1], 'chars', len(text))
