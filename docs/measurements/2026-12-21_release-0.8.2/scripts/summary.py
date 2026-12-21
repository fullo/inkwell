"""Summary of the 0.8.2 release control (same script as ../2026-12-21_splitk): check lines, byte equality of repeated runs, matrix speeds, turn texts.

  python summary.py RAW_DIR
"""
import glob, hashlib, json, os, re, sys

raw = sys.argv[1]
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:12]
print("### checks\n\n| file | md5 | summary | verdict |\n|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(raw, "check", "*.txt"))):
    L = open(f, encoding="utf-8", errors="replace").read().splitlines()
    s = next((l for l in L if l.startswith("summary")), "")
    print("| %s | %s | %s | %s |" % (os.path.basename(f)[:-4], md5(f), s.replace("summary: ", ""), (L[-1] if L else "")[:4]))
print("\n### repeated runs (r1 vs r2)\n")
for f in sorted(glob.glob(os.path.join(raw, "check", "*_r1.txt"))):
    g = f.replace("_r1.txt", "_r2.txt")
    if os.path.exists(g):
        print("- %s: %s" % (os.path.basename(f)[:-7], "identical" if open(f, "rb").read() == open(g, "rb").read() else "differ"))
print("\n### speed\n\n| run | prompt tok/s | gen tok/s |\n|---|---|---|")
for f in sorted(glob.glob(os.path.join(raw, "speed", "*.json"))):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        print("| %s | %s | %s |" % (os.path.basename(f)[:-5], round(r["prefill_tok_s"], 1), round(r["decode_tok_s"], 2)))
print("\n### turns\n")
T = {}
for f in sorted(glob.glob(os.path.join(raw, "turns", "*", "turns.jsonl"))):
    T[os.path.basename(os.path.dirname(f))] = [json.loads(l) for l in open(f, encoding="utf-8")]
for k, v in T.items():
    print("- %s: %d turns, prompt tok/s %s, gen tok/s %s" % (k, len(v), [ (t.get("timings") or {}).get("prompt_per_second") for t in v],
                                                     [(t.get("timings") or {}).get("predicted_per_second") for t in v]))
ks = list(T)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        a, b = T[ks[i]], T[ks[j]]
        same = [x["text"] == y["text"] for x, y in zip(a, b)]
        print("- %s vs %s: identical turns %s" % (ks[i], ks[j], same))
