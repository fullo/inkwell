"""Prints the tables of results.md from raw/ (turns/*/turns.jsonl, speed/*.json). Standard library only."""
import glob, json, os, re, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw")
print("## turns")
texts = {}
for f in sorted(glob.glob(os.path.join(D, "turns", "*", "turns.jsonl"))):
    run = os.path.basename(os.path.dirname(f))
    rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    dec = [r["timings"]["predicted_per_second"] for r in rows]
    sec = [r["seconds"] for r in rows]
    mb = []
    for r in rows:
        m = sum(int(x) for l in r["log"] if "lent" in l for x in re.findall(r"(\d+) MB copied", l))
        n = [l for l in r["log"] if "experts brought from RAM" in l]
        mb.append("%d MB/%s" % (m, re.search(r"(\d+) experts brought", n[0]).group(1) if n else "?"))
    texts[run] = [r["text"] for r in rows]
    print(run, "| decode", " | ".join("%.2f" % x for x in dec), "| mean2-6 %.2f" % (sum(dec[1:]) / max(1, len(dec[1:]))))
    print(run, "| seconds", " | ".join("%.2f" % x for x in sec), "| sum %.2f" % sum(sec))
    print(run, "| loan MB / LRU experts", " | ".join(mb))
for a, b in [("A_nosplitk", "B_nosplitk"), ("A_nosplitk", "B_loanfill_nosplitk"), ("B_nosplitk", "B_loanfill_nosplitk"), ("A", "B"), ("A", "B_loanfill")]:
    if a in texts and b in texts:
        same = texts[a] == texts[b]
        first = None
        if not same:
            ta, tb = "".join(texts[a]), "".join(texts[b])
            first = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        print("answers %s vs %s: %s" % (a, b, "identical" if same else "differ at char %s" % first))
print("## speed")
for f in sorted(glob.glob(os.path.join(D, "speed", "*.json"))):
    for l in open(f, encoding="utf-8"):
        j = json.loads(l)
        ec = j.get("expert_cache") or [0, 0, 0]
        print("%s | %.1f | %.2f | %d | %.0f | %.2f" % (j["label"], j["prefill_tok_s"], j["decode_tok_s"], ec[0], ec[2] / 1e6, j["vram_gib"]))
