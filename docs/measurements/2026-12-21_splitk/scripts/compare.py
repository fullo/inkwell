"""Compare the greedy answers of resume.py: every case against the cold one (a1), per version and mode.

  python compare.py RAW_DIR      (reads RAW_DIR/{resume,port,bad}/*/resume.jsonl, prints Markdown tables)

"same" = reasoning and answer text identical; otherwise the character where the two texts part.
"""
import glob, json, os, sys

raw = sys.argv[1]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


REF = {"resume": {"a1r": "a1", "b": "a1", "a2": "a1", "c": "a1", "d": "dref"},
       "port": {"p1024r": "p512", "p1024": "p512"},
       "bad": {"bad1": "w", "bad2": "w"}}
for plan, refs in REF.items():
    rows = []
    for f in sorted(glob.glob(os.path.join(raw, plan, "*", "resume.jsonl"))):
        L = {}
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            L[r["case"]] = r
        for case, ref in refs.items():
            if case not in L or ref not in L:
                continue
            d = first_diff(L[case]["text"], L[ref]["text"])
            u = L[case]["usage"] or {}
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            rows.append((L[case]["ver"], L[case]["mode"], case, ref, u.get("prompt_tokens"), cached,
                         "same" if d is None else "differs at char %d of %d" % (d, len(L[ref]["text"])), L[case]["seconds"]))
    if rows:
        print("\n### %s\n" % plan)
        print("| version | mode | case | against | prompt tokens | cached tokens | text | request s |")
        print("|---|---|---|---|---|---|---|---|")
        for r in rows:
            print("| " + " | ".join(str(x) for x in r) + " |")
