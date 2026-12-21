"""Tables of step 4 from raw/sizes/{A,B}/sizes.jsonl: file, save, cold read, resume after a restart (3 restarts).

  python sizes_table.py RAW_DIR
"""
import json, os, re, sys

raw = sys.argv[1]
for kv in ("q8", "q4"):
    print("\n### KV %s\n" % kv)
    print("| version | prompt tokens | file bytes | save s | cold read s | resume s, 3 restarts | whole request after restart s |")
    print("|---|---|---|---|---|---|---|")
    for v in ("A", "B"):
        f = os.path.join(raw, "sizes", v, "sizes.jsonl")
        if not os.path.exists(f):
            continue
        R = [json.loads(l) for l in open(f, encoding="utf-8")]
        saves = next((r["saves"] for r in R if r.get("label") == kv + "-saves"), [])
        save_s = {}
        for l in saves:
            m = re.search(r"KV saved to disk: (\d+) tokens, \d+ checkpoints, ([\d.]+)s", l)
            save_s[int(m[1])] = float(m[2])
        files = next((r["files"] for r in R if r.get("label") == kv + "-saves"), [])
        cold = {r["file"]: r["cold"].get("seconds") for r in R if r.get("label") == kv + "-cold-read"}
        firsts = [r for r in R if r.get("label", "").startswith(kv + "-") and r["label"].endswith("-first")]
        for r in firsts:
            size = r["size"]
            res = [x for x in R if x.get("label", "").startswith("%s-%d-resume" % (kv, size))]
            res.sort(key=lambda x: x["rep"])
            # the file of this prompt: its name ends with -<tokens>.inkv, tokens = the saved prompt length
            pt = r["prompt_tokens"]
            fl = [(n, b) for n, b in files if n.endswith(".inkv") and abs(int(n.split("-")[-1].split(".")[0]) - pt) < 64]
            n, b = fl[0] if fl else ("?", None)
            st = next((s for t, s in save_s.items() if abs(t - pt) < 64), None)
            print("| %s | %s | %s | %s | %s | %s | %s |" % (
                v, f"{pt:,}", f"{b:,}" if b else "?", st, cold.get(n),
                " / ".join(str((x.get("load") or {}).get("seconds")) for x in res),
                " / ".join(str(x["client_s"]) for x in res)))
