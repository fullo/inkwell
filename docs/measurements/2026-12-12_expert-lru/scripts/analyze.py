# Summary of the A/B runs: per build and session, generation and prompt speed per turn (median over runs) and overall.
import json, glob, re, statistics as st, pathlib, collections
D = pathlib.Path(r"F:\Claude-Data\F--GitHub-Inference\expert-lru\speed\runs")
rows = collections.defaultdict(list)   # (label, session) -> list of runs (list of turns)
for f in sorted(D.glob("*_[AB]_[0-9].json")):
    j = json.load(open(f, encoding="utf-8"))
    turns = []
    log = (D / (f.stem + ".server.log")).read_text(encoding="utf-8", errors="replace")
    mb = [float(x) for x in re.findall(r"expert cache: .*?, ([0-9.]+) MB/token\)", log)]
    for i, t in enumerate(j["turns"]):
        u, tm = t["usage"], t["timings"]
        new = u["prompt_tokens"] - (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        turns.append({"gen": tm["predicted_per_second"], "n": u["completion_tokens"], "pp": tm["prompt_per_second"], "new": new,
                      "mb": mb[i] if i < len(mb) else None, "pct": None})
    pct = [float(x) for x in re.findall(r"\(([0-9.]+)% of the picks", log)]
    for i, p in enumerate(pct[:len(turns)]): turns[i]["pct"] = p
    rows[(j["label"], j["session"])].append(turns)
def fmt(v): return f"{st.median(v):.1f} ({min(v):.1f}-{max(v):.1f})"
out = {}
for (lab, s), runs in sorted(rows.items()):
    print(f"== {lab} session {s}: {len(runs)} runs")
    for i in range(max(len(r) for r in runs)):
        g = [r[i]["gen"] for r in runs if i < len(r)]
        p = [r[i]["pp"] for r in runs if i < len(r)]
        mbs = [r[i]["mb"] for r in runs if i < len(r) and r[i]["mb"] is not None]
        pc = [r[i]["pct"] for r in runs if i < len(r) and r[i]["pct"] is not None]
        extra = f"  RAM {st.median(pc):.2f}% {st.median(mbs):.1f} MB/t" if mbs else ""
        print(f"  turn {i+1}: gen {fmt(g)}  prompt {fmt(p)}{extra}")
    # overall per run: tokens / time
    G = [sum(t["n"] for t in r) / sum(t["n"] / t["gen"] for t in r) for r in runs]
    P = [sum(t["new"] for t in r) / sum(t["new"] / t["pp"] for t in r) for r in runs]
    print(f"  session: gen {fmt(G)}  prompt {fmt(P)}")
    out[f"{lab}_{s}"] = {"gen": G, "prompt": P, "turn_gen": [[t["gen"] for t in r] for r in runs]}
json.dump(out, open(D.parent / "summary.json", "w"), indent=1)
