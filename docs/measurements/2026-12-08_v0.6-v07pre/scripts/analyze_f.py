# Measure F analysis (no GPU): "cold" expert sets from routing counts, per task category.
# Input: F/req/*.json (48 visits x 128 per request). Visits of layers 6-17 (3 passes) are summed: 24 x 128 = 3,072 experts.
import json, glob, os, random, sys
import numpy as np

FDIR = sys.argv[1]
OUT = FDIR + "/analysis.md"
tel = json.load(open(os.path.join(FDIR, "..", "E", "e_telemetry_final.json")))
visits = tel["model"]["visits"]
NL, NE = 24, 128
CATS = ["rust", "cuda", "typescript", "corso", "analisi-documento", "dati-finanza", "inglese-tecnico", "strumenti"]
BUDGETS = [(11, 338), (15, 461), (25, 768)]

reqs = [json.load(open(f, encoding="utf-8")) for f in glob.glob(FDIR + "/req/*.json")]
reqs.sort(key=lambda r: (CATS.index(r["category"]), int(r["id"].rsplit("-", 1)[1])))


def fold(h):
    m = np.zeros((NL, NE))
    for i, v in enumerate(visits):
        m[v["layer"]] += np.array(h[i])
    return m.reshape(-1)


def rank_avg(x):
    # average ranks for ties (Spearman)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank_avg(a), rank_avg(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def cold(counts, n):
    # the n least used experts (ties broken by index, deterministic)
    return set(np.argsort(counts, kind="mergesort")[:n].tolist())


lines = []
P = lines.append
ram_layers = [l for l, b in enumerate(tel["model"]["host_expert_bytes"]) if b]
for kind, key in (("generation (decode)", "total_decode"), ("prompt reading (prefill)", "total_prefill")):
    X = {r["id"]: fold(r[key]) for r in reqs}
    cat = {r["id"]: r["category"] for r in reqs}
    ids = [r["id"] for r in reqs]
    share = lambda rid, S: X[rid][list(S)].sum() / X[rid].sum()
    today = {rid: sum(X[rid].reshape(NL, NE)[l].sum() for l in ram_layers) / X[rid].sum() for rid in ids}
    P(f"## {kind}"); P("")
    P(f"Requests: {len(ids)}. Today's RAM layers {ram_layers}: share of the request's choices "
      f"mean {100*np.mean(list(today.values())):.2f}% (min {100*min(today.values()):.2f}%, max {100*max(today.values()):.2f}%).")
    P("")
    # a) cold-set share per reference
    refs = {
        "1 oracle (r itself)": lambda rid: X[rid],
        "2 same task, without r": lambda rid: sum(X[o] for o in ids if cat[o] == cat[rid] and o != rid),
        "3 other tasks only": lambda rid: sum(X[o] for o in ids if cat[o] != cat[rid]),
        "4 all requests but r": lambda rid: sum(X[o] for o in ids if o != rid),
    }
    res = {}
    for pct, n in BUDGETS:
        for rn, rf in refs.items():
            res[(pct, rn)] = {rid: share(rid, cold(rf(rid), n)) for rid in ids}
    P("### a) Share of each request's choices on the cold set (\"share in RAM\")"); P("")
    for pct, n in BUDGETS:
        P(f"**Budget {pct}% ({n} experts)**: per category mean (min - max) over its requests; last row: all requests.")
        P("")
        P("| category | " + " | ".join(refs) + " |"); P("|---|" + "---|" * len(refs))
        for c in CATS + ["ALL"]:
            row = []
            for rn in refs:
                v = [res[(pct, rn)][rid] * 100 for rid in ids if c == "ALL" or cat[rid] == c]
                row.append(f"{np.mean(v):.2f} ({min(v):.2f} - {max(v):.2f})")
            P(f"| {c} | " + " | ".join(row) + " |")
        P("")
    # b) similarity
    C = {c: sum(X[r] for r in ids if cat[r] == c) for c in CATS}
    P("### b) Similarity between tasks"); P("")
    P("Spearman correlation of expert usage (counts summed per category, 3,072 experts):"); P("")
    P("| | " + " | ".join(CATS) + " |"); P("|---|" + "---|" * len(CATS))
    for a in CATS:
        P(f"| {a} | " + " | ".join(f"{spearman(C[a], C[b]):.3f}" for b in CATS) + " |")
    P("")
    P("Jaccard index of the cold sets at budget 11% (338 experts, built from each category's summed counts):"); P("")
    CS = {c: cold(C[c], 338) for c in CATS}
    P("| | " + " | ".join(CATS) + " |"); P("|---|" + "---|" * len(CATS))
    for a in CATS:
        P(f"| {a} | " + " | ".join(f"{len(CS[a] & CS[b]) / len(CS[a] | CS[b]):.3f}" for b in CATS) + " |")
    P("")
    P("Stability within a task: mean Spearman over the 15 pairs of requests of the same category (min - max); "
      "and, for comparison, over pairs of requests of different categories:"); P("")
    P("| category | mean Spearman within | min | max |"); P("|---|---|---|---|")
    allin = []
    for c in CATS:
        rs = [r for r in ids if cat[r] == c]
        v = [spearman(X[a], X[b]) for i, a in enumerate(rs) for b in rs[i + 1:]]
        allin += v
        P(f"| {c} | {np.mean(v):.3f} | {min(v):.3f} | {max(v):.3f} |")
    cross = [spearman(X[a], X[b]) for i, a in enumerate(ids) for b in ids[i + 1:] if cat[a] != cat[b]]
    P(f"| (all within pairs) | {np.mean(allin):.3f} | {min(allin):.3f} | {max(allin):.3f} |")
    P(f"| (pairs across categories) | {np.mean(cross):.3f} | {min(cross):.3f} | {max(cross):.3f} |")
    P("")
    # c) worst case
    r4 = res[(11, "4 all requests but r")]
    worst = max(ids, key=lambda r: r4[r])
    P("### c) Worst case"); P("")
    for pct, n in BUDGETS:
        rr = res[(pct, "4 all requests but r")]
        w = max(ids, key=lambda r: rr[r])
        P(f"- Budget {pct}%, reference 4: highest share in RAM **{100*rr[w]:.2f}%**, request {w} ({cat[w]}).")
    G = cold(sum(X.values()), 338)
    hot_any = set()
    for c in CATS:
        hot_any |= set(np.argsort(-C[c], kind="mergesort")[:768].tolist())
    P(f"- Experts of the general cold set (11%, all 48 requests) that are among the 25% most used (768) of at least one category: "
      f"**{len(G & hot_any)}** of 338.")
    hot_cat = {c: len(G & set(np.argsort(-C[c], kind="mergesort")[:768].tolist())) for c in CATS}
    P("  Per category: " + ", ".join(f"{c} {v}" for c, v in hot_cat.items()) + ".")
    zero = int((sum(X.values()) == 0).sum())
    P(f"- Experts never chosen in all 48 requests: {zero} of 3,072.")
    P("")
    # d) how many requests to build the cold set
    P("### d) How many requests are needed (reference 4, budget 11%)"); P("")
    P("Cold set built from k requests drawn at random (never including the evaluated request), 10 draws per k, seed 7; "
      "share in RAM averaged over all 48 evaluated requests, then mean (min - max) over the 10 draws.")
    P("")
    P("| k requests | share in RAM, mean (min - max over draws) |"); P("|---|---|")
    rng = random.Random(7)
    for k in (1, 2, 4, 8, 16, 32):
        draws = []
        for _ in range(10):
            vals = []
            for rid in ids:
                pool = [o for o in ids if o != rid]
                pick = rng.sample(pool, k)
                vals.append(share(rid, cold(sum(X[o] for o in pick), 338)))
            draws.append(100 * np.mean(vals))
        P(f"| {k} | {np.mean(draws):.2f} ({min(draws):.2f} - {max(draws):.2f}) |")
    P(f"| 47 (= reference 4) | {100*np.mean(list(r4.values())):.2f} |")
    P("")
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
