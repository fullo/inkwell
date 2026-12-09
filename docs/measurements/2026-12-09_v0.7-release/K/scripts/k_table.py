# Measure K: tables from k.jsonl (speed, 2 runs) and share.jsonl (telemetry pass).
import json
from statistics import mean
K = [json.loads(l) for l in open("k.jsonl")]; S = {r["id"]: r for r in map(json.loads, open("share.jsonl"))}
ids = list(dict.fromkeys(r["id"] for r in K)); NEW = ids[:6]; OLD = ids[6:]
def g(i, l, k): return [r[k] for r in K if r["id"] == i and r["label"] == l]
L, I = "llama-ncmoe2", "inkwell-0.7"; M = {}
for i in ids:
    M[i] = [mean(g(i, l, k)) for k in ("prompt_tok_s", "gen_tok_s") for l in (L, I)] + [mean(g(i, l, "seconds")) for l in (L, I)]
    f = lambda l, k, d: " / ".join(f"{x:.{d}f}" for x in g(i, l, k))
    print(f"| {i} | {g(i,L,'prompt_tokens')[0]}/{g(i,I,'prompt_tokens')[0]} | {f(L,'prompt_tok_s',0)} | {f(I,'prompt_tok_s',0)} | {100*(M[i][1]/M[i][0]-1):+.0f}% | {f(L,'gen_tok_s',1)} | {f(I,'gen_tok_s',1)} | {100*(M[i][3]/M[i][2]-1):+.0f}% | {S[i]['cold_share_pct']:.2f}% | tok {g(i,L,'completion_tokens')} {g(i,I,'completion_tokens')} {set(g(i,L,'finish')+g(i,I,'finish'))} s {f(L,'seconds',1)} ; {f(I,'seconds',1)} cached {set(g(i,L,'cached')+g(i,I,'cached'))}")
for n, s in (("new", NEW), ("in profile", OLD)):
    a = [mean(M[i][j] for i in s) for j in range(6)]
    print(f"| mean {n} | {a[0]:.0f} {a[1]:.0f} {100*(a[1]/a[0]-1):+.1f}% | {a[2]:.1f} {a[3]:.1f} {100*(a[3]/a[2]-1):+.1f}% | cold {mean(S[i]['cold_share_pct'] for i in s):.2f}% | s {a[4]:.1f} {a[5]:.1f}")
print("host experts", {r["n_host_experts"] for r in S.values()}, "picks", {i: S[i]["picks"] for i in ids})
