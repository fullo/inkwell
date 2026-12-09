# Measure H: turn measure F's per-request files (F/req/*.json, routing counts after - before, 48 visits x 128)
# into telemetry-shaped snapshots that tools/expert_profile.py reads (model.visits + routing.request_decode).
# The visit -> physical layer map comes from measure E's telemetry (same model, same server build).
import json, glob, os, sys
F, E, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
model = json.load(open(E, encoding="utf-8"))["model"]
m = {"name": model.get("name", ""), "n_expert": model["n_expert"], "visits": model["visits"]}
n = 0
for p in sorted(glob.glob(os.path.join(F, "req", "*.json"))):
    r = json.load(open(p, encoding="utf-8"))
    dec = r["total_decode"]
    assert len(dec) == len(m["visits"]) and all(len(x) == m["n_expert"] for x in dec), p
    snap = {"model": m, "routing": {"request_decode": dec}, "source": {"file": p, "category": r["category"], "id": r["id"],
            "completion_tokens": r["usage"]["completion_tokens"], "picks": sum(map(sum, dec))}}
    json.dump(snap, open(os.path.join(OUT, r["id"] + ".json"), "w", encoding="utf-8"))
    print(r["id"], r["category"], r["usage"]["completion_tokens"], sum(map(sum, dec)))
    n += 1
print("snapshots:", n, "visits:", len(m["visits"]), "physical layers:", max(v["layer"] for v in m["visits"]) + 1)
