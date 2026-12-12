# per-layer LRU vs global LRU on the recorded traces (same parsing as unsloth-spunti/lru/sim.py)
import json, sys, struct, collections, pathlib
import numpy as np
D = pathlib.Path(r"F:\Claude-Data\F--GitHub-Inference\unsloth-spunti\lru")
PROFILE = r"F:\GitHub\Inference\profiles\inkling-2-mini-experts.json"
which = sys.argv[1]
meta = json.load(open(D / f"trace_{which}.bin.meta.json"))
NE, K = meta["n_expert"], meta["k"]; visits = meta["visits"]; NV = len(visits)
EB = meta["expert_bytes"][0]; NL = len(meta["expert_bytes"]); nslots = max(v[0] for v in visits) + 1
raw = open(D / f"trace_{which}.bin", "rb").read(); reqs, i = [], 0
while i < len(raw):
    tag = raw[i:i+1]; pos = struct.unpack_from("<I", raw, i+1)[0]; i += 5
    if tag == b"P":
        n = nslots*NE; i += 4*n; reqs.append({"dec": []})
    else:
        n = NV*K; ids = np.frombuffer(raw, "<i4", n, i).reshape(NV, K); i += 4*n
        if not reqs: reqs.append({"dec": []})
        reqs[-1]["dec"].append(ids.copy())
lay = [v[1] for v in visits]
prof = np.array(json.load(open(PROFILE))["decode"], float)
vpl = np.bincount(lay, minlength=NL)
def choose_cold(n):
    tot = prof.sum(); ppt = vpl.sum()*K
    c = sorted((prof[l, e]/tot*ppt + 4*vpl[l]/512, l, e) for l in range(NL) for e in range(NE))
    cold = np.zeros((NL, NE), bool)
    for _, l, e in c[:n]: cold[l, e] = True
    return cold
n_cold = int(sys.argv[2]) if len(sys.argv) > 2 else 515
cold = choose_cold(n_cold)
def run(per_layer, only_split=True):
    caches = {}
    if per_layer:
        for l in range(NL):
            c = collections.OrderedDict()
            for e in sorted(range(NE), key=lambda e: prof[l, e]):   # least used oldest
                if not cold[l, e]: c[e] = None
            caches[l] = (c, NE - cold[l].sum())
    else:
        g = collections.OrderedDict()
        for _, l, e in sorted((prof[l, e]/prof.sum()*vpl.sum()*K + 4*vpl[l]/512, l, e) for l in range(NL) for e in range(NE)):
            if not cold[l, e]: g[(l, e)] = None
        cap = NL*NE - n_cold
    picks = miss = 0; T = 0
    for r in reqs:
        for ids in r["dec"]:
            T += 1
            for v in range(NV):
                l = lay[v]
                for e in ids[v]:
                    e = int(e); picks += 1
                    if per_layer:
                        c, cap_l = caches[l]
                        if cold[l].sum() == 0: continue
                        if e in c: c.move_to_end(e)
                        else:
                            miss += 1; c[e] = None
                            if len(c) > cap_l: c.popitem(last=False)
                    else:
                        k = (l, e)
                        if k in g: g.move_to_end(k)
                        else:
                            miss += 1; g[k] = None
                            if len(g) > cap: g.popitem(last=False)
    return 100*miss/picks, miss/T, miss/T*EB/1e6
fixed = sum(int(cold[lay[v], int(e)]) for r in reqs for ids in r["dec"] for v in range(NV) for e in ids[v])
T = sum(len(r["dec"]) for r in reqs)
print(f"{which} n_cold={n_cold}: fixed {100*fixed/(T*NV*K):.2f}% {fixed/T*EB/1e6:.1f} MB/t")
for name, pl in (("global", False), ("per-layer", True)):
    p, n, mb = run(pl); print(f"  {name:10s} {p:.2f}% {n:.2f} exp/t {mb:.1f} MB/t")
