# sim.py <trace> <slots> [warm_trace]: hit rates of expert cache policies on a pick trace of mistral5-gpu
# (INKWELL_N5_TRACE: "pos moe e0 .. e9" per MoE call). Policies: static (lowest ids per layer), lru (global),
# lfu (global, counts since start), lru-k2 (evict the slot whose second-last use is oldest).
import sys

def load(p):
    out = []
    for line in open(p):
        f = line.split()
        if len(f) < 3:
            continue
        out.append((int(f[0]), int(f[1]), [int(x) for x in f[2:]]))
    return out

def run(trace, slots, policy, n_moe=28, ne=512):
    # initial fill as the engine: round robin over layers, lowest ids
    order = [m * ne + e for e in range(ne) for m in range(n_moe)][:slots]
    loc = {g: i for i, g in enumerate(order)}
    owner = list(order)
    age = [slots - i for i in range(slots)]
    age2 = [0] * slots
    cnt = {}
    tick = slots + 1
    hits = miss = 0
    for pos, moe, ids in trace:
        tick += 1
        gs = [moe * ne + e for e in ids]
        for g in gs:
            cnt[g] = cnt.get(g, 0) + 1
        missing = []
        for g in gs:
            if g in loc:
                hits += 1
                s = loc[g]
                age2[s] = age[s]
                age[s] = tick
            else:
                missing.append(g)
        for g in missing:
            miss += 1
            if policy == "static":
                continue
            if policy == "lru":
                s = min(range(slots), key=lambda i: age[i])
            elif policy == "lru2":
                s = min(range(slots), key=lambda i: (age2[i], age[i]) if age[i] != tick else (1 << 60, 0))
            elif policy == "lfu":
                s = min(range(slots), key=lambda i: (cnt.get(owner[i], 0) if age[i] != tick else 1 << 60, age[i]))
            del loc[owner[s]]
            owner[s] = g
            loc[g] = s
            age2[s] = 0
            age[s] = tick
    return hits / max(1, hits + miss)

tr = load(sys.argv[1])
slots = int(sys.argv[2])
for pol in ["static", "lru", "lru2", "lfu"]:
    print(f"{pol:7s} slots {slots}: hit rate {100 * run(tr, slots, pol):.1f}%  ({len(tr)} calls)")
