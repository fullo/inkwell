# Tail share of expert choices from inkwell telemetry (e_telemetry_final.json): no GPU, read-only.
import json, statistics as st, sys
T = json.load(open(sys.argv[1])); V = T["model"]["visits"]; ne = T["model"]["n_expert"]
eb, hb = T["model"]["expert_bytes"], T["model"]["host_expert_bytes"]
nl = len(eb)
out = []
def P(s=""): out.append(s)
P("# Tail share of expert choices (Inkwell v0.6.0, precise mode, NVFP4, from E/e_telemetry_final.json)"); P()
P("Source: one request (kvdisk.rs + comment instruction, 3,629 prompt tokens, 800 generated, temperature 0). "
  "Visits of the same layer (layers 6-17, 3 passes) are summed: 24 layers x 128 experts. "
  "Script: scripts/tail_share.py.")
P()
res = {}
for key, name in (("total_decode", "Generation (decode, 800 tokens)"), ("total_prefill", "Prompt reading (prefill, 3,629 tokens)")):
    H = [[0] * ne for _ in range(nl)]
    for i, v in enumerate(V):
        for e, c in enumerate(T["routing"][key][i]): H[v["layer"]][e] += c
    rows = []
    for l in range(nl):
        h = sorted(H[l]); s = sum(h)
        rows.append((l, s, 100 * sum(h[:14]) / s, 100 * sum(h[:19]) / s, 100 * sum(h[:32]) / s, sum(1 for x in h if x == 0)))
    allc = sorted(c for l in range(nl) for c in H[l]); tot = sum(allc)
    g11, g15 = 100 * sum(allc[:338]) / tot, 100 * sum(allc[:461]) / tot
    ram = [l for l in range(nl) if hb[l]]
    ram_share = 100 * sum(sum(H[l]) for l in ram) / tot
    res[key] = (rows, g11, g15, ram_share, tot)
    P(f"## {name}"); P()
    P(f"Total choices: {tot:,} (check: tokens x 48 visits x 8)."); P()
    P("### 1. Per layer: share of the layer's choices on its least used experts"); P()
    P("| | 14 least used (11%) | 19 least used (15%) | 32 least used (25%) | experts with 0 choices |"); P("|---|---|---|---|---|")
    for j, lab in ((2, "14"), (3, "19"), (4, "32")): pass
    def stat(j, f="{:.2f}%"): xs = [r[j] for r in rows]; return f"{f.format(st.median(xs))} ({f.format(min(xs))} - {f.format(max(xs))})"
    P(f"| median (min - max) over 24 layers | {stat(2)} | {stat(3)} | {stat(4)} | {stat(5, '{:g}')} |"); P()
    P("| layer | visits | choices | 14 least | 19 least | 32 least | zero |"); P("|---|---|---|---|---|---|---|")
    for (l, s, a, b, c, z) in rows:
        nv = sum(1 for v in V if v["layer"] == l)
        P(f"| {l} | {nv} | {s:,} | {a:.2f}% | {b:.2f}% | {c:.2f}% | {z} |")
    P(); P("### 2. Global (all 24 x 128 = 3,072 experts, equal weight)"); P()
    P(f"- 11% least used (338 experts): **{g11:.2f}%** of all choices")
    P(f"- 15% least used (461 experts): **{g15:.2f}%** of all choices"); P()
    P("### 3. Today: share of choices on the layers with experts in RAM"); P()
    P(f"- Layers with host_expert_bytes != 0: {ram}. Their whole-layer share: **{ram_share:.2f}%** of all choices.")
    for l in ram: P(f"  - layer {l}: {sum(H[l]):,} choices = {100*sum(H[l])/tot:.2f}%; in RAM {hb[l]:,} of {eb[l]:,} bytes per expert ({100*hb[l]/eb[l]:.0f}% of each expert's weights)")
    P()
P("## Note on the RAM state")
P("- The server log of this run said `weights in RAM (PCIe): 5 expert tensors, 1.78 GiB`: 5 tensors over 5 layers, so each of these layers has "
  "only one of its expert tensors in RAM (the percentage per expert above), not the whole layer. Section 3 reports the share of the whole layer, as asked: "
  "every choice on those layers reads that part of the expert over PCIe.")
P("- This is the server's state (KV mix, 64K context, 1.78 GiB in RAM), not that of measurement A (KV q8, 32K, 4 tensors, 1.42 GiB).")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out))
