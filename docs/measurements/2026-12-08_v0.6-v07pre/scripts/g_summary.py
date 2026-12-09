# Measure G: collects every run (ppl and matrix) from the .cmd/.out/.err files, prints per-run rows and
# median (min-max) per group. No GPU.
import glob, json, os, re, statistics as st, sys

G = sys.argv[1]
rows = []
for cmd in sorted(glob.glob(G + "/**/*.cmd", recursive=True)):
    b = cmd[:-4]
    rel = os.path.relpath(b, G).replace("\\", "/")
    group = re.sub(r"_run\d+$", "", rel)
    out = open(b + ".out", encoding="utf-8", errors="replace").read() if os.path.exists(b + ".out") else ""
    err = open(b + ".err", encoding="utf-8", errors="replace").read() if os.path.exists(b + ".err") else ""
    c = open(cmd, encoding="utf-8").read()
    ram = re.search(r"weights in RAM \(PCIe\): ([^\n]*)", err)
    pt = re.search(r"prefill chunk: (\d+)", err)
    r = {"run": rel, "group": group, "exit": re.search(r"exit=(\d+)", c).group(1), "vram_before": re.search(r"vram_before_mib=(\d+)", c).group(1),
         "ram": ram.group(1) if ram else "none", "pt": pt.group(1) if pt else "?"}
    m = re.search(r"top-1 agreement ([0-9.]+)\s+mean dNLL ([-+0-9.]+)", out + err)
    if m:
        r.update(kind="ppl", top1=float(m.group(1)), dnll=float(m.group(2)))
    j = [l for l in out.splitlines() if l.startswith("{")]
    if j:
        o = json.loads(j[0])
        r.update(kind="matrix", prompt=o["prefill_tok_s"], gen=o["decode_tok_s"], vram=o["vram_gib"], host=o["host_weights_gib"])
    if "kind" not in r:
        r.update(kind="failed", error=(err.strip().splitlines() or ["?"])[-1])
    rows.append(r)

json.dump(rows, open(G + "/all_runs.json", "w"), indent=1)


def med(v, f):
    return f"{f.format(st.median(v))} ({f.format(min(v))}-{f.format(max(v))})"


print("## Every run\n")
print("| run | exit | VRAM others before (MiB) | weights in RAM line | chunk | top-1 | ΔNLL | prompt tok/s | gen tok/s | VRAM GiB |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["kind"] == "ppl":
        print(f"| {r['run']} | {r['exit']} | {r['vram_before']} | {r['ram']} | {r['pt']} | {r['top1']:.4f} | {r['dnll']:+.5f} | | | |")
    elif r["kind"] == "matrix":
        print(f"| {r['run']} | {r['exit']} | {r['vram_before']} | {r['ram']} | {r['pt']} | | | {r['prompt']:.1f} | {r['gen']:.2f} | {r['vram']:.2f} |")
    else:
        print(f"| {r['run']} | {r['exit']} | {r['vram_before']} | | | FAILED: {r['error']} | | | | |")
print("\n## Median (min-max) per group\n")
print("| group | runs | top-1 | ΔNLL | prompt tok/s | gen tok/s | weights in RAM line |")
print("|---|---|---|---|---|---|---|")
groups = {}
for r in rows:
    groups.setdefault(r["group"], []).append(r)
for g, rs in groups.items():
    ok = [r for r in rs if r["kind"] != "failed"]
    if not ok:
        print(f"| {g} | 0 | failed | | | | |"); continue
    if ok[0]["kind"] == "ppl":
        print(f"| {g} | {len(ok)} | {med([100*r['top1'] for r in ok], '{:.2f}%')} | {med([r['dnll'] for r in ok], '{:+.5f}')} | | | {ok[0]['ram']} |")
    else:
        print(f"| {g} | {len(ok)} | | | {med([r['prompt'] for r in ok], '{:.1f}')} | {med([r['gen'] for r in ok], '{:.2f}')} | {ok[0]['ram']} (chunk {ok[0]['pt']}) |")
