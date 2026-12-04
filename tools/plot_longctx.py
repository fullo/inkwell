"""Draw docs/longctx.png: Inkwell and llama.cpp with a long context, same file (UD-IQ3_XXS), same card.

Usage: python -I tools/plot_longctx.py docs/longctx.png
Numbers from docs/benchmark.md ("Long context"), measured on 2026-12-04. The engines are compared with the memory
(KV) at the same number of bits; the mixed memory exists only in Inkwell and is drawn as its own line.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K8, K4, MIX = "#eba000", "#e8683a", "#2a78d6"
# Inkwell 0.5 (inkwell matrix) and llama.cpp b12858 (llama-server log). llama.cpp 8-bit at 256K is the llama-bench
# run of 2026-12-02: it does not fit on the card.
GEN = [  # label, contexts (K tokens), generation tokens/s, colour, linestyle, marker
    ("llama.cpp, 8-bit memory", [32, 128, 256], [57.3, 41.8, 3.8], K8, "--", "s"),
    ("Inkwell, 8-bit memory (256K: 2 GB of weights in RAM)", [32, 128, 256], [60.4, 45.2, 26.4], K8, "-", "o"),
    ("llama.cpp, 4-bit memory", [32, 128, 256], [57.5, 40.8, 30.7], K4, "--", "s"),
    ("Inkwell, 4-bit memory", [32, 128, 256], [63.0, 52.1, 42.7], K4, "-", "o"),
    ("Inkwell, mixed 8/4-bit memory (Inkwell only)", [32, 128, 256], [56.3, 50.6, 38.8], MIX, "-", "o"),
]
# A 128K-token conversation after a restart: seconds until the answer, server start included.
RESTART = [  # label, seconds, colour, hatch (hatched: only if the slot was saved by hand before the shutdown)
    ("Inkwell\n8-bit\n(automatic)", 9.3, K8, None),
    ("llama.cpp\n8-bit\nslot saved\nby hand", 16.1, K8, "//"),
    ("llama.cpp\n8-bit\nreads again", 139.9, "#9aa5b1", None),
    ("Inkwell\n4-bit\n(automatic)", 8.2, K4, None),
    ("llama.cpp\n4-bit\nslot saved\nby hand", 16.5, K4, "//"),
    ("llama.cpp\n4-bit\nreads again", 139.6, "#9aa5b1", None),
]
GB = 262144 / 1e9
SIZES = [("16-bit", 32768 * GB, "reference", "#1bb07a"), ("8-bit\n(both engines)", 17408 * GB, "ΔNLL +0.0004", K8),
         ("4-bit\n(both engines)", 9216 * GB, "ΔNLL +0.0017", K4),
         ("mixed 8/4-bit\n(Inkwell only)", 9216 * GB + 0.1, "ΔNLL +0.0005", MIX)]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 5.2))
fig.patch.set_facecolor("#fafaf8")
for ax in (a, b, c):
    ax.set_facecolor("#fafaf8")
    ax.grid(axis="y", color="#e4e4e4")
    ax.set_axisbelow(True)

for lab, x, yv, col, ls, mk in GEN:
    a.plot(x, yv, ls, color=col, marker=mk, lw=2.2, ms=7, label=lab)
a.set_xticks([32, 128, 256], ["32K", "128K", "256K"])
a.set_ylim(0, 75)
a.legend(frameon=False, fontsize=8.5, loc="lower left")
a.annotate("llama.cpp 8-bit no longer fits\nin 16 GB: 3.8 tokens/s", (256, 3.8), xytext=(165, 64), fontsize=9,
           arrowprops={"arrowstyle": "->", "color": "#555"})
a.set_title("Writing the answer, with the text in memory\n(tokens/s; dashed: llama.cpp, solid: Inkwell)", loc="left",
            fontsize=11)

xs = range(len(SIZES))
b.bar(xs, [s[1] for s in SIZES], color=[s[3] for s in SIZES], width=0.62)
for i, (lab, v, note, _) in enumerate(SIZES):
    b.text(i, v + 0.15, note, ha="center", fontsize=9.5)
b.set_xticks(list(xs), [s[0] for s in SIZES], fontsize=9.5)
b.set_title("Memory of 256K tokens (GB) and its cost in quality\n(the same formats give the same quality in both engines)",
            loc="left", fontsize=11)

xs = range(len(RESTART))
bars = c.bar(xs, [r[1] for r in RESTART], color=[r[2] for r in RESTART], width=0.62, edgecolor="white")
for bar, r in zip(bars, RESTART):
    if r[3]:
        bar.set_hatch(r[3])
for i, r in enumerate(RESTART):
    c.text(i, r[1] + 3, f"{r[1]:.1f} s", ha="center", fontsize=9.5)
c.set_xticks(list(xs), [r[0] for r in RESTART], fontsize=8)
c.set_title("A 128K-token conversation after a restart\n(seconds to the answer, server start included;\nhatched: only if the slot was saved by hand)",
            loc="left", fontsize=11)

fig.tight_layout()
fig.savefig(sys.argv[1], dpi=144, facecolor=fig.get_facecolor())
