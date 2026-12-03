"""Draw docs/longctx.png: Inkwell and llama.cpp with a long context, same file (UD-IQ3_XXS), same card.

Usage: python -I tools/plot_longctx.py docs/longctx.png
Numbers from docs/benchmark.md ("Long context"). The engines are compared with the memory (KV) at the
same number of bits; the mixed memory exists only in Inkwell and is drawn as its own line.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K8, K4, MIX = "#eba000", "#e8683a", "#2a78d6"
GEN = [  # label, contexts (K tokens), generation tokens/s, colour, linestyle, marker
    ("llama.cpp, 8-bit memory", [32, 128, 256], [56.2, 41.9, 3.8], K8, "--", "s"),
    ("Inkwell, 8-bit memory (256K not measured yet)", [32, 128], [55.0, 36.6], K8, "-", "o"),
    ("llama.cpp, 4-bit memory", [32, 128, 256], [59.4, 43.2, 31.7], K4, "--", "s"),
    ("Inkwell, 4-bit memory", [32, 128, 256], [56.1, 38.6, 27.1], K4, "-", "o"),
    ("Inkwell, mixed 8/4-bit memory (Inkwell only)", [32, 128, 256], [55.6, 36.7, 26.7], MIX, "-", "o"),
]
CTX = 131072
READ128 = [  # label, seconds, colour, hatch (hatched = not yet measured bit for bit)
    ("Inkwell\n8-bit\nreads", CTX / 625, K8, None),
    ("llama.cpp\n8-bit\nreads", CTX / 1040, K8, None),
    ("Inkwell\n4-bit\nreads", CTX / 639, K4, None),
    ("llama.cpp\n4-bit\nreads", CTX / 1127, K4, None),
    ("Inkwell\nfrom disk\n(mixed)", 3.4, MIX, "//"),
    ("llama.cpp\nslot restore\n(manual)", 4.5, "#9aa5b1", "//"),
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
a.set_ylim(0, 70)
a.legend(frameon=False, fontsize=8.5, loc="upper right")
a.annotate("llama.cpp 8-bit no longer fits\nin 16 GB: 3.8 tokens/s", (256, 3.8), xytext=(120, 12), fontsize=9,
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

xs = range(len(READ128))
bars = b2 = c.bar(xs, [r[1] for r in READ128], color=[r[2] for r in READ128], width=0.62,
                  hatch=None, edgecolor="white")
for bar, r in zip(bars, READ128):
    if r[3]:
        bar.set_hatch(r[3])
for i, r in enumerate(READ128):
    c.text(i, r[1] + 3, f"{r[1]:.1f} s", ha="center", fontsize=9.5)
c.set_xticks(list(xs), [r[0] for r in READ128], fontsize=8.5)
c.set_title("A 128K-token book after a restart\n(reads computed from measured speeds;\nhatched: not yet measured bit for bit)",
            loc="left", fontsize=11)

fig.tight_layout()
fig.savefig(sys.argv[1], dpi=144, facecolor=fig.get_facecolor())
