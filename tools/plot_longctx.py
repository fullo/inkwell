"""Draw docs/longctx.png: Inkwell and llama.cpp with a long context, same file (UD-IQ3_XXS), same card.

Usage: python -I tools/plot_longctx.py docs/longctx.png
Inkwell 0.8 and llama.cpp official b13171 and Unsloth b13146, 2026-12-12, docs/measurements/2026-12-12_v0.7.4-release
(fast file at the same bits, resume). The Inkwell speeds were measured with the code of 0.7.4, whose CUDA kernels 0.8 runs
unchanged (0.8 measured again within 1%: docs/measurements/2026-12-13_v0.8-cuda). The resume bars are of 0.7.4: since 0.8
the disk cache files carry checksums, and the resume of 0.8 has no clean measurement yet; KV sizes and cost: v0.7.0, docs/measurements/2026-12-09_v0.7-release/suite (2-kvcost). The engines are
compared with the memory (KV) at the same number of bits; the mixed memory exists only in Inkwell and is drawn as its own line.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K8, K4, MIX = "#eba000", "#e8683a", "#2a78d6"
# Inkwell 0.8 (code of 0.7.4) and llama.cpp (llama-server timings). At 256K with 8-bit memory llama.cpp keeps some experts on the CPU.
GEN = [  # label, contexts (K tokens), generation tokens/s, colour, linestyle, marker
    ("llama.cpp official b13171, 8-bit memory (256K: -ncmoe 8)", [32, 128, 256], [60.2, 43.4, 19.6], K8, ":", "^"),
    ("llama.cpp Unsloth b13146, 8-bit memory (256K: -ncmoe 2)", [32, 128, 256], [62.2, 45.6, 29.4], K8, "--", "s"),
    ("Inkwell 0.8, 8-bit memory (256K: 1.93 GiB of experts in RAM)", [32, 128, 256], [68.0, 52.5, 37.8], K8, "-", "o"),
    ("llama.cpp official b13171, 4-bit memory", [32, 128, 256], [59.6, 43.2, 31.0], K4, ":", "^"),
    ("llama.cpp Unsloth b13146, 4-bit memory", [32, 128, 256], [62.6, 44.9, 32.2], K4, "--", "s"),
    ("Inkwell 0.8, 4-bit memory", [32, 128, 256], [71.1, 60.0, 50.5], K4, "-", "o"),
    ("Inkwell 0.8, mixed 8/4-bit memory (Inkwell only)", [32, 128, 256], [70.3, 58.7, 48.8], MIX, "-", "o"),
]
# A 128K-token conversation after a restart: seconds until the answer, server start included (llama.cpp: official build).
RESTART = [  # label, seconds, colour, hatch (hatched: only if the slot was saved by hand before the shutdown)
    ("Inkwell 0.7.4\n8-bit\n(automatic)", 10.1, K8, None),
    ("llama.cpp\n8-bit\nslot saved\nby hand", 13.4, K8, "//"),
    ("llama.cpp\n8-bit\nreads again", 221.8, "#9aa5b1", None),
    ("Inkwell 0.7.4\n4-bit\n(automatic)", 10.1, K4, None),
    ("llama.cpp\n4-bit\nslot saved\nby hand", 12.9, K4, "//"),
    ("llama.cpp\n4-bit\nreads again", 220.6, "#9aa5b1", None),
]
GB = 262144 / 1e9
SIZES = [("16-bit", 32768 * GB, "reference", "#1bb07a"), ("8-bit\n(both engines)", 17408 * GB, "no measurable cost", K8),
         ("4-bit\n(both engines)", 9216 * GB, "ΔNLL +0.0009", K4),
         ("mixed 8/4-bit\n(Inkwell only)", 9216 * GB + 0.1, "no measurable cost", MIX)]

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
a.set_title("Writing the answer, with the text in memory\n(tokens/s; dashed and dotted: llama.cpp, solid: Inkwell)", loc="left",
            fontsize=11)

xs = range(len(SIZES))
b.bar(xs, [s[1] for s in SIZES], color=[s[3] for s in SIZES], width=0.62)
for i, (lab, v, note, _) in enumerate(SIZES):
    b.text(i, v + 0.15, note, ha="center", fontsize=9.5)
b.set_xticks(list(xs), [s[0] for s in SIZES], fontsize=9.5)
b.set_title("Memory of 256K tokens (GB) and its cost in quality\n(cost measured in Inkwell at 49K tokens, against 16-bit memory)",
            loc="left", fontsize=11)

xs = range(len(RESTART))
bars = c.bar(xs, [r[1] for r in RESTART], color=[r[2] for r in RESTART], width=0.62, edgecolor="white")
for bar, r in zip(bars, RESTART):
    if r[3]:
        bar.set_hatch(r[3])
for i, r in enumerate(RESTART):
    c.text(i, r[1] + 4, f"{r[1]:.1f} s", ha="center", fontsize=9.5)
c.set_xticks(list(xs), [r[0] for r in RESTART], fontsize=8)
c.set_title("A 128K-token conversation after a restart (Inkwell 0.7.4)\n(seconds to the answer, server start included;\nllama.cpp official build; hatched: only if the slot was saved by hand)",
            loc="left", fontsize=11)

fig.tight_layout()
fig.savefig(sys.argv[1], dpi=144, facecolor=fig.get_facecolor(), bbox_inches="tight")
