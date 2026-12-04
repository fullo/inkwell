"""Draw docs/history_speed.png and docs/history_vs_llamacpp.png for docs/history.md and docs/storia.md.

Usage: python -I tools/plot_history.py docs
Every number below was measured on the test machine (RTX 5060 Ti 16 GB, UD-IQ3_XXS, 4-bit KV unless stated):
- "v0.2-v0.3": inkwell matrix on 2026-12-02, before v0.4 (the engine of v0.2 and v0.3 for this file);
- "v0.4": inkwell matrix, v0.4.0 (docs/benchmark.md of v0.4);
- "v0.5": inkwell matrix on 2026-12-04, median of 2 runs;
- llama.cpp b12858: the timings llama-server printed during the needle tests of 2026-12-04 (median of 3 requests;
  at 256K the first request) and, for 8-bit KV at 256K, llama-bench on 2026-12-02 (it does not fit on the card).
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs"
CTX = ["32K", "128K", "256K"]
# version: (prompt tokens/s, generation tokens/s) at 32K, 128K, 256K
INKWELL = {
    "v0.2-v0.3": ([471, 388, 310], [56.2, 38.5, 26.9]),
    "v0.4": ([906, 639, 462], [56.1, 38.6, 27.1]),
    "v0.5": ([1094, 941, 789], [63.0, 52.1, 42.7]),
}
LLAMA_Q4 = ([1389, 1028, 693], [57.5, 40.8, 30.7])
# same bit depth, v0.5 against llama.cpp: (Inkwell, llama.cpp), prompt and generation, at 32K, 128K, 256K
SAME_BITS = {
    "8-bit memory": {"Inkwell": ([1097, 907, 202], [60.4, 45.2, 26.4]), "llama.cpp": ([1386, 1051, 60], [57.3, 41.8, 3.8])},
    "4-bit memory": {"Inkwell": ([1094, 941, 789], [63.0, 52.1, 42.7]), "llama.cpp": ([1389, 1028, 693], [57.5, 40.8, 30.7])},
}
COL = {"v0.2-v0.3": "#b9c2cc", "v0.4": "#7d8ea1", "v0.5": "#2a78d6", "llama.cpp": "#e8683a", "Inkwell": "#2a78d6"}

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.set_facecolor("#fafaf8")
    ax.grid(axis="y", color="#e4e4e4")
    ax.set_axisbelow(True)


# --- 1. speed by version -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#fafaf8")
width = 0.2
for k, (title, idx) in enumerate((("Reading the prompt", 0), ("Writing the answer", 1))):
    ax = axes[k]
    style(ax)
    for i, (ver, vals) in enumerate(INKWELL.items()):
        xs = [x + (i - 1.5) * width for x in range(3)]
        bars = ax.bar(xs, vals[idx], width, color=COL[ver], label=f"Inkwell {ver}")
        for b, v in zip(bars, vals[idx]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
    xs = [x + 1.5 * width for x in range(3)]
    bars = ax.bar(xs, LLAMA_Q4[idx], width, color=COL["llama.cpp"], label="llama.cpp b12858 (llama-server)")
    for b, v in zip(bars, LLAMA_Q4[idx]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3), CTX)
    ax.set_xlabel("tokens already in memory")
    ax.set_ylabel("tokens/s")
    ax.set_title(f"{title}, 4-bit memory (tokens/s, higher is better)", loc="left")
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "history_speed.png"), dpi=144, facecolor=fig.get_facecolor())

# --- 2. v0.5 against llama.cpp at the same bit depth ------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#fafaf8")
for k, (title, idx) in enumerate((("Reading the prompt", 0), ("Writing the answer", 1))):
    ax = axes[k]
    style(ax)
    for bits, mk in (("8-bit memory", "--"), ("4-bit memory", "-")):
        for eng in ("Inkwell", "llama.cpp"):
            ys = SAME_BITS[bits][eng][idx]
            ax.plot(range(3), ys, mk, color=COL[eng], marker="o" if eng == "Inkwell" else "s", lw=2.2, ms=7,
                    label=f"{eng}, {bits}")
    ax.set_xticks(range(3), CTX)
    ax.set_xlabel("tokens already in memory")
    ax.set_ylabel("tokens/s")
    ax.set_ylim(0, None)
    ax.set_title(f"{title}: Inkwell 0.5 and llama.cpp, same bits", loc="left")
axes[0].annotate("8-bit at 256K: Inkwell moves 2 GB\nof experts to RAM, llama.cpp\ndoes not fit on the card",
                 (2, 202), xytext=(0.05, 250), fontsize=9, arrowprops={"arrowstyle": "->", "color": "#555"})
axes[1].legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "history_vs_llamacpp.png"), dpi=144, facecolor=fig.get_facecolor())
