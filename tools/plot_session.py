"""Draw docs/session.png: what the measured speeds and memory costs mean for a working session.

Usage: python -I tools/plot_session.py docs/session.png
Every input is a number measured in docs/benchmark.md on 2026-12-04 (RTX 5060 Ti 16 GB, UD-IQ3_XXS, Inkwell 0.5,
llama.cpp b12858 through llama-server). The two engines are compared with the memory (KV) at the same number of
bits. The session totals are derived from the measurements with the assumptions written below.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- measured at 128K tokens: prompt and generation tokens/s (Inkwell: inkwell matrix; llama.cpp: llama-server log) ---
CTX = 131072
SPEED = {  # (engine, bits): (prompt tokens/s, generation tokens/s)
    ("Inkwell", 8): (907, 45.2), ("llama.cpp", 8): (1051, 41.8),
    ("Inkwell", 4): (941, 52.1), ("llama.cpp", 4): (1028, 40.8),
}
# One resume after a restart, s, server start included (measured, same number of bits).
# llama.cpp "by hand": slot saved before the shutdown (6.4 s at 8 bits, 3.6 s at 4) + start + restore + answer.
RESUME = {
    ("Inkwell", 8): 9.3, ("llama.cpp", 8): 139.9, ("llama.cpp, slot saved by hand", 8): 6.4 + 16.1,
    ("Inkwell", 4): 8.2, ("llama.cpp", 4): 139.6, ("llama.cpp, slot saved by hand", 4): 3.6 + 16.5,
}
# 256K tokens: (label, ΔNLL of the memory format, generation tokens/s, colour, marker)
Q256 = [
    ("llama.cpp 8-bit (spills off the card)", 0.0004, 3.8, "#eba000", "s"),
    ("Inkwell 8-bit (2 GB of weights in RAM)", 0.0004, 26.4, "#eba000", "o"),
    ("llama.cpp 4-bit", 0.0017, 30.7, "#e8683a", "s"),
    ("Inkwell 4-bit", 0.0017, 42.7, "#e8683a", "o"),
    ("Inkwell mixed 8/4-bit (Inkwell only)", 0.0005, 38.8, "#2a78d6", "o"),
]

# --- assumptions for one day of work (stated in the docs) ---
GENERATED = 24_000   # tokens written in the day
RESUMES = 3          # after lunch, after a reboot, the next morning

rows = []
for bits in (8, 4):
    for name in ("Inkwell", "llama.cpp", "llama.cpp, slot\nsaved by hand"):
        engine = name.split(",")[0]
        pre, gen = SPEED[(engine, bits)]
        rows.append((f"{name}, {bits}-bit", (CTX / pre, GENERATED / gen, RESUMES * RESUME[(name.replace(chr(10), " "), bits)])))

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.35, 1]})
fig.patch.set_facecolor("#fafaf8")
for ax in (a, b):
    ax.set_facecolor("#fafaf8")

parts = [("reading the code once", "#9aa5b1"), ("writing answers", "#5b8def"),
         (f"{RESUMES} resumes after a restart", "#e8683a")]
y = [7, 6, 5, 3, 2, 1]
for yi, (name, secs) in zip(y, rows):
    left = 0
    for (lab, col), s in zip(parts, secs):
        a.barh(yi, s / 60, left=left, color=col, height=0.7, label=lab if yi == y[0] else None)
        left += s / 60
    a.text(left + 0.2, yi, f"{left:.1f} min", va="center")
a.set_yticks(y, [r[0] for r in rows])
a.text(-0.5, 7.75, "memory at 8 bits", fontweight="bold", ha="left")
a.text(-0.5, 3.75, "memory at 4 bits", fontweight="bold", ha="left")
a.set_ylim(0.3, 8.4)
a.set_xlabel("minutes spent waiting in one day (computed from measured speeds)")
a.set_xlim(0, 23)
a.grid(axis="x", color="#e4e4e4")
a.set_axisbelow(True)
a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=3, frameon=False, fontsize=9.5)
a.set_title("One day with Claude Code on a codebase that fills 128K tokens", loc="left")

for lab, dnll, gen, col, mk in Q256:
    b.scatter(dnll, gen, s=150, color=col, marker=mk, zorder=3)
    dy = {"Inkwell 4-bit": 8, "llama.cpp 4-bit": -8, "Inkwell 8-bit (2 GB of weights in RAM)": 0,
          "Inkwell mixed 8/4-bit (Inkwell only)": 0}.get(lab, 0)
    b.annotate(f"{lab}: {gen:g} tokens/s", (dnll, gen), xytext=(10, dy), textcoords="offset points",
               fontsize=9.5, va="center", ha="left")
b.set_xlim(0, 0.0034)
b.set_ylim(0, 50)
b.set_xlabel("cost of the memory format in quality (ΔNLL, lower is better)")
b.set_ylabel("writing speed with 256K in memory (tokens/s)")
b.grid(color="#e4e4e4")
b.set_axisbelow(True)
b.text(0.00005, 48, "squares: llama.cpp   circles: Inkwell", fontsize=9.5, color="#555", va="top")
b.set_title("256K tokens: each memory format, both engines", loc="left")

fig.tight_layout()
fig.savefig(sys.argv[1], dpi=144, facecolor=fig.get_facecolor())
for name, secs in rows:
    print(name.replace("\n", " "), [round(s, 1) for s in secs], round(sum(secs) / 60, 2), "min")
