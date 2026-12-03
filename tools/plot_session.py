"""Draw docs/session.png: what the measured speeds and memory costs mean for a working session.

Usage: python -I tools/plot_session.py docs/session.png
Every input is a number measured in docs/benchmark.md (RTX 5060 Ti 16 GB, UD-IQ3_XXS, Inkwell 0.4,
llama.cpp b12858). The session totals are derived from them with the assumptions written below.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- measured (docs/benchmark.md, "Long context") ---
CTX = 131072                       # a coding session that grew to 128K tokens
READ = {"inkwell": 607, "llama_q8": 1040}          # prompt tokens/s at 128K
WRITE = {"inkwell": 36.7, "llama_q8": 41.9}        # generated tokens/s with 128K in memory
RESUME = {"inkwell": 3.4, "llama_q8": 126.2, "llama_slot": 4.5}  # answer after a restart, s
Q256 = [  # (label, memory cost ΔNLL, generation tokens/s at 256K, prompt tokens/s at 256K, colour)
    ("Inkwell, mixed 8/4-bit", 0.0005, 26.7, 460, "#2a78d6"),
    ("llama.cpp, 4-bit", 0.0017, 31.7, 836, "#e8683a"),
    ("llama.cpp, 8-bit\n(does not fit in 16 GB)", 0.0004, 3.8, 60, "#eba000"),
]

# --- assumptions for one day of work (stated in the docs) ---
GENERATED = 24_000   # tokens written in the day (e.g. 30 answers of ~800 tokens, reasoning included)
RESUMES = 3          # after lunch, after a reboot, the next morning


def session(read_tps, write_tps, resume_s):
    return CTX / read_tps, GENERATED / write_tps, RESUMES * resume_s


rows = [
    ("Inkwell", session(READ["inkwell"], WRITE["inkwell"], RESUME["inkwell"])),
    ("llama.cpp", session(READ["llama_q8"], WRITE["llama_q8"], RESUME["llama_q8"])),
    ("llama.cpp, slot saved\nby hand before each stop", session(READ["llama_q8"], WRITE["llama_q8"], RESUME["llama_slot"])),
]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
fig.patch.set_facecolor("#fafaf8")
for ax in (a, b):
    ax.set_facecolor("#fafaf8")

parts = [("reading the code once", "#9aa5b1"), ("writing answers", "#5b8def"),
         (f"{RESUMES} resumes after a restart", "#e8683a")]
y = list(range(len(rows)))[::-1]
for yi, (name, secs) in zip(y, rows):
    left = 0
    for (lab, col), s in zip(parts, secs):
        a.barh(yi, s / 60, left=left, color=col, height=0.55, label=lab if yi == y[0] else None)
        left += s / 60
    a.text(left + 0.2, yi, f"{left:.1f} min", va="center")
a.set_yticks(y, [r[0] for r in rows])
a.set_xlabel("minutes spent waiting in one day")
a.set_xlim(0, 21)
a.grid(axis="x", color="#e4e4e4")
a.set_axisbelow(True)
a.legend(loc="lower right", frameon=False, fontsize=10)
a.set_title("One day with Claude Code on a codebase that fills 128K tokens", loc="left")

for lab, dnll, gen, pre, col in Q256:
    b.scatter(dnll, gen, s=160, color=col, zorder=3)
    b.annotate(f"{lab}\n{gen:g} tokens/s, reads 256K in {256 * 1024 / pre / 60:.0f} min",
               (dnll, gen), xytext=(10, -4), textcoords="offset points", fontsize=9.5, va="center")
b.set_xlim(0, 0.0032)
b.set_ylim(0, 40)
b.set_xlabel("cost of the memory in quality (ΔNLL, lower is better)")
b.set_ylabel("writing speed with 256K in memory (tokens/s)")
b.grid(color="#e4e4e4")
b.set_axisbelow(True)
b.text(0.00005, 37.5, "best corner: 8-bit quality, usable speed", fontsize=9.5, color="#555")
b.set_title("256K tokens: quality and speed together", loc="left")

fig.tight_layout()
fig.savefig(sys.argv[1], dpi=144, facecolor=fig.get_facecolor())
for name, secs in rows:
    print(name.replace("\n", " "), [round(s, 1) for s in secs], round(sum(secs) / 60, 2), "min")
