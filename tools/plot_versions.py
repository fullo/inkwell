"""Draw docs/versions_cuda.png and docs/versions_metal.png: Inkwell's speed version by version, same tests only.

Usage: python -I tools/plot_versions.py docs

Only measurements of the same test are put side by side: the same command, the same model file, the same text and
the same KV bits. A version without that measurement gets no bar and the words "not measured"; nothing is estimated.

CUDA, RTX 5060 Ti 16 GB, `inkwell matrix <model> <kv> <context>` on the llama.cpp v1.1.0 sources (bench/corpus),
128 generated tokens. Sources:
- v0.6.0: docs/measurements/2026-12-05_v0.6 (0-same-bit-iq3/inkwell-bench/summary.md for the fast file at 32K,
  3-speed256k for 256K, 4-speed-modes for the precise file);
- v0.7.0: docs/measurements/2026-12-09_v0.7-release/suite (measurements 0, 3, 4);
- v0.7.4: docs/measurements/2026-12-12_v0.7.4-release (fast file at the same bits, precise mode at 32K and 128K;
  precise 32K is the run of the comparison table, raw/A);
- v0.8.0: docs/measurements/2026-12-13_v0.8-cuda (section 4); the precise file at 128K was not measured with 0.8.
Versions 0.7.1-0.7.3 changed only the Mac engine and have no CUDA measurement. Versions before 0.6 were measured on
an older copy of the corpus (absolute file paths in the text), so they are not drawn here: they are in
docs/history_speed.png.

Metal, MacBook Pro M5 Pro 24 GB, 16-bit KV: `inkwell metal-prefill` (2,000 tokens) and `inkwell metal-gen`
(128 tokens after a 22-token prompt, median of three runs). Sources:
- v0.7.2: docs/measurements/2026-12-12_v0.7.3-mac-m5/v0.7.2 (the v0.7.2 binary, same Mac, same morning);
- v0.7.3: docs/measurements/2026-12-12_v0.7.3-mac-m5;
- v0.8.0: docs/measurements/2026-12-13_v0.8-mac-m5/readme.
v0.7.1 was measured only on an M1 Pro and v0.7.4 was not measured on the M5 Pro.
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs"

# test: {version: (prompt tokens/s, generation tokens/s)}; a missing version was not measured
CUDA_VERSIONS = ["v0.6.0", "v0.7.0", "v0.7.4", "v0.8.0"]
CUDA = [
    ("precise file (NVFP4)\n8-bit memory, 32K tokens\n(experts in RAM)",
     {"v0.6.0": (811, 44.8), "v0.7.0": (1269, 45.1), "v0.7.4": (1268, 59.8), "v0.8.0": (1257, 59.8)}),
    ("precise file (NVFP4)\n8-bit memory, 128K tokens\n(experts in RAM)",
     {"v0.6.0": (485, 28.0), "v0.7.0": (725, 28.3), "v0.7.4": (724, 42.6)}),
    ("fast file (UD-IQ3_XXS)\n8-bit memory, 256K tokens\n(experts in RAM)",
     {"v0.6.0": (409, 29.9), "v0.7.0": (777, 31.0), "v0.7.4": (788, 37.8), "v0.8.0": (784, 37.8)}),
    ("fast file (UD-IQ3_XXS)\n4-bit memory, 32K tokens\n(everything on the card)",
     {"v0.6.0": (1869, 71.5), "v0.7.0": (1894, 71.1), "v0.7.4": (1896, 71.1), "v0.8.0": (1893, 70.9)}),
]
METAL_VERSIONS = ["v0.7.2", "v0.7.3", "v0.8.0"]
METAL = [
    ("fast file (UD-IQ3_XXS)", {"v0.7.2": (327.0, 44.40), "v0.7.3": (395.3, 52.26), "v0.8.0": (573.9, 52.25)}),
    ("ultra-fast file (UD-IQ2_XXS)", {"v0.7.2": (329.6, 47.63), "v0.7.3": (398.8, 56.43), "v0.8.0": (555.0, 56.39)}),
]
SHADES = ["#b9c2cc", "#7d8ea1", "#4f86c6", "#1f5fae"]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.set_facecolor("#fafaf8")
    ax.grid(axis="y", color="#e4e4e4")
    ax.set_axisbelow(True)


def draw(tests, versions, titles, fname, suptitle, figsize, small="{:,.1f}"):
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.patch.set_facecolor("#fafaf8")
    n = len(versions)
    width = 0.8 / n
    cols = SHADES[-n:]
    for k, (title, idx) in enumerate(titles):
        ax = axes[k]
        style(ax)
        top = max(v[idx] for _, d in tests for v in d.values())
        for i, ver in enumerate(versions):
            for t, (_, d) in enumerate(tests):
                x = t + (i - (n - 1) / 2) * width
                if ver in d:
                    v = d[ver][idx]
                    ax.bar(x, v, width, color=cols[i], label=ver if t == 0 else None)
                    ax.text(x, v + top * 0.01, small.format(v) if v < 100 else f"{v:,.0f}", ha="center", va="bottom",
                            fontsize=7.5)
                else:
                    ax.text(x, top * 0.02, "not measured", rotation=90, ha="center", va="bottom", fontsize=7.5,
                            color="#777")
        ax.set_xticks(range(len(tests)), [t for t, _ in tests], fontsize=8.5)
        ax.set_ylim(0, top * 1.12)
        ax.set_ylabel("tokens/s")
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False, fontsize=9, ncol=n, loc="upper left")
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=144, facecolor=fig.get_facecolor())


draw(CUDA, CUDA_VERSIONS, (("Reading the prompt (higher is better)", 0), ("Writing the answer (higher is better)", 1)),
     "versions_cuda.png", "Inkwell on CUDA, version by version: RTX 5060 Ti 16 GB, inkwell matrix on the same corpus",
     (15, 5.6))
draw(METAL, METAL_VERSIONS, (("Reading a 2,000-token prompt (higher is better)", 0),
                             ("Writing 128 tokens (higher is better)", 1)),
     "versions_metal.png", "Inkwell on a Mac, version by version: M5 Pro 24 GB, 16-bit memory", (12, 5), "{:.2f}")
