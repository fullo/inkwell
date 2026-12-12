# ms/token against MB/token brought from RAM by the expert cache, every turn of every LRU session run
import json, re, pathlib, numpy as np
D = pathlib.Path(r"F:\Claude-Data\F--GitHub-Inference\expert-lru\speed\runs")
x, y = [], []
for f in sorted(D.glob("lru_[AB]_[0-9].json")):
    j = json.load(open(f, encoding="utf-8"))
    mb = [float(v) for v in re.findall(r"([0-9.]+) MB/token\)", (D / (f.stem + ".server.log")).read_text(encoding="utf-8"))]
    for t, m in zip(j["turns"], mb):
        x.append(m); y.append(1000 / t["timings"]["predicted_per_second"])
x, y = np.array(x), np.array(y)
b, a = np.polyfit(x, y, 1); r = np.corrcoef(x, y)[0, 1]
print(f"{len(x)} turns: ms/token = {a:.2f} + {b:.4f} x MB  (r = {r:.2f}); MB range {x.min():.1f}-{x.max():.1f}")
print(f"0.7.2 (simulation fit): ms/token = 14.61 + 0.0742 x MB")
