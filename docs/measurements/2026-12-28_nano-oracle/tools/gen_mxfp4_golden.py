# gen_mxfp4_golden.py <gguf-py dir> <out.json>: 6 MXFP4 blocks (random codes, scales 0, 1, 2, 100, 127, 200)
# and the values llama.cpp's gguf-py dequantizes them to
import sys, json
sys.path.insert(0, sys.argv[1])
import numpy as np
from gguf import quants, GGMLQuantizationType
rng = np.random.default_rng(28122026)
blocks = []
for e in (0, 1, 2, 100, 127, 200):
    blocks.append(bytes([e]) + rng.integers(0, 256, 16, dtype=np.uint8).tobytes())
raw = b''.join(blocks)
vals = quants.dequantize(np.frombuffer(raw, dtype=np.uint8), GGMLQuantizationType.MXFP4).astype(np.float32).ravel()
json.dump({'bytes': raw.hex(), 'values': [float(v) for v in vals]}, open(sys.argv[2], 'w'))
print(len(raw), len(vals), vals[:4], vals[-4:])
