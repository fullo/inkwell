# Writes src/testdata/dequant_golden.json: random blocks of every ggml type that gguf-py knows and the values
# gguf-py (the Python reference of llama.cpp) dequantizes them to. Run: pip install gguf==0.19.0 numpy;
# python tools/gen_dequant_golden.py src/testdata/dequant_golden.json
import json, numpy as np, sys
from gguf.constants import GGML_QUANT_SIZES as S, GGMLQuantizationType as T
from gguf.quants import dequantize
rng = np.random.default_rng(20261213)
out = {}
for name in ['F16','BF16','Q8_0','Q4_K','Q5_K','Q6_K','IQ2_XXS','IQ2_XS','IQ2_S','IQ3_XXS','IQ4_NL','IQ4_XS','IQ1_S','NVFP4']:
    be, bb = S[T[name]]
    nb = 2 if be > 1 else 64
    for attempt in range(1000):
        raw = rng.integers(0, 256, size=nb * bb, dtype=np.uint8)
        y = dequantize(raw.reshape(1, -1), T[name]).reshape(-1).astype(np.float32)
        if np.all(np.isfinite(y)) and np.any(y != 0):
            break
    out[name] = {"bytes": bytes(raw).hex(), "values": [float(v) for v in y]}
json.dump({"source": "gguf-py 0.19.0 (gguf.quants.dequantize), numpy random bytes, seed 20261213; script tools/gen_dequant_golden.py", "types": out}, open(sys.argv[1], 'w'))
print({k: len(v["values"]) for k, v in out.items()})
