"""Compare inkling.exe dequant output with llama.cpp's gguf-py for one row of several tensors.
Run with the Unsloth venv python (numpy) and PYTHONPATH pointing at llama.cpp/gguf-py."""
import subprocess, sys, os
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

model, exe, tmp = sys.argv[1], sys.argv[2], sys.argv[3]
names = ["token_embd.weight", "output.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
         "blk.3.attn_rel.weight", "blk.0.attn_sink_proj.weight", "blk.5.attn_k_conv_proj.weight"]
r = GGUFReader(model)
by = {t.name: t for t in r.tensors}
# one tensor per expert quant type
seen = set()
for t in r.tensors:
    if t.name.endswith("_exps.weight") and t.tensor_type.name not in seen:
        seen.add(t.tensor_type.name)
        names.append(t.name)
ok = True
for n in names:
    t = by[n]
    ne0 = int(t.shape[0])
    raw = np.asarray(t.data)
    # gguf-py returns data shaped with rows last-dim major; flatten to bytes per row
    flat = raw.reshape(-1, raw.shape[-1])
    row = 3
    ref = dequantize(flat[row:row + 1], t.tensor_type).reshape(-1)[:ne0]
    out = os.path.join(tmp, "row.f32")
    subprocess.run([exe, "dequant", model, n, str(row), out], check=True)
    mine = np.fromfile(out, dtype=np.float32)
    err = np.max(np.abs(mine - ref)) if mine.shape == ref.shape else float("inf")
    print(f"{n:40s} {t.tensor_type.name:8s} ne0={ne0:5d} maxabs={err:.3g} ref[:3]={ref[:3]}")
    ok &= err < 1e-6
print("ALL OK" if ok else "MISMATCH")
