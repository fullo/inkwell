# read-only: per-layer expert tensors (type, shape, bytes) in the NVFP4 and UD-IQ3_XXS files, the saving per layer,
# and whether the per-expert .scale tensors are equal in the two files.
import sys
import numpy as np
from gguf import GGUFReader
A, B = GGUFReader(sys.argv[1], 'r'), GGUFReader(sys.argv[2], 'r')
ta = {t.name: t for t in A.tensors}; tb = {t.name: t for t in B.tensors}
print("| layer | tensor | NVFP4 file | IQ3_XXS file | shape equal | scale equal | scale min-max (NVFP4 / IQ3) |")
print("|---|---|---|---|---|---|---|")
tot = []
for l in range(24):
    sa = sb = 0
    for k in ("ffn_gate_up_exps", "ffn_down_exps"):
        n = f"blk.{l}.{k}.weight"; a, b = ta[n], tb.get(n)
        sa += a.n_bytes; sb += b.n_bytes
        sn = f"blk.{l}.{k}.scale"
        x = np.array(ta[sn].data); y = np.array(tb[sn].data) if sn in tb else None
        print(f"| {l} | {k} | {a.tensor_type.name} {a.n_bytes/2**20:.1f} MiB | {b.tensor_type.name} {b.n_bytes/2**20:.1f} MiB | "
              f"{list(map(int,a.shape)) == list(map(int,b.shape))} | {"no scale in IQ3" if y is None else bool(np.array_equal(x, y))} | {x.min():.4g}-{x.max():.4g} / {"-" if y is None else f"{y.min():.4g}-{y.max():.4g}"} |")
    tot.append((l, sa, sb))
print()
print("| layer | experts NVFP4 MiB | experts IQ3_XXS MiB | saving MiB |"); print("|---|---|---|---|")
for l, sa, sb in tot:
    print(f"| {l} | {sa/2**20:.1f} | {sb/2**20:.1f} | {(sa-sb)/2**20:.1f} |")
print(f"| all | {sum(t[1] for t in tot)/2**30:.2f} GiB | {sum(t[2] for t in tot)/2**30:.2f} GiB | {sum(t[1]-t[2] for t in tot)/2**30:.2f} GiB |")
other = [n for n in ta if n.endswith("_exps.weight") and n not in tb]
print("expert tensors of NVFP4 missing in IQ3:", other)
