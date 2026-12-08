# read-only: expert tensors (and any tensor of blk.0 / blk.6) of two GGUF files
import sys
from gguf import GGUFReader
for path in sys.argv[1:]:
    r = GGUFReader(path, 'r')
    print("==", path.split("\\")[-1], "tensors", len(r.tensors), "alignment", r.alignment if hasattr(r,'alignment') else '?')
    for t in r.tensors:
        if t.name.startswith("blk.0.") or t.name.startswith("blk.20."):
            print(f"  {t.name:40} {t.tensor_type.name:8} {list(t.shape)} {t.n_bytes}")
    print("  non-blk:", [t.name for t in r.tensors if not t.name.startswith("blk.")])
