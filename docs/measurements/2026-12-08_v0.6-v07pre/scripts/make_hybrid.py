# Builds a "hybrid" GGUF: everything copied byte for byte from the official NVFP4 file (metadata verbatim, tensors in
# the same order), except the expert tensors (*_exps.weight) of the chosen layers, which are copied byte for byte, with
# their type, from the UD-IQ3_XXS file.
#   * Layers 0-19: the per-expert .scale tensors are kept (they are byte-identical in the two files).
#   * Layers 20-23: the UD-IQ3_XXS file has no .scale tensors for its experts (the engine multiplies by a .scale
#     tensor only when it exists), so the NVFP4 .scale tensors of those layers are dropped.
# usage: make_hybrid.py <nvfp4.gguf> <iq3.gguf> <out.gguf> <layers, e.g. 0,1,2,3>
import os, struct, sys, hashlib

ALIGN_KEY = b"general.alignment"


class Gguf:
    def __init__(self, path):
        self.path = path
        f = self.f = open(path, "rb")
        assert f.read(4) == b"GGUF"
        self.version, = struct.unpack("<I", f.read(4))
        self.n_tensors, self.n_kv = struct.unpack("<QQ", f.read(16))
        kv_start = f.tell()
        self.alignment = 32
        for _ in range(self.n_kv):
            key = self._str()
            t, = struct.unpack("<I", f.read(4))
            val = self._val(t)
            if key == ALIGN_KEY:
                self.alignment = int(val)
        self.kv_bytes = (kv_start, f.tell())
        self.tensors = []  # (name, dims, type, offset)
        for _ in range(self.n_tensors):
            name = self._str()
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            typ, off = struct.unpack("<IQ", f.read(12))
            self.tensors.append((name, dims, typ, off))
        p = f.tell()
        self.data_start = (p + self.alignment - 1) // self.alignment * self.alignment
        size = os.path.getsize(path)
        offs = sorted(t[3] for t in self.tensors) + [size - self.data_start]
        nxt = {o: offs[i + 1] for i, o in enumerate(offs[:-1])}
        # byte size of each tensor = distance to the next tensor's offset (minus padding: recomputed below)
        self.span = {t[0]: nxt[t[3]] - t[3] for t in self.tensors}

    def _str(self):
        n, = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n)

    def _val(self, t):
        f = self.f
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fmt:
            return struct.unpack("<" + fmt[t], f.read(struct.calcsize(fmt[t])))[0]
        if t == 8:
            return self._str()
        if t == 9:
            at, n = struct.unpack("<IQ", f.read(12))
            return [self._val(at) for _ in range(n)]
        raise ValueError(f"GGUF value type {t}")


# bytes per block, values per block of the types that occur in the two files
BLOCK = {0: (4, 1), 1: (2, 1), 30: (2, 1), 8: (34, 32), 12: (144, 256), 13: (176, 256), 14: (210, 256),
         16: (66, 256), 17: (74, 256), 22: (82, 256), 18: (98, 256), 20: (18, 32), 40: (36, 64)}
TNAME = {0: "F32", 1: "F16", 30: "BF16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS",
         22: "IQ2_S", 18: "IQ3_XXS", 20: "IQ4_NL", 40: "NVFP4"}


def nbytes(dims, typ):
    n = 1
    for d in dims:
        n *= d
    b, v = BLOCK[typ]
    assert n % v == 0
    return n // v * b


def build(src_path, alt_path, out_path, layers):
    A, B = Gguf(src_path), Gguf(alt_path)
    bt = {t[0]: t for t in B.tensors}
    out_tensors = []  # (name, dims, type, file, offset, size)
    replaced = []
    for name, dims, typ, off in A.tensors:
        s = name.decode()
        parts = s.split(".")
        layer = int(parts[1]) if parts[0] == "blk" else -1
        if layer in layers and s.endswith("_exps.weight"):
            bn, bdims, btyp, boff = bt[name]
            if tuple(bdims) != tuple(dims):
                raise SystemExit(f"incompatible shapes for {s}: {dims} vs {bdims}")
            out_tensors.append((name, bdims, btyp, B, boff, nbytes(bdims, btyp)))
            replaced.append((s, TNAME[typ], TNAME[btyp], nbytes(dims, typ), nbytes(bdims, btyp)))
            continue
        if layer in layers and s.endswith("_exps.scale") and name not in bt:
            replaced.append((s, "F32", "(dropped: not in IQ3 file)", nbytes(dims, typ), 0))
            continue
        out_tensors.append((name, dims, typ, A, off, nbytes(dims, typ)))
    al = A.alignment
    with open(out_path, "wb") as o:
        o.write(b"GGUF" + struct.pack("<IQQ", A.version, len(out_tensors), A.n_kv))
        A.f.seek(A.kv_bytes[0]); o.write(A.f.read(A.kv_bytes[1] - A.kv_bytes[0]))
        cur = 0
        offsets = []
        for name, dims, typ, src, off, size in out_tensors:
            offsets.append(cur)
            o.write(struct.pack("<Q", len(name)) + name + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
                    + struct.pack("<IQ", typ, cur))
            cur = (cur + size + al - 1) // al * al
        p = o.tell()
        o.write(b"\0" * ((p + al - 1) // al * al - p))
        for (name, dims, typ, src, off, size), noff in zip(out_tensors, offsets):
            src.f.seek(src.data_start + off)
            left = size
            while left:
                chunk = src.f.read(min(left, 64 << 20))
                o.write(chunk); left -= len(chunk)
            pad = (noff + size + al - 1) // al * al - (noff + size)
            o.write(b"\0" * pad)
    return replaced


if __name__ == "__main__":
    src, alt, out, ls = sys.argv[1:5]
    layers = [int(x) for x in ls.split(",") if x != ""]
    rep = build(src, alt, out, set(layers))
    saved = sum(a - b for _, _, _, a, b in rep)
    for r in rep:
        print(f"  {r[0]:36} {r[1]:6} -> {r[2]:28} {r[3]/2**20:8.1f} -> {r[4]/2**20:8.1f} MiB")
    print(f"layers {layers}: {len(rep)} tensors replaced/dropped, saving {saved/2**30:.3f} GiB, out {os.path.getsize(out)/2**30:.3f} GiB")
