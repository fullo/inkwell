#!/usr/bin/env python3
"""Build an Inkling-2-Mini GGUF from the official (modelopt) checkpoint.

The official checkpoint ships the routed experts in two formats (hf_quant_config.json):
  * layers 0-19: NVFP4 (E2M1 values in 1x16 blocks, one float8_e4m3 scale per block,
    one global scale per expert = amax / outer_scale_denominator, the denominator being 6*448);
  * layers 20-23: MXFP8 (float8_e4m3 values, one ue8m0 scale per 1x32 run of a row);
everything else is BF16/F32.

What this script writes:
  * NVFP4 experts (0-19): the official bits, only reordered into the ggml NVFP4 block
    (type 40, 64 values in 36 bytes: 4 scale bytes then 4x8 bytes, byte j of a 16-value
    sub-block holding value j in the low nibble and value j+8 in the high nibble). The e4m3
    block scales are copied as they are (ggml's UE4M3 decode with the x0.5 and the doubled FP4
    table gives the same value), the global scale goes into blk.N.ffn_*_exps.scale (F32[128]).
    w13 is stored gate/up interleaved by row (row 2i = gate i, row 2i+1 = up i): ggml wants
    all gate rows then all up rows.
  * MXFP8 experts (20-23): dequantized and requantized to NVFP4. Global scale per expert
    amax/(6*448) like modelopt; each 16-value block scale is the float8_e4m3 code, among a few
    around amax_block/6 (from 4 codes below to 8 above), that gives the smallest squared error.
  * every other tensor and all metadata (tokenizer included): copied as they are from a template
    GGUF (Unsloth's UD-Q4_K_XL). Its non-expert tensors are exactly Q8_0/F32/BF16 conversions of
    the official tensors (checked with --verify), so nothing is lost by copying them.

Usage:
  python tools/convert_official.py --official models/Inkling-2-Mini-official \
      --template models/Inkling-2-Mini-UD-Q4_K_XL.gguf \
      --out models/Inkling-2-Mini-official-NVFP4.gguf [--verify] [--stats stats.json]

Needs numpy and torch (CUDA if available; CPU works, slowly). --verify also needs the `gguf` package.
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch

GGML_F32, GGML_Q8_0, GGML_NVFP4 = 0, 8, 40
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FP4_MAX, E4M3_MAX = 6.0, 448.0


# ----------------------------------------------------------------------------- safetensors
class SafeTensors:
    DT = {"U8": np.uint8, "F8_E4M3": np.uint8, "F32": np.float32, "BF16": np.uint16}

    def __init__(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.h = json.loads(f.read(n))
        self.h.pop("__metadata__", None)
        self.mm = np.memmap(path, np.uint8, "r", offset=8 + n)

    def dtype(self, k):
        return self.h[k]["dtype"]

    def raw(self, k):
        v = self.h[k]
        a, b = v["data_offsets"]
        return self.mm[a:b].view(self.DT[v["dtype"]]).reshape(v["shape"])


# ----------------------------------------------------------------------------- GGUF
GGUF_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class GgufFile:
    """Just enough of GGUF v3 to copy the metadata verbatim and rewrite the tensor table."""

    def __init__(self, path):
        self.path = path
        f = self.f = open(path, "rb")
        magic, self.version, self.n_tensors, self.n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and self.version == 3, "only GGUF v3"
        kv_start = f.tell()
        self.alignment = 32
        for _ in range(self.n_kv):
            key = self._str()
            t = struct.unpack("<I", f.read(4))[0]
            val = self._val(t)
            if key == "general.alignment":
                self.alignment = int(val)
        self.kv_bytes = self._slice(kv_start, f.tell())
        self.tensors = []  # (name, dims, type, offset)
        for _ in range(self.n_tensors):
            name = self._str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            typ, off = struct.unpack("<IQ", f.read(12))
            self.tensors.append((name, dims, typ, off))
        p = f.tell()
        self.data_start = (p + self.alignment - 1) // self.alignment * self.alignment
        ends = sorted(o for _, _, _, o in self.tensors)[1:] + [os.path.getsize(path) - self.data_start]
        order = sorted(range(len(self.tensors)), key=lambda i: self.tensors[i][3])
        self.size = {}
        for i, e in zip(order, ends):
            self.size[self.tensors[i][0]] = e - self.tensors[i][3]

    def _slice(self, a, b):
        p = self.f.tell()
        self.f.seek(a)
        d = self.f.read(b - a)
        self.f.seek(p)
        return d

    def _str(self):
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8")

    def _val(self, t):
        if t in GGUF_SCALAR:
            fmt = "<" + GGUF_SCALAR[t]
            return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return self._str()
        if t == 9:
            et, n = struct.unpack("<IQ", self.f.read(12))
            if et in GGUF_SCALAR:
                self.f.seek(n * struct.calcsize("<" + GGUF_SCALAR[et]), 1)
                return None
            return [self._val(et) for _ in range(n)]
        raise ValueError(f"GGUF value type {t}")

    def read(self, name, nbytes=None):
        off = next(o for n, _, _, o in self.tensors if n == name)
        self.f.seek(self.data_start + off)
        return self.f.read(nbytes if nbytes is not None else self.size[name])


def tensor_nbytes(dims, typ):
    n = int(np.prod(dims))
    if typ == GGML_F32:
        return 4 * n
    if typ in (1, 30):  # F16, BF16
        return 2 * n
    if typ == GGML_Q8_0:
        return n // 32 * 34
    if typ == GGML_NVFP4:
        return n // 64 * 36
    raise ValueError(typ)


# ----------------------------------------------------------------------------- formats
def e4m3_table():
    t = torch.zeros(256, dtype=torch.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 15, b & 7
        v = m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = float("nan") if (b & 0x7F) == 0x7F else s * v
    return t


def modelopt_to_ggml(w, s):
    """w: (..., K/2) uint8, modelopt NVFP4 (value 2k in the low nibble of byte k);
    s: (..., K/16) e4m3 bytes. Returns (..., K/64*36) ggml NVFP4 bytes."""
    sh, K = w.shape[:-1], w.shape[-1] * 2
    q = torch.empty(sh + (K,), dtype=torch.uint8, device=w.device)
    q[..., 0::2] = w & 15
    q[..., 1::2] = w >> 4
    q = q.reshape(sh + (K // 16, 2, 8))
    packed = (q[..., 0, :] | (q[..., 1, :] << 4)).reshape(sh + (K // 64, 32))
    out = torch.empty(sh + (K // 64, 36), dtype=torch.uint8, device=w.device)
    out[..., :4] = s.reshape(sh + (K // 64, 4))
    out[..., 4:] = packed
    return out.reshape(sh + (K // 64 * 36,))


def deinterleave_rows(x):
    """w13 rows are gate0, up0, gate1, up1, ...; ggml wants gate0..gateN, up0..upN."""
    return torch.cat([x[..., 0::2, :], x[..., 1::2, :]], dim=-2)


class Nvfp4Quantizer:
    def __init__(self, dev, search=tuple(range(-4, 9))):
        self.dev = dev
        self.tab = e4m3_table().to(dev)
        self.grid = torch.tensor(E2M1, device=dev)
        self.mid = (self.grid[1:] + self.grid[:-1]) / 2
        self.search = search
        # positive finite e4m3 codes 1..0x7e are increasing in value
        self.pos = self.tab[: 0x7F].clone()

    def code_of(self, v):
        """largest e4m3 code whose value is <= v (v >= 0), clamped to [1, 0x7e]"""
        c = torch.searchsorted(self.pos, v.contiguous(), right=True) - 1
        return c.clamp(1, 0x7E)

    def quantize(self, w):
        """w: (R, K) float32 on dev. Returns (ggml bytes (R, K/64*36) uint8, global scale float,
        dequantized weights (R, K) float32)."""
        R, K = w.shape
        amax = w.abs().max()
        gs = (amax / (FP4_MAX * E4M3_MAX)).item()
        if gs == 0.0:
            gs = 1.0
        wn = (w / gs).reshape(R, K // 16, 16)
        bmax = wn.abs().amax(-1)
        base = self.code_of(bmax / FP4_MAX)
        best_err = None
        for d in self.search:
            code = (base + d).clamp(1, 0x7E)
            sc = self.tab[code.long()].unsqueeze(-1)
            x = (wn / sc).abs().clamp(max=FP4_MAX)
            idx = torch.bucketize(x, self.mid)
            deq = self.grid[idx] * sc * torch.sign(wn)
            err = ((deq - wn) ** 2).sum(-1)
            if best_err is None:
                best_err, best_code, best_idx = err, code.clone(), idx
            else:
                m = err < best_err
                best_err = torch.where(m, err, best_err)
                best_code = torch.where(m, code, best_code)
                best_idx = torch.where(m.unsqueeze(-1), idx, best_idx)
        sign = (wn < 0) & (best_idx > 0)
        nib = (best_idx | (sign.to(torch.int64) << 3)).to(torch.uint8)  # (R, K/16, 16)
        packed = nib[..., :8] | (nib[..., 8:] << 4)  # (R, K/16, 8)
        out = torch.empty(R, K // 64, 36, dtype=torch.uint8, device=self.dev)
        out[..., :4] = best_code.to(torch.uint8).reshape(R, K // 64, 4)
        out[..., 4:] = packed.reshape(R, K // 64, 32)
        sc = self.tab[best_code.long()].unsqueeze(-1)
        deq = (self.grid[best_idx] * torch.where(sign, -1.0, 1.0) * sc).reshape(R, K) * gs
        return out.reshape(R, -1), gs, deq


def nvfp4_dequant(b, tab, grid2):
    """ggml NVFP4 bytes (R, K/64*36) -> float32 (R, K), without the global scale."""
    R = b.shape[0]
    blk = b.reshape(R, -1, 36)
    sc = tab[blk[..., :4].long()] * 0.5  # UE4M3 x0.5 ...
    q = blk[..., 4:].reshape(R, -1, 4, 8)
    lo, hi = (q & 15).long(), (q >> 4).long()
    v = torch.cat([grid2[lo], grid2[hi]], dim=-1)  # ... with the doubled table
    return (v * sc.unsqueeze(-1)).reshape(R, -1)


def q8_0_dequant(b, R):
    blk = b.reshape(R, -1, 34)
    d = blk[..., :2].contiguous().view(torch.float16).float()
    q = blk[..., 2:].contiguous().view(torch.int8).float()
    return (q * d).reshape(R, -1)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official", required=True, help="folder of the official checkpoint")
    ap.add_argument("--template", required=True, help="GGUF to take metadata and non-expert tensors from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true",
                    help="check that NVFP4 experts match the template byte for byte where the template "
                         "has NVFP4, and that non-expert tensors are the official ones")
    ap.add_argument("--stats", help="write MXFP8->NVFP4 error statistics (json) here")
    ap.add_argument("--layers", help="only requantize these MXFP8 layers (debug), e.g. 20")
    ap.add_argument("--verify-only", action="store_true", help="only check the template's non-expert tensors")
    a = ap.parse_args()

    if os.path.abspath(a.out) == os.path.abspath(a.template):
        sys.exit("--out must differ from --template")
    if a.verify_only:
        verify_non_experts(SafeTensors(os.path.join(a.official, "model-00001-of-00001.safetensors")), a.template)
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = SafeTensors(os.path.join(a.official, "model-00001-of-00001.safetensors"))
    tpl = GgufFile(a.template)
    qz = Nvfp4Quantizer(dev)
    tab = qz.tab
    grid2 = torch.tensor([2 * x for x in E2M1] + [-2 * x for x in E2M1], device=dev)
    gen = torch.Generator(device=dev).manual_seed(0)
    stats = {}

    n_layers = 1 + max(int(k.split(".")[3]) for k in st.h if k.startswith("model.llm.layers."))
    fmt = {}
    for L in range(n_layers):
        d = st.dtype(f"model.llm.layers.{L}.mlp.experts.w13_weight")
        fmt[L] = "nvfp4" if d == "U8" else "mxfp8" if d == "F8_E4M3" else d
    only = {int(x) for x in a.layers.split(",")} if a.layers else None
    print(f"device {dev}; expert formats: " + ", ".join(f"{L}:{fmt[L]}" for L in range(n_layers)))

    def expert_tensor(L, which, dims):
        """returns (bytes, scale F32[n_exp] bytes) for blk.L.ffn_{gate_up,down}_exps"""
        nm = "w13" if which == "gate_up" else "w2"
        pre = f"model.llm.layers.{L}.mlp.experts.{nm}_weight"
        n_exp = dims[2]
        chunks, scales = [], []
        tname = f"blk.{L}.ffn_{which}_exps.weight"
        for e in range(n_exp):
            if fmt[L] == "nvfp4":
                w = torch.from_numpy(np.ascontiguousarray(st.raw(pre)[e])).to(dev)
                s = torch.from_numpy(np.ascontiguousarray(st.raw(pre + "_scale")[e])).to(dev)
                g = modelopt_to_ggml(w, s)
                if nm == "w13":
                    g = deinterleave_rows(g)
                chunks.append(g.cpu().numpy())
            else:
                w = torch.from_numpy(np.ascontiguousarray(st.raw(pre)[e])).to(dev)
                s = torch.from_numpy(np.ascontiguousarray(st.raw(pre + "_scale")[e])).to(dev)
                wf = tab[w.long()] * torch.exp2(s.float() - 127).repeat_interleave(32, dim=1)
                if nm == "w13":
                    wf = deinterleave_rows(wf)
                g, gs, deq = qz.quantize(wf)
                if e == 0:  # the bytes must decode (as ggml does) to what the quantizer measured
                    back = nvfp4_dequant(g, tab, grid2) * gs
                    assert torch.allclose(back, deq, rtol=1e-6, atol=1e-12), f"{pre}: NVFP4 encoding mismatch"
                chunks.append(g.cpu().numpy())
                scales.append(gs)
                if a.stats:
                    R, K = wf.shape
                    x = torch.randn(K, 64, device=dev, generator=gen)
                    y = wf @ x
                    rec = stats.setdefault(tname, {"w_err": [], "y_err": [], "q8_w_err": [], "q8_y_err": []})
                    rec["w_err"].append((torch.linalg.norm(deq - wf) / torch.linalg.norm(wf)).item())
                    rec["y_err"].append((torch.linalg.norm(deq @ x - y) / torch.linalg.norm(y)).item())
                    if tpl_types.get(tname) == GGML_Q8_0:
                        per = tpl.size[tname] // n_exp
                        tb = tpl_mm[tpl_off[tname] + e * per: tpl_off[tname] + (e + 1) * per]
                        q8 = q8_0_dequant(torch.from_numpy(np.ascontiguousarray(tb)).to(dev), R)
                        rec["q8_w_err"].append((torch.linalg.norm(q8 - wf) / torch.linalg.norm(wf)).item())
                        rec["q8_y_err"].append((torch.linalg.norm(q8 @ x - y) / torch.linalg.norm(y)).item())
        if fmt[L] == "nvfp4":
            amax = st.raw(pre + "_amax").astype(np.float32)
            den = st.raw(pre + "_outer_scale_denominator").astype(np.float32)[0]
            sc = (amax / den).astype(np.float32)
        else:
            sc = np.array(scales, np.float32)
        return np.concatenate([c.reshape(1, -1) for c in chunks]).tobytes(), sc.tobytes()

    tpl_types = {n: t for n, _, t, _ in tpl.tensors}
    tpl_off = {n: tpl.data_start + o for n, _, _, o in tpl.tensors}
    tpl_mm = np.memmap(a.template, np.uint8, "r")

    # output tensor table: the template's, with NVFP4 experts everywhere and a .scale for each
    plan = []  # (name, dims, type, source)  source: ("tpl", name) | ("exp", L, which) | ("scale", L, which)
    names = {n for n, _, _, _ in tpl.tensors}
    for name, dims, typ, _ in tpl.tensors:
        parts = name.split(".")
        if len(parts) == 4 and parts[2] in ("ffn_gate_up_exps", "ffn_down_exps") and parts[3] == "weight":
            L, which = int(parts[1]), parts[2][4:-5]
            if f"blk.{L}.ffn_{which}_exps.scale" not in names:
                plan.append((f"blk.{L}.ffn_{which}_exps.scale", [dims[2]], GGML_F32, ("scale", L, which)))
            plan.append((name, dims, GGML_NVFP4, ("exp", L, which)))
        elif len(parts) == 4 and parts[2] in ("ffn_gate_up_exps", "ffn_down_exps") and parts[3] == "scale":
            plan.append((name, dims, GGML_F32, ("scale", int(parts[1]), parts[2][4:-5])))
        else:
            plan.append((name, dims, typ, ("tpl", name)))

    al = tpl.alignment
    offs, cur = [], 0
    for name, dims, typ, _ in plan:
        offs.append(cur)
        cur += (tensor_nbytes(dims, typ) + al - 1) // al * al

    t0 = time.time()
    tmp = a.out + ".part"
    cache = {}
    mismatches = []
    with open(tmp, "wb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(plan), tpl.n_kv))
        out.write(tpl.kv_bytes)
        for (name, dims, typ, _), off in zip(plan, offs):
            nb = name.encode()
            out.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
            out.write(struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", typ, off))
        p = out.tell()
        out.write(b"\0" * ((p + al - 1) // al * al - p))
        base = out.tell()
        for (name, dims, typ, src), off in zip(plan, offs):
            assert out.tell() == base + off
            if src[0] == "tpl":
                data = tpl.read(name, tensor_nbytes(dims, typ))
            else:
                _, L, which = src
                if (L, which) not in cache:
                    if only is not None and fmt[L] == "mxfp8" and L not in only:
                        sys.exit(f"--layers excludes layer {L}")
                    tl = time.time()
                    dims_w = next(d for n, d, _, _ in tpl.tensors if n == f"blk.{L}.ffn_{which}_exps.weight")
                    cache[(L, which)] = [*expert_tensor(L, which, dims_w), 2]
                    print(f"  blk.{L}.ffn_{which}_exps  {fmt[L]} -> NVFP4  {time.time() - tl:.1f}s", flush=True)
                entry = cache[(L, which)]
                data = entry[0 if src[0] == "exp" else 1]
                entry[2] -= 1  # weight and scale both written: drop it
                if entry[2] == 0:
                    del cache[(L, which)]
                if a.verify and tpl_types.get(name) == typ:
                    if data != tpl.read(name, len(data)):
                        mismatches.append(name)
            assert len(data) == tensor_nbytes(dims, typ), (name, len(data))
            out.write(data)
            out.write(b"\0" * ((len(data) + al - 1) // al * al - len(data)))
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 2**30:.2f} GiB, {len(plan)} tensors, {time.time() - t0:.0f}s")

    if a.verify:
        print("verify: tensors equal to the template where the type is the same:",
              "all" if not mismatches else f"MISMATCH {mismatches}")
        verify_non_experts(st, a.template)

    if a.stats:
        summ = {}
        for k, v in stats.items():
            summ[k] = {m: {"mean": float(np.mean(x)), "max": float(np.max(x))} for m, x in v.items() if x}
        with open(a.stats, "w") as f:
            json.dump({"summary": summ, "per_expert": stats}, f, indent=1)
        for k, v in summ.items():
            print(k, json.dumps(v))


def verify_non_experts(st, template):
    """Every non-expert template tensor must equal the official one after the known layout changes
    (dequantizing Q8_0 to compare would be lossy, so Q8_0 is checked by re-quantizing)."""
    import gguf
    from gguf.quants import quantize

    def off(k):
        a = np.asarray(st.raw(k))
        return (a.astype(np.uint32) << 16).view(np.float32) if st.dtype(k) == "BF16" else a.astype(np.float32)

    r = gguf.GGUFReader(template)
    T = {t.name: t for t in r.tensors}
    n = bad = 0
    mq = off("model.llm.middle_cycle_cross_pass_queries")
    mkv = off("model.llm.middle_cycle_cross_pass_kv_queries")
    for name, t in T.items():
        if "_exps." in name:
            continue
        src = official_name(name, st)
        if src is None:
            print("  no official source:", name)
            bad += 1
            continue
        if src == "loop_msg_query":
            i = int(name.split(".")[1]) - 6
            ref = np.stack([mq[2 * i], mkv[2 * i], mkv[2 * i + 1], mq[2 * i + 1]])
        else:
            ref = off(src)
            if src.endswith("sconv.static_w"):
                ref = ref[::-1].T
            elif src.endswith("rel_logits_proj.proj"):
                ref = ref.T
        g = np.asarray(t.data)
        if t.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            ok = np.array_equal(quantize(np.ascontiguousarray(ref.reshape(g.shape[0], -1)), t.tensor_type).reshape(g.shape), g)
        else:
            if t.tensor_type == gguf.GGMLQuantizationType.BF16:  # the reader hands BF16 out as raw bytes
                gv = (np.ascontiguousarray(g).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                gv = g
            ok = np.array_equal(np.ascontiguousarray(ref).reshape(-1), gv.reshape(-1).astype(np.float32))
        n += 1
        if not ok:
            bad += 1
            print("  differs from official:", name, "<-", src)
    print(f"verify: {n - bad}/{n} non-expert tensors equal to the official weights")


def official_name(g, st):
    """GGUF tensor name -> official safetensors name (None if unknown)."""
    top = {
        "token_embd.weight": "model.llm.embed.weight",
        "token_embd_norm.weight": "model.llm.embed_norm.weight",
        "output.weight": "model.llm.unembed.weight",
        "output_norm.weight": "model.llm.norm.weight",
        "output_res_query.weight": "model.llm.attn_res.output_query",
    }
    if g in top:
        return top[g]
    p = g.split(".")
    if p[0] != "blk":
        return None
    L, t = int(p[1]), p[2]
    pre = f"model.llm.layers.{L}."
    kv_dyn = pre + "attn.k_sconv.static_w" in st.h
    m = {
        "attn_gate": "attn.gate_attn.weight", "attn_k": "attn.wk_dv.weight", "attn_q": "attn.wq_du.weight",
        "attn_v": "attn.wv_dv.weight", "attn_output": "attn.wo_ud.weight", "attn_rel": "attn.wr_du.weight",
        "attn_sink_proj": "attn.attn_sink_proj.weight", "attn_q_clip": "attn.q_l2_clip.scale",
        "attn_rel_clip": "attn.rel_l2_clip.scale", "attn_rel_bias": "attn.rel_logits_proj.proj",
        "attn_k_conv": "attn.k_sconv.static_w" if kv_dyn else "attn.k_sconv.weight",
        "attn_v_conv": "attn.v_sconv.static_w" if kv_dyn else "attn.v_sconv.weight",
        "attn_k_conv_proj": "attn.k_sconv.weight_proj", "attn_v_conv_proj": "attn.v_sconv.weight_proj",
        "attn_norm": "attn_norm.weight", "attn_post_conv": "attn_sconv.weight",
        "ffn_norm": "mlp_norm.weight", "ffn_post_conv": "mlp_sconv.weight",
        "ffn_gate_inp": "mlp.gate.weight", "exp_probs_b": "mlp.gate.bias",
        "attn_k_inp_norm": "k_input_norm.weight", "attn_q_inp_norm": "q_input_norm.weight",
        "attn_v_inp_norm": "v_input_norm.weight",
    }
    if t in m:
        return pre + m[t]
    if t.startswith("loop_") and "_ctrl_" in t:
        who = {"q": "attn", "k": "k", "v": "v", "ffn": "mlp"}[t.split("_")[1]]
        return pre + f"controllers.{who}.{t.split('_')[-1]}_weight"
    if t == "loop_msg_query":
        return "loop_msg_query"
    if t == "attn_res_query":
        return f"model.llm.attn_res.attn_queries.{L - 1}"
    if t == "ffn_res_query":
        return f"model.llm.attn_res.mlp_queries.{L}"
    return None


if __name__ == "__main__":
    main()
