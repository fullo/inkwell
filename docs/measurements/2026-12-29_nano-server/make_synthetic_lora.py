# A synthetic PEFT adapter with the layout of the OpenUncensored Nano adapter (rank 3, the same 72 targets), random
# values, to test the loader and GPU vs CPU. Not a real adapter.
import json, struct, random, sys
out = sys.argv[1]
random.seed(7)
attn = {12, 17, 22, 27, 32}
noffn = {11, 16, 21, 26, 31, 35}
r = 3; D = 3072
tensors = {}
def add(name, rows, cols, scale):
    tensors[name] = (rows, cols, [random.gauss(0, scale) for _ in range(rows * cols)])
for l in range(8, 36):
    base = f"base_model.model.language_model.model.layers.{l}."
    n_in = 4096 if l in attn else 1536
    targets = [("self_attn.o_proj", n_in)]
    if l not in noffn:
        targets += [("mlp.routed_expert_up_proj", 768), ("mlp.shared_experts.w2", 4096)]
    for t, ni in targets:
        add(base + t + ".lora_A.weight", r, ni, 0.05)
        add(base + t + ".lora_B.weight", D, r, 0.05)
hdr = {}; off = 0; blobs = []
for k, (rows, cols, v) in tensors.items():
    b = struct.pack(f"<{len(v)}f", *v)
    hdr[k] = {"dtype": "F32", "shape": [rows, cols], "data_offsets": [off, off + len(b)]}
    off += len(b); blobs.append(b)
h = json.dumps(hdr).encode()
h += b" " * ((8 - len(h) % 8) % 8)
with open(out + "/adapter_model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(h))); f.write(h); [f.write(b) for b in blobs]
json.dump({"peft_type": "LORA", "r": r, "lora_alpha": r, "use_rslora": False, "use_dora": False}, open(out + "/adapter_config.json", "w"))
print(len(tensors), "tensors")
