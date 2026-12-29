# mem.py <gguf>: bytes of the weights by kind, for the CUDA memory plan
import struct, sys, collections
sys.stdout.reconfigure(encoding="utf-8")
f = open(sys.argv[1], 'rb')
def rd(fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def s(): n = rd('Q'); return f.read(n).decode('utf-8','replace')
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t == 8: return s()
    if t == 9:
        et = rd('I'); n = rd('Q'); return [val(et) for _ in range(n)]
    return rd(T[t])
f.read(4); rd('I'); nt = rd('Q'); nkv = rd('Q')
for _ in range(nkv): s(); val(rd('I'))
BL = {0:(1,4),1:(1,2),30:(1,2),8:(32,34),39:(32,17)}
kind = collections.Counter(); n_exp_layers = set()
for _ in range(nt):
    name = s(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; ty = rd('I'); rd('Q')
    ne = 1
    for d in dims: ne *= d
    be, bb = BL[ty]; by = ne // be * bb
    if '_exps' in name: k = 'routed experts (MXFP4)'; n_exp_layers.add(name.split('.')[1])
    elif name in ('token_embd.weight',): k = 'token embedding (Q8_0, read 1 row per token)'
    elif name == 'output.weight': k = 'output head (Q8_0)'
    elif 'shexp' in name or 'latent' in name or 'gate_inp' in name or 'probs_b' in name or 'routed_norm' in name: k = 'shared expert, latent, router'
    elif '.ffn_up.' in name or '.ffn_down.' in name: k = 'dense MLP layers 0,1,38,39'
    elif 'indexer' in name or ('attn_' in name and int(name.split('.')[1]) in (3,7,12,17,22,27,32,36)): k = 'attention + indexer'
    else: k = 'DeltaProduct + norms + hc'
    kind[k] += by
tot = sum(kind.values())
for k, v in kind.most_common(): print(f'{v/2**30:8.3f} GiB  {k}')
print(f'{tot/2**30:8.3f} GiB  total ({tot} bytes), MoE layers {len(n_exp_layers)}')
per_exp = (768*4096 + 4096*768) // 32 * 17
print(f'one expert (up + down): {per_exp/2**20:.3f} MiB; 10 per token per layer: {10*per_exp/2**20:.1f} MiB; x {len(n_exp_layers)} layers: {10*per_exp*len(n_exp_layers)/2**30:.3f} GiB per token')
