# kld.py <ids file> <a.bin> <b.bin> [from]: f32 logits [n][vocab] of the same prompt; NLL of each file on the next
# token and the KLD(a || b) per position, from position `from` on (default 0)
import sys, numpy as np
ids = [int(x) for x in open(sys.argv[1]).read().strip().split(',')]
V = 262144
a = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, V)
b = np.fromfile(sys.argv[3], dtype=np.float32).reshape(-1, V)
f = int(sys.argv[4]) if len(sys.argv) > 4 else 0
n = min(len(a), len(b), len(ids) - 1)
def lsm(x):
    x = x.astype(np.float64); m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))
kl, na, nb, same = [], [], [], 0
for i in range(f, n, 32):
    j = min(i + 32, n)
    la, lb = lsm(a[i:j]), lsm(b[i:j])
    pa = np.exp(la)
    kl += list((pa * (la - lb)).sum(axis=1))
    t = np.array(ids[i + 1:j + 1])
    na += list(-la[np.arange(j - i), t]); nb += list(-lb[np.arange(j - i), t])
    same += int((la.argmax(1) == lb.argmax(1)).sum())
kl = np.array(kl); m = len(kl)
print(f'positions {m} (from {f}): NLL a {np.mean(na):.4f} (ppl {np.exp(np.mean(na)):.3f})  NLL b {np.mean(nb):.4f} (ppl {np.exp(np.mean(nb)):.3f})')
print(f'KLD mean {kl.mean():.5f} median {np.median(kl):.5f} p99 {np.percentile(kl, 99):.4f} max {kl.max():.4f}  same top-1 {100 * same / m:.1f}%')
