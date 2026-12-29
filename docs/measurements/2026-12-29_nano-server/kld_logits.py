import sys, numpy as np
a=np.fromfile(sys.argv[1],dtype=np.float32); b=np.fromfile(sys.argv[2],dtype=np.float32)
V=262144; a=a.reshape(-1,V); b=b.reshape(-1,V)
def ls(x): x=x-x.max(1,keepdims=True); return x-np.log(np.exp(x).sum(1,keepdims=True))
k=[];t=0
for i in range(0,len(a),32):
    la,lb=ls(a[i:i+32].astype(np.float64)),ls(b[i:i+32].astype(np.float64))
    k+=list((np.exp(la)*(la-lb)).sum(1)); t+=(a[i:i+32].argmax(1)==b[i:i+32].argmax(1)).sum()
k=np.array(k); print(f"positions {len(a)}: mean KLD {k.mean():.4f}, max {k.max():.3f}, same top-1 {t}/{len(a)} ({100*t/len(a):.1f}%)")
