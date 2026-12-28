import sys, re, numpy as np, os
d=sys.argv[1]
for f in ["check93.txt","check93_ram.txt","check93_lora.txt"]:
    t=open(os.path.join(d,f),encoding="utf-8",errors="replace").read()
    k=np.array([float(x) for x in re.findall(r"check pos \d+: KLD ([0-9.]+)",t)])
    print(f, len(k), "mean %.6f median %.6f p99 %.6f max %.6f"%(k.mean(),np.median(k),np.percentile(k,99),k.max()))
a=np.fromfile(os.path.join(d,"logits_base.bin"),dtype=np.float32); b=np.fromfile(os.path.join(d,"logits_lora.bin"),dtype=np.float32)
n=93; a=a.reshape(n,-1).astype(np.float64); b=b.reshape(n,-1).astype(np.float64); print("vocab",a.shape[1])
def lsm(x): m=x.max(1,keepdims=True); return x-m-np.log(np.exp(x-m).sum(1,keepdims=True))
la,lb=lsm(a),lsm(b); kl=(np.exp(la)*(la-lb)).sum(1)
print("GPU base vs GPU LoRA: mean KLD %.6f max %.6f, same top %d/93"%(kl.mean(),kl.max(),(a.argmax(1)==b.argmax(1)).sum()))
