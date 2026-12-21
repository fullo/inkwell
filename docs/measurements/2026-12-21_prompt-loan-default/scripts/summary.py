"""Prints the numbers of results.md from raw/ (check/*.txt|.err, speed/*.json|.err). Standard library only."""
import glob, json, os, re
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw")
def grab(t, pat):
    m = re.search(pat, t); return m.group(1) if m else "-"
print("## check (label | verdict | summary | chunk | experts in RAM | lent places | seconds)")
for f in sorted(glob.glob(os.path.join(D, "check", "*.txt"))):
    t = open(f, encoding="utf-8").read(); e = open(f[:-4] + ".err", encoding="utf-8").read()
    v = "PASS" if "PASS" in t.splitlines()[-1] else t.splitlines()[-1][:40]
    print(" | ".join([os.path.basename(f)[:-4], v, grab(t, r"summary: (.*)"), grab(e, r"prefill chunk: (\d+)"),
                      grab(e, r"weights in RAM \(PCIe\): (\d+)"), grab(e, r"expert places lent by the prompt reading: (\d+)"), grab(e, r"seconds=(\d+)")]))
for a, b in [("A_default_pcheck-nosplitk", "B_default_pcheck-nosplitk"), ("A_default_pcheck", "B_default_pcheck"), ("A_default_gpu-check", "B_default_gpu-check")]:
    fa, fb = os.path.join(D, "check", a + ".txt"), os.path.join(D, "check", b + ".txt")
    if os.path.exists(fa) and os.path.exists(fb):
        print("%s vs %s: %s" % (a, b, "identical" if open(fa, "rb").read() == open(fb, "rb").read() else "differ"))
print("## speed (label | prompt tok/s | gen tok/s | LRU places | MB | VRAM GiB | chunk | experts in RAM | lent)")
for f in sorted(glob.glob(os.path.join(D, "speed", "*.json"))):
    e = open(f[:-5] + ".err", encoding="utf-8", errors="replace").read()
    for l in open(f, encoding="utf-8"):
        j = json.loads(l); ec = j.get("expert_cache") or [0, 0, 0]
        print("%s | %.1f | %.2f | %d | %.0f | %.2f | %s | %s | %s" % (j["label"], j["prefill_tok_s"], j["decode_tok_s"], ec[0], ec[2] / 1e6, j["vram_gib"],
              grab(e, r"prefill chunk: (\d+)"), grab(e, r"weights in RAM \(PCIe\): (\d+)"), grab(e, r"expert places lent by the prompt reading: (\d+)")))
