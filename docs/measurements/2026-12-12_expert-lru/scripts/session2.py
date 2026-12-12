# Sessions A and B of the LRU simulation (unsloth-spunti/lru/session.py), same prompts, for the A/B speed runs.
# usage: session2.py LABEL BINARY A|B RUN [ENV=VALUE ...]   -> runs/<LABEL>_<A|B>_<RUN>.json (skipped if it exists)
import json, os, subprocess, sys, time, urllib.request, pathlib
D = pathlib.Path(r"F:\Claude-Data\F--GitHub-Inference\expert-lru\speed")
P = D / "prompts"   # experts.rs, vram.rs, loopguard.rs, kvdisk.rs of v0.7.2 (the files the simulation sent)
REPO = r"F:\GitHub\Inference"   # cwd of the server: models/ and the precise model are found from here
PORT = 8098
label, binary, which, run = sys.argv[1:5]
extra = dict(a.split("=", 1) for a in sys.argv[5:])
out = D / "runs" / f"{label}_{which}_{run}.json"
if out.exists():
    print("exists", out); sys.exit(0)
out.parent.mkdir(exist_ok=True)
def src(*names):
    return "\n\n".join(f"===== src/{n} =====\n" + (P / n).read_text(encoding="utf-8") for n in names)
code_turns = [
    "I'm working on Inkwell, a Rust/CUDA inference engine for a MoE model. Here are two source files:\n\n"
    + src("experts.rs", "vram.rs")
    + "\n\nExplain how the engine decides which experts stay in VRAM and which go to host memory, and how much VRAM is left for them.",
    "Write two new unit tests for choose_cold in experts.rs: one where prefill_weight dominates, one with experts of different sizes across layers. Show the Rust code.",
    "Here is another file of the same project:\n\n" + src("loopguard.rs")
    + "\n\nWhat does it do, and is there any edge case where it could stop a legitimate answer?",
    "Here is the disk cache code:\n\n" + src("kvdisk.rs") + "\n\nReview it for bugs or races. Be concrete, cite the functions.",
    "Now propose a change to choose_cold so that half of the host-memory budget is chosen by frequency and the other half is managed at runtime as an LRU cache of recently used experts. Sketch the Rust code and the data structures.",
    "Write the commit message for the changes we discussed (tests, the LRU sketch), in the style of a concise engineering commit.",
]
other_turns = [
    "Cambiamo argomento. Scrivimi una ricetta dettagliata per il ragù alla bolognese, con dosi per 6 persone e tempi.",
    "Now explain, as for a high-school student, the causes of the fall of the Western Roman Empire, in about 400 words.",
    "Solve step by step: a train leaves at 9:40 at 84 km/h, a second train leaves the same station at 10:15 at 112 km/h on the same track. When and where does the second catch up? Then write a short Python function that solves the general case.",
]
turns = code_turns if which == "A" else code_turns[:3] + other_turns
env = dict(os.environ)
for k in ("TMP", "TEMP", "TMPDIR"):
    env[k] = r"F:\Claude-Data\F--GitHub-Inference\expert-lru\tmp"
env.update(extra)
log = open(D / "runs" / f"{label}_{which}_{run}.server.log", "w", encoding="utf-8")
p = subprocess.Popen([binary, "serve", "--port", str(PORT), "--mode", "precise", "--kv", "q8", "--kv-cache-gb", "0"],
                     cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))
res, ok = [], False
try:
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2); break
        except Exception:
            if p.poll() is not None: raise SystemExit("server died")
            time.sleep(1)
    msgs = []
    for i, t in enumerate(turns):
        msgs.append({"role": "user", "content": t})
        t0 = time.time()
        j = post({"model": "inkling-2-mini-precise", "max_tokens": 900, "messages": msgs})
        m = j["choices"][0]["message"]
        msgs.append({"role": "assistant", "content": m.get("content") or ""})
        r = {"turn": i + 1, "usage": j.get("usage"), "timings": j.get("timings"), "wall_s": time.time() - t0,
             "finish": j["choices"][0].get("finish_reason"), "content": m.get("content"), "reasoning": m.get("reasoning_content")}
        res.append(r)
        print(label, which, run, i + 1, r["usage"], r["timings"], flush=True)
    ok = True
finally:
    p.terminate(); p.wait(30)
    if ok:
        out.write_text(json.dumps({"label": label, "binary": binary, "session": which, "run": run, "env": extra, "turns": res},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
