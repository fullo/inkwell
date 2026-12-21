"""Step 5 of the split-K A/B (2026-12-21; A = main 9ca5195 via b-loan2, B = claude/splitk-deterministic 6ac1e06): one conversation of 6 short turns, precise mode, KV q8, context 65536.

  python turns.py VERSION(A|B) OUT_DIR

Starts `inkwell serve --mode precise --kv q8 --ctx-precise 65536 --kv-cache-gb 0` (no other INKWELL_* but
INKWELL_ELASTIC_LOG=1, which only prints), sends 6 user turns in one conversation (each answer appended), greedy,
max_tokens 200, and writes per turn: seconds, usage, timings, and the server log lines printed during that turn
(the loan's "filled"/"retired" lines with MB copied). Standard library only.
"""
import json, os, subprocess, sys, time, urllib.request

VER, OUT = sys.argv[1], sys.argv[2]
BIN = {"A": r"F:\claude\b-loan2\release\inkwell.exe", "B": r"F:\claude\b-splitk\release\inkwell.exe"}[VER]
IQ3 = r"F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf"
NV = r"F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf"
WORK = r"F:\Claude-Data\F--GitHub-Inference\splitk\run_turns_%s_%s" % (VER, os.path.basename(OUT.rstrip("\\/")))
PORT = 8096
TURNS = [
    "I am planning a small vegetable garden on a balcony of about four square metres that gets direct sun from late "
    "morning to mid afternoon. I would like to grow tomatoes, basil, lettuce and maybe some chili peppers. Which "
    "containers and soil mix would you suggest, and how should I arrange the pots so the taller plants do not shade "
    "the others? Please keep it practical.",
    "Thanks. How often should I water each of them in July, when it is hot and windy, and what are the signs that I "
    "am watering too much or too little?",
    "The lettuce keeps bolting after a few weeks. What causes that, and what can I change in the setup you described "
    "to delay it? Are there varieties that resist bolting better?",
    "Some tomato leaves have yellow patches with brown spots, starting from the lowest leaves and moving up. What "
    "could it be, and what should I do first? Please list the possible causes from most to least likely.",
    "Write a short weekly checklist, at most ten items, that I can stick on the balcony door to remember all of this.",
    "Finally, estimate how many kilograms of tomatoes four plants in 30-litre pots could give over a season, and "
    "explain briefly what the estimate depends on.",
]

os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
env = {k: v for k, v in os.environ.items() if not k.startswith("INKWELL_")}
env["INKWELL_ELASTIC_LOG"] = "1"
env.update(json.loads(os.environ.get("TURNS_ENV", "{}")))   # e.g. {"INKWELL_NO_SPLITK": "1"}
args = [BIN, "serve", "--port", str(PORT), "--mode", "precise", "--kv", "q8", "--ctx-precise", "65536",
        "--model", IQ3, "--model-precise", NV, "--kv-cache-gb", "0"]
logp = os.path.join(OUT, "server.log")
logf = open(logp, "w", encoding="utf-8")
logf.write("# " + json.dumps({"args": args, "env": {k: v for k, v in env.items() if k.startswith("INKWELL_")}}) + "\n")
logf.flush()
srv = subprocess.Popen(args, cwd=WORK, env=env, stdout=logf, stderr=subprocess.STDOUT)
t0 = time.time()
for _ in range(1200):
    try:
        urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2).read()
        break
    except Exception:
        if srv.poll() is not None:
            raise SystemExit("server exited, see server.log")
        time.sleep(0.5)
print("server up in %.1f s" % (time.time() - t0), flush=True)


def log_size():
    logf.flush()
    return os.path.getsize(logp)


msgs = []
try:
    for i, t in enumerate(TURNS, 1):
        msgs.append({"role": "user", "content": t})
        b = {"model": "inkling", "messages": msgs, "max_tokens": 200, "temperature": 0, "stream": False}
        pos = log_size()
        r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(),
                                   {"Content-Type": "application/json"})
        t1 = time.time()
        res = json.loads(urllib.request.urlopen(r, timeout=1800).read())
        dt = time.time() - t1
        time.sleep(1.0)
        with open(logp, encoding="utf-8", errors="replace") as f:
            f.seek(pos)
            lines = [l.rstrip() for l in f.read().splitlines() if l.strip()]
        m = res["choices"][0]["message"]
        msgs.append({"role": "assistant", "content": m.get("content") or ""})
        rec = {"ver": VER, "turn": i, "seconds": round(dt, 2), "usage": res.get("usage"), "timings": res.get("timings"),
               "finish": res["choices"][0].get("finish_reason"), "log": lines,
               "text": (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")}
        with open(os.path.join(OUT, "turns.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(i, round(dt, 2), json.dumps(res.get("usage")), json.dumps(res.get("timings")), flush=True)
        for l in lines:
            if "filled" in l or "retired" in l:
                print("   ", l, flush=True)
finally:
    srv.terminate()
    srv.wait(timeout=60)
    logf.close()
