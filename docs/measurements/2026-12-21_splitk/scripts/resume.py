"""Step 2 of the checkpoint-ring A/B (2026-12-21): is a resumed answer the same as the cold one?

  python resume.py VERSION(A|B) MODE(precise|fast) OUT_DIR [PLAN]

PLAN resume (default, step 2), port (step 3), bad (step 5; needs CK_OLD_FILE = a cache file of the other version).

A = main 2f2a9f0, B = branch claude/prompt-loan (40b5e5e). Standard library only. Starts and stops
`inkwell serve` by itself, one at a time, split-K on (INKWELL_NO_SPLITK=1 only with CK_NOSPLITK=1), no other INKWELL_*.
Split-K A/B 2026-12-21: A = main 9ca5195 (b-loan2), B = claude/splitk-deterministic 6ac1e06.
Greedy (temperature 0), 128 tokens. Cases, each from the request files of docs/measurements/2026-12-20_basalt:
  a1  code-16k (files and question as two messages) cold (fresh empty cache folder)                       server 1
  a1r code-16k again in the same server (state in VRAM)              server 1
  b   code-16k after a restart, resumed from the file of a1          server 2 (same cache folder)
  a2  code-16k cold, session "s1" (second fresh cache folder)        server 3
  sw  e-table-reasoning, session "s2" (suspends s1 to disk)          server 3
  c   code-16k, session "s1" again (resumed from its saved state)    server 3
  dref  code-16k split in two messages, cache_control on the first one, cold, no disk cache   server 4
  dsw   the same first message, then e-table-reasoning (moves past the mark)                  server 4
  d     dref again: resumed from the checkpoint of the mark, in RAM                           server 4
Every answer (whole JSON) and every server log goes to OUT_DIR; one line per case in OUT_DIR/resume.jsonl.
"""
import json, os, shutil, subprocess, sys, time, urllib.request

VER, MODE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PLAN = sys.argv[4] if len(sys.argv) > 4 else "resume"
BIN = {"A": r"F:\claude\b-loan2\release\inkwell.exe", "B": r"F:\claude\b-splitk\release\inkwell.exe"}[VER]
IQ3 = r"F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf"
NV = r"F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf"
REQ = r"F:\Claude\wt-splitk\docs\measurements\2026-12-20_basalt\requests"
WORK = r"F:\Claude-Data\F--GitHub-Inference\splitk\run_%s_%s_%s" % (PLAN, VER, MODE)
PORT = int(os.environ.get("CK_PORT", "8097"))
EXTRA = os.environ.get("CK_EXTRA", "").split()      # extra server arguments (step 3: none; INKWELL_PT is env)
ENV_EXTRA = json.loads(os.environ.get("CK_ENV", "{}"))
MODE_ARGS = {"precise": ["--mode", "precise", "--kv", "q8"], "fast": ["--mode", "fast"]}[MODE]

os.makedirs(OUT, exist_ok=True)
code16 = json.load(open(os.path.join(REQ, "code-16k.json"), encoding="utf-8"))
etab = json.load(open(os.path.join(REQ, "e-table-reasoning.json"), encoding="utf-8"))
text16 = code16["messages"][0]["content"]
cut = text16.rindex("\n\n\n\nList the main components")
files16, question16 = text16[:cut], text16[cut + 4:]


def body(messages):
    return {"model": "inkling", "messages": messages, "max_tokens": 128, "temperature": 0, "stream": False}


# two messages (the files, then the question), as in a conversation: the engine keeps a checkpoint before the last
# message, which a later request needs to resume (a one-message prompt has none, so nothing can be resumed: tried
# first, raw/resume_first_try)
P_A = body([{"role": "user", "content": files16}, {"role": "user", "content": question16}])
P_D = body([{"role": "user", "content": [{"type": "text", "text": files16, "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": question16}])
P_DSW = body([{"role": "user", "content": [{"type": "text", "text": files16, "cache_control": {"type": "ephemeral"}}]},
              {"role": "user", "content": etab["messages"][0]["content"]}])
P_SW = body([{"role": "user", "content": etab["messages"][0]["content"]}])

srv = None
logf = None


def start(name, cache_dir, env_more=None):
    global srv, logf
    env = {k: v for k, v in os.environ.items() if not k.startswith("INKWELL_")}
    if os.environ.get("CK_NOSPLITK") == "1":
        env["INKWELL_NO_SPLITK"] = "1"
    env.update(ENV_EXTRA)
    env.update(env_more or {})
    args = [BIN, "serve", "--port", str(PORT), *MODE_ARGS, "--model", IQ3, "--model-precise", NV, *EXTRA]
    args += ["--kv-cache-dir", cache_dir] if cache_dir else ["--kv-cache-gb", "0"]
    logf = open(os.path.join(OUT, "server_%s.log" % name), "w", encoding="utf-8")
    logf.write("# " + json.dumps({"args": args, "env": {k: v for k, v in env.items() if k.startswith("INKWELL_")}}) + "\n")
    logf.flush()
    t0 = time.time()
    srv = subprocess.Popen(args, cwd=WORK, env=env, stdout=logf, stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2).read()
            return time.time() - t0
        except Exception:
            if srv.poll() is not None:
                raise SystemExit("server exited, see server_%s.log" % name)
            time.sleep(0.5)
    raise SystemExit("server did not start")


def wait_saved(n=1, timeout=120):
    """Wait until the server log has n lines "KV saved to disk" (the save runs after the answer is sent)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        logf.flush()
        if open(logf.name, encoding="utf-8", errors="replace").read().count("KV saved to disk") >= n:
            return True
        time.sleep(0.5)
    return False


def stop():
    global srv
    srv.terminate()
    srv.wait(timeout=60)
    logf.close()
    srv = None
    time.sleep(3)


def ask(case, b, session=None):
    h = {"Content-Type": "application/json"}
    if session:
        h["X-Inkwell-Session"] = session
    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(), h)
    t0 = time.time()
    res = json.loads(urllib.request.urlopen(r, timeout=1800).read())
    dt = time.time() - t0
    json.dump(res, open(os.path.join(OUT, "answer_%s.json" % case), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    msg = res["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or "")
    line = {"ver": VER, "mode": MODE, "case": case, "seconds": round(dt, 2), "usage": res.get("usage"),
            "finish": res["choices"][0].get("finish_reason"), "text": text}
    with open(os.path.join(OUT, "resume.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(case, round(dt, 2), json.dumps(res.get("usage"))[:200], flush=True)
    return text


if os.path.isdir(WORK):
    shutil.rmtree(WORK)
os.makedirs(WORK)
shutil.copy(r"F:\GitHub\Inference\inkwell-profile.json", WORK)
c1, c2 = os.path.join(WORK, "cache1"), os.path.join(WORK, "cache2")
starts = {}
if PLAN == "port":
    # step 3: a file written with prompt chunk 512, read by a server with chunk 1024; then a cold reference at 1024
    starts["pt512"] = start("pt512", c1, {"INKWELL_PT": "512"})
    ask("p512", P_A)
    saved = {"pt512": wait_saved()}
    stop()
    files1 = sorted(os.listdir(c1))
    starts["pt1024_resume"] = start("pt1024_resume", c1, {"INKWELL_PT": "1024"})
    ask("p1024r", P_A)
    stop()
    starts["pt1024_cold"] = start("pt1024_cold", c2, {"INKWELL_PT": "1024"})
    ask("p1024", P_A)
    saved["pt1024_cold"] = wait_saved()
    stop()
    json.dump({"server_start_s": starts, "saved": saved, "cache1_after_pt512": files1, "cache1_files": sorted(os.listdir(c1)),
               "cache2_files": sorted(os.listdir(c2))}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
elif PLAN == "bad":
    # step 5: write a file, then a folder with a file of the other version and a truncated copy of this one
    starts["write"] = start("write", c1)
    ask("w", P_A)
    saved = wait_saved()
    stop()
    own = [f for f in os.listdir(c1) if f.endswith(".inkv")]
    os.makedirs(c2)
    for f in own:
        data = open(os.path.join(c1, f), "rb").read()
        open(os.path.join(c2, f), "wb").write(data[: len(data) // 2])
    old = os.environ["CK_OLD_FILE"]
    shutil.copy(old, os.path.join(c2, "old_" + os.path.basename(old)))
    before = [(f, os.path.getsize(os.path.join(c2, f))) for f in sorted(os.listdir(c2))]
    starts["bad"] = start("bad", c2)
    ask("bad1", P_A)
    ask("bad2", P_A)
    stop()
    json.dump({"server_start_s": starts, "saved": saved, "own_files": own, "c2_before": before,
               "c2_after": [(f, os.path.getsize(os.path.join(c2, f))) for f in sorted(os.listdir(c2))]},
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
else:
    starts["s1"] = start("1", c1)
    ask("a1", P_A)
    ask("a1r", P_A)
    stop()
    starts["s2"] = start("2", c1)
    ask("b", P_A)
    stop()
    starts["s3"] = start("3", c2)
    ask("a2", P_A, "s1")
    ask("sw", P_SW, "s2")
    ask("c", P_A, "s1")
    stop()
    starts["s4"] = start("4", None)
    ask("dref", P_D)
    ask("dsw", P_DSW)
    ask("d", P_D)
    stop()
    json.dump({"server_start_s": starts, "cache1_files": sorted(os.listdir(c1)), "cache2_files": sorted(os.listdir(c2))},
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
