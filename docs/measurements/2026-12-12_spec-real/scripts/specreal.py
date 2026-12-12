# Speculative decoding with prompt lookup in the server (INKWELL_SPEC), on a replayed chat of code-editing requests.
# One server per run; the same six turns in one conversation (the server keeps the session, as with a real client);
# speeds from the server's own "timings", accepted drafts from its log.
# usage: specreal.py BINARY SRC OUTDIR LABEL TEMP [ENV=VALUE ...]
#   BINARY  inkwell.exe of branch claude/spec-verify-fast
#   SRC     folder with the src/ files quoted in the prompts (loopguard.rs, vram.rs, kvdisk.rs of v0.7.4, 7536051)
#   LABEL   off | on (only a name; the speculative path is turned on by INKWELL_SPEC=8 among the ENV values)
import json, os, subprocess, sys, time, urllib.request, pathlib
binary, src, outdir, label, temp = sys.argv[1:6]
extra = dict(a.split("=", 1) for a in sys.argv[6:])
temp = float(temp)
REPO = r"F:\GitHub\Inference"   # cwd of the server: models/ is found from here
PORT = 8099
out = pathlib.Path(outdir); out.mkdir(parents=True, exist_ok=True)
stem = f"{label}_t{temp:g}_{int(time.time())}"
def f(n): return f"===== src/{n} =====\n" + (pathlib.Path(src) / n).read_text(encoding="utf-8")
turns = [
    "I'm working on Inkwell, a Rust inference engine. Here is a source file:\n\n" + f("loopguard.rs")
    + "\n\nAdd a doc comment (///) to every public item that does not have one, without changing any code. Reply with the complete updated file in one code block.",
    "In the same file, rename the method `gap` to `reset_run` everywhere (definition and uses). Reply with the complete updated file.",
    "Here is another file:\n\n" + f("vram.rs")
    + "\n\nChange `largest_ctx` so that it returns the context rounded down to a multiple of 1024 instead of the current step. Show the complete function before and after the change, then the unified diff.",
    "Write two unit tests for `largest_ctx` with the new rounding, in a #[cfg(test)] module, using only the types already in vram.rs. Show the code.",
    "Here is the disk cache code:\n\n" + f("kvdisk.rs")
    + "\n\nAdd error context to every `?` that reads or writes a file (use anyhow's `.with_context(|| ...)` with the path). Reply with the complete updated file.",
    "Now explain in about 250 words, for a new contributor, how the disk cache decides when to save a checkpoint and how it is found again.",
]
env = {k: v for k, v in os.environ.items() if not k.startswith("INKWELL_")}   # nothing left over from an earlier run
env.update(extra)
log = open(out / f"{stem}.server.log", "w", encoding="utf-8")
p = subprocess.Popen([binary, "serve", "--port", str(PORT), "--mode", "fast", "--kv", "q8", "--kv-cache-gb", "0"],
                     cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
for _ in range(600):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2); break
    except Exception:
        time.sleep(1)
recs, msgs = [], []
try:
    for i, t in enumerate(turns):
        msgs.append({"role": "user", "content": t})
        t0 = time.time()
        r = post({"messages": msgs, "max_tokens": 2000, "temperature": temp, "seed": 1})
        m = r["choices"][0]["message"]
        msgs.append({"role": "assistant", "content": m.get("content") or ""})
        u, tm = r.get("usage", {}), r.get("timings", {})
        rec = {"label": label, "temp": temp, "turn": i + 1, "seconds": round(time.time() - t0, 2),
               "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
               "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "prompt_tok_s": tm.get("prompt_per_second"), "gen_tok_s": tm.get("predicted_per_second"),
               "finish": r["choices"][0].get("finish_reason"), "env": extra,
               "reasoning": m.get("reasoning_content") or m.get("reasoning") or "", "content": m.get("content") or ""}
        recs.append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k not in ("reasoning", "content")}), flush=True)
finally:
    p.terminate(); p.wait(); log.close()
(out / f"{stem}.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
