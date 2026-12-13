# #60 console on the Mac: functional check and cost. usage (from the repository folder):
#   python3 console.py check KV     server with --kv KV (default: no --kv): console page, expert map (prompt and generation), token path,
#                                   token-by-token mode with 5 alternatives, KV label, Apple GPU panel
#   python3 console.py cost         fast mode, --kv mix --ctx 32768, same prompt, 256 tokens, 3 runs (+1 warm-up) for
#                                   closed / open cumulative / open token by token (no pause) / closed again
# The server listens on 127.0.0.1 only; it is stopped at the end.
import json, os, subprocess, sys, threading, time, urllib.request
D = "docs/measurements/2026-12-13_v0.8-mac-m5/console"
BIN = "./target/release/inkwell"
MODEL = "models/Inkling-2-Mini-UD-IQ3_XXS.gguf"
PORT = 8096
BASE = f"http://127.0.0.1:{PORT}"
DOC = open("docs/storia.md", encoding="utf-8").read()[:4000]


def get(path):
    return json.load(urllib.request.urlopen(BASE + path, timeout=60))


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def start(name, args):
    cmd = [BIN, "serve", "--host", "127.0.0.1", "--port", str(PORT), "--mode", "fast", "--model", MODEL,
           "--kv-cache-gb", "0"] + args
    open(f"{D}/{name}.cmd", "w").write(" ".join(cmd) + "\n")
    p = subprocess.Popen(["caffeinate", "-i"] + cmd, stdout=open(f"{D}/{name}.server.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            urllib.request.urlopen(BASE + "/v1/models", timeout=2)
            return p
        except Exception:
            if p.poll() is not None:
                raise SystemExit(f"server exited, see {D}/{name}.server.log")
            time.sleep(1)
    raise SystemExit("server not ready")


def gen(tag, n=256):
    body = {"model": "inkling-2-mini-fast", "max_tokens": n, "temperature": 0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"Run {tag}. Summarize this text in detail.\n\n{DOC}"}]}
    r = post("/v1/chat/completions", body)
    t = r.get("timings", {})
    return t.get("predicted_per_second"), t.get("prompt_per_second"), r.get("usage", {})


def check(kv):
    name = f"check-{kv}"
    p = start(name, ([] if kv == "default" else ["--kv", kv]) + ["--ctx", "32768"])
    out = {"kv_arg": kv}
    try:
        page = urllib.request.urlopen(BASE + "/console", timeout=10).read().decode()
        out["console_page_bytes"] = len(page)
        # open the console (the page polls every second), cumulative view
        post("/v1/inkwell/console", {"mode": "cumulative", "delay_ms": 0, "reset": True})
        s = get("/v1/inkwell/telemetry?since=0")
        stop = threading.Event()
        def poll():
            while not stop.is_set():
                try: get("/v1/inkwell/telemetry?since=0")
                except Exception: pass
                time.sleep(1)
        threading.Thread(target=poll, daemon=True).start()
        time.sleep(2)
        gen("check-cumulative", 64)
        s = get("/v1/inkwell/telemetry?since=0")
        rt = s["routing"]
        pre = sum(map(sum, rt["request_prefill"])); dec = sum(map(sum, rt["request_decode"]))
        toks = s["tokens"]
        out["memory_kv_type"] = s["memory"]["kv_type"]
        out["memory"] = {k: s["memory"][k] for k in ("vram_used", "kv_reserved", "kv_per_token", "weights_read_per_token")}
        out["gpu"] = s["gpu"]
        out["visits"] = len(s["model"]["visits"])
        out["expert_map_prompt_assignments"] = pre
        out["expert_map_generation_assignments"] = dec
        out["expert_map_layers_with_prompt_routing"] = sum(1 for r in rt["request_prefill"] if sum(r))
        out["cumulative_tokens_traced"] = len(toks)
        out["token_path_ids_per_token"] = len(toks[-1]["ids"]) if toks else 0
        out["token_path_weights_per_token"] = len(toks[-1]["w"]) if toks else 0
        out["cumulative_alts_example"] = toks[-1]["alts"] if toks else None
        out["last_request"] = s["requests"][-1] if s["requests"] else None
        # token-by-token view: the next-token candidates
        post("/v1/inkwell/console", {"mode": "token", "delay_ms": 0, "reset": True})
        time.sleep(2)
        gen("check-token", 32)
        s = get("/v1/inkwell/telemetry?since=0")
        toks = s["tokens"]
        out["token_mode_tokens"] = len(toks)
        out["token_mode_alts_counts"] = sorted({len(t["alts"]) for t in toks})
        out["token_mode_example"] = toks[3] if len(toks) > 3 else None
        stop.set()
    finally:
        p.terminate(); p.wait(60)
    json.dump(out, open(f"{D}/{name}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False)[:3000])


def cost():
    p = start("cost", ["--kv", "mix", "--ctx", "32768"])
    OUT = f"{D}/cost.jsonl"
    polling = threading.Event()
    def poller():
        since = 0
        while True:
            if polling.is_set():
                try:
                    s = get(f"/v1/inkwell/telemetry?since={since}")
                    since = s.get("last_token_seq", since) or since
                except Exception:
                    pass
            time.sleep(1.0)
    threading.Thread(target=poller, daemon=True).start()
    try:
        for mode in ["closed", "cumulative", "token", "closed2"]:
            if mode.startswith("closed"):
                polling.clear()
                time.sleep(8)  # the server counts a console as open for 5 s after the last poll
                post("/v1/inkwell/console", {"mode": "cumulative", "delay_ms": 0, "reset": True})
            else:
                post("/v1/inkwell/console", {"mode": mode, "delay_ms": 0, "reset": True})
                polling.set()
                time.sleep(3)
            gen(f"{mode}-warmup")
            for r in range(3):
                g, pp, u = gen(f"{mode}-{r}")
                rec = {"mode": mode, "run": r + 1, "gen_tok_s": g, "prompt_tok_s": pp,
                       "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}
                print(json.dumps(rec), flush=True)
                open(OUT, "a").write(json.dumps(rec) + "\n")
        polling.clear()
    finally:
        p.terminate(); p.wait(60)


if __name__ == "__main__":
    check(sys.argv[2]) if sys.argv[1] == "check" else cost()
