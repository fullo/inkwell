"""Copy of docs/measurements/2026-12-13_sessions/scripts/sessions.py for the 2026-12-21 checkpoint-ring A/B, with one
change: since 0.8 the save runs after the answer is sent, so stage `sizes` waits for every "KV saved to disk" line
before it stops the writing server, and records those lines (record label "<kv>-saves"). Original docstring below.

Measurements for issue #79 (agent runtime, several sessions): suspend, resume by size, N projects, failures.

Windows only (TELETRAN-1). Standard library only. Starts and stops `inkwell serve` by itself, one at a time.

  python sessions.py --bin F:\\...\\inkwell.exe --model F:\\...\\IQ3.gguf --corpus <dir of text files> --out <raw dir> [stages]

Stages: sizes  switch  fail  (default: all three, in this order). A stage already done (file done_<stage>) is skipped.

What is measured, and where the number comes from:
- suspend time: the server log line "KV saved to disk: N tokens, k checkpoints, X s" (dump of the KV rows to host
  memory + write of the file; the answer is sent to the client only after it, see src/server.rs);
- resume time: the log line "KV from disk: N tokens in X s", plus the client time of the whole request;
- cold read: the same file read once with FILE_FLAG_NO_BUFFERING (no Windows file cache), the lower bound of a resume
  after a reboot;
- RAM: private bytes of the server process, sampled every 100 ms (GetProcessMemoryInfo), peak per request;
- disk: size of each .inkv file and of the whole folder.
"""
import argparse, ctypes, ctypes.wintypes as wt, hashlib, json, os, random, re, shutil, subprocess, sys, threading, time
import urllib.request, urllib.error

QUESTIONS = ["In one sentence, what is the main purpose of the code above?",
             "Name one function defined above and say what it does, in one sentence.",
             "In one sentence, which file above looks the most complex, and why?",
             "In one sentence, is there any error handling above?",
             "In one sentence, what would you test first in the code above?"]

# ---------------------------------------------------------------- Windows helpers
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)


class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


class MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD), ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64), ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64), ("ullAvailExtendedVirtual", ctypes.c_uint64)]


def avail_phys():
    m = MEMSTAT(); m.dwLength = ctypes.sizeof(m); k32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ullAvailPhys


def proc_mem(pid):
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        c = PMC(); c.cb = ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return None
        return {"private": c.PrivateUsage, "ws": c.WorkingSetSize, "peak_ws": c.PeakWorkingSetSize}
    finally:
        k32.CloseHandle(h)


class Sampler:
    """Peak private bytes and working set of a process while a request runs."""
    def __init__(self, pid):
        self.pid, self.peak_priv, self.peak_ws, self.min_avail, self.stop = pid, 0, 0, avail_phys(), False
        self.t = threading.Thread(target=self.run, daemon=True); self.t.start()

    def run(self):
        while not self.stop:
            m = proc_mem(self.pid)
            if m:
                self.peak_priv = max(self.peak_priv, m["private"]); self.peak_ws = max(self.peak_ws, m["ws"])
            self.min_avail = min(self.min_avail, avail_phys())
            time.sleep(0.1)

    def done(self):
        self.stop = True; self.t.join()
        return {"peak_private_bytes": self.peak_priv, "peak_working_set_bytes": self.peak_ws, "min_avail_phys_bytes": self.min_avail}


def cold_read(path):
    """Read a file once without the Windows file cache: seconds and MB/s."""
    GENERIC_READ, OPEN_EXISTING, NO_BUFFERING, SEQ = 0x80000000, 3, 0x20000000, 0x08000000
    k32.CreateFileW.restype = wt.HANDLE
    h = k32.CreateFileW(str(path), GENERIC_READ, 1, None, OPEN_EXISTING, NO_BUFFERING | SEQ, None)
    if h in (None, wt.HANDLE(-1).value):
        return {"error": f"CreateFileW {ctypes.get_last_error()}"}
    size = 64 << 20
    k32.VirtualAlloc.restype = ctypes.c_void_p
    buf = k32.VirtualAlloc(None, size, 0x3000, 0x04)  # page aligned
    got, n = 0, wt.DWORD(0)
    t = time.perf_counter()
    try:
        while True:
            if not k32.ReadFile(h, ctypes.c_void_p(buf), size, ctypes.byref(n), None):
                return {"error": f"ReadFile {ctypes.get_last_error()}"}
            if n.value == 0:
                break
            got += n.value
    finally:
        k32.CloseHandle(h); k32.VirtualFree(ctypes.c_void_p(buf), 0, 0x8000)
    s = time.perf_counter() - t
    return {"seconds": round(s, 3), "bytes": got, "mb_per_s": round(got / 1e6 / s, 1)}


def gpu_others():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        return out, int(used.split()[0])
    except Exception as e:  # noqa
        return f"nvidia-smi failed: {e}", -1


# ---------------------------------------------------------------- server
class Server:
    def __init__(self, a, name, kv, cache_dir, extra=()):
        self.a, self.name = a, name
        self.log = os.path.join(a.out, name + ".log")
        apps, used = gpu_others()
        if any(x in apps.lower() for x in ("inkwell", "llama", "ollama")) or used > 2600:
            sys.exit(f"STOP: GPU busy ({used} MiB used; {apps})")
        self.cmd = [a.bin, "serve", "--model", a.model, "--mode", "fast", "--kv", kv, "--ctx", str(a.ctx),
                    "--port", str(a.port), "--kv-cache-dir", cache_dir, "--kv-cache-gb", str(a.cache_gb), *extra]
        with open(os.path.join(a.out, name + ".cmd"), "w") as f:
            f.write(json.dumps({"cmd": self.cmd, "vram_used_mib_before": used, "gpu_apps": apps, "start_utc": time.strftime("%FT%TZ", time.gmtime())}) + "\n")
        self.fh = open(self.log, "w", encoding="utf-8", errors="replace")
        t = time.perf_counter()
        self.p = subprocess.Popen(self.cmd, stdout=self.fh, stderr=subprocess.STDOUT)
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2).read(); break
            except Exception:
                if self.p.poll() is not None:
                    raise RuntimeError(f"server exited, see {self.log}")
                if time.perf_counter() - t > 900:
                    raise RuntimeError("server did not start")
                time.sleep(0.2)
        self.start_s = round(time.perf_counter() - t, 2)

    def lines(self):
        self.fh.flush()
        with open(self.log, encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()

    def alive(self):
        return self.p.poll() is None

    def stop(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait(); self.fh.close(); time.sleep(5)


def post(a, path, body, timeout=3600, session=None):
    hdr = {"Content-Type": "application/json"}
    if session:
        hdr["X-Inkwell-Session"] = session
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), hdr)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {"error_body": e.read().decode("utf-8", "replace")[:2000]}
    except Exception as e:  # connection reset, server died
        return -1, {"error": repr(e)[:2000]}


def chat(a, srv, messages, label, session=None):
    """One request; returns client time, usage, the log lines it produced and the RAM peak."""
    n0 = len(srv.lines())
    smp = Sampler(srv.p.pid)
    t = time.perf_counter()
    st, r = post(a, "/v1/chat/completions", {"model": "inkling", "messages": messages, "max_tokens": 24, "temperature": 0, "seed": 1}, session=session)
    s = round(time.perf_counter() - t, 2)
    mem = smp.done()
    new = srv.lines()[n0:]
    saved = [l for l in new if l.startswith("KV saved to disk")]
    suspended = [l for l in new if " suspended in " in l]
    loaded = [l for l in new if l.startswith("KV from disk")]
    m_s = re.search(r"KV saved to disk: (\d+) tokens, (\d+) checkpoints, ([\d.]+)s", saved[-1]) if saved else None
    m_l = re.search(r"KV from disk: (\d+) tokens in ([\d.]+)s", loaded[-1]) if loaded else None
    u = r.get("usage", {}) if isinstance(r, dict) else {}
    ans = r["choices"][0]["message"].get("content", "") if st == 200 and r.get("choices") else ""
    # the model thinks first: with max_tokens 24 the text is in reasoning_content (src/server.rs), content stays empty
    reasoning = r["choices"][0]["message"].get("reasoning_content", "") if st == 200 and r.get("choices") else ""
    return {"label": label, "http": st, "client_s": s, "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "save": {"tokens": int(m_s[1]), "ckpts": int(m_s[2]), "seconds": float(m_s[3])} if m_s else None,
            "load": {"tokens": int(m_l[1]), "seconds": float(m_l[2])} if m_l else None,
            "suspended": suspended, "queue_s": u.get("inkwell_queue_s"), "answer": ans, "reasoning": reasoning, "error": None if st == 200 else r, "server_alive": srv.alive(),
            "log_tail": new[-6:], **mem}


# ---------------------------------------------------------------- texts
class Corpus:
    def __init__(self, d):
        files = []
        for root, _, fs in os.walk(d):
            for f in fs:
                if f.endswith((".c", ".cpp", ".h", ".hpp", ".py", ".md", ".txt", ".cu", ".rs")):
                    files.append(os.path.join(root, f))
        files.sort()
        parts = []
        for p in files:
            try:
                t = open(p, encoding="utf-8").read()
            except Exception:
                continue
            parts.append(f"\n===== {os.path.relpath(p, d)} =====\n{t}")
        self.text, self.pos = "".join(parts), 0
        self.sha = hashlib.sha256(self.text.encode()).hexdigest()[:16]

    def take(self, chars):
        if self.pos + chars > len(self.text):
            raise RuntimeError("corpus too small")
        t = self.text[self.pos:self.pos + chars]; self.pos += chars; return t


def doc_of(a, corpus, tokens, ratio):
    """A document of about `tokens` tokens (counted by the server), disjoint from every other one."""
    t = corpus.take(int(tokens * ratio))
    st, r = post(a, "/v1/messages/count_tokens", {"model": "inkling", "messages": [{"role": "user", "content": t}]})
    n = r.get("input_tokens") if st == 200 else None
    return t, n


def conv(doc, turns):
    """Document, an acknowledgement, then the turns: [(question, answer or None)]; the last question is open."""
    m = [{"role": "user", "content": "Read these files, I will ask questions about them.\n" + doc}, {"role": "assistant", "content": "I have read them."}]
    for q, ans in turns:
        m.append({"role": "user", "content": q})
        if ans is not None:
            m.append({"role": "assistant", "content": ans})
    return m


def rec(a, f, d):
    d["utc"] = time.strftime("%FT%TZ", time.gmtime())
    with open(os.path.join(a.out, f), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(json.dumps({k: d.get(k) for k in ("stage", "label", "http", "client_s", "prompt_tokens", "cached_tokens", "save", "load")}), flush=True)


def files_of(d):
    return sorted((f, os.path.getsize(os.path.join(d, f))) for f in os.listdir(d)) if os.path.isdir(d) else []


def calibrate(a, srv, corpus):
    sample = corpus.text[-400_000:]  # the end of the corpus, never used for a document
    st, r = post(a, "/v1/messages/count_tokens", {"model": "inkling", "messages": [{"role": "user", "content": sample}]})
    return len(sample) / r["input_tokens"]


# ---------------------------------------------------------------- stages
def stage_sizes(a, corpus, ratio):
    """1-2: suspend (write) and resume (read) time by KV size, q8 and q4, three restarts."""
    sizes = [int(x) for x in a.sizes.split(",")]
    docs = [doc_of(a, corpus, s, ratio) for s in sizes]  # same texts for q8 and q4
    rec(a, "sizes.jsonl", {"stage": "sizes", "label": "docs", "target": sizes, "counted": [d[1] for d in docs], "chars_per_token": ratio})
    for kv in ("q8", "q4"):
        cd = os.path.join(a.work, f"cache_sizes_{kv}"); shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd)
        srv = Server(a, f"sizes_{kv}_write", kv, cd)
        for s, (t, n) in zip(sizes, docs):
            r = chat(a, srv, conv(t, [(QUESTIONS[0], None)]), f"{kv}-{s}-first")
            before = set(f for f, _ in files_of(cd))
            r.update(stage="sizes", kv=kv, size=s, files=files_of(cd), server_start_s=srv.start_s)
            rec(a, "sizes.jsonl", r)
        t0 = time.time()
        while time.time() - t0 < 600 and sum(l.startswith("KV saved to disk") for l in srv.lines()) < len(sizes):
            time.sleep(0.5)
        rec(a, "sizes.jsonl", {"stage": "sizes", "label": f"{kv}-saves", "kv": kv, "files": files_of(cd),
                               "saves": [l for l in srv.lines() if l.startswith("KV saved to disk")]})
        srv.stop()
        for rep in range(1, a.reps + 1):
            srv = Server(a, f"sizes_{kv}_read{rep}", kv, cd)
            order = sizes[rep - 1:] + sizes[:rep - 1]  # rotated, so no size is always first after the start
            for s in order:
                t = docs[sizes.index(s)][0]
                r = chat(a, srv, conv(t, [(QUESTIONS[rep % len(QUESTIONS)], None)]), f"{kv}-{s}-resume{rep}")
                r.update(stage="sizes", kv=kv, size=s, rep=rep, server_start_s=srv.start_s)
                rec(a, "sizes.jsonl", r)
            srv.stop()
        for f, b in files_of(cd):
            if f.endswith(".inkv"):
                rec(a, "sizes.jsonl", {"stage": "sizes", "label": f"{kv}-cold-read", "kv": kv, "file": f, "bytes": b, "cold": cold_read(os.path.join(cd, f))})
        if not a.keep:
            shutil.rmtree(cd, ignore_errors=True)


def stage_switch(a, corpus, ratio):
    """3: three projects open in the same period, switched turn after turn (A B C A B C ...), KV q8."""
    cd = os.path.join(a.work, "cache_switch"); shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd)
    projects = {p: doc_of(a, corpus, a.switch_tokens, ratio)[0] for p in "ABC"}
    hist = {p: [] for p in "ABC"}
    srv = Server(a, "switch", "q8", cd)
    for turn in range(a.switch_turns):
        for p in "ABC":
            q = QUESTIONS[turn % len(QUESTIONS)]
            r = chat(a, srv, conv(projects[p], hist[p] + [(q, None)]), f"{p}{turn + 1}")
            hist[p].append((q, r["answer"] or "(no answer)"))
            fl = files_of(cd)
            r.update(stage="switch", project=p, turn=turn + 1, files=fl, disk_bytes=sum(b for _, b in fl),
                     process_now=proc_mem(srv.p.pid), avail_phys_now=avail_phys())
            rec(a, "switch.jsonl", r)
    srv.stop()
    if not a.keep:
        shutil.rmtree(cd, ignore_errors=True)


def stage_switch_named(a, corpus, ratio):
    """3b (after #79): three named projects, every turn carries ~turn_tokens of new text (like a tool result)."""
    cd = os.path.join(a.work, "cache_switch_named"); shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd)
    projects = {p: doc_of(a, corpus, a.switch_tokens, ratio)[0] for p in "ABC"}
    hist = {p: [] for p in "ABC"}
    srv = Server(a, "switch_named", "q8", cd)
    for turn in range(a.switch_turns):
        for p in "ABC":
            q = "Tool output:\n" + corpus.take(int(a.turn_tokens * ratio)) + "\n" + QUESTIONS[turn % len(QUESTIONS)]
            r = chat(a, srv, conv(projects[p], hist[p] + [(q, None)]), f"{p}{turn + 1}", session=f"project-{p}")
            hist[p].append((q, r["answer"] or "(no answer)"))
            fl = files_of(cd)
            r.update(stage="switch_named", project=p, turn=turn + 1, files=fl, disk_bytes=sum(b for _, b in fl),
                     process_now=proc_mem(srv.p.pid), avail_phys_now=avail_phys())
            rec(a, "switch_named.jsonl", r)
    srv.stop()
    if not a.keep:
        shutil.rmtree(cd, ignore_errors=True)


def stage_fail(a, corpus, ratio):
    """4: resume with an incompatible, cut, damaged file; server killed while saving and while loading."""
    base = os.path.join(a.work, "cache_fail_base"); shutil.rmtree(base, ignore_errors=True); os.makedirs(base)
    t, n = doc_of(a, corpus, a.fail_tokens, ratio)
    big, _ = doc_of(a, corpus, a.kill_tokens, ratio)
    srv = Server(a, "fail_ref", "q8", base)
    ref1 = chat(a, srv, conv(t, [(QUESTIONS[0], None)]), "ref-first"); ref1["stage"] = "fail"; rec(a, "fail.jsonl", ref1)
    srv.stop()
    srv = Server(a, "fail_ref2", "q8", base)
    ref2 = chat(a, srv, conv(t, [(QUESTIONS[1], None)]), "ref-resume"); ref2["stage"] = "fail"; rec(a, "fail.jsonl", ref2)
    srv.stop()
    inkv = [f for f, _ in files_of(base) if f.endswith(".inkv")][0]

    def case(name, kv, mutate):
        d = os.path.join(a.work, f"cache_fail_{name}"); shutil.rmtree(d, ignore_errors=True); shutil.copytree(base, d)
        info = mutate(os.path.join(d, inkv)) if mutate else None
        try:
            s = Server(a, f"fail_{name}", kv, d)
        except Exception as e:
            rec(a, "fail.jsonl", {"stage": "fail", "label": name, "start_error": repr(e), "mutation": info}); return
        start_lines = [l for l in s.lines() if "disk KV cache" in l]
        r = chat(a, s, conv(t, [(QUESTIONS[1], None)]), name)
        r.update(stage="fail", mutation=info, startup=start_lines, same_answer_as_ref=((r["answer"], r["reasoning"]) == (ref2["answer"], ref2["reasoning"])))
        if s.alive():
            r2 = chat(a, s, conv(t, [(QUESTIONS[2], None)]), name + "-next")
            r["next_request"] = {k: r2[k] for k in ("http", "client_s", "cached_tokens", "load", "error", "server_alive")}
        r["files_after"] = files_of(d)
        s.stop(); rec(a, "fail.jsonl", r)
        if not a.keep:
            shutil.rmtree(d, ignore_errors=True)

    def cut(p):
        sz = os.path.getsize(p)
        with open(p, "r+b") as f:
            f.truncate(sz // 2)
        return {"what": "cut at half", "bytes_before": sz, "bytes_after": sz // 2}

    def flip_rows(p):
        sz = os.path.getsize(p)
        with open(p, "rb") as f:
            f.seek(8); hl = int.from_bytes(f.read(4), "little"); head = json.loads(f.read(hl).decode().strip())
        rows_off = head["rows_off"]; end = head["ckpts"][0][1] if head["ckpts"] else sz
        rng = random.Random(79); offs = sorted(rng.randrange(rows_off, end) for _ in range(4096))
        with open(p, "r+b") as f:
            for o in offs:
                f.seek(o); b = f.read(1); f.seek(o); f.write(bytes([b[0] ^ 0xFF]))
        return {"what": "4096 bytes inverted in the KV rows", "rows": [rows_off, end]}

    def short_ckpt(p):
        with open(p, "rb") as f:
            f.seek(8); hl = int.from_bytes(f.read(4), "little"); raw = f.read(hl)
        head = json.loads(raw.decode().strip())
        old = [list(c) for c in head["ckpts"]]
        for c in head["ckpts"]:
            c[2] = c[2] // 2
        nb = json.dumps(head).encode()
        assert len(nb) <= hl
        with open(p, "r+b") as f:
            f.seek(12); f.write(nb.ljust(hl, b" "))
        return {"what": "checkpoint lengths halved in the header", "before": old, "after": head["ckpts"]}

    case("incompatible_q4", "q4", None)
    case("cut_half", "q8", cut)
    case("rows_damaged", "q8", flip_rows)
    case("ckpt_short", "q8", short_ckpt)

    # killed while saving: the server is killed as soon as the .tmp file appears
    d = os.path.join(a.work, "cache_fail_kill_save"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    s = Server(a, "fail_kill_save", "q8", d)
    res = {}
    th = threading.Thread(target=lambda: res.update(r=post(a, "/v1/chat/completions", {"model": "inkling", "messages": conv(big, [(QUESTIONS[0], None)]), "max_tokens": 8, "temperature": 0})), daemon=True)
    th.start(); seen = None; t0 = time.perf_counter()
    while time.perf_counter() - t0 < 1800 and seen is None:
        tmp = [f for f in os.listdir(d) if f.endswith(".tmp")]
        if tmp:
            time.sleep(0.5); seen = files_of(d); s.p.kill()
        time.sleep(0.05)
    th.join(30); s.stop()
    s = Server(a, "fail_kill_save_restart", "q8", d)
    r = chat(a, s, conv(big, [(QUESTIONS[1], None)]), "kill_save-restart")
    r.update(stage="fail", files_at_kill=seen, startup=[l for l in s.lines() if "disk KV cache" in l], files_after=files_of(d))
    s.stop(); rec(a, "fail.jsonl", r)

    # killed while loading: a resume request, the server killed 0.3 s after the request is sent
    d = os.path.join(a.work, "cache_fail_kill_load"); shutil.rmtree(d, ignore_errors=True); shutil.copytree(base, d)
    s = Server(a, "fail_kill_load", "q8", d)
    th = threading.Thread(target=lambda: post(a, "/v1/chat/completions", {"model": "inkling", "messages": conv(t, [(QUESTIONS[2], None)]), "max_tokens": 8, "temperature": 0}), daemon=True)
    th.start(); time.sleep(0.3); s.p.kill(); th.join(30); s.stop()
    s = Server(a, "fail_kill_load_restart", "q8", d)
    r = chat(a, s, conv(t, [(QUESTIONS[1], None)]), "kill_load-restart")
    r.update(stage="fail", same_answer_as_ref=((r["answer"], r["reasoning"]) == (ref2["answer"], ref2["reasoning"])), files_after=files_of(d))
    s.stop(); rec(a, "fail.jsonl", r)
    if not a.keep:
        for x in ("base", "kill_save", "kill_load"):
            shutil.rmtree(os.path.join(a.work, f"cache_fail_{x}"), ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True); ap.add_argument("--model", required=True); ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--work", required=True, help="folder for the cache files (not in git)")
    ap.add_argument("--port", type=int, default=8087); ap.add_argument("--ctx", type=int, default=140000)
    ap.add_argument("--cache-gb", type=float, default=40); ap.add_argument("--sizes", default="16384,32768,65536,98304,131072")
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--switch-tokens", type=int, default=65536)
    ap.add_argument("--switch-turns", type=int, default=3); ap.add_argument("--fail-tokens", type=int, default=16384)
    ap.add_argument("--kill-tokens", type=int, default=65536); ap.add_argument("--turn-tokens", type=int, default=3000); ap.add_argument("--keep", action="store_true")
    ap.add_argument("stages", nargs="*", default=["sizes", "switch", "fail"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    corpus = Corpus(a.corpus)
    h = hashlib.sha256()
    with open(a.bin, "rb") as f:
        h.update(f.read())
    apps, used = gpu_others()
    env = {"bin": a.bin, "bin_sha256": h.hexdigest(), "model": a.model, "corpus": a.corpus, "corpus_chars": len(corpus.text),
           "corpus_sha256_16": corpus.sha, "args": vars(a), "gpu_apps": apps, "vram_used_mib": used,
           "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
           "avail_phys_bytes": avail_phys(), "utc": time.strftime("%FT%TZ", time.gmtime())}
    with open(os.path.join(a.out, "env.json"), "w") as f:
        json.dump(env, f, indent=1)
    # calibrate characters per token once, with a short-lived server
    cd = os.path.join(a.work, "cache_calib"); os.makedirs(cd, exist_ok=True)
    s = Server(a, "calibrate", "q8", cd); ratio = calibrate(a, s, corpus); s.stop()
    for st in a.stages:
        done = os.path.join(a.out, f"done_{st}")
        if os.path.exists(done):
            continue
        {"sizes": stage_sizes, "switch": stage_switch, "switch_named": stage_switch_named, "fail": stage_fail}[st](a, corpus, ratio)
        open(done, "w").close()


if __name__ == "__main__":
    main()
