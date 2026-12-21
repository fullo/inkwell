#!/usr/bin/env python3
"""Send one task to a local Inkwell and keep what it answers. Standard library only (Python 3.9+), macOS, Linux, Windows.

    python3 ask.py [BRIEF.md | -] [--context FILE ...] [--files-to DIR | --write PATH] [--log run.jsonl]
                   [--session NAME] [--effort low|medium|high] [--max-tokens N] [--temperature T] [--system FILE]

- BRIEF.md is the task: plain words, decisions already taken, numbered acceptance criteria. Without it, or with "-",
  the brief is read from standard input (UTF-8), so a heredoc works.
- --context FILE... (or --file FILE, repeatable): files added after the brief as "EXISTING FILE: path" blocks.
- --files-to DIR: the answer is expected as blocks "FILE: path" + one fenced block each; every block is written
  under DIR (paths that leave DIR are skipped).
- --write PATH: the answer is expected as ONE fenced block, the whole new content of PATH, which is written there.
  Without --files-to and --write the answer goes to stdout.
- The stable part (system prompt) carries cache_control, so Inkwell keeps a checkpoint after it.
- Every request carries X-Inkwell-Session (default: name of the current folder + 6 hex of its path; "off" sends none).
- A stop of the loop guard (usage.inkwell_stop_reason == "loop") is resumed once with a short user message,
  same reasoning effort (changing it makes Inkwell read the whole prompt again).
- Files are read and written as UTF-8 with "\n" line ends, on every system; stdout and stderr are UTF-8 too
  (on Windows the console code page turned "·" into "Â·").
Environment: INKWELL_URL (default http://127.0.0.1:8085), INKWELL_MODEL (default inkling-2-mini), INKWELL_API_KEY,
INKWELL_SESSION, INKWELL_LOG (default for --log), INKWELL_TIMEOUT (seconds per request, default 7200).
Exit code: 0 answer kept, 2 cut by length or loop after the resume (or nothing to write), 1 error.
"""
import argparse, hashlib, json, os, re, sys, time, urllib.request

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

DEFAULT_SYSTEM = (
    "You write complete, working results: no placeholders, no TODO, nothing left to the reader. "
    "You have no tools and no file access: everything you need is in this message. "
    "When you write files, put a line 'FILE: relative/path' and right below it the whole content in one fenced "
    "code block; outside the blocks write at most a few lines of notes.")

RESUME = "Stop re-checking and answer now with what you already have: write the complete result."


def session_name(cwd):
    full = os.path.realpath(cwd)
    h = hashlib.sha1(full.lower().encode()).hexdigest()[:6]
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", os.path.basename(full)).strip("-")[:57] or "project"
    return f"{base}-{h}"


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def write_text(path, text):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text if text.endswith("\n") else text + "\n")


def shown_path(f, root):
    try:
        rel = os.path.relpath(f, root)
    except ValueError:  # Windows: another drive
        rel = f
    return rel.replace(os.sep, "/")


def post(url, body, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("brief", nargs="?", default="-")
    p.add_argument("--context", nargs="*", default=[])
    p.add_argument("--file", action="append", default=[])
    out = p.add_mutually_exclusive_group()
    out.add_argument("--files-to")
    out.add_argument("--write")
    p.add_argument("--log", default=os.environ.get("INKWELL_LOG"))
    p.add_argument("--system")
    p.add_argument("--session", default=os.environ.get("INKWELL_SESSION"))
    p.add_argument("--url", default=os.environ.get("INKWELL_URL", "http://127.0.0.1:8085"))
    p.add_argument("--model", default=os.environ.get("INKWELL_MODEL", "inkling-2-mini"))
    p.add_argument("--effort", default="low")
    p.add_argument("--max-tokens", type=int, default=32000)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--timeout", type=float, default=float(os.environ.get("INKWELL_TIMEOUT", "7200")))
    a = p.parse_args()

    system = read_text(a.system) if a.system else DEFAULT_SYSTEM
    user = sys.stdin.buffer.read().decode("utf-8") if a.brief == "-" else read_text(a.brief)
    root = a.files_to or "."
    for f in a.context + a.file:
        user += f"\n\nEXISTING FILE: {shown_path(f, root)}\n```\n{read_text(f)}\n```"
    if a.write:
        user += (f"\n\nAnswer with the complete new content of `{shown_path(a.write, '.')}` in ONE fenced code "
                 "block, nothing else.")

    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer " + os.environ.get("INKWELL_API_KEY", "inkwell")}
    sess = a.session or session_name(os.getcwd())
    if sess.lower() != "off":
        headers["X-Inkwell-Session"] = sess

    messages = [{"role": "system", "content": system, "cache_control": {"type": "ephemeral"}},
                {"role": "user", "content": user}]
    body = {"model": a.model, "messages": messages, "temperature": a.temperature,
            "max_tokens": a.max_tokens, "reasoning_effort": a.effort}
    url = a.url.rstrip("/") + "/v1/chat/completions"

    t = time.time()
    v = post(url, body, headers, a.timeout)
    resumed = False
    usage = v.get("usage", {})
    msg = v["choices"][0]["message"]
    if usage.get("inkwell_stop_reason") == "loop":
        # resume once, same effort: the conversation so far + a short nudge
        body["messages"] = messages + [{"role": "assistant", "content": msg.get("content") or ""},
                                       {"role": "user", "content": RESUME}]
        v = post(url, body, headers, a.timeout)
        resumed = True
        usage = v.get("usage", {})
        msg = v["choices"][0]["message"]
    dt = time.time() - t
    text = msg.get("content") or ""
    fin = v["choices"][0].get("finish_reason")
    stop = usage.get("inkwell_stop_reason") or fin

    written = []
    if a.files_to:
        rootabs = os.path.abspath(a.files_to)
        for path, code in re.findall(r"FILE:\s*`?([^\s`*]+)`?\**\s*\n+```[^\n]*\n(.*?)\n```", text, re.S):
            dest = os.path.abspath(os.path.join(rootabs, path))
            if not dest.startswith(rootabs + os.sep):
                print("skip (outside root):", path, file=sys.stderr)
                continue
            write_text(dest, code)
            written.append(path)
    elif a.write:
        blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.S)
        if len(blocks) == 1:
            write_text(a.write, blocks[0])
            written.append(a.write)
        else:
            print(text)
            print(f"[inkwell] expected one code block, got {len(blocks)}: nothing written", file=sys.stderr)
    else:
        print(text)

    if a.log:
        with open(a.log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"brief": a.brief, "session": sess, "seconds": round(dt, 1), "finish": fin,
                                 "stop": stop, "resumed": resumed, "usage": usage, "files": written,
                                 "prompt": user, "answer": text,
                                 "reasoning": msg.get("reasoning_content") or ""}, ensure_ascii=False) + "\n")
    name = "stdin" if a.brief == "-" else os.path.basename(a.brief)
    print(f"[inkwell] {name} {dt:.0f}s stop={stop} resumed={resumed} "
          f"tokens={usage.get('completion_tokens')} cached={usage.get('prompt_tokens_details', {}).get('cached_tokens')} "
          f"files={written}", file=sys.stderr)
    if stop in ("length", "loop") or ((a.files_to or a.write) and not written):
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # network, JSON, file errors
        print(f"[inkwell] error: {e}", file=sys.stderr)
        sys.exit(1)
