#!/usr/bin/env python3
"""Ask Inkling (through Inkwell) to write code. Reconstructed on 21/12 for tests/regress-codegen: the original skill
lives in the Mac repo (.claude/skills/inkwell) and was not on this PC.

  python ask.py [--file PATH ...] [--write PATH] [--max-tokens N] < prompt.txt
  python ask.py --prompt "text" ...

--file     adds the file's content to the request (path + fenced block), repeatable
--write    writes the single fenced code block of the answer to PATH (the whole file); without it the answer is printed
Environment: INKWELL_URL (default http://127.0.0.1:8085), INKWELL_MODEL (default inkling-2-mini-fast),
RG_ASK_LOG (optional jsonl: one line per call with the usage block).
"""
import argparse, json, os, re, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--file", action="append", default=[])
ap.add_argument("--write")
ap.add_argument("--prompt")
ap.add_argument("--max-tokens", type=int, default=16000)
a = ap.parse_args()

# stdin and stdout as UTF-8: on Windows the default code page turned "·" into "Â·" (c1 run of 21/12)
sys.stdout.reconfigure(encoding="utf-8")
prompt = a.prompt if a.prompt is not None else sys.stdin.buffer.read().decode("utf-8")
parts = []
for f in a.file:
    with open(f, encoding="utf-8") as h:
        parts.append(f"File `{f}`:\n```\n{h.read()}\n```")
parts.append(prompt)
if a.write:
    parts.append(f"Answer with the complete new content of `{a.write}` in ONE fenced code block, nothing else.")
system = ("You write code for a project. Follow the request exactly, keep the style of the files you are shown, "
          "and do not invent APIs that are not in them.")
body = {"model": os.environ.get("INKWELL_MODEL", "inkling-2-mini-fast"), "max_tokens": a.max_tokens,
        "system": system, "messages": [{"role": "user", "content": "\n\n".join(parts)}]}
url = os.environ.get("INKWELL_URL", "http://127.0.0.1:8085").rstrip("/") + "/v1/messages"
t0 = time.time()
req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    res = json.load(r)
text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
usage = res.get("usage", {})
if os.environ.get("RG_ASK_LOG"):
    with open(os.environ["RG_ASK_LOG"], "a", encoding="utf-8") as h:
        h.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "s": round(time.time() - t0, 1),
                            "write": a.write, "files": a.file, "usage": usage}) + "\n")
print(f"[inkwell] {usage.get('input_tokens')} in, {usage.get('output_tokens')} out, "
      f"stop {usage.get('inkwell_stop_reason')}", file=sys.stderr)
if a.write:
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.S)
    if len(blocks) != 1:
        print(text)
        sys.exit(f"expected one code block, got {len(blocks)}: nothing written")
    with open(a.write, "w", encoding="utf-8", newline="\n") as h:
        h.write(blocks[0])
    print(f"wrote {a.write} ({len(blocks[0])} chars)")
else:
    print(text)
