# Builds the long code requests from the public bench corpus (llama.cpp v1.1.0, 171527522).
# Files of src/ then ggml/src/ (sorted), each under a header, cut at a file boundary so that the
# user message is at most TARGET tokens (counted with the official tokenizer.json).
# usage: python build_code.py <corpus dir> <tokenizer.json> <out dir>
import hashlib, json, os, sys
from tokenizers import Tokenizer
C, TOK, OUT = sys.argv[1:4]
tk = Tokenizer.from_file(TOK)
Q = "\n\nList the main components of this code base and, for each one, the file it is in and what it does. Answer in at most 10 lines."
files = []
for d in ("src", "ggml/src"):
    for root, _, fs in sorted(os.walk(os.path.join(C, d))):
        for f in sorted(fs):
            if f.endswith((".c", ".cpp", ".h", ".cu", ".cuh")):
                files.append(os.path.join(root, f))
for name, target in (("code-32k", 30000), ("code-128k", 120000)):
    parts, n = [], len(tk.encode(Q).ids)
    for p in files:
        rel = os.path.relpath(p, C).replace("\\", "/")
        t = f"--- File: {rel} ---\n" + open(p, encoding="utf-8", errors="replace").read() + "\n"
        k = len(tk.encode(t).ids)
        if n + k > target:
            continue
        parts.append(t); n += k
    text = "".join(parts) + Q
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": 128, "temperature": 0}
    s = json.dumps(body, ensure_ascii=False)
    open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8", newline="\n").write(s)
    print(name, "tokens", len(tk.encode(text).ids), "files", len(parts), hashlib.sha256(s.encode()).hexdigest())
