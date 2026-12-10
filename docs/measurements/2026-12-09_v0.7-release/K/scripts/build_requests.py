# Measure K: builds the six new requests (none in, or derived from, the 48 requests of the expert profile).
# Run and hashed BEFORE any engine is started. Request c uses a private book: its text stays in private/, outside the repository.
import hashlib, json, os, random, sys
C = "F:/GitHub/Inference-bench/bench/corpus/llama.cpp/"
PRIVATE = sys.argv[1]
def rd(p): return open(p, encoding="utf-8").read()
def save(d, rid, body):
    os.makedirs(d, exist_ok=True)
    s = json.dumps(body, ensure_ascii=False, indent=1)
    open(f"{d}/{rid}.json", "w", encoding="utf-8", newline="\n").write(s)
    print(rid, hashlib.sha256(s.encode()).hexdigest(), "chars", sum(len(m.get("content") or "") for m in body["messages"]))
U = lambda t: {"messages": [{"role": "user", "content": t}]}
save("requests", "a-python-review", U("Review this Python script from an open source project. List the real bugs and robustness problems, most serious first, and for each one show the corrected code.\n\n--- File: scripts/tool_bench.py ---\n" + rd(C + "scripts/tool_bench.py")))
save("requests", "b-c-function", U("""Write one C11 function that follows this specification, using only the C standard library and the public header below.

int gguf_print_summary(const char * path, FILE * out, size_t max_kv);

- Open the GGUF file at `path` without allocating tensor data. Return -1 if it cannot be opened, and print nothing in that case.
- Print one line with the GGUF version, the alignment, the number of key/value pairs and the number of tensors.
- Print at most `max_kv` key/value pairs, one per line, as `key (type) = value`. Strings longer than 60 bytes are cut to 60 and followed by `...`; never cut in the middle of a UTF-8 sequence. Newlines inside strings are printed as `\\n`. Arrays are printed as `[type x count]` with the first 4 elements, strings included.
- If pairs were left out, print `... N more`.
- Then print, for every tensor type present, the number of tensors and their total size in bytes, largest total first. Ties are ordered by type name.
- Free everything on every path. Return the number of tensors, or -2 if it does not fit in an int.

Give the complete function with the helpers it needs, then explain in a few lines how you handled the UTF-8 cut.

--- Header: ggml/include/gguf.h ---
""" + rd(C + "ggml/include/gguf.h")))
save(PRIVATE, "c-book-chapter", U("Analizza criticamente questo capitolo: qual è la tesi, quali passaggi la sostengono, quali sono deboli o senza prove, e quali tre obiezioni farebbe un lettore esperto.\n\n" + rd("<private book chapter>.md")))
save("requests", "d-translation", U("Traduci in inglese questo testo tecnico. Mantieni la struttura Markdown, usa la terminologia corrente dell'informatica e non aggiungere commenti.\n\n" + rd("requests/d_source_it.md")))
r = random.Random(20261209)
rows = ["plant,month,line,units_planned,units_made,scrap,hours_down,energy_kwh,operators"]
for plant in ("Arezzo", "Brno", "Cadiz"):
    for m in range(1, 9):
        for line in ("L1", "L2", "L3"):
            p = r.randrange(800, 2400, 50); d = round(r.uniform(0, 40), 1)
            made = int(p * (1 - d / 200) * r.uniform(.93, 1.03))
            rows.append(f"{plant},2026-{m:02d},{line},{p},{made},{int(made * r.uniform(.005, .06))},{d},{int(made * r.uniform(2.1, 3.4))},{r.randrange(4, 12)}")
save("requests", "e-table-reasoning", U("The CSV below has the monthly production of three plants. Good units are units_made minus scrap.\n1. Which plant has the worst ratio of good units to planned units over the whole period?\n2. Does downtime explain it, or is scrap the larger cause? Show the figures you use.\n3. One line should be stopped for a month of maintenance. Which one, and in which plant, costs the fewest good units?\nReason step by step and say where the data is not enough to be sure.\n\n" + "\n".join(rows)))
fn = lambda n, d, p, req: {"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": req}}}
S = {"type": "string"}
call = lambda i, n, a: {"role": "assistant", "content": "", "tool_calls": [{"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}]}
src = rd(C + "scripts/compare-logprobs.py")
listing = "\n".join(sorted(f for f in os.listdir(C + "scripts") if f.endswith(".py")))
body = {"messages": [
    {"role": "system", "content": "You are a coding assistant working in a repository. Use the tools to read files before you answer, and to make changes."},
    {"role": "user", "content": "Which script compares the log probabilities of two servers?"},
    call("call_1", "list_files", {"dir": "scripts", "pattern": "*.py"}),
    {"role": "tool", "tool_call_id": "call_1", "content": listing},
    {"role": "assistant", "content": "It is scripts/compare-logprobs.py."},
    {"role": "user", "content": "Read it and tell me how it handles a request that fails."},
    call("call_2", "read_file", {"path": "scripts/compare-logprobs.py"}),
    {"role": "tool", "tool_call_id": "call_2", "content": src},
    {"role": "assistant", "content": "I have read the whole script. The requests are sent one at a time, and the results are written to a file that the compare step reads later."},
    {"role": "user", "content": "Add a retry with exponential backoff to the request, at most 4 attempts, only for connection errors and 5xx answers. Explain the change briefly, then make it with the edit_file tool."}],
    "tools": [fn("list_files", "List the files of a directory", {"dir": S, "pattern": S}, ["dir"]),
              fn("read_file", "Read a text file", {"path": S}, ["path"]),
              fn("edit_file", "Replace a piece of text that occurs once in a file", {"path": S, "old_text": S, "new_text": S}, ["path", "old_text", "new_text"])]}
save("requests", "f-tools-multiturn", body)
