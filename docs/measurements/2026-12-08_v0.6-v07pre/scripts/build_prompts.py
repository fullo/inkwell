# Builds the 48 prompts of measurement F (8 task categories x 6 requests) into F/prompts.jsonl.
# Sources: Inference at tag v0.6.0 (git show), inkpen working tree, <private> working tree. Read-only.
import json, re, subprocess, sys

INF = "F:/GitHub/Inference"
INK = "F:/GitHub/inkpen"
TRW = "<private repository>"
OUT = "F:/claude/v07pre/F/prompts.jsonl"
TARGET, CAP = 8000, 10000


def git060(path):
    return subprocess.run(["git", "-C", INF, "show", "v0.6.0:" + path], capture_output=True, check=True).stdout.decode("utf-8")


def disk(path):
    return open(path, encoding="utf-8", errors="replace").read()


def excerpt(text, start=1):
    """Lines from `start` (1-based) until about TARGET bytes; the whole file if it is under CAP."""
    lines = text.splitlines(keepends=True)
    if len(text.encode()) <= CAP and start == 1:
        return text, 1, len(lines)
    out, n, i = [], 0, start - 1
    while i < len(lines) and n < TARGET:
        b = len(lines[i].encode())
        if n + b > CAP:
            break
        out.append(lines[i]); n += b; i += 1
    return "".join(out), start, i


def at_frac(text, frac):
    """Start line at a fraction of the file, moved to the next blank line so the excerpt starts at a boundary."""
    lines = text.splitlines()
    s = int(len(lines) * frac)
    while s < len(lines) - 1 and lines[s].strip():
        s += 1
    return s + 2 if s + 2 <= len(lines) else 1


def densest_table(text, win=150):
    lines = text.splitlines()
    num = [1 if re.match(r"^\s*\|.*\d.*\|", l) or re.match(r"^[^,]*(,[^,]*){3,}$", l) else 0 for l in lines]
    best, bi = -1, 0
    for i in range(0, max(1, len(lines) - 10)):
        s = sum(num[i:i + win])
        if s > best:
            best, bi = s, i
    # back up to the heading or blank line before the table
    while bi > 0 and lines[bi - 1].strip() and not lines[bi - 1].startswith("#"):
        bi -= 1
    return max(1, bi)


prompts = []


def add(cat, src, text, start, instr, label, tools=None, english=False):
    body, a, b = excerpt(text, start)
    i = sum(1 for p in prompts if p["category"] == cat) + 1
    sep = "\n\n---\n" if not english else "\n\n---\n"
    content = f"{instr}{sep}File: {label} (righe {a}-{b})\n\n{body}" if not english else f"{instr}{sep}File: {label} (lines {a}-{b})\n\n{body}"
    p = {"category": cat, "id": f"{cat}-{i}", "source": src, "lines": [a, b], "bytes": len(body.encode()),
         "instruction": instr, "messages": [{"role": "user", "content": content}]}
    if tools:
        p["tools"] = tools
    prompts.append(p)


# 1. rust
RI = ["Trova un difetto in questo codice Rust e proponi la correzione, con il codice corretto.",
      "Aggiungi un test unitario significativo per questo codice Rust (scrivi il modulo #[cfg(test)]).",
      "Rifattorizza la funzione più lunga di questo codice Rust per renderla più leggibile, senza cambiarne il comportamento.",
      "Spiega cosa fa questo codice Rust, sezione per sezione, a un programmatore che non lo conosce."]
for k, (f, frac) in enumerate([("src/kvdisk.rs", 0), ("src/gguf.rs", 0), ("src/tokenizer.rs", 0),
                               ("src/quant.rs", 0), ("src/server.rs", 0.40), ("src/gpu.rs", 0.18)]):
    t = git060(f)
    add("rust", f"Inference v0.6.0 {f}", t, 1 if frac == 0 else at_frac(t, frac), RI[k % 4], f)

# 2. cuda
CI = ["Spiega cosa fa questo kernel CUDA: organizzazione dei thread, uso della memoria condivisa, accessi alla memoria globale.",
      "Proponi un'ottimizzazione concreta di questo codice CUDA per una GPU Blackwell consumer (RTX 5060 Ti) e stima il guadagno.",
      "Cerca in questo codice CUDA una possibile corsa critica (race condition) o una sincronizzazione mancante, e spiega lo scenario."]
for k, (f, frac) in enumerate([("src/kernels4.cu", 0), ("src/kernels8.cu", 0), ("src/kernels9.cu", 0),
                               ("src/kernels14.cu", 0.45), ("src/kernels5.cu", 0.30), ("src/kernels.cu", 0.55)]):
    t = git060(f)
    add("cuda", f"Inference v0.6.0 {f}", t, 1 if frac == 0 else at_frac(t, frac), CI[k % 3], f)

# 3. typescript (inkpen)
TI = ["Trova un difetto in questo codice TypeScript e proponi la correzione, con il codice corretto.",
      "Aggiungi un test significativo per questo codice TypeScript (node:test).",
      "Rifattorizza la funzione più lunga di questo codice TypeScript per renderla più leggibile, senza cambiarne il comportamento.",
      "Spiega cosa fa questo codice TypeScript, sezione per sezione, a un programmatore che non lo conosce."]
for k, (f, frac) in enumerate([("src/index.ts", 0.0001), ("src/index.ts", 0.30), ("src/index.ts", 0.60),
                               ("src/compaction.ts", 0), ("test/unit.test.ts", 0), ("src/fetch.ts", 0)]):
    t = disk(f"{INK}/{f}")
    st = 1 if frac == 0 else (1 if frac < 0.001 else at_frac(t, frac))
    if frac == 0.0001:
        body, a, b = excerpt(t, 1)  # force an excerpt (index.ts is larger than CAP)
    add("typescript", f"inkpen {f}", t, st, TI[k % 4], f)

# 4. corso (<private> chapters)
# (private course chapters: list not included)

# 5. analisi-documento
DI = ["Elenca le affermazioni di questo documento che contengono numeri e, per ciascuna, la fonte indicata (o 'nessuna fonte').",
      "Trova le incoerenze in questo documento: numeri che non tornano, affermazioni in contraddizione, termini usati in modi diversi.",
      "Riassumi questo documento in 10 righe."]
for k, (f, frac) in enumerate([("README.it.md", 0.05), ("README.it.md", 0.50), ("docs/benchmark.it.md", 0.0001),
                               ("docs/benchmark.it.md", 0.55), ("docs/official-nvfp4.md", 0.0001), ("docs/official-nvfp4.md", 0.50)]):
    t = git060(f)
    add("analisi-documento", f"Inference v0.6.0 {f}", t, 1 if frac < 0.001 else at_frac(t, frac), DI[k % 3], f)

# 6. dati-finanza (tables and data of <private>)
# (private tables and data exports: list not included)

# 7. inglese-tecnico
EI = ["Summarize this document for an engineer in about 10 lines.",
      "Rewrite this text for a non-specialist reader, keeping every fact correct.",
      "Write release notes from this text: new features, changes, known issues."]
for k, (f, frac) in enumerate([("README.md", 0.0001), ("README.md", 0.40), ("README.md", 0.75),
                               ("docs/history.md", 0.0001), ("docs/history.md", 0.40), ("docs/history.md", 0.75)]):
    t = git060(f)
    add("inglese-tecnico", f"Inference v0.6.0 {f}", t, 1 if frac < 0.001 else at_frac(t, frac), EI[k % 3], f, english=True)

# 8. strumenti (tool calls)
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file of the repository.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "search", "description": "Search the repository with a regular expression; returns file:line:text.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "glob": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command in the repository root and return its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
SI = [("src/main.rs", 0.0001, "Trova dove viene calcolata la firma della cache KV su disco e leggi quella funzione. Usa gli strumenti."),
      ("src/server.rs", 0.10, "Trova dove il server gestisce il parametro 'tools' delle richieste e leggi il codice che produce le tool_calls. Usa gli strumenti."),
      ("src/telemetry.rs", 0.30, "Esegui i test del progetto (cargo test --release) e poi leggi il test che fallisce, se ce n'è uno. Usa gli strumenti."),
      ("src/gpu.rs", 0.45, "Cerca tutti i punti in cui viene letta una variabile d'ambiente INKWELL_ e leggi il primo. Usa gli strumenti."),
      ("src/chat.rs", 0.0001, "Trova dove viene costruito il prompt della chat (chat_prompt) e leggilo, poi cerca chi lo chiama. Usa gli strumenti."),
      ("src/prefill.rs", 0.30, "Trova la costante PT_MAX, leggi il commento che la spiega e cerca dove viene usata. Usa gli strumenti.")]
for f, frac, instr in SI:
    t = git060(f)
    add("strumenti", f"Inference v0.6.0 {f}", t, 1 if frac < 0.001 else at_frac(t, frac),
        instr + " Contesto: un estratto di un file vicino.", f, tools=TOOLS)

with open(OUT, "w", encoding="utf-8") as fo:
    for p in prompts:
        fo.write(json.dumps(p, ensure_ascii=False) + "\n")
for p in prompts:
    print(p["id"], p["source"], p["lines"], p["bytes"])
print(len(prompts))
