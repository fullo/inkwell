#!/usr/bin/env python3
"""Run Qwen4-35B-A3B (GGUF arch qwen4exp) through Inkwell's GPU path and get one JSON object back, for an external
engine or agent that drives Inkwell. Standard library only (Python 3.9+). Experimental: no server yet, one process per
request (the weights are a memory-mapped file, so a second run starts in about a second once they are in the page cache).

    python3 qwen4.py --prompt "The capital of France is" [--n 64]
    python3 qwen4.py --chat --effort off --prompt "Explain QSA in two lines" [--system TEXT] [--n 256]
    python3 qwen4.py --ids 760,6511,314,9338,369 --check 5          # GPU against the CPU reference, per position
    python3 qwen4.py --prompt-file text.txt --nll-from 0 --n 1       # perplexity of a text
    python3 qwen4.py --prompt "..." --lora adapter_model.safetensors # a Qwen4 LoRA (qwen4_lora.rs), on

- --chat wraps the prompt in Qwen4's chat template (text only, as src/tokenizer.rs qwen4_chat_prompt): system line
  "Reasoning effort is set to EFFORT.", the optional --system message, the user message, then the assistant turn
  opened with <think> (and closed at once with --effort off, so the answer starts without reasoning).
- Decoding is greedy. --n is the number of tokens generated (the first comes from the prompt's last logits).
- --check N also runs the CPU reference on the first N prompt tokens (slow: about 0.35 s a token on an M5 Pro) and
  reports the mean KL divergence, how often the top token is the same, and the largest logit difference.
- --dense: INKWELL_QSA_DENSE=1, every cell attended to (QSA selects blocks only past 2052 tokens).
Environment: INKWELL_BIN (default ./target/release/inkwell or inkwell on PATH), INKWELL_QWEN4_MODEL (default
models/qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf; the other parts are found next to it), INKWELL_CTX.
Output: {"ok", "text", "ids", "prompt_tokens", "gen_tok_s", "prompt_s", "check": {...}, "nll": {...}, "memory", "log"}.
Exit code: 0 ok, 1 error (the JSON says which, with the tail of the engine's log).
"""
import argparse, json, os, re, shutil, subprocess, sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


def chat_prompt(user, system, effort):
    s = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
    if system:
        s += f"<|im_start|>system\n{system}<|im_end|>\n"
    s += f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>"
    if effort == "off":
        s += "</think>"
    return s


def fail(msg, log=""):
    print(json.dumps({"ok": False, "error": msg, "log": log[-2000:]}, ensure_ascii=False))
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt")
    src.add_argument("--prompt-file")
    src.add_argument("--ids", help="comma-separated token ids, used as they are")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--system", default="")
    ap.add_argument("--effort", default="off", choices=["xhigh", "high", "low", "off"])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--nll-from", type=int)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--lora")
    ap.add_argument("--model", default=os.environ.get("INKWELL_QWEN4_MODEL", "models/qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"))
    ap.add_argument("--bin", default=os.environ.get("INKWELL_BIN"))
    a = ap.parse_args()

    exe = a.bin or ("./target/release/inkwell" if os.path.exists("./target/release/inkwell") else shutil.which("inkwell"))
    if not exe:
        fail("inkwell binary not found: set INKWELL_BIN or run from the Inkwell folder")
    if not os.path.exists(a.model):
        fail(f"model not found: {a.model} (set INKWELL_QWEN4_MODEL)")

    if a.ids:
        ids = a.ids.strip()
    else:
        text = a.prompt if a.prompt is not None else open(a.prompt_file, encoding="utf-8").read()
        if a.chat:
            text = chat_prompt(text, a.system, a.effort)
        r = subprocess.run([exe, "tokenize", "--model", a.model, text], capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            fail("tokenize failed", r.stderr)
        ids = r.stdout.strip()
    if not re.fullmatch(r"\d+(,\d+)*", ids):
        fail(f"bad token ids: {ids[:80]}")

    env = dict(os.environ)
    if a.check:
        env["INKWELL_Q4_CHECK"] = str(a.check)
    if a.nll_from is not None:
        env["INKWELL_NLL_FROM"] = str(a.nll_from)
    if a.dense:
        env["INKWELL_QSA_DENSE"] = "1"
    if a.lora:
        env["INKWELL_Q4_LORA"] = a.lora
    cmd = [exe, "qwen4-gpu", a.model, ids, str(max(a.n, 1))]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)
    out, err = r.stdout, r.stderr
    if r.returncode != 0:
        fail("qwen4-gpu failed", err + out)

    res = {"ok": True, "prompt_tokens": ids.count(",") + 1}
    m = re.search(r"^text: (.*)$", out, re.M)
    res["text"] = json.loads(m.group(1)) if m else None
    m = re.search(r"^generated: (.*)$", out, re.M)
    res["ids"] = [int(x) for x in m.group(1).split(",") if x] if m else []
    m = re.search(r"generation \d+ tok in .*?\(([\d.]+) tok/s\)", err)
    res["gen_tok_s"] = float(m.group(1)) if m else None
    m = re.search(r"prompt \d+ tok in ([\d.]+)(ms|s)", err)
    res["prompt_s"] = (float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)) if m else None
    m = re.search(r"check: (\d+) positions, mean KLD ([\d.]+), same top (\d+)/\d+, max \|dlogit\| ([\d.]+)", out)
    if m:
        res["check"] = {"positions": int(m.group(1)), "mean_kld": float(m.group(2)), "same_top1": int(m.group(3)), "max_dlogit": float(m.group(4))}
    m = re.search(r"nll: (\d+) predictions from position (\d+), mean NLL ([\d.]+), perplexity ([\d.]+)", out)
    if m:
        res["nll"] = {"predictions": int(m.group(1)), "from": int(m.group(2)), "mean_nll": float(m.group(3)), "perplexity": float(m.group(4))}
    m = re.findall(r"^metal memory: .*$", err, re.M)
    res["memory"] = m[-1] if m else None
    res["log"] = err[-1500:]
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
