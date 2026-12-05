# One request with the 128K haystack and a question; prints the wall time and the cached tokens.
# usage: python resume_req.py <base url> <question number>
import json, sys, time, urllib.request

BASE, Q = sys.argv[1], int(sys.argv[2])
h = open("F:/claude/perf/samebit/texts/hay_131072.txt", encoding="utf-8").read()
questions = ["Which file of these documents is the first one? Answer with its path only.",
             "Name one programming language used in these documents. One word."]
body = {"model": "inkling-2-mini-fast", "max_tokens": 64, "temperature": 0, "reasoning_effort": "none", "cache_prompt": True,
        "messages": [{"role": "system", "content": "You answer questions about the documents."},
                     {"role": "user", "content": "Documents:\n\n" + h},
                     {"role": "assistant", "content": "I have read the documents."},
                     {"role": "user", "content": questions[Q]}]}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                                            {"content-type": "application/json"}), timeout=3600))
u = r.get("usage", {})
cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
tim = r.get("timings", {})
print(json.dumps({"seconds": round(time.time() - t, 2), "prompt_tokens": u.get("prompt_tokens"), "cached": cached,
                  "llama_prompt_n": tim.get("prompt_n"), "llama_cache_n": tim.get("cache_n"),
                  "answer": (r["choices"][0]["message"].get("content") or "")[:80]}))
