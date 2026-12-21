#!/usr/bin/env python3
"""Inkwell at a glance: mode, context, session in VRAM, activity, saved sessions, loaded engine.
    python3 status.py [--url http://127.0.0.1:8085]      exit 1 if the server does not answer"""
import json, os, sys, urllib.request
for _s in (sys.stdout, sys.stderr):  # UTF-8 also on a Windows console
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
url = (sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else os.environ.get("INKWELL_URL", "http://127.0.0.1:8085")).rstrip("/")
H = {"Authorization": "Bearer " + os.environ.get("INKWELL_API_KEY", "inkwell")}
def get(path):
    with urllib.request.urlopen(urllib.request.Request(url + path, headers=H), timeout=10) as r:
        return json.load(r)
try:
    p = get("/v1/inkwell/profile")
except Exception as e:
    print(f"Inkwell does not answer at {url}: {e}"); sys.exit(1)
eng = p.get("engine") or {}
print(f"mode={p.get('current_mode')} engine={eng.get('mode')} ctx={eng.get('context')} kv={p.get('kv')} "
      f"cached={p.get('cached_tokens')} session={p.get('session')} activity={p.get('activity')} "
      f"side_branches={p.get('side_branches')}")
print("contexts:", p.get("contexts"), " models:", p.get("models"))
try:
    s = get("/v1/inkwell/sessions")
    print("sessions: active=%s keep=%s" % (s.get("active"), s.get("keep")))
    for x in s.get("data", []):
        print("  session", json.dumps(x, ensure_ascii=False)[:200])
except Exception:
    pass
