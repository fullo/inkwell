# Wrapper: runs sessions.py unchanged, but saves GET /v1/inkwell/sessions before each server stop.
import sys, os, runpy, urllib.request, time
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
import importlib.util
spec = importlib.util.spec_from_file_location("sessions", script); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig = m.Server.stop
def stop(self):
    if self.name == "switch_named" and self.p.poll() is None:
        try:
            body = urllib.request.urlopen(f"http://127.0.0.1:{self.a.port}/v1/inkwell/sessions", timeout=30).read().decode("utf-8", "replace")
        except Exception as e:
            body = f"ERROR {e!r}"
        with open(os.path.join(self.a.out, "sessions.json.txt"), "w", encoding="utf-8") as f:
            f.write(body + "\n")
    return orig(self)
m.Server.stop = stop
m.main()
