#!/usr/bin/env python3
"""Build the expert profile (profiles/*.json) that tells Inkwell which experts to keep in VRAM.

Input: snapshots of the console's telemetry (GET /v1/inkwell/telemetry), one per request, saved as JSON.
Each snapshot has model.visits (visit -> physical layer) and routing.<key> (visit x expert pick counts).
The counts of the visits of the same physical layer (the looped layers are visited 3 times) are added, then every
file is scaled to the same total, so that each request weighs the same whatever its length.

    python tools/expert_profile.py --key request_decode -o profiles/inkling-2-mini-experts.json snap1.json snap2.json ...

Use --key request_decode for per-request snapshots (counts of the last request), total_decode for cumulative ones.
"""
import argparse
import json
import sys


def per_layer(snap, key):
    m = snap["model"]
    ne = m["n_expert"]
    visits = m["visits"]
    rows = snap["routing"][key]
    n_phys = max(v["layer"] for v in visits) + 1
    out = [[0.0] * ne for _ in range(n_phys)]
    for v, row in zip(visits, rows):
        for e, x in enumerate(row):
            out[v["layer"]][e] += x
    return out, m.get("name", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshots", nargs="+")
    ap.add_argument("--key", default="request_decode")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    acc = None
    used = 0
    model = ""
    for path in a.snapshots:
        with open(path, encoding="utf-8") as f:
            snap = json.load(f)
        lay, model = per_layer(snap, a.key)
        tot = sum(map(sum, lay))
        if tot == 0:
            print(f"{path}: no picks under routing.{a.key}, skipped", file=sys.stderr)
            continue
        if acc is None:
            acc = [[0.0] * len(r) for r in lay]
        if len(lay) != len(acc) or len(lay[0]) != len(acc[0]):
            sys.exit(f"{path}: shape {len(lay)}x{len(lay[0])} differs from the others")
        for il, r in enumerate(lay):
            for e, x in enumerate(r):
                acc[il][e] += x / tot
        used += 1
    if not acc:
        sys.exit("no data")
    # share of all the picks, in parts per million, rounded (small file, same order)
    decode = [[round(x / used * 1e6, 2) for x in r] for r in acc]
    prof = {
        "format": "inkwell-expert-profile/1",
        "model": model,
        "key": a.key,
        "requests": used,
        "unit": "parts per million of the picks, per request averaged",
        "note": a.note,
        "decode": decode,
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(prof, f, separators=(",", ":"))
        f.write("\n")
    print(f"{a.out}: {used} requests, {len(decode)} layers x {len(decode[0])} experts")


if __name__ == "__main__":
    main()
