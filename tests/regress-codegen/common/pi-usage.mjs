#!/usr/bin/env node
// pi-usage.mjs <step folder>...: token usage of pi sessions from rpc-events.jsonl (assistant message_end events),
// so the 9/12 runs (no proxy then) can be compared with today's. Prints one JSON line per folder and a total.
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
const tot = { requests: 0, read: 0, cached: 0, generated: 0 };
for (const d of process.argv.slice(2)) {
	const f = join(d, "rpc-events.jsonl");
	if (!existsSync(f)) continue;
	const t = { requests: 0, read: 0, cached: 0, generated: 0 };
	for (const l of readFileSync(f, "utf8").split("\n")) {
		if (!l.includes('"message_end"')) continue;
		let o; try { o = JSON.parse(l); } catch { continue; }
		const m = o.message;
		if (o.type !== "message_end" || m?.role !== "assistant" || !m.usage) continue;
		t.requests++; t.read += (m.usage.input ?? 0) + (m.usage.cacheRead ?? 0); t.cached += m.usage.cacheRead ?? 0;
		t.generated += m.usage.output ?? 0;
	}
	for (const k in tot) tot[k] += t[k];
	console.log(JSON.stringify({ step: d, ...t }));
}
console.log(JSON.stringify({ total: tot }));
