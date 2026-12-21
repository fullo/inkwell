#!/usr/bin/env node
// Transparent logging proxy in front of Inkwell: node proxy.mjs <listen port> <upstream base> <requests.jsonl>
// Every request is forwarded unchanged; for each response it appends one JSON line with the path, the duration,
// the usage block (input/cache/output tokens, usage.inkwell_stop_reason) and whether the body carries
// Inkwell's unreadable-tool-call marker. Works with JSON and SSE (OpenAI and Anthropic) responses.
import http from "node:http";
import { appendFileSync } from "node:fs";

const [port = "8086", upstream = "http://127.0.0.1:8085", log = "requests.jsonl"] = process.argv.slice(2);
const up = new URL(upstream);
const MARKER = "raw text of the tool call:";

function usageOf(body) {
	const out = { usage: null, stop: null, unreadable: body.includes(MARKER) };
	const merge = (u) => { if (u && typeof u === "object") out.usage = { ...(out.usage ?? {}), ...u }; };
	const take = (o) => {
		if (!o || typeof o !== "object") return;
		merge(o.usage); merge(o.message?.usage);
		out.stop = o.stop_reason ?? o.delta?.stop_reason ?? o.choices?.[0]?.finish_reason ?? out.stop;
	};
	try { take(JSON.parse(body)); return out; } catch {}
	for (const line of body.split("\n")) {
		if (!line.startsWith("data:")) continue;
		const s = line.slice(5).trim();
		if (!s || s === "[DONE]") continue;
		try { take(JSON.parse(s)); } catch {}
	}
	return out;
}

http.createServer((req, res) => {
	const t0 = Date.now();
	const chunks = [];
	req.on("data", (c) => chunks.push(c));
	req.on("end", () => {
		const reqBody = Buffer.concat(chunks);
		let model = null;
		try { model = JSON.parse(reqBody.toString("utf8")).model ?? null; } catch {}
		const p = http.request({ host: up.hostname, port: up.port, path: req.url, method: req.method,
			headers: { ...req.headers, host: up.host } }, (r) => {
			res.writeHead(r.statusCode ?? 502, r.headers);
			const got = [];
			r.on("data", (c) => { got.push(c); res.write(c); });
			r.on("end", () => {
				res.end();
				if (!/\/(messages|chat\/completions)/.test(req.url ?? "")) return;
				const u = usageOf(Buffer.concat(got).toString("utf8"));
				appendFileSync(log, JSON.stringify({ t: new Date(t0).toISOString(), ms: Date.now() - t0, path: req.url,
					status: r.statusCode, model, ...u }) + "\n");
			});
		});
		p.on("error", (e) => { res.writeHead(502); res.end(String(e)); });
		p.end(reqBody);
	});
}).listen(Number(port), "127.0.0.1", () => console.log(`proxy ${port} -> ${upstream}, log ${log}`));
