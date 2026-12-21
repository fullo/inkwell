#!/usr/bin/env node
// metrics.mjs <run dir>: writes <run dir>/metrics.json from what the run left on disk.
//   meta.json          written by the run script (config, branch, binary, times, timeouts, interventions)
//   requests.jsonl     the proxy log, one line per request to Inkwell
//   serve-slice.log    the lines Inkwell's log got during the run (for "tool call repaired")
//   ci.json            the CI run on the branch head (gh run view), if any
//   steps/<x>/claude.jsonl  stream-json of claude -p (configs 1 and 2), for Claude's own usage
import { readFileSync, existsSync, writeFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { execFileSync } from "node:child_process";

const run = process.argv[2];
const rd = (f) => (existsSync(join(run, f)) ? readFileSync(join(run, f), "utf8") : "");
const lines = (f) => rd(f).split("\n").filter(Boolean).map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
const meta = JSON.parse(rd("meta.json") || "{}");

// Inkwell side (through the proxy)
const reqs = lines("requests.jsonl");
const tok = { requests: reqs.length, read: 0, cached: 0, generated: 0 };
const stops = {};
let unreadable = 0;
for (const r of reqs) {
	const u = r.usage ?? {};
	tok.read += (u.input_tokens ?? 0) + (u.cache_read_input_tokens ?? 0) + (u.cache_creation_input_tokens ?? 0) + (u.prompt_tokens ?? 0);
	tok.cached += (u.cache_read_input_tokens ?? 0) + (u.prompt_tokens_details?.cached_tokens ?? 0);
	tok.generated += (u.output_tokens ?? 0) + (u.completion_tokens ?? 0);
	const s = u.inkwell_stop_reason ?? `(none:${r.stop ?? "?"})`;
	stops[s] = (stops[s] ?? 0) + 1;
	if (r.unreadable) unreadable++;
}
const repaired = (rd("serve-slice.log").match(/tool call repaired/g) ?? []).length;

// pieces: a-d = the expected local commit exists on the branch; e = CI green on the branch head
const want = { a: "Tap dance: model, keycodes, writeKeymap and writeRules", b: "Tap dance: parseKeymap reads the table back",
	c: "Tap dance: export.mjs writes rules.mk", d: "Tap dance: page panel, rules.mk export" };
let log = "";
try { log = execFileSync("git", ["-C", join(run, "repo"), "log", "--format=%s", "3a2b865..HEAD"], { encoding: "utf8" }); } catch {}
const ci = JSON.parse(rd("ci.json") || "null");
const ciGreen = !!ci && ci.status === "completed" && ci.conclusion === "success";
const pieces = Object.fromEntries(Object.entries(want).map(([k, m]) => [k, log.split("\n").includes(m)]));
pieces.e = ciGreen;

// Claude's own usage (configs 1 and 2: in config 2 these are Inkling tokens as Claude Code counts them)
const claude = { turns: 0, input: 0, cache_read: 0, cache_write: 0, output: 0, cost_usd: 0, models: new Set() };
const stepsDir = join(run, "steps");
const steps = {};
if (existsSync(stepsDir)) for (const s of readdirSync(stepsDir).sort()) {
	const st = JSON.parse(existsSync(join(stepsDir, s, "step.json")) ? readFileSync(join(stepsDir, s, "step.json"), "utf8") : "{}");
	steps[s] = st;
	const f = join(stepsDir, s, "claude.jsonl");
	if (!existsSync(f)) continue;
	for (const l of readFileSync(f, "utf8").split("\n")) {
		let o; try { o = JSON.parse(l); } catch { continue; }
		if (o.type === "system" && o.model) claude.models.add(o.model);
		if (o.type === "result") {
			claude.turns += o.num_turns ?? 0;
			const u = o.usage ?? {};
			claude.input += u.input_tokens ?? 0; claude.cache_read += u.cache_read_input_tokens ?? 0;
			claude.cache_write += u.cache_creation_input_tokens ?? 0; claude.output += u.output_tokens ?? 0;
			claude.cost_usd += o.total_cost_usd ?? 0;
		}
	}
}
claude.models = [...claude.models];

const t0 = meta.start ? Date.parse(meta.start) : NaN, t1 = meta.end ? Date.parse(meta.end) : NaN;
const out = {
	config: meta.config, branch: meta.branch, inkwell: meta.inkwell, start: meta.start, end: meta.end,
	total_s: Number.isFinite(t1 - t0) ? Math.round((t1 - t0) / 1000) : null,
	pieces_ok: Object.values(pieces).filter(Boolean).length, pieces_of: 5, pieces,
	ci: ci ? { run: ci.databaseId, status: ci.status, conclusion: ci.conclusion, url: ci.url,
		jobs: (ci.jobs ?? []).map((j) => `${j.name}:${j.conclusion}`) } : null,
	inkwell_tokens: tok, inkwell_stop_reason: stops,
	stops_loop: stops.loop ?? 0, stops_length: stops.length ?? 0,
	unreadable_tool_calls: unreadable, repaired_tool_calls: repaired,
	interventions: meta.interventions ?? 0, intervention_notes: meta.intervention_notes ?? [],
	timed_out: meta.timed_out ?? false, steps,
	claude: claude.turns ? claude : undefined,
	pi: meta.pi,
};
writeFileSync(join(run, "metrics.json"), JSON.stringify(out, null, 1) + "\n");
console.log(JSON.stringify({ config: out.config, total_s: out.total_s, pieces_ok: out.pieces_ok, ci: out.ci?.conclusion, tok, stops, unreadable, repaired }));
