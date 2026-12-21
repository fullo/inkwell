#!/usr/bin/env node
// Replay the tool calls recorded in pi sessions through the "too many re-reads" rules. No model, no GPU.
//   node --experimental-strip-types --no-warnings simulate.mjs [--json out.json] [--md out.md] [--calls <run>]
// The calls after a warning or a block are the recorded ones: what the model would have done instead is unknown.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { isReadOnly } from "./progress-0.6.0.ts";
import { analyse } from "./shell.mjs";

const REG = process.env.RG_RUNS ?? "F:/Claude-Data/F--GitHub-Inference/regress-codegen/runs";
const OLD = process.env.RG_OLD ?? "F:/claude";
const LOOPS = ["c4 21/12 d", "#20-d 9/12", "#20-d2 9/12"]; // the runs that never left a read cycle

export function* sessions() {
	const one = (dir, name, set) => {
		const s = path.join(dir, "session");
		if (!fs.existsSync(s)) return [];
		return fs.readdirSync(s).filter((f) => f.endsWith(".jsonl")).map((f) => ({ name, set, file: path.join(s, f) }));
	};
	for (const [r, n] of [["c4-20261221-c4", "c4 21/12"], ["c4-20261221-c4b", "c4b 21/12"]])
		for (const s of "abcde") yield* one(`${REG}/${r}/steps/${s}`, `${n} ${s}`, n);
	for (const s of "abcde") {
		const f = `${REG}/c2-20261221-c2/steps/${s}/claude.jsonl`;
		if (fs.existsSync(f)) yield { name: `c2 21/12 ${s}`, set: "c2 21/12 (Claude Code + Inkling)", file: f, claude: true };
	}
	for (const [g, set] of [["ap2r4", ""], ["pi07", "pi07 10/12"], ["ap2r3", "ap2r3 9/12"], ["ap2r2", "ap2r2 8/12"], ["ap2", "ap2 8/12"], ["ap2-prova19/F", "prova19 F 12/12"], ["ap2-prova19/R", "prova19 R 12/12"]]) {
		if (!fs.existsSync(`${OLD}/${g}`)) continue;
		for (const d of fs.readdirSync(`${OLD}/${g}`).sort()) {
			const m = /^(bench-\w+?|task\d+)-?(\w*)$/.exec(d);
			const st = set || (m ? (m[1].startsWith("bench") ? `${m[1]} 9/12` : `#${m[1].slice(4, 6)} 9/12`) : d);
			yield* one(`${OLD}/${g}/${d}`, set ? `${set} ${d}` : `${d.replace(/^task/, "#")} 9/12`, st);
		}
	}
}

const text = (c) => (typeof c === "string" ? c : (c ?? []).map((x) => x.text ?? "").join("\n"));

export function load({ file, claude }) {
	const calls = [], byId = new Map();
	let cwd = "", delivered = false;
	for (const l of fs.readFileSync(file, "utf8").split("\n")) {
		if (!l.trim()) continue;
		let o; try { o = JSON.parse(l); } catch { continue; }
		if (o.cwd) cwd = o.cwd;
		if (o.type === "compaction") calls.push({ compaction: true });
		if (claude) {
			if (o.type === "result") delivered = !o.is_error;
			for (const c of Array.isArray(o.message?.content) ? o.message.content : []) {
				if (c.type === "tool_use") {
					const i = { ...c.input, path: c.input.file_path ?? c.input.path };
					const k = { name: c.name.toLowerCase(), input: i, out: "", error: false }; calls.push(k); byId.set(c.id, k);
				}
				if (c.type === "tool_result" && byId.has(c.tool_use_id)) Object.assign(byId.get(c.tool_use_id), { out: text(c.content), error: !!c.is_error });
			}
			continue;
		}
		const m = o.message;
		if (m?.role === "assistant") for (const c of m.content) if (c.type === "toolCall") { const k = { name: c.name, input: c.arguments ?? {}, out: "", error: false }; calls.push(k); byId.set(c.id, k); }
		if (m?.role === "toolResult") {
			const k = byId.get(m.toolCallId);
			if (k) Object.assign(k, { out: text(m.content), error: !!m.isError, diff: m.details?.diff });
			if (m.toolName === "deliver" && !m.isError) delivered = true;
		}
	}
	const scripts = new Map();
	let n = 0;
	for (const c of calls) {
		if (c.compaction) continue;
		c.n = ++n;
		c.a = analyse(c.name, c.input, cwd, scripts);
		if (c.error && (c.name === "edit" || c.name === "write" || c.a.runs)) c.a.writes = []; // the change did not happen
	}
	return { calls, delivered, n };
}

// --- rules: push(call) -> count reached by this call (0 = not a read this rule counts) ------------------------
const hits = (ranges, seen) => ranges.some(([a, b]) => seen.some(([c, d]) => a <= d && c <= b));
const perFile = () => new Map();
const wrote = (c, f) => c.a.writes.filter((w) => w.file === f || w.file === "*");

/** (a) NoProgressWatch of Inkpen 0.6.0, as it is. */
class Now { n = 0; push(c) { return (this.n = isReadOnly(c.name, c.input) ? this.n + 1 : 0); } }
/** (a2) The same, with a parser that respects quotes. */
class Quotes { n = 0; push(c) { return (this.n = c.a.readOnly ? this.n + 1 : 0); } }
/** (e) As (a2), and calls that neither change a repo file nor run something (cat > /tmp/x, rm /tmp/x) leave the count alone. */
class NoopsIgnored { n = 0; push(c) { if (c.a.readOnly) return ++this.n; if (c.a.writes.length || c.a.runs) this.n = 0; return 0; } }
/** (b) Reads of one file since that file last changed. */
class SinceFileChange {
	m = perFile();
	push(c) {
		let top = 0;
		for (const f of new Set(c.a.reads.map((r) => r.file))) { const k = (this.m.get(f) ?? 0) + 1; this.m.set(f, k); top = Math.max(top, k); }
		for (const w of c.a.writes) w.file === "*" ? this.m.clear() : this.m.delete(w.file);
		return top;
	}
}
/** (c) As (b), but only a change inside the lines already read resets the count. */
class InsideRead {
	m = perFile();
	push(c) {
		let top = 0;
		for (const f of new Set(c.a.reads.map((r) => r.file))) {
			const s = this.m.get(f) ?? { n: 0, seen: [] };
			s.n++; this.m.set(f, s); top = Math.max(top, s.n);
			for (const r of c.a.reads) if (r.file === f && r.ranges) s.seen.push(...r.ranges);
		}
		for (const [f, s] of [...this.m]) for (const w of wrote(c, f)) {
			const lines = c.diff ? [...c.diff.matchAll(/^[+-]\s*(\d+) /gm)].map((x) => [+x[1], +x[1]]) : w.append ? [] : [[1, Infinity]];
			if (hits(lines, s.seen)) this.m.delete(f);
		}
		return top;
	}
}
/** (d) Reads that show nothing new: at least `share` of the lines were already shown. Only a change of a repo file resets. */
export const lineKey = (l) => l.replace(/^\s*\d+[:\-\t→ ]/, "").replace(/\^I/g, "\t").replace(/\$$/, "").trim();
class NothingNew {
	n = 0; seen = new Set();
	constructor(share = 0.8, runResets = false) { this.share = share; this.runResets = runResets; }
	push(c) {
		if (c.a.writes.length || (this.runResets && c.a.runs)) this.n = 0;
		if (!c.a.readOnly) return 0;
		const lines = c.out.split("\n").map(lineKey).filter((l) => l.length > 2);
		const old = lines.filter((l) => this.seen.has(l)).length;
		for (const l of lines) this.seen.add(l);
		return lines.length && old >= this.share * lines.length ? ++this.n : 0;
	}
	compaction() { this.n = 0; this.seen.clear(); }
}

export const RULES = {
	"a 0.6.0": { make: () => new Now(), at: [[30, 45]] },
	"a2 quotes": { make: () => new Quotes(), at: [[30, 45]] },
	"e quotes + no-ops": { make: () => new NoopsIgnored(), at: [[15, 25], [30, 45]] },
	"b same file": { make: () => new SinceFileChange(), at: [[8, 12], [15, 25]] },
	"c inside read": { make: () => new InsideRead(), at: [[8, 12], [15, 25]] },
	"d nothing new": { make: () => new NothingNew(), at: [[8, 12], [10, 15], [12, 18], [15, 25]] },
	"d2 + run resets": { make: () => new NothingNew(+(process.env.SHARE ?? 0.8), true), at: [[8, 12], [10, 15], [12, 18], [15, 25]] },
};

function run(calls, make) {
	const r = make(); const out = []; let max = 0, maxAt = 0;
	for (const c of calls) {
		if (c.compaction) { if (r.compaction) r.compaction(); else { if (r.m) r.m.clear(); if ("n" in r) r.n = 0; } continue; }
		const v = r.push(c); out.push(v); if (v > max) { max = v; maxAt = c.n; }
	}
	return { counts: out, max, maxAt, first: (k) => { const i = out.findIndex((v) => v >= k); return i < 0 ? null : i + 1; } };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) main();

function main() {
	const arg = (k) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : null; };
	const all = [...sessions()].map((s) => ({ ...s, ...load(s) })).filter((s) => s.n);
	for (const s of all) { s.loop = LOOPS.includes(s.name); s.r = Object.fromEntries(Object.entries(RULES).map(([k, v]) => [k, run(s.calls, v.make)])); }

	if (arg("--calls")) {
		const s = all.find((x) => x.name === arg("--calls"));
		if (!s) { console.log(all.map((x) => x.name).join("\n")); process.exit(1); }
		let i = 0;
		for (const c of s.calls) {
			if (c.compaction) { console.log("--- compaction"); continue; }
			const v = Object.keys(RULES).map((k) => String(s.r[k].counts[i]).padStart(3)).join(" ");
			console.log(String(c.n).padStart(3), v, c.name, c.error ? "ERR" : "", c.a.writes.length ? `W[${c.a.writes.map((w) => w.file)}]` : c.a.readOnly ? "" : "(not a read)", (c.input.command ?? JSON.stringify(c.input)).replace(/\n/g, "⏎").slice(0, 110));
			i++;
		}
		process.exit(0);
	}

	const kind = (s) => (s.loop ? "loop" : s.delivered ? "ok" : "not delivered (other cause)");
	const cell = (x) => x ?? "–";
	const L = [];
	const table = (list) => {
		L.push("| run | calls | outcome | " + Object.entries(RULES).flatMap(([k, v]) => v.at.map(([w, b]) => `${k} ${w}/${b}`)).join(" | ") + " |");
		L.push("|---|---|---|" + Object.values(RULES).flatMap((v) => v.at.map(() => "---|")).join(""));
		for (const s of list) L.push(`| ${s.name} | ${s.n} | ${kind(s)} | ` + Object.entries(RULES).flatMap(([k, v]) => v.at.map(([w, b]) => { const a = s.r[k].first(w), z = s.r[k].first(b); return a ? `${a} / ${cell(z)}` : "–"; })).join(" | ") + " |");
	};
	L.push("Each cell: number of the call that gets the first warning / the first block; – = never.", "");
	table(all);
	L.push("", "Highest count in the runs that were delivered (a threshold must stay above it), and false alarms:", "", "| rule | highest counts (delivered runs) | warn/block | delivered runs warned | blocked | loops: first warning / block |", "|---|---|---|---|---|---|");
	const ok = all.filter((s) => s.delivered && !s.loop), loops = all.filter((s) => s.loop);
	for (const [k, v] of Object.entries(RULES)) {
		const top = ok.map((s) => [s.r[k].max, s.name, s.r[k].maxAt]).sort((a, b) => b[0] - a[0]).slice(0, 4).map((x) => `${x[0]} (${x[1]}, call ${x[2]})`).join(", ");
		for (const [w, b] of v.at) L.push(`| ${k} | ${top} | ${w}/${b} | ${ok.filter((s) => s.r[k].max >= w).length}/${ok.length} | ${ok.filter((s) => s.r[k].max >= b).length}/${ok.length} | ${loops.map((s) => `${s.name}: ${cell(s.r[k].first(w))}/${cell(s.r[k].first(b))}`).join("; ")} |`);
	}
	const md = L.join("\n") + "\n";
	if (arg("--md")) fs.writeFileSync(arg("--md"), md);
	if (arg("--json")) fs.writeFileSync(arg("--json"), JSON.stringify(all.map((s) => ({ name: s.name, set: s.set, calls: s.n, outcome: kind(s), rules: Object.fromEntries(Object.entries(s.r).map(([k, r]) => [k, { max: r.max, maxAt: r.maxAt, at: Object.fromEntries([8, 10, 12, 15, 18, 25, 30, 45].map((t) => [t, r.first(t)])) }])) })), null, 1));
	if (!arg("--md")) console.log(md);
}
