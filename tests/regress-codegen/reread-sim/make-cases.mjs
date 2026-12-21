#!/usr/bin/env node
// Cut short real sequences out of the recorded sessions and write them, anonymised, to cases.json.
// The lines each call printed become ids ("12-20,31"): the same id = the same line of text, so the rule sees the same
// repetitions without the private text. Expected verdicts are what rule d2 at 15/25 gives on the sequence itself.
import fs from "node:fs";
import { lineKey, load, RULES, sessions } from "./simulate.mjs";

const CUTS = [
	["loop, first 42 calls: grep/sed on one file, two no-op writes in /tmp between them", "c4 21/12 d", 1, 42],
	["same step, delivered: read, script edits, tests, commit", "c4b 21/12 d", 1, 18],
	["delivered: 16 calls of re-reading, then the edit; must not be blocked or warned", "#18-a 9/12", 1, 28],
	["delivered, but stalled for 47 calls with echo/true in between: a warning is right, no block", "pi07 10/12 fast07-b", 39, 74],
];
const NAMES = [[/ui\.mjs/g, "page.mjs"], [/keymap-(parse|write)/g, "file-$1"], [/keycodes/g, "codes"], [/KEYMAP|keymap/g, "doc"], [/Keymap/g, "Doc"], [/tap[- ]?dances?/gi, "widget"], [/ap2_td_keys\w*/g, "table_keys"], [/accents/g, "marks"], [/ACC_/g, "MRK_"], [/annepro2?|Anne Pro 2/gi, "board"], [/[Kk]eycode/g, "code"], [/[Ll]ayout/g, "shape"], [/regress\/\S+/g, "work"]];
const clean = (s) => NAMES.reduce((x, [a, b]) => x.replace(a, b), s);
const ranges = (ids) => { const o = []; for (const i of ids) { const l = o.at(-1); if (l && l[1] === i - 1) l[1] = i; else o.push([i, i]); } return o.map(([a, b]) => (a === b ? `${a}` : `${a}-${b}`)).join(","); };

const byName = new Map([...sessions()].map((s) => [s.name, s]));
const cases = CUTS.map(([title, run, from, to]) => {
	const calls = load(byName.get(run)).calls.filter((c) => c.n >= from && c.n <= to);
	const rule = RULES["d2 + run resets"].make(), ids = new Map();
	return { title, run, calls: calls.map((c) => {
		const count = rule.push(c);
		const lines = c.out.split("\n").map(lineKey).filter((l) => l.length > 2).map((l) => ids.get(l) ?? (ids.set(l, ids.size + 1), ids.size));
		let command = c.name === "bash" ? clean(c.input.command) : clean(JSON.stringify(c.input.path ? { path: c.input.path, offset: c.input.offset, limit: c.input.limit } : {}));
		if (command.length > 160) command = command.slice(0, 120).replace(/\n[^\n]*$/, "") + " …";
		return { tool: c.name, command, ...(c.a.readOnly ? { lines: ranges(lines) } : {}), kind: c.a.readOnly ? "read" : c.a.writes.length ? "change" : c.a.runs ? "run" : "no-op", ...(c.error ? { error: true } : {}), count, verdict: count >= 25 ? "block" : count === 15 ? "warn" : "none" };
	}) };
});
fs.writeFileSync(new URL("./cases.json", import.meta.url), "[\n" + cases.map((c) => `{"title":${JSON.stringify(c.title)},"run":${JSON.stringify(c.run)},"calls":[\n` + c.calls.map((x) => "  " + JSON.stringify(x)).join(",\n") + "\n]}").join(",\n") + "\n]\n");
for (const c of cases) console.log(c.run, c.calls.length, "max", Math.max(...c.calls.map((x) => x.count)), c.calls.map((x, i) => x.verdict !== "none" ? `${x.verdict}@${i + 1}` : "").filter(Boolean).join(" "));
