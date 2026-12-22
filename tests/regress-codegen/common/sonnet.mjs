#!/usr/bin/env node
// The executor of configurations 5 and 6: the brief comes on standard input, one Claude Sonnet session (claude -p, the PC's
// Claude Code login) writes the code in the current folder. No Bash: running the tests is the coordinator's job.
// Every call appends one line to $RG_SONNET_LOG: brief, answer, files changed, tokens, cost, and `outside`: the files that
// changed between two calls, so by the coordinator and not by Sonnet (observed, not declared).
// "node sonnet.mjs --check" only looks for `outside` changes (run at the end of a step).
import { spawnSync, execFileSync } from "node:child_process";
import { readFileSync, writeFileSync, existsSync, appendFileSync } from "node:fs";
import { createHash } from "node:crypto";

const LOG = process.env.RG_SONNET_LOG, STATE = LOG + ".state";
const snap = () => {
	const out = {};
	const fs = execFileSync("git", ["ls-files", "-co", "--exclude-standard"], { encoding: "utf8" }).split("\n").filter(Boolean);
	for (const f of fs) if (f !== "package-lock.json" && existsSync(f)) out[f] = createHash("sha256").update(readFileSync(f)).digest("hex");
	return out;
};
const diff = (a, b) => [...new Set([...Object.keys(a), ...Object.keys(b)])].filter((f) => a[f] !== b[f]).sort();
const before = snap();
const outside = existsSync(STATE) ? diff(JSON.parse(readFileSync(STATE, "utf8")), before) : [];
const note = (o) => appendFileSync(LOG, JSON.stringify({ step: process.env.RG_STEP ?? null, ...o, outside }) + "\n");
if (process.argv[2] === "--check") { writeFileSync(STATE, JSON.stringify(before)); note({ check: true }); process.exit(0); }

const brief = readFileSync(0, "utf8");
if (brief.trim().length < 20) { console.error("sonnet.mjs: the brief on standard input is empty"); process.exit(2); }
// Sonnet must not inherit the coordinator's settings (ANTHROPIC_BASE_URL points to Inkwell there)
const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => !/^(ANTHROPIC_|CLAUDE)/i.test(k)));
const t0 = Date.now();
const r = spawnSync("claude", ["-p", "--model", "sonnet", "--output-format", "json", "--setting-sources", "project,local",
	"--strict-mcp-config", "--permission-mode", "acceptEdits", "--tools", "Read,Edit,Write,Glob,Grep",
	"--allowedTools", "Read,Edit,Write,Glob,Grep", "--max-turns", "60"],
	{ input: brief, env, encoding: "utf8", maxBuffer: 1 << 28, timeout: 570000 });
let o = null;
try { o = JSON.parse(r.stdout); if (Array.isArray(o)) o = o.find((x) => x.type === "result"); } catch {}
const after = snap(), changed = diff(before, after), u = o?.usage ?? {};
writeFileSync(STATE, JSON.stringify(after));
note({ start: new Date(t0).toISOString(), ms: Date.now() - t0, exit: r.status, error: !o || !!o.is_error, turns: o?.num_turns ?? null,
	input: u.input_tokens ?? 0, cache_read: u.cache_read_input_tokens ?? 0, cache_write: u.cache_creation_input_tokens ?? 0,
	output: u.output_tokens ?? 0, cost_usd: o?.total_cost_usd ?? 0, models: Object.keys(o?.modelUsage ?? {}), changed, brief,
	result: o?.result ?? (r.stdout + r.stderr).slice(-2000) });
console.log(o?.result ?? `Sonnet failed (exit ${r.status}): ${(r.stdout + r.stderr + (r.error ?? "")).slice(-1000)}`);
console.log(`\n[files changed by Sonnet: ${changed.join(", ") || "none"}]`);
process.exit(o && !o.is_error ? 0 : 1);
