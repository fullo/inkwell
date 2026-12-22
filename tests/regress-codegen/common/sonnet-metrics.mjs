#!/usr/bin/env node
// sonnet-metrics.mjs <run dir>: adds to metrics.json the executor's side (sonnet.jsonl) and the pieces as the tests see them.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
const run = process.argv[2], repo = join(run, "repo");
const m = JSON.parse(readFileSync(join(run, "metrics.json"), "utf8"));
const L = readFileSync(join(run, "sonnet.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
const calls = L.filter((l) => !l.check), sum = (k) => calls.reduce((a, c) => a + (c[k] ?? 0), 0);
m.coordinator = m.claude; delete m.claude; // Inkling's tokens as Claude Code counts them
m.sonnet = { calls: calls.length, failed_calls: calls.filter((c) => c.error).length, seconds: Math.round(sum("ms") / 1000), turns: sum("turns"),
	input: sum("input"), cache_read: sum("cache_read"), cache_write: sum("cache_write"), output: sum("output"),
	cost_usd: +sum("cost_usd").toFixed(4), models: [...new Set(calls.flatMap((c) => c.models))],
	per_call: calls.map((c) => ({ step: c.step, s: Math.round(c.ms / 1000), brief_chars: c.brief.length, output: c.output, cost_usd: c.cost_usd, changed: c.changed })) };
m.coordinator_edits = L.filter((l) => l.outside.length).map((l) => l.outside);
const sh = (c) => spawnSync(c, { cwd: repo, shell: true, encoding: "utf8", timeout: 300000 });
const t = sh("node --test --test-reporter=tap test/tap-dance.test.mjs"), n = sh("npm test"), e = sh("npm run e2e");
m.final_tests = { tap_dance_failed: (t.stdout.match(/^not ok .*/gm) ?? []), npm_test: n.status === 0, e2e: e.status === 0,
	tests_changed: sh("git diff --name-only 3a2b865 -- test .github package.json").stdout.trim() };
writeFileSync(join(run, "metrics.json"), JSON.stringify(m, null, 1) + "\n");
console.log(JSON.stringify({ sonnet: { ...m.sonnet, per_call: undefined }, edits: m.coordinator_edits, final: m.final_tests }));
