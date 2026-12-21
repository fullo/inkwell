// A small quote-aware reader of bash commands: which files a command reads (and which lines), which it changes.
// It does not run anything. Used only by simulate.mjs.

/** Take heredoc bodies out: returns the command without them and the bodies in order. */
function heredocs(cmd) {
	const lines = cmd.split("\n"), out = [], bodies = [];
	for (let i = 0; i < lines.length; i++) {
		out.push(lines[i]);
		for (const m of lines[i].matchAll(/<<(-?)\s*(['"]?)([A-Za-z_]\w*)\2/g)) {
			const body = [];
			while (++i < lines.length && (m[1] ? lines[i].trim() : lines[i]) !== m[3]) body.push(lines[i]);
			bodies.push(body.join("\n"));
		}
	}
	return { text: out.join("\n"), bodies };
}

/** Statements -> pipeline stages -> words, with quotes respected ("a\|b" and '1,12p;55,100p' are one word). */
export function parse(cmd) {
	const { text, bodies } = heredocs(cmd);
	const statements = [[]];
	let stage = { words: [], redirects: [], bodies: [] }, word = null, redirect = null;
	const endWord = () => {
		if (word === null) return;
		if (redirect) { stage.redirects.push({ op: redirect, target: word }); redirect = null; }
		else stage.words.push(word);
		word = null;
	};
	const endStage = () => { endWord(); if (stage.words.length || stage.redirects.length) statements.at(-1).push(stage); stage = { words: [], redirects: [], bodies: [] }; };
	const endStatement = () => { endStage(); if (statements.at(-1).length) statements.push([]); };
	for (let i = 0; i < text.length; i++) {
		const c = text[i];
		if (c === "'") { const j = text.indexOf("'", i + 1); const e = j < 0 ? text.length : j; word = (word ?? "") + text.slice(i + 1, e); i = e; }
		else if (c === '"') { word ??= ""; for (i++; i < text.length && text[i] !== '"'; i++) { if (text[i] === "\\" && '"\\$`'.includes(text[i + 1])) i++; word += text[i]; } }
		else if (c === "\\") { word = (word ?? "") + (text[++i] ?? ""); }
		else if (c === "$" && text[i + 1] === "(") { let d = 0; const s = i; for (i++; i < text.length; i++) { if (text[i] === "(") d++; else if (text[i] === ")" && --d === 0) break; } word = (word ?? "") + text.slice(s, i + 1); }
		else if (text.startsWith("<<", i)) { endWord(); const m = /^<<-?\s*(['"]?)\w+\1/.exec(text.slice(i)); if (m) { stage.bodies.push(bodies.shift() ?? ""); i += m[0].length - 1; } else i++; }
		else if (c === ">" || c === "<" || (c === "&" && text[i + 1] === ">")) {
			if (word !== null && /^\d$/.test(word)) word = null; else endWord();
			if (c === "&") i++;
			let op = c === "<" ? "<" : ">";
			if (text[i + 1] === ">") { op = ">>"; i++; }
			if (text[i + 1] === "&") { i++; while (/[\d-]/.test(text[i + 1] ?? "")) i++; } else redirect = op;
		}
		else if (c === "|" && text[i + 1] !== "|") { endStage(); }
		else if (c === ";" || c === "\n" || c === "&" || c === "|") { endStatement(); if (text[i + 1] === c && c !== "\n") i++; }
		else if (/\s/.test(c)) endWord();
		else word = (word ?? "") + c;
	}
	endStatement();
	return statements.filter((s) => s.length);
}

const PROGRAMS = new Set("sed grep egrep fgrep rg findstr cat head tail wc ls find awk sort uniq less more nl cut tr diff cmp echo printf pwd cd stat file type which command true false test [ od xxd hexdump git".split(" "));
const GIT_READS = new Set(["diff", "log", "show", "status", "grep", "blame", "ls-files", "rev-parse", "branch"]);
const NULLS = /^(\/dev\/null|nul)$/i;

function stageReads({ words, redirects }) {
	if (redirects.some((r) => r.op !== "<" && !NULLS.test(r.target))) return false;
	const p = words[0];
	if (p === undefined) return true;
	if (!PROGRAMS.has(p)) return words.length === 2 && /^(--version|-v|-V)$/.test(words[1]);
	if (p === "sed") return words.some((w) => /^-[a-zE]*n/.test(w)) && !words.some((w) => /^(-[a-zE]*i|--in-place)/.test(w));
	if (p === "git") return GIT_READS.has(words[1]);
	if (p === "find") return !words.some((w) => /^-(delete|exec|execdir|ok)$/.test(w));
	return true;
}

const norm = (f, cwd = "") => {
	let p = f.replace(/\\/g, "/").replace(/^\/([a-z])\//i, (_, d) => `${d}:/`);
	const base = cwd.replace(/\\/g, "/").toLowerCase() + "/";
	if (cwd && p.toLowerCase().startsWith(base)) p = p.slice(base.length);
	return p.replace(/^(\.\/)+/, "");
};
const outside = (f) => /^(\/|[a-z]:|~|\$|\.\.\/)/i.test(f);
const ALL = [[1, Infinity]];

/** "8p;111,114p;$p" -> line ranges, or null when the script is not only line prints. */
function sedRanges(script) {
	const out = [];
	for (const s of script.split(/[;\n]/).map((x) => x.trim()).filter(Boolean)) {
		const m = /^(\d+|\$)(?:,(\d+|\$))?\s*p$/.exec(s);
		if (!m) return null;
		const a = m[1] === "$" ? Infinity : +m[1];
		out.push([a, m[2] === undefined ? a : m[2] === "$" ? Infinity : +m[2]]);
	}
	return out.length ? out : null;
}

const args = (w, withValue) => { const o = []; for (let i = 1; i < w.length; i++) { if (withValue.test(w[i])) i++; else if (!/^-./.test(w[i])) o.push(w[i]); } return o; };
const looksLikeFile = (w) => /[\w\]]\.[a-z]{1,5}$/i.test(w) && !/[\s*?]/.test(w);

/** Files read by one pipeline: [{ file, ranges }], ranges null for a search. */
function pipelineReads(stages) {
	const { words: w } = stages[0];
	let files = [], ranges = ALL;
	if (w[0] === "sed") {
		const a = args(w, /^-e$/), e = w.indexOf("-e");
		ranges = sedRanges(e > 0 ? w[e + 1] : a.shift() ?? ""); files = a;
	} else if (/^([ef]?grep|rg|findstr)$/.test(w[0])) {
		const a = args(w, /^-[ABCmf]$/), e = w.indexOf("-e");
		const pattern = e > 0 ? w[e + 1] : a.shift();
		ranges = pattern === "" ? ALL : null; files = e > 0 ? a.filter((x) => x !== pattern) : a;
	} else if (w[0] === "head" || w[0] === "tail") { files = args(w, /^-[nc]$/); const n = +(/-n?\s*(\d+)/.exec(w.join(" "))?.[1] ?? 10); ranges = w[0] === "head" ? [[1, n]] : null; }
	else if (/^(cat|nl|less|more|od|xxd|hexdump|awk|cut|sort)$/.test(w[0])) { files = args(w, /^-[wdfslj]$/); if (w[0] === "awk") { files.shift(); ranges = null; } }
	else if (w[0] === "wc") { files = args(w, /^$/); ranges = null; }
	files = files.filter(looksLikeFile);
	// "grep -n '' f | sed -n 78,82p": the sed picks the lines
	for (const s of stages.slice(1)) {
		if (s.words[0] === "sed" && ranges === ALL) ranges = sedRanges(args(s.words, /^$/)[0] ?? "");
		else if (/^grep$/.test(s.words[0]) && ranges === ALL) ranges = null;
		else if (s.words[0] === "head" && ranges === ALL) ranges = [[1, +(/-n?\s*(\d+)/.exec(s.words.join(" "))?.[1] ?? 10)]];
	}
	return files.map((file) => ({ file, ranges }));
}

/** Files changed by a script (node -e, heredoc, a script written before in /tmp). */
function scriptWrites(body) {
	if (!/writeFile|appendFile|\.write\(|open\([^)]*['"][wa]b?['"]|write_text/.test(body)) return [];
	return [...new Set([...body.matchAll(/['"`]([\w./\\:-]+\.[a-z]{1,5})['"`]/gi)].map((m) => m[1]))];
}

/**
 * What one tool call does: { readOnly, reads: [{file, ranges}], writes: [{file, append, all}], runs }.
 * scripts: Map path -> body, filled with the scripts the session writes outside the repo.
 */
export function analyse(tool, input, cwd, scripts) {
	const none = { readOnly: false, reads: [], writes: [], runs: false };
	if (tool === "read") {
		const a = input.offset ?? 1;
		return { ...none, readOnly: true, reads: [{ file: norm(String(input.path), cwd), ranges: [[a, input.limit ? a + input.limit - 1 : Infinity]] }] };
	}
	if (tool === "edit" || tool === "write") return { ...none, writes: [{ file: norm(String(input.path), cwd), all: tool === "write" }] };
	if (["grep", "find", "ls"].includes(tool)) return { ...none, readOnly: true, reads: input.path && tool === "grep" ? [{ file: norm(String(input.path), cwd), ranges: null }] : [] };
	if (tool !== "bash") return { ...none, runs: true };
	const statements = parse(String(input.command ?? ""));
	const r = { readOnly: true, reads: [], writes: [], runs: false };
	for (const stages of statements) {
		r.reads.push(...pipelineReads(stages).map((x) => ({ ...x, file: norm(x.file, cwd) })));
		for (const s of stages) {
			if (stageReads(s)) continue;
			r.readOnly = false;
			const w = s.words, body = s.bodies.join("\n");
			for (const x of s.redirects) if (x.op !== "<" && !NULLS.test(x.target)) {
				const file = norm(x.target, cwd);
				if (body) scripts.set(file, body);
				if (!(s.bodies.length && !body.trim() && x.op === ">>")) r.writes.push({ file, append: x.op === ">>", all: x.op === ">" });
			}
			if (PROGRAMS.has(w[0]) && w[0] !== "sed" && w[0] !== "git") continue;
			if (w[0] === "sed") r.writes.push(...args(w, /^-e$/).slice(w.includes("-e") ? 0 : 1).map((f) => ({ file: norm(f, cwd), all: true })));
			else if (/^(mv|cp|rm|tee|touch|mkdir)$/.test(w[0])) r.writes.push(...args(w, /^$/).slice(/^(mv|cp)$/.test(w[0]) ? -1 : 0).map((f) => ({ file: norm(f, cwd), all: true })));
			else if (w[0] === "git" && /^(checkout|restore|reset|stash|apply|pull|merge)$/.test(w[1])) r.writes.push({ file: "*", all: true });
			else {
				const e = w.findIndex((x) => /^(-e|-c|--eval)$/.test(x));
				const src = [body, e > 0 ? w[e + 1] ?? "" : "", ...w.slice(1).map((f) => scripts.get(norm(f, cwd)) ?? "")].join("\n");
				const files = /^(node|python3?|py|perl|ruby|bash|sh|npx)$/.test(w[0]) ? scriptWrites(src) : [];
				r.writes.push(...files.map((f) => ({ file: norm(f, cwd), all: true })));
				r.runs = true;
			}
		}
	}
	r.writes = r.writes.filter((x) => x.file === "*" || !outside(x.file));
	return r;
}
