#!/usr/bin/env node
// Controlli eseguibili per i pezzi della pagina visuale (vedi CONTRATTO.md).
// Uso:
//   node tools/check.mjs sections/03-cap1.html --fonte fonti/03.md   controlla un frammento
//   node tools/check.mjs --shell shell.html                          controlla la shell
// Uscita 0 = nessun errore (gli avvisi non bloccano), 1 = errori.
import { readFileSync, existsSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const opt = (n) => { const i = args.indexOf(n); return i >= 0 ? args[i + 1] : null; };
const errors = [], warns = [];
const err = (m) => errors.push(m), warn = (m) => warns.push(m);

const VOID = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"]);
const SVG_SELF = /\/>$/;

function decode(s) {
	return s.replace(/&nbsp;|&#160;/g, " ").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
		.replace(/&quot;/g, '"').replace(/&#39;|&apos;/g, "'").replace(/&minus;/g, "−").replace(/&times;/g, "×")
		.replace(/&middot;/g, "·").replace(/&hellip;/g, "…").replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(+d))
		.replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCodePoint(parseInt(h, 16)));
}

// Tag balance with a simple stack (HTML + inline SVG).
function checkBalance(html, name) {
	const body = html.replace(/<!--[\s\S]*?-->/g, "").replace(/<script\b[\s\S]*?<\/script>/gi, "<script></script>")
		.replace(/<style\b[\s\S]*?<\/style>/gi, "<style></style>");
	const re = /<\/?([a-zA-Z][a-zA-Z0-9:-]*)\b[^>]*?\/?>/g;
	const stack = [];
	let m;
	while ((m = re.exec(body))) {
		const tag = m[0], n = m[1].toLowerCase();
		if (tag.startsWith("<!")) continue;
		if (VOID.has(n) || SVG_SELF.test(tag)) continue;
		if (tag.startsWith("</")) {
			const top = stack.pop();
			if (top !== n) { err(`${name}: tag chiuso </${n}> ma era aperto <${top ?? "niente"}> (vicino a: ${body.slice(Math.max(0, m.index - 60), m.index + 20).replace(/\s+/g, " ")})`); return; }
		} else stack.push(n);
	}
	if (stack.length) err(`${name}: tag non chiusi: ${stack.join(", ")}`);
}

function visibleText(html) {
	let s = html.replace(/<!--[\s\S]*?-->/g, " ").replace(/<script\b[\s\S]*?<\/script>/gi, " ").replace(/<style\b[\s\S]*?<\/style>/gi, " ");
	const attrs = [];
	s.replace(/\b(?:aria-label|title|alt|data-title|data-unit)\s*=\s*"([^"]*)"/g, (_, v) => { attrs.push(v); return ""; });
	s = s.replace(/<[^>]+>/g, " ");
	return decode(s + " " + attrs.join(" "));
}

const NUM = /\d+(?:[.,]\d+)*/g;
function numbers(text) { return (text.match(NUM) || []).map((x) => x.replace(/[.,]$/, "")); }

// Canonical form: digits only, so "4.6" (mermaid) and "4,6" (Italian) match; "1.844" and "1844" too.
const canon = (x) => x.replace(/[.,]/g, "").replace(/^0+(?=\d)/, "");
// The corpus: storia.md, history.md, README.it.md, README.md and the measurement files the pages cite.
function storiaNumbers() { return new Set(numbers(storiaText).map(canon)); }

function externalRefs(html, name, storiaText) {
	if (/<script\b[^>]*\bsrc\s*=/i.test(html)) err(`${name}: <script src> non ammesso`);
	if (/<link\b/i.test(html)) err(`${name}: <link> non ammesso`);
	if (/@import/i.test(html)) err(`${name}: @import non ammesso`);
	if (/url\(\s*['"]?https?:/i.test(html)) err(`${name}: url(http...) non ammesso`);
	if (/<(?:img|iframe|video|audio|source|object|embed)\b/i.test(html)) err(`${name}: immagini o media esterni non ammessi (usa SVG inline)`);
	for (const m of html.matchAll(/\bhref\s*=\s*"(https?:[^"]+)"/g)) {
		if (!m[1].startsWith("https://github.com/fullo/inkwell/") && !storiaText.includes(m[1])) err(`${name}: link esterno che non è del repository fullo/inkwell né citato nei documenti: ${m[1]}`);
	}
	for (const m of html.matchAll(/\b(?:src|xlink:href)\s*=\s*"(https?:[^"]+)"/g)) err(`${name}: risorsa esterna: ${m[1]}`);
}

function checkBars(html, name) {
	for (const chunk of html.split(/<div class="bars"/).slice(1)) {
		const head = chunk.slice(0, chunk.indexOf(">"));
		const max = Number((head.match(/data-max="([\d.]+)"/) || [])[1]);
		if (!max) { err(`${name}: .bars senza data-max numerico`); continue; }
		for (const b of chunk.matchAll(/<div class="bar(?:\s[^"]*)?"([^>]*)>/g)) {
			const v = Number((b[1].match(/data-value="([\d.]+)"/) || [])[1]);
			const css = Number((b[1].match(/--v:\s*([\d.]+)/) || [])[1]);
			if (!Number.isFinite(v) || !Number.isFinite(css)) { err(`${name}: barra senza data-value o --v: ${b[0]}`); continue; }
			if (Math.abs(v / max - css) > 0.002) err(`${name}: barra ${v} su max ${max}: --v dovrebbe essere ${(v / max).toFixed(3)}, è ${css}`);
		}
	}
}

function checkAnims(html, name) {
	const figs = [...html.matchAll(/<figure\b[^>]*class="[^"]*\banim\b[^"]*"[^>]*>([\s\S]*?)<\/figure>/g)];
	for (const f of figs) {
		const n = Number((f[0].match(/data-steps="(\d+)"/) || [])[1]);
		if (!(n >= 2 && n <= 8)) { err(`${name}: figure.anim con data-steps non valido`); continue; }
		const inner = f[1];
		for (const k of inner.matchAll(/data-(?:step|only)="(\d+)"/g)) if (+k[1] < 1 || +k[1] > n) err(`${name}: passo ${k[1]} fuori da 1..${n}`);
		for (let k = 1; k <= n; k++) {
			const caps = [...inner.matchAll(new RegExp(`<p class="cap" data-only="${k}"`, "g"))].length;
			if (caps !== 1) err(`${name}: animazione con ${n} passi: il passo ${k} ha ${caps} didascalie p.cap (serve 1)`);
		}
		if (!/<figcaption>/.test(inner)) err(`${name}: figure.anim senza figcaption`);
	}
	return figs.length;
}

function checkSvgs(html, name) {
	for (const s of html.matchAll(/<svg\b([^>]*)>/g)) {
		const a = s[1];
		if (!/viewBox=/.test(a)) err(`${name}: <svg> senza viewBox`);
		if (!/role="img"/.test(a) || !/aria-label="[^"]+"/.test(a)) err(`${name}: <svg> senza role="img" e aria-label`);
		if (/\bwidth="\d+(px)?"/.test(a)) warn(`${name}: <svg> con larghezza fissa`);
	}
	if (/\b(?:fill|stroke)="#[0-9a-fA-F]{3,6}"|\b(?:fill|stroke):\s*#[0-9a-fA-F]{3,6}/.test(html)) warn(`${name}: colore scritto a mano negli SVG (usa le classi c-*)`);
}

function checkFragmentStyle(html, name, ids) {
	for (const st of html.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
		const css = st[1].replace(/\/\*[\s\S]*?\*\//g, "");
		for (const k of css.matchAll(/@keyframes\s+([\w-]+)/g)) if (!ids.some((id) => k[1].startsWith(id))) err(`${name}: @keyframes ${k[1]} deve cominciare con l'id di una sezione (${ids.join(", ")})`);
		const noKf = css.replace(/@keyframes[^{]*\{(?:[^{}]*\{[^}]*\})*[^}]*\}/g, "");
		for (const r of noKf.matchAll(/([^{}]+)\{[^}]*\}/g)) {
			let sel = r[1].trim();
			if (sel.startsWith("@")) continue;
			sel = sel.replace(/^@media[^{]*\{/, "").trim();
			for (const part of sel.split(",")) if (!ids.some((id) => part.trim().startsWith("#" + id))) err(`${name}: selettore CSS "${part.trim()}" non comincia con l'id di una sezione (${ids.map((i) => "#" + i).join(", ")})`);
		}
	}
}

const corpusDir = join(here, "corpus");
const storiaText = existsSync(corpusDir) ? readdirSync(corpusDir).map((f) => readFileSync(join(corpusDir, f), "utf8")).join("\n") : "";
if (!storiaText) err("tools/corpus mancante");

if (opt("--shell")) {
	const p = opt("--shell"), html = readFileSync(p, "utf8");
	checkBalance(html, p);
	externalRefs(html, p, storiaText);
	if (!/^<!DOCTYPE html>/i.test(html.trimStart())) err(`${p}: deve cominciare con <!DOCTYPE html>`);
	if (!/<html lang="\{\{lang\}\}">/.test(html)) err(`${p}: serve <html lang="{{lang}}">`);
	for (const ph of ["title", "description", "h1", "subtitle", "fulltext_href", "fulltext", "other_href", "other_lang", "other_label", "toc", "footer"])
		if (!html.includes(`{{${ph}}}`)) err(`${p}: manca il segnaposto {{${ph}}}`);
	for (const lbl of ["Un paragone", "An analogy", "Dove il paragone si ferma", "Where the analogy stops", "calcolato", "calculated", "passo", "step"])
		if (!html.includes(lbl)) err(`${p}: manca il testo "${lbl}" (etichette e dizionario nelle due lingue)`);
	if ((html.match(/<!-- SECTIONS -->/g) || []).length !== 1) err(`${p}: serve esattamente un <!-- SECTIONS -->`);
	if (!/<meta name="viewport"/.test(html)) err(`${p}: manca meta viewport`);
	if (!/prefers-reduced-motion/.test(html)) err(`${p}: manca la gestione di prefers-reduced-motion`);
	if (!/prefers-color-scheme/.test(html)) err(`${p}: manca il tema scuro (prefers-color-scheme)`);
	for (const c of ["lead", "idea", "paragone", "limite", "formula", "qualita", "misure", "no", "domanda", "fonte", "calc", "dati", "bars", "bar", "bar-pair", "anim", "cap", "fig", "flow", "pulse", "blink", "c-mem", "c-calc", "c-kv", "c-ram", "c-mute", "c-hi", "stroke", "t-small", "t-bold", "on", "hi", "alt"])
		if (!new RegExp(`\\.${c}\\b`).test(html)) err(`${p}: manca lo stile per .${c}`);
	const nums = numbers(visibleText(html.replace(/<!-- SECTIONS -->/, ""))).filter((x) => !/^\d$/.test(x));
	const sn = storiaNumbers();
	for (const x of new Set(nums)) if (!sn.has(canon(x))) err(`${p}: numero visibile non presente nei documenti di Inkwell (storia, README, misure): ${x}`);
} else {
	const p = args[0];
	if (!p || !existsSync(p)) { console.error("uso: node tools/check.mjs sections/NN.html --fonte fonti/NN.md | --shell shell.html"); process.exit(2); }
	const html = readFileSync(p, "utf8").trim();
	const ids = [...html.matchAll(/<section class="chapter" id="([a-z0-9-]+)" data-title="[^"]+">/g)].map((m) => m[1]);
	if (!ids.length) err(`${p}: deve contenere almeno una <section class="chapter" id="..." data-title="...">`);
	if (!/^<section\b/.test(html) || !/<\/section>$/.test(html)) err(`${p}: il file deve cominciare con <section e finire con </section>`);
	if (/<h1\b/i.test(html)) err(`${p}: niente <h1> nei frammenti`);
	if (/<script\b/i.test(html)) err(`${p}: niente <script> nei frammenti`);
	checkBalance(html, p);
	externalRefs(html, p, storiaText);
	checkBars(html, p);
	const nAnim = checkAnims(html, p);
	checkSvgs(html, p);
	checkFragmentStyle(html, p, ids);
	if (/<style\b/i.test(html) && ids.length > 1) warn(`${p}: <style> con più sezioni: i selettori devono cominciare con l'id della sezione a cui si riferiscono`);
	const nums = numbers(visibleText(html));
	const sn = storiaNumbers();
	const fonte = opt("--fonte");
	const fn = fonte && existsSync(fonte) ? new Set(numbers(readFileSync(fonte, "utf8")).map(canon)) : null;
	for (const x of new Set(nums)) {
		if (!sn.has(canon(x))) err(`${p}: numero visibile non presente nei documenti di Inkwell (storia, README, misure): ${x}`);
		else if (fn && !fn.has(canon(x)) && !/^(?:\d|1[01])$/.test(x)) warn(`${p}: numero ${x} non presente nel testo del compito (c'è altrove nei documenti: va bene solo se è un rimando giusto)`);
	}
	console.log(`sezioni: ${ids.join(", ")}; animazioni: ${nAnim}; numeri visibili: ${new Set(nums).size}`);
}

for (const w of warns) console.log("AVVISO " + w);
for (const e of errors) console.log("ERRORE " + e);
console.log(errors.length ? `${errors.length} errori` : "ok");
process.exit(errors.length ? 1 : 0);
