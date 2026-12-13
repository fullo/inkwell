#!/usr/bin/env node
// Confronta un frammento inglese con il frammento italiano da cui è tradotto.
// Uso: node tools/en-compare.mjs sections/it/NN.html sections/en/NN.html
// Errori: struttura diversa (tag, classi, id, attributi diversi dal testo), numeri diversi, parole italiane rimaste.
import { readFileSync } from "node:fs";

const [itPath, enPath] = process.argv.slice(2);
if (!itPath || !enPath) { console.error("uso: node tools/en-compare.mjs sections/it/NN.html sections/en/NN.html"); process.exit(2); }
const it = readFileSync(itPath, "utf8"), en = readFileSync(enPath, "utf8");
const errors = [], warns = [];

// Attributes whose value is text for the reader: they may differ.
const TEXT_ATTRS = new Set(["aria-label", "data-title", "title", "data-unit", "alt"]);
const normHref = (v) => v.replace("docs/storia.md", "docs/history.md").replace("README.it.md", "README.md").replace(/#.*$/, "");

function tags(html) {
	const out = [];
	const body = html.replace(/<!--[\s\S]*?-->/g, "");
	for (const m of body.matchAll(/<\/?([a-zA-Z][a-zA-Z0-9:-]*)\b([^>]*)>/g)) {
		const close = m[0].startsWith("</");
		const attrs = [];
		for (const a of m[2].matchAll(/([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*=\s*"([^"]*)"/g)) {
			if (TEXT_ATTRS.has(a[1])) continue;
			attrs.push(a[1] === "href" ? `href=${normHref(a[2])}` : `${a[1]}=${a[2]}`);
		}
		out.push(`${close ? "/" : ""}${m[1].toLowerCase()} ${attrs.join(" ")}`.trim());
	}
	return out;
}
const ti = tags(it), te = tags(en);
const n = Math.max(ti.length, te.length);
for (let i = 0; i < n; i++) {
	if (ti[i] !== te[i]) {
		errors.push(`struttura diversa al tag ${i + 1}: italiano <${ti[i] ?? "fine"}>, inglese <${te[i] ?? "fine"}>`);
		break;
	}
}

function visible(html) {
	let s = html.replace(/<!--[\s\S]*?-->/g, " ").replace(/<style\b[\s\S]*?<\/style>/gi, " ");
	const attrs = [];
	s.replace(/\b(?:aria-label|title|alt|data-title|data-unit)\s*=\s*"([^"]*)"/g, (_, v) => { attrs.push(v); return ""; });
	return (s.replace(/<[^>]+>/g, " ") + " " + attrs.join(" ")).replace(/&nbsp;/g, " ").replace(/&amp;/g, "&");
}
const canon = (x) => x.replace(/[.,]/g, "").replace(/^0+(?=\d)/, "");
const nums = (t) => new Set((t.match(/\d+(?:[.,]\d+)*/g) || []).map((x) => canon(x.replace(/[.,]$/, ""))));
const ni = nums(visible(it)), ne = nums(visible(en));
for (const x of ni) if (!ne.has(x)) errors.push(`numero del testo italiano che manca in inglese: ${x}`);
for (const x of ne) if (!ni.has(x)) errors.push(`numero in inglese che non c'è nel testo italiano: ${x}`);

// Italian number format left in English text: 1.234 (thousands with a dot) or 3,5 (decimal comma).
const vt = visible(en);
for (const m of vt.matchAll(/(?<![\w.])[1-9]\d{0,2}(?:\.\d{3})+\b(?![.,]\d)/g)) errors.push(`numero scritto all'italiana (punto delle migliaia): ${m[0]}`);
for (const m of vt.matchAll(/\b\d+,\d{1,2}\b(?!\d)/g)) errors.push(`numero scritto all'italiana (virgola decimale): ${m[0]}`);

// Italian words left over.
const IT_WORDS = ["della", "delle", "degli", "nella", "nelle", "sono", "anche", "quando", "perché", "questo", "questa", "che", "non", "più", "il", "lo", "gli", "una", "con", "Domanda", "calcolato", "passo"];
const words = vt.split(/[^\p{L}]+/u);
const left = new Map();
for (const w of words) if (IT_WORDS.includes(w)) left.set(w, (left.get(w) || 0) + 1);
for (const [w, c] of left) (c > 1 ? errors : warns).push(`parola italiana rimasta: "${w}" (${c} volte)`);

for (const w of warns) console.log("AVVISO " + w);
for (const e of errors) console.log("ERRORE " + e);
console.log(errors.length ? `${errors.length} errori` : "ok");
process.exit(errors.length ? 1 : 0);
