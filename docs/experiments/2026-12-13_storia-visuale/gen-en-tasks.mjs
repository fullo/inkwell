// Genera parts/eNN/task.md: tradurre sections/it/NN-*.html in sections/en/NN-*.html.
// Il testo inglese di riferimento (history.md, README.md su main) è incollato per i termini;
// la tabella dei link porta ogni storia.md#x e README.it.md#x al titolo inglese giusto.
// Uso: node check/gen-en-tasks.mjs [eNN ...]
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const corpus = join(root, "work", "tools", "corpus");
const GH = "https://github.com/fullo/inkwell/blob/main/";
const load = (f) => readFileSync(join(corpus, f), "utf8").split("\n");
const pairs = {
	"storia-main.md": { it: load("storia-main.md"), en: load("history-main.md"), itPath: "docs/storia.md", enPath: "docs/history.md", enTitle: "history" },
	"README.it.md": { it: load("README.it.md"), en: load("README-main.md"), itPath: "README.it.md", enPath: "README.md", enTitle: "README" },
};

const slug = (h) => h.trim().toLowerCase().replace(/[^\p{L}\p{N} _-]/gu, "").replace(/ /g, "-");
function headings(lines) {
	const seen = new Map(); let fence = false; const out = [];
	lines.forEach((l, i) => {
		if (l.startsWith("```")) fence = !fence;
		const m = !fence && l.match(/^(#{1,6}) (.+)$/);
		if (!m) return;
		const base = slug(m[2]); const k = seen.get(base) ?? 0; seen.set(base, k + 1);
		out.push({ line: i + 1, level: m[1].length, text: m[2], anchor: k ? `${base}-${k}` : base });
	});
	return out;
}
for (const p of Object.values(pairs)) {
	p.hi = headings(p.it); p.he = headings(p.en);
	if (p.hi.length !== p.he.length) throw new Error(`titoli diversi: ${p.hi.length} contro ${p.he.length}`);
	p.hi.forEach((h, i) => { if (h.level !== p.he[i].level) throw new Error(`livello diverso: ${h.text} / ${p.he[i].text}`); });
}

// English text covering an Italian line range: from the heading that contains `a` to the end of the heading section containing `b`.
function englishFor(p, a, b) {
	let first = p.hi.findLastIndex((h) => h.line <= a); if (first < 0) first = 0;
	let last = p.hi.findLastIndex((h) => h.line <= b); if (last < first) last = first;
	const from = p.he[first].line, to = last + 1 < p.he.length ? p.he[last + 1].line - 1 : p.en.length;
	return { from, to, text: p.en.slice(from - 1, to).join("\n").trimEnd() };
}

// storia.md used by the first parts is older than main: same shift as in gen-tasks.mjs.
const shift = [[19,2],[42,2],[805,1],[1114,14],[1143,12],[1153,4],[1178,175],[1232,2]];
const mapLine = (l) => l + shift.filter(([after]) => l > after).reduce((a, [, d]) => a + d, 0);
const itDir = join(root, "work", "sections", "it");
const files = readdirSync(itDir).filter((f) => /^\d\d-.*\.html$/.test(f) && !f.startsWith("00-")).sort();
const want = process.argv.slice(2);
mkdirSync(join(root, "work", "sections", "en"), { recursive: true });

for (const file of files) {
	const n = file.slice(0, 2), id = file === "12-spec.html" ? "e19" : "e" + n;
	if (want.length && !want.includes(id)) continue;
	const html = readFileSync(join(itDir, file), "utf8");
	const fonte = readFileSync(join(root, "work", "fonti", `${id === "e19" ? "19" : n}.md`), "utf8");
	// English reference text, one block per source block of the Italian task.
	const blocks = [], seenRange = new Set();
	for (const m of fonte.matchAll(/^<<<(\S+), righe (\d+)-(\d+)/gm)) {
		const old = m[1] === "storia.md";
		const p = pairs[old ? "storia-main.md" : m[1]]; if (!p) continue;
		const e = englishFor(p, old ? mapLine(+m[2]) : +m[2], old ? mapLine(+m[3]) : +m[3]);
		const key = `${m[1]}:${e.from}`; if (seenRange.has(key)) continue; seenRange.add(key);
		blocks.push(`<<<${p.enPath}, righe ${e.from}-${e.to}\n${e.text}\n>>>`);
	}
	// Link table: every storia/README link in the fragment, with its English target and title.
	const links = [];
	for (const m of html.matchAll(/<a href="(https:\/\/github\.com\/fullo\/inkwell\/blob\/main\/(docs\/storia\.md|README\.it\.md)(?:#([^"]*))?)">([^<]*)<\/a>/g)) {
		const p = m[2] === "docs/storia.md" ? pairs["storia-main.md"] : pairs["README.it.md"];
		const anchor = m[3] ? decodeURIComponent(m[3]) : "";
		const i = anchor ? p.hi.findIndex((h) => h.anchor === anchor) : -1;
		if (anchor && i < 0) { console.log(`${id}: ancora non trovata: ${m[2]}#${anchor}`); continue; }
		const h = i >= 0 ? p.he[i] : null;
		const href = GH + p.enPath + (h ? "#" + h.anchor : "");
		const title = `${p.enTitle}: ${h ? h.text.replace(/^\d+\. /, "") : p.enPath}`;
		if (!links.some((l) => l.from === m[1])) links.push({ from: m[1], href, title });
	}
	const linkTable = links.length
		? links.map((l) => `- \`${l.from}\` → \`<a href="${l.href}">${l.title}</a>\``).join("\n")
		: "- (nessun link a storia.md o README.it.md in questo pezzo)";
	const md = `# Traduzione ${n}: ${file}

Stai traducendo in inglese un pezzo della pagina web che racconta la storia di Inkwell (un motore di inferenza per
modelli linguistici) con schemi, figure e animazioni. Il pezzo italiano è già finito e verificato: la traduzione deve
dire le stesse cose, con le stesse figure, nell'inglese semplice di \`docs/history.md\`.

1. Copia il file italiano: \`cp sections/it/${file} sections/en/${file}\`. Poi lavora solo su \`sections/en/${file}\`.
2. Traduci con lo strumento \`edit\` (non con bash), un pezzo piccolo alla volta: al massimo 15 righe e un solo oldText per chiamata, dall'inizio alla fine. Se una chiamata a edit non parte, rifalla più piccola.
   Non riscrivere il file intero, non usare script o file temporanei (Python non c'è, \`/tmp\` è fuori dalla cartella
   permessa).
3. Controlla con questi due comandi e correggi finché tutti e due dicono \`ok\`:
   - \`node tools/en-compare.mjs sections/it/${file} sections/en/${file}\`
   - \`node tools/check.mjs sections/en/${file} --fonte sections/it/${file}\`
4. Poi chiama \`deliver\` (files: \`sections/en/${file}\`; checks: i due comandi; doubts: le parole che hai scelto da
   solo). Se qualcosa non è chiaro usa \`ask_supervisor\` invece di indovinare.

## Criteri di accettazione

1. La struttura resta identica a quella italiana: stessi tag, nello stesso ordine, con le stesse classi, gli stessi
   \`id\`, gli stessi \`data-*\`, \`style\` e coordinate SVG. Si traducono solo il testo e gli attributi \`aria-label\`,
   \`data-title\`, \`title\` e \`data-unit\`. \`tools/en-compare.mjs\` lo controlla.
2. I numeri sono gli stessi, scritti all'inglese: virgola per le migliaia, punto per i decimali (1.844 → 1,844;
   62,2 → 62.2; 0,0011 → 0.0011; 1,5-1,8 → 1.5-1.8). Il numero delle sezioni negli \`<h2>\` e nei \`data-title\` non
   cambia.
3. I termini sono quelli del testo inglese incollato qui sotto (per esempio precise / fast / ultra-fast mode, KV cache,
   expert, prompt reading, generation). Se il testo inglese dice una cosa con altre parole, usa le sue.
4. \`Domanda N.M\` diventa \`Question N.M\`; "circa" diventa "about"; le unità restano (token/s, GB, GiB, ms, s).
5. I link a \`docs/storia.md\` e a \`README.it.md\` diventano quelli inglesi di questa tabella, con il testo indicato.
   I link interni alla pagina (\`href="#..."\`) e quelli alle misure restano uguali.
${linkTable}
6. Frasi complete in inglese semplice, come in \`docs/history.md\`: niente parole italiane rimaste, niente aggiunte o
   tagli rispetto al pezzo italiano.
7. Nelle figure SVG il testo inglese deve stare nello stesso spazio di quello italiano: se una scritta diventa più
   lunga, scegli parole più brevi invece di spostare le coordinate.

## Testo inglese di riferimento (dai documenti di Inkwell, ramo main)

${blocks.join("\n\n")}
`;
	const dir = join(root, "parts", id);
	mkdirSync(dir, { recursive: true });
	writeFileSync(join(dir, "task.md"), md);
	console.log(`${id}: ${file}, ${md.length} caratteri, ${links.length} link`);
}
