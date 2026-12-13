// Unisce work-sonnet/shell.html e work-sonnet/sections/it/*.html in out/index.sonnet.html.
import { readFileSync, writeFileSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const GH = "https://github.com/fullo/inkwell/blob/main/";
const v = { lang: "it", title: "Come Inkwell è arrivato fin qui: la storia in figure (versione Sonnet)",
	description: "La storia delle strategie di Inkwell spiegata con schemi, grafici e animazioni: la stessa pagina, scritta da Claude Sonnet 5.5 con gli stessi compiti.",
	h1: "Come Inkwell è arrivato fin qui", subtitle: "La storia delle strategie, in figure (versione scritta da Sonnet 5.5)",
	fulltext_href: GH + "docs/storia.md", fulltext: "il testo completo", other_href: "index.it.html", other_lang: "it", other_label: "versione pi",
	toc: "Indice", footer: "Pagina scritta da Claude Sonnet 5.5 con gli stessi compiti e gli stessi controlli della versione di pi, guidato da Claude, a partire dai documenti del repository fullo/inkwell." };
const shell = readFileSync(join(root, "work-sonnet", "shell.html"), "utf8");
const dir = join(root, "work-sonnet", "sections", "it");
const files = readdirSync(dir).filter((f) => /^\d\d-.*\.html$/.test(f) && !f.startsWith("00-")).sort();
const body = files.map((f) => `<!-- ${f} -->\n` + readFileSync(join(dir, f), "utf8").trim()).join("\n\n");
let html = shell.replace("<!-- SECTIONS -->", body).replace(/\{\{(\w+)\}\}/g, (m, k) => (k in v ? v[k] : m));
const left = html.match(/\{\{\w+\}\}/g); if (left) console.log("segnaposto: " + [...new Set(left)]);
writeFileSync(join(root, "out", "index.sonnet.html"), html);
console.log(`out/index.sonnet.html: ${files.length} frammenti, ${html.length} caratteri`);
