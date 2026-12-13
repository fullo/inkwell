// Genera parts/pNN/task.md e work/fonti/NN.md (italiano) dai blocchi di righe dei documenti di Inkwell.
// Uso: node gen-tasks.mjs [pNN ...]   (senza argomenti: tutti)
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const docs = {
	S: { path: "docs/storia.md", name: "storia.md" },
	R: { path: "README.it.md", name: "README.it.md" },
	N: { path: "docs/storia.md", name: "storia-cd4e0db.md", title: "storia" },
	M: { path: "docs/storia.md", name: "storia-main.md", title: "storia" },
};
for (const d of Object.values(docs)) d.lines = readFileSync(join(root, "work", "tools", "corpus", d.name), "utf8").split("\n");
const GH = "https://github.com/fullo/inkwell/blob/main/";

// GitHub heading anchors: lower case, drop punctuation except - and _, spaces to -.
const slug = (h) => h.trim().toLowerCase().replace(/[^\p{L}\p{N} _-]/gu, "").replace(/ /g, "-");
function anchors(d) {
	if (d.anch) return d.anch;
	const seen = new Map(); let fence = false; d.anch = [];
	d.lines.forEach((l, i) => {
		if (l.startsWith("```")) fence = !fence;
		const m = !fence && l.match(/^(#{1,6}) (.+)$/);
		if (!m) return;
		const base = slug(m[2]); const k = seen.get(base) ?? 0; seen.set(base, k + 1);
		d.anch.push({ line: i + 1, text: m[2], anchor: k ? `${base}-${k}` : base });
	});
	return d.anch;
}
function headingFor(d, line) {
	const h = anchors(d).filter((x) => x.line <= line).pop();
	return h ?? { text: d.name, anchor: "" };
}

const G = [
	"Il file comincia con `<section` e finisce con `</section>`; ogni sezione ha `class=\"chapter\"`, l'`id` e il `data-title` indicati qui sotto.",
	"Ogni numero visibile viene dal testo incollato qui sotto, scritto come lì (punto per le migliaia, virgola per i decimali), con la versione di Inkwell quando il testo la dice. Nessun numero nuovo, nessun conto nuovo. `node tools/check.mjs` lo controlla.",
	"Ogni paragone del testo incollato è in un `div.paragone`, con il punto in cui smette di funzionare in `p.limite` se il testo lo dice.",
	"Le domande del testo incollato ci sono tutte, come `details.domanda`, con la risposta (puoi accorciarla, senza cambiarne il senso).",
	"Frasi complete in italiano semplice, con i termini del testo. Il testo spiega le figure: chi guarda solo le figure e le didascalie capisce l'idea della sezione.",
	"Il testo incollato viene da più punti dei documenti: nella sezione diventa un racconto solo, nell'ordine indicato nei criteri, e un numero che il testo ripete compare una volta sola.",
	"Ogni sezione finisce con un `p.fonte` con i link indicati qui sotto (testo del link: il titolo indicato).",
	"Usa solo classi e attributi di CONTRATTO.md; colori negli SVG solo con le classi `c-*`.",
	"Niente Markdown dentro l'HTML (`<em>`, `<strong>`, non asterischi). La shell stampa già le etichette di `.paragone`, `.misure`, `.qualita`, `.no` e `.idea`: dentro quei riquadri niente `<h3>`/`<h4>` di titolo. Nelle domande la domanda sta nel `<summary>` (`<b>Domanda N.M</b> testo?`) e nel corpo solo la risposta. Ogni linea o freccia SVG ha `class=\"stroke\"`; le barre di una stessa figura sono in scala tra loro. `span.calc` scrive da solo \" calcolato\" dopo il suo contenuto: avvolge solo il numero, senza la parola \"calcolato\" accanto, e in una barra va nell'etichetta (`<span class=\"calc\"></span>`), non nel valore. Una tabella con più di tre colonne o con testo lungo nelle celle diventa una griglia di schede, perché sul telefono una tabella larga esce dallo schermo.",
];

// Each part: n, file, src: [[doc, from, to]], sections: [[id, title, h2, what]]
const parts = [
	{ n: "02", file: "02-intro.html", src: [["S", 1, 46], ["S", 48, 77], ["S", 79, 99]], sections: [
		["intro", "Cosa imparerai", "Cosa imparerai", "\"Alla fine saprai\" come una griglia di schede con un'icona SVG semplice ciascuna; \"Cosa serve sapere prima\" in un riquadro; la frase sulla macchina delle misure (CPU, RAM, scheda, sistema) come una piccola figura del PC. NON il percorso di lettura di storia.md: la pagina ha il suo indice"],
		["tempo", "Linea del tempo", "Le versioni, in breve", "una linea del tempo verticale con tutte le versioni del diagramma (versione, data, novità), ogni versione un nodo; i nodi del Mac (0.7.1, 0.7.3) di un altro colore"],
		["modello", "Il modello", "Il modello in un disegno", "una `figure.anim` di un token che attraversa gli strati 0-5, poi tre giri degli strati 6-17 (un passo per giro, con il contatore dei giri), poi 18-23, fino a 48 passaggi; una figura di un passaggio: l'attenzione (finestra di 1.024 token in 40 passaggi, tutti i token in 8) e una griglia di 128 quadratini con 8 accesi (gli esperti scelti)"],
	] },
	{ n: "03", file: "03-memoria.html", src: [["S", 101, 171], ["S", 1507, 1515]], sections: [
		["memoria", "1. Scrivere un token", "<span class=\"num\">1</span> Scrivere un token è un problema di memoria", "nell'ordine: il problema; una `figure.anim` dell'autostrada (magazzino VRAM, fabbrica di calcolo, camion con `.flow`, la fabbrica che aspetta); il conto del limite in `div.formula`; i tre rimedi della 0.1 (leggere meno, una volta sola, non aspettare mai), un passo dell'animazione o una figura ciascuno; barre dei token/s della 0.1 (40, 58,8, 64,5) con `data-max=\"150\"`, spiegando che la scala è il limite calcolato; la cache KV che si aggiunge ai byte per token (limite a 128K 105 calcolato con `span.calc`, 52 misurati nella 0.5); la velocità che cala con il contesto e la retta 1/velocità = a + b·n (dalla Domanda 1.2 e dal paragrafo \"Velocità e lunghezza del contesto\": a 256K la KV mista è 2,3 GB, quasi quanto i 2,8 GB di pesi), come figura con due rettangoli che crescono; le domande 1.1-1.3"],
	] },
	{ n: "04", file: "04-calcolo.html", src: [["S", 173, 225], ["S", 1446, 1462]], sections: [
		["calcolo", "2. Leggere un prompt", "<span class=\"num\">2</span> Leggere un prompt è un problema di calcolo", "nell'ordine: il problema; una `figure.anim` a due righe (generazione: un carico di pesi per un token; prompt: lo stesso carico per 512 token sul nastro dei tensor core); il paragone della catena di montaggio; barre della 0.4 a 32K (da 471 a 906); la tabella \"Cosa abbiamo provato da llama.cpp\" come schede con un segno adottata / provata e lasciata / non serve, con i numeri di ciascuna; le domande 2.1-2.2"],
	] },
	{ n: "05", file: "05-kv.html", src: [["S", 227, 289], ["S", 1270, 1278], ["S", 1405, 1409], ["S", 1434, 1444]], sections: [
		["kv", "3. La cache KV", "<span class=\"num\">3</span> La cache KV: comprimere la memoria prima dei pesi", "nell'ordine: il problema; una figura dei byte per token (17 KB a 8 bit, 9 KB a 4 bit) come rettangoli proporzionali; la finestra scorrevole (40 passaggi, 1.024 token, 250 MB fissi) contro gli 8 globali; una `figure.anim` della KV mista (l'anello degli ultimi 8.192 token a 8 bit che avanza, i token vecchi che restano a 4 bit); barre della memoria a 256K (2,3 GB contro 8,6 GB, `span.calc`); il costo in qualità di ogni formato come barre del ΔNLL (8 bit, mista, 4 bit, e i pesi da 4 a 3 bit come scala), una volta sola anche se il testo lo ripete; il paragone dei prezzi arrotondati; la tabella del contesto massimo della 0.5 (righe di Inkwell e di llama.cpp) come barre o schede; le domande 3.1-3.2"],
	] },
	{ n: "06", file: "06-ripresa.html", src: [["S", 321, 364], ["S", 1422, 1433], ["S", 1568, 1571], ["R", 104, 136]], sections: [
		["ripresa", "4. Riprendere senza rileggere", "<span class=\"num\">4</span> Riprendere senza rileggere", "nell'ordine: il problema; una `figure.anim` della sequenza client / Inkwell / disco (un passo per ogni riga del diagramma); il paragone del segnalibro; la cache su disco con un prompt di 27.600 token (68 s contro 0,27 s); la ripresa a 128K misurata con la 0.5 come una linea del tempo per motore (prima richiesta, salvataggio, avvio, ripristino, risposta) con Inkwell e llama.cpp; la stessa prova con la 0.7.4 (10,1 s contro 222 s, o 13,4 s con lo slot a mano); \"una giornata di lavoro\" della 0.7.4 come barre impilate per motore (leggere, scrivere, 3 riprese) con i totali; la domanda 5.1 (chiamala \"Domanda 4.1\")"],
	] },
	{ n: "07", file: "07-modalita.html", src: [["S", 291, 319], ["S", 1280, 1287], ["R", 589, 621], ["R", 1036, 1062], ["R", 785, 800]], sections: [
		["modalita", "5. Tre file, tre modalità", "<span class=\"num\">5</span> Tre file, tre modalità", "nell'ordine: il problema; le tre cartine (preciso, veloce, ultra-veloce) con file e dimensione; come sceglie il server, come diagramma di flusso; la tabella della 0.7.4 (VRAM, prompt, generazione, token uguali, ΔNLL) come tre colonne di schede con barre; una figura a punti \"una previsione su 13 diversa\" contro \"una su 25\"; poi **gli stessi lavori con le tre modalità**, una scheda per lavoro, ognuna con quello che il testo dice per ciascuna modalità e niente di più: (a) una conversazione su 32K token; (b) un agente che lavora su 128K token di codice; (c) un libro di 99.206 token; (d) un contesto di 262.144 token (`--ctx auto`); (e) una scheda da 12 GB. Dove il testo non ha il numero di una modalità, la scheda lo dice (\"non misurato con la 0.7.4\", \"non provata su una scheda da 12 GB\") invece di stimarlo; la domanda 4.1 (chiamala \"Domanda 5.1\")"],
	] },
	{ n: "08", file: "08-kernel.html", src: [["S", 366, 446], ["S", 1464, 1470]], sections: [
		["kernel", "6. La 0.5: kernel per l'hardware", "<span class=\"num\">6</span> La 0.5: gli stessi kernel, scritti per l'hardware", "nell'ordine: il problema; il profiler; quattro piccole figure, una per spreco (letture byte per byte: 32 byte consegnati, 5-8 usati; conflitti di banco: 32 banchi e la fila; onde mezze vuote; divisioni pensate per il massimo); una `figure.anim` dei 36 cassieri (128 clienti in onde da 72, il secondo giro con 56 e 16 cassieri fermi; poi 576 cestini in onde piene e la ricombinazione); la ricombinazione delle 9 parti con il sink; la tabella dei kernel 0.4/0.5 come coppie di barre; il risultato sul motore intero; le domande 6.1-6.2 (la 6.3 va nella sezione su llama.cpp)"],
	] },
	{ n: "09", file: "09-v06.html", src: [["S", 456, 571]], sections: [
		["v06", "7. La 0.6: ogni parte del token", "<span class=\"num\">7</span> La 0.6: ogni parte del token", "nell'ordine: il problema e i tre obiettivi come tre cartellini; le idee prese da altri motori; le cinque modifiche del prompt come barre che crescono (da 1.307 a 1.844) con la linea dell'obiettivo 1.800; una `figure.anim` del foglio di calcolo della convoluzione (un lavoratore per colonna dalla riga 1 alla 2.048, poi 128 lavoratori con 16 righe ciascuno); i registri (168 per thread: 3 blocchi; 128: 4 blocchi); il token a 32K come una barra divisa nei cinque pezzi misurati; le modifiche della generazione come barre (da 63,4 a 71,9) con la linea dell'obiettivo 75; l'attenzione con gli interi e il calcolo con `dp4a` in `div.formula`; la qualità controllata. Questa sezione continua nel frammento successivo: qui NON mettere `p.fonte` né domande"],
	] },
	{ n: "10", file: "10-v06b.html", src: [["S", 573, 591], ["S", 608, 648]], sections: [
		["v06b", "7. Cosa non ha funzionato", "<span class=\"num\">7</span> La 0.6: cosa non ha funzionato, e gli obiettivi", "nell'ordine: i quattro tentativi come quattro schede `div.no` (idea, cosa è successo, perché); una `figure.anim` della cucina con i foglietti (cinque postazioni con un foglietto ciascuna, poi un foglietto unico e i cuochi che aspettano al passe); gli obiettivi come tre cartellini raggiunto/mancato; perché la generazione non è arrivata a 75; una frase che rimanda al confronto con llama.cpp nella sezione 12; le domande 7.1-7.3. Link di `p.fonte` per tutto il capitolo 7"],
	] },
	{ n: "11", file: "11-esperti.html", src: [["S", 650, 765], ["S", 1517, 1527], ["S", 801, 844]], sections: [
		["esperti", "8. La 0.7: gli esperti in RAM", "<span class=\"num\">8</span> La 0.7: gli esperti che servono di più restano sulla scheda", "nell'ordine: il problema, con la scheda da 16 GB riempita (pesi, KV, buffer) e gli esperti che restano fuori; il bus PCIe (13-14 GB/s) contro la memoria della scheda (423-429 GB/s) come due tubi di larghezza diversa; dal paragrafo \"Velocità e memoria per modalità\" il confronto Q4_K_XL / NVFP4 ufficiale (quanti GB in RAM e quanta velocità); una `figure.anim` della biblioteca (scaffali interi in magazzino, poi solo i libri rari uno per uno); il loop che rende alcuni esperti tre volte più cari; una `figure.anim` dei due buffer da 128 MB che si alternano mentre il layer precedente calcola; la tabella 0.6/0.7 come coppie di barre; la prova di controllo e il limite; \"Cosa non abbiamo fatto\" come schede `div.no`; le domande 8.1-8.4"],
	] },
	{ n: "12", file: "12-lru.html", src: [["S", 1054, 1140], ["S", 1144, 1177]], sections: [
		["lru", "9. La 0.7.4: la cache degli esperti", "<span class=\"num\">9</span> La 0.7.4: gli esperti si spostano mentre il modello scrive", "nell'ordine: una frase che lega questa sezione alla 8 (stesso problema, profilo fisso); le due sessioni (A sullo stesso progetto, B che cambia argomento) con la velocità del turno del ragù; una `figure.anim` del bancone con posti fissi (arriva un libro dal magazzino, esce quello chiesto meno di recente, dopo poche richieste il bancone ha i libri di cucina); la simulazione; una `figure.anim` dello scambio sul posto tra un esperto in RAM e uno in VRAM (si scambiano i byte, la memoria usata non cambia); l'alternativa scartata (0,1 ms per token); la tabella 0.7.2/0.7.4 come coppie di barre; simulazione contro misura (+9% e +34% stimati, +7% e +33% misurati); le misure della versione pubblicata; \"Cosa non abbiamo fatto\" come schede `div.no`; le domande 11.1-11.4 (chiamale 9.1-9.4); il conto semplice dello scambio (+20% per byte, una volta sola) con la retta ms per token in `div.formula`; \"Cosa cambia per chi usa Inkwell da un harness\" in una frase e una figura (+7%, +33%, +32%)"],
	] },
	{ n: "19", file: "12-spec.html", src: [["N", 1181, 1344]], sections: [
		["spec", "10. Un esperimento fermato", "<span class=\"num\">10</span> Un esperimento fermato: scrivere più token in un passo", "nell'ordine: una frase che dice che è un'idea provata e fermata, non una versione (il codice è nel branch, link al branch); una `figure.anim` della decodifica speculativa (la bozza propone 5 token, il modello li controlla in un passo, tiene i primi giusti, al primo errore mette il suo token e butta il resto); il paragone del dettato con `p.limite` (conviene solo se controllare la riga costa poco più di una parola); perché in teoria la qualità non cambia; le tre fonti di bozza come tre schede (rete MTP, rete nostra, ricerca nel prompt) con il limite del 10% del contesto; il patto del +10%; la prima misura (74,3 contro 35,2-35,4 token/s) come barre e il conto degli 11,3 passi in `div.formula`; la sorpresa dei 128 esperti: una figura di 9 token con i loro 8 esperti su una griglia di 128 che si sommano, e la tabella di `unionbench` come barre (da 1,56-1,64 a 3,92-4,27; per gli intervalli scrivi l'intervallo come nel testo); i quattro giri sui kernel come barre del costo con 8 bozze (14,1, 8,8, 6,7) e la tabella del giro 3; la retta 1,7 + 0,62 per token in `div.formula` con il tetto di 1,35 volte (`span.calc`, è un calcolo); la scoperta dello split-K come `div.qualita`; l'ultima misura sulle richieste vere (tabella spenta/accesa a temperatura 0 e 0,7 come barre; +2,4% e −2,6%, bozze tenute dal 41 all'85%); il confronto di qualità non riuscito; \"Cosa ci ha insegnato\" come quattro schede; \"Cosa non abbiamo fatto\" come `div.no`; le domande 12.1-12.3 (chiamale 10.1-10.3). Il testo cita \"il modello in un disegno\": nella pagina il link è `#modello`. Il link alle misure va su https://github.com/fullo/inkwell/blob/main/docs/measurements/2026-12-12_spec-real/results.md"],
	] },
	{ n: "13", file: "13-agenti.html", src: [["S", 767, 799]], sections: [
		["agenti", "11. Chi usa Inkwell da un agente", "<span class=\"num\">11</span> Chi usa Inkwell da un agente", "nell'ordine: che cos'è un harness, con una `figure.anim` del giro (conversazione, richiesta di uno strumento, risultato, token nuovi da leggere, compattazione); perché la lettura del prompt conta quanto la generazione, con il conto dei 10.000 token (8 s contro 12 s, come dice il testo); Inkwell come sotto-modello di un modello più grande; la prova del 9 dicembre come figura: il compito intero (2 ore e 21 minuti, non finito, 14 compattazioni) contro 5 pezzi (26 minuti in modalità precisa, circa 15 in veloce e ultra-veloce); la ripetizione con la 0.7 e perché una prova sola non dice nulla sul motore"],
	] },
	{ n: "14", file: "14-mac.html", src: [["S", 881, 996], ["S", 1021, 1052]], sections: [
		["mac", "12. Inkwell sul Mac", "<span class=\"num\">12</span> Inkwell sul Mac", "nell'ordine: le due cucine con la stessa porta (server, chat, console fuori; CUDA e Metal dentro); due figure affiancate della memoria (PC: VRAM 16 GB separata dalla RAM; Mac: una memoria unificata con la parte che macOS lascia alla GPU); le scelte, con una figura del file mappato a viste sovrapposte; le quattro lezioni come quattro schede; la tabella 0.7.2 → 0.7.3 come coppie di barre; \"Cosa non abbiamo fatto\" come schede `div.no`; una frase che rimanda al confronto con llama.cpp sul Mac nella sezione 12; le domande 10.1-10.3 (chiamale 12.1-12.3)"],
	] },
	{ n: "15", file: "15-llama-storia.html", src: [["S", 1316, 1333], ["S", 447, 453], ["S", 1366, 1389], ["S", 592, 606]], sections: [
		["llama", "13. Contro llama.cpp", "<span class=\"num\">13</span> Contro llama.cpp, versione per versione", "nell'ordine: perché si confronta a parità di bit (stesso formato della memoria, stessa qualità); una figura che mostra come è cambiato il distacco versione per versione: 0.4 (llama.cpp legge i prompt circa 1,7 volte più in fretta), 0.5 (llama.cpp legge il 26% più in fretta a 32K, Inkwell scrive più in fretta), 0.6 (Inkwell legge il 31-34% più in fretta); la tabella della 0.4 come coppie di barre; la tabella della 0.5 sul contesto lungo come coppie di barre; la tabella della 0.6 a parità di bit come coppie di barre; la nota sul vecchio confronto sbagliato (6 volte); la domanda 6.3 (chiamala 13.1). Questa sezione continua nel frammento successivo: qui NON mettere `p.fonte`"],
	] },
	{ n: "16", file: "16-llama-oggi.html", src: [["R", 56, 102], ["R", 137, 176], ["S", 1141, 1142], ["S", 997, 1019]], sections: [
		["llamaoggi", "13. llama.cpp oggi", "<span class=\"num\">13</span> Contro llama.cpp, oggi (0.7.4)", "nell'ordine: le due build di llama.cpp e perché due; la tabella del confronto della 0.7.4 come gruppi di barre (Inkwell, build di Unsloth, build ufficiale) per il file veloce a 8 bit e a 4 bit, per il file preciso, con un segno dove ci sono esperti nella RAM; ripresa, ago nel pagliaio e contesto più lungo come tre schede; il Mac: perché il confronto giusto è a 16 bit (la flash attention di llama.cpp su Metal non sa eseguire l'attenzione di Inkling 2) e la tabella come coppie di barre; dove llama.cpp è ancora più veloce, detto chiaramente. NON ripetere la giornata di lavoro e i tre casi d'uso: sono nelle sezioni 4 e 5"],
	] },
	{ n: "17", file: "17-verifica.html", src: [["S", 846, 879], ["S", 1410, 1421], ["S", 1562, 1566]], sections: [
		["verifica", "14. Più veloce, non peggiore", "<span class=\"num\">14</span> Come si controlla che più veloce non voglia dire peggiore", "nell'ordine: i quattro controlli come una scala dal più preciso al più pratico; l'ago nel pagliaio, con una figura di un testo lungo e l'ago al 10%, 50% e 90%, e la tabella della 0.5 come griglia di caselle 3/3; la fascia di rumore (±0,0005) e gli intervalli della 0.5 che si sovrappongono (da +0,0051 a +0,0056 contro da +0,0049 a +0,0059) disegnati su un asse; le domande 9.1-9.2 (chiamale 14.1-14.2)"],
	] },
	{ n: "18", file: "18-glossario.html", src: [["S", 1198, 1232]], sections: [
		["glossario", "Glossario", "Glossario", "il glossario come griglia di schede (termine in grassetto, definizione), nello stesso ordine del testo"],
	] },
];

// storia.md on main (aaa1390 + 7d8ef0d) moved lines: map the old ranges of the parts not yet generated.
const shift = [[19,2],[42,2],[805,1],[1114,14],[1143,12],[1153,4],[1178,175],[1232,2]];
const mapLine = (l) => l + shift.filter(([after]) => l > after).reduce((a, [, d]) => a + d, 0);
for (const p of parts) {
	if (+p.n < 5) continue;
	if (p.n === "12") { p.src = [["M", 1059, 1159], ["M", 1163, 1222]]; continue; }
	if (p.n === "19") { p.src = [["M", 1223, 1387]]; continue; }
	if (p.n === "18") { p.src = [["M", 1408, 1444]]; continue; }
	p.src = p.src.map(([d, a, b]) => d === "S" ? ["M", mapLine(a), mapLine(b)] : [d, a, b]);
}

function task(p) {
	const blocks = p.src.map(([k, a, b]) => {
		const d = docs[k];
		return { label: `${d.name}, righe ${a}-${b}`, text: d.lines.slice(a - 1, b).join("\n"), h: headingFor(d, a), d };
	});
	const text = blocks.map((b) => `<<<${b.label}\n${b.text}\n>>>`).join("\n\n");
	writeFileSync(join(root, "work", "fonti", `${p.n}.md`), text);
	const links = [];
	for (const b of blocks) {
		const href = GH + b.d.path + (b.h.anchor ? "#" + b.h.anchor : "");
		if (!links.some((l) => l.href === href)) links.push({ href, title: `${b.d.name.startsWith("storia") ? "storia" : "README"}: ${b.h.text.replace(/^\d+\. /, "")}` });
	}
	const crit = [...G];
	p.sections.forEach(([id, title, h2, what]) => {
		crit.push(`Sezione \`id="${id}"\`, \`data-title="${title}"\`, \`<h2>${h2}</h2>\`. Contenuto e figure: ${what}.`);
	});
	crit.push(`Link di \`p.fonte\` (uno per riga di questo elenco, nell'ordine): ${links.map((l) => `[${l.title}](${l.href})`).join("; ")}.`);
	crit.push("Almeno una figura per ogni idea del testo, oltre a quelle richieste. Le figure sono chiare anche senza il testo intorno: etichette leggibili dentro l'SVG, che non si sovrappongono, e didascalie che dicono che cosa guardare.");
	const files = p.sections.length;
	const md = `# Pezzo ${p.n}: ${p.sections.map((s) => s[1]).join(", ")}

Stai costruendo un pezzo della pagina web che racconta la storia di Inkwell (un motore di inferenza per modelli
linguistici) a una persona con una memoria molto visuale: schemi, esempi grafici e animazioni al posto dei muri di
testo, con tutto il rigore del testo originale. La pagina è divisa per temi; questo pezzo ne copre ${files === 1 ? "uno" : files}.

1. Leggi \`CONTRATTO.md\` (classi, attributi, regole del testo). Non leggere altri file del progetto: tutto il testo
   che serve è incollato in fondo a questo compito (ed è anche in \`fonti/${p.n}.md\`).
2. Scrivi **un solo file**: \`sections/it/${p.file}\`. Non toccare altri file.
3. Controlla con \`node tools/check.mjs sections/it/${p.file} --fonte fonti/${p.n}.md\` e correggi finché dice \`ok\`.
   Gli AVVISO non bloccano, ma ognuno va letto.
4. Poi chiama \`deliver\` (files: \`sections/it/${p.file}\`; checks: il comando del punto 3; doubts: le scelte che hai
   fatto da solo). Se qualcosa non è chiaro usa \`ask_supervisor\` invece di indovinare.

Scrivi il file a blocchi (prima la struttura con i titoli, poi una figura alla volta con \`edit\`, al massimo una
sessantina di righe per volta), così ogni scrittura resta piccola. Python non c'è e \`/tmp\` è fuori dalla cartella
permessa: non costruire il file con script o file temporanei, e non cancellarlo né riscriverlo tutto dopo la prima scrittura: le correzioni si fanno con \`edit\`. Negli SVG le linee e le frecce hanno \`class="stroke"\`
(più \`flow\` se si muovono), e nessun testo si sovrappone a un altro o esce dal \`viewBox\`.

## Criteri di accettazione

${crit.map((c, i) => `${i + 1}. ${c}`).join("\n")}

## Testo (dai documenti di Inkwell)

${text}
`;
	const dir = join(root, "parts", `p${p.n}`);
	mkdirSync(dir, { recursive: true });
	writeFileSync(join(dir, "task.md"), md);
	return md.length;
}

const want = process.argv.slice(2);
mkdirSync(join(root, "work", "fonti"), { recursive: true });
mkdirSync(join(root, "work", "sections", "it"), { recursive: true });
for (const p of parts) if (!want.length || want.includes("p" + p.n)) console.log(`p${p.n}: ${task(p)} caratteri`);
