// Apre una pagina in Edge headless (CDP), raccoglie errori JS, controlla struttura e overflow, salva screenshot.
// Uso: node render.mjs <file.html> <cartella-screenshot> [--full]
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, rmSync } from "node:fs";
import { resolve, join } from "node:path";
import { pathToFileURL } from "node:url";

const file = resolve(process.argv[2]);
const outDir = resolve(process.argv[3] ?? "shots");
const full = process.argv.includes("--full");
mkdirSync(outDir, { recursive: true });
const port = 9333 + Math.floor(Math.random() * 500);
const prof = join(outDir, ".edge-profile-" + port);
const browser = process.env.BROWSER || (process.platform === "darwin" ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" : "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe");
const edge = spawn(browser,
	["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`, "--no-first-run", "--disable-gpu", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 150; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; } catch { await sleep(200); } }
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0; const pend = new Map(); const problems = [];
ws.addEventListener("message", (e) => {
	const m = JSON.parse(e.data);
	if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); }
	if (m.method === "Runtime.exceptionThrown") problems.push("ECCEZIONE " + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text));
	if (m.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(m.params.type)) problems.push("CONSOLE " + m.params.args.map((a) => a.value ?? a.description).join(" "));
	if (m.method === "Log.entryAdded" && m.params.entry.level === "error") problems.push("LOG " + m.params.entry.text);
});
const cdp = (method, params = {}) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (expr) => (await cdp("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true })).result?.result?.value;
await cdp("Runtime.enable"); await cdp("Log.enable"); await cdp("Page.enable");

async function shot(name, w, h, dark) {
	await cdp("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: w < 600 });
	await cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: dark ? "dark" : "light" }] });
	await cdp("Page.navigate", { url: pathToFileURL(file).href });
	await sleep(4500);
	const info = await ev(`(() => {
		const secs = [...document.querySelectorAll('section.chapter')].map(s => s.id);
		const nav = document.querySelectorAll('#indice a').length;
		const anims = [...document.querySelectorAll('figure.anim')].map(f => ({ id: f.closest('section')?.id, ctrl: !!f.querySelector('button'), on: f.querySelectorAll('.on').length }));
		const vw = document.documentElement.clientWidth;
		const wide = [...document.querySelectorAll('main *')].filter(e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.right > vw + 2; }).slice(0, 8).map(e => e.tagName + '.' + e.className + ' in ' + (e.closest('section')?.id ?? '?') + ' right=' + Math.round(e.getBoundingClientRect().right));
		const hscroll = document.documentElement.scrollWidth > vw + 2;
		const ids = [...document.querySelectorAll('[id]')].map(e => e.id); const dup = ids.filter((x, i) => ids.indexOf(x) !== i);
		const badLinks = [...document.querySelectorAll('a[href^="#"]')].map(a => a.getAttribute('href').slice(1)).filter(x => x && !document.getElementById(x));
		return { secs, nav, anims, wide, hscroll, dup, badLinks, height: document.documentElement.scrollHeight };
	})()`);
	const shotParams = { format: "png" };
	if (full) { shotParams.captureBeyondViewport = true; shotParams.clip = { x: 0, y: 0, width: w, height: Math.min(info.height, 16000), scale: 1 }; }
	const img = await cdp("Page.captureScreenshot", shotParams);
	writeFileSync(join(outDir, `${name}.png`), Buffer.from(img.result.data, "base64"));
	return info;
}

const res = {};
res.desktop = await shot("desktop", 1400, 900, false);
res.dark = await shot("dark", 1400, 900, true);
res.mobile = await shot("mobile", 390, 844, false);
console.log(JSON.stringify({ problems: [...new Set(problems)], ...res }, null, 1));
// Browser.close ferma anche i processi figli: con il solo kill() restano vivi, tengono aperti i file e il profilo (600 MB) non si cancella.
const closed = edge.exitCode !== null ? Promise.resolve() : new Promise((r) => edge.once("exit", r));
ws.send(JSON.stringify({ id: ++id, method: "Browser.close" }));
await Promise.race([closed, sleep(10000)]);
ws.close(); edge.kill();
// I processi figli possono lasciare i file qualche secondo dopo l'uscita: riprova per 30 s, poi avvisa.
for (let i = 0; ; i++) {
	try { rmSync(prof, { recursive: true, force: true }); break; }
	catch (e) {
		if (i >= 60) { console.error("Profilo temporaneo non cancellato: " + prof + " (" + e.message + ")"); process.exitCode = 1; break; }
		await sleep(500);
	}
}
