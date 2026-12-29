// Inkwell configuration helper: questions -> start command, variables and the reason for each choice.
// Every number below comes from a measurement or a document in the repository; the link is next to it.
// Data as of Inkwell 0.8.2. The precise-mode numbers (experts in RAM) were measured with 0.8.1
// (docs/measurements/2026-12-21_v0.8.1-readme); the others with 0.8 or earlier, where 0.8.1 runs the same code.
// 0.8.2 keeps the defaults of `serve` and measures the same speed within 0.3% in prompt reading at 32K
// (docs/measurements/2026-12-21_splitk); INKWELL_LOAN=1 is an option this page does not suggest.
// 0.9.0 does not change the engine (same kernels, weights and defaults), so every number here holds for it.
// 0.10.0 adds the Qwen4 and Mistral 5 Nano engines and leaves the Inkling defaults as they were: this page is still
// about Inkling only (the other two models are in the README section "Other models").
// When a measurement changes, change it here and in the linked file together.
(function () {
  "use strict";
  var IT = document.documentElement.lang === "it";
  function t(en, it) { return IT ? it : en; }

  var GH = "https://github.com/fullo/inkwell/blob/main/";
  var README = GH + (IT ? "README.it.md" : "README.md");
  var BENCH = GH + (IT ? "docs/benchmark.it.md" : "docs/benchmark.md");
  function rd(en, it) { return README + "#" + (IT ? it : en); }
  function bn(en, it) { return BENCH + "#" + (IT ? it : en); }
  var SRC = {
    install: rd("installation", "installazione"),
    recommended: rd("recommended-setup", "configurazione-consigliata"),
    modes: rd("modes-precise-fast-and-ultra-fast", "modalità-precisa-veloce-e-ultra-veloce"),
    kv: rd("long-context-kv-cache-compression-and-the-disk-cache", "contesto-lungo-compressione-della-kv-e-cache-su-disco"),
    precise: rd("the-precise-gguf-from-the-official-weights", "il-gguf-preciso-dai-pesi-ufficiali"),
    mac: rd("macos-apple-silicon", "macos-apple-silicon"),
    access: rd("access-from-other-machines", "accesso-da-altre-macchine"),
    apps: rd("connecting-apps", "collegare-le-app"),
    harness: rd("for-harness-authors", "per-chi-scrive-harness"),
    trouble: rd("troubleshooting", "problemi-comuni"),
    speed: bn("speed", "velocità"),
    quality: bn("quality", "qualità"),
    benchMac: bn("on-a-mac", "su-mac"),
    ctxauto: GH + "docs/measurements/2026-12-09_ctx-auto/results.md",
    mac08: GH + "docs/measurements/2026-12-13_v0.8-mac-m5/readme/results.md",
    mac16: GH + "docs/measurements/2026-12-11_v0.7.1-mac/results.md",
    pimaster: GH + "docs/measurements/2026-12-09_pi-master/results.md",
    inkpen: "https://github.com/fullo/inkpen#install",
    sandbox: "https://github.com/fullo/inkpen#sandbox-per-project-allowed-folders-and-bash-timeout"
  };

  var MODELS = {
    fast: { file: "Inkling-2-Mini-UD-IQ3_XXS.gguf", size: t("11.7 GB", "11,7 GB") },
    ultra: { file: "Inkling-2-Mini-UD-IQ2_XXS.gguf", size: t("8.5 GB", "8,5 GB") },
    precise: { file: "Inkling-2-Mini-official-NVFP4.gguf", size: t("15.6 GB", "15,6 GB") }
  };

  var PRI = {
    q: t("quality (fewer errors)", "qualità (meno errori)"),
    c: t("context (longer documents and conversations)", "contesto (documenti e conversazioni più lunghi)"),
    s: t("speed (tokens per second)", "velocità (token al secondo)")
  };

  var state = { os: "win", hw: "pc16", use: "browser", order: ["q", "c", "s"], access: "local" };

  // ---------- questions ----------
  var Q = [
    { key: "os", title: t("1. Which system will run Inkwell?", "1. Su quale sistema girerà Inkwell?"),
      opts: [["win", "Windows"], ["linux", t("Linux (also WSL 2)", "Linux (anche WSL 2)")], ["mac", "macOS"]] },
    { key: "hw", title: t("2. Which graphics card or Mac?", "2. Quale scheda video o quale Mac?"),
      opts: function () {
        if (state.os === "mac") return [
          ["mac24", t("Apple chip with 24 GB of memory or more (measured: M5 Pro, 24 GB)", "Chip Apple con 24 GB di memoria o più (misurato: M5 Pro, 24 GB)")],
          ["mac16", t("Apple chip with 16 GB (measured once: M1 Pro, 16 GB)", "Chip Apple con 16 GB (misurato una volta: M1 Pro, 16 GB)")],
          ["macintel", t("Intel Mac, or an Apple chip with less than 16 GB", "Mac Intel, oppure chip Apple con meno di 16 GB")]];
        return [
          ["pc16", t("NVIDIA RTX 50-series with 16 GB (measured: RTX 5060 Ti 16 GB)", "NVIDIA RTX serie 50 con 16 GB (misurata: RTX 5060 Ti 16 GB)")],
          ["pc12", t("NVIDIA RTX 50-series with 12 GB (not tested)", "NVIDIA RTX serie 50 con 12 GB (non provata)")],
          ["pcother", t("another card (RTX 40-series or older, AMD, Intel)", "un'altra scheda (RTX serie 40 o precedenti, AMD, Intel)")]];
      } },
    { key: "use", title: t("3. Which program will talk to Inkwell?", "3. Quale programma userà Inkwell?"),
      opts: [["browser", t("the chat in the browser", "la chat nel browser")], ["claude", "Claude Code"],
        ["pi", t("pi with Inkpen", "pi con Inkpen")], ["unsloth", "Unsloth Studio"], ["openwebui", "Open WebUI"],
        ["openai", t("another OpenAI-compatible app (Continue, the openai SDK, ...)", "un'altra app compatibile OpenAI (Continue, l'SDK openai, ...)")],
        ["ollama", t("an Ollama-compatible app", "un'app compatibile Ollama")]] },
    { key: "order", title: t("4. Put your priorities in order (the first one counts most)", "4. Metti in ordine le tue priorità (la prima conta di più)") },
    { key: "access", title: t("5. Who must reach Inkwell?", "5. Chi deve raggiungere Inkwell?"),
      opts: [["local", t("only programs on this computer", "solo i programmi di questo computer")],
        ["net", t("also other machines on the local network (phone, another PC)", "anche altre macchine della rete locale (telefono, un altro PC)")],
        ["netlocal", t("other machines with the key, programs on this computer without it", "altre macchine con la chiave, i programmi di questo computer senza")]] }
  ];

  function el(tag, attrs, kids) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) {
      if (k === "text") e.textContent = attrs[k];
      else if (k === "html") e.innerHTML = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    (kids || []).forEach(function (c) { if (c) e.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return e;
  }

  function renderForm() {
    var form = document.getElementById("questions");
    form.innerHTML = "";
    Q.forEach(function (q) {
      var fs = el("fieldset", { class: "q" }, [el("legend", { text: q.title })]);
      if (q.key === "order") {
        var ol = el("ol", { class: "order" });
        state.order.forEach(function (p, i) {
          var up = el("button", { type: "button", class: "mv", "aria-label": t("move up: ", "sposta su: ") + PRI[p], text: "↑" });
          var dn = el("button", { type: "button", class: "mv", "aria-label": t("move down: ", "sposta giù: ") + PRI[p], text: "↓" });
          if (i === 0) up.disabled = true;
          if (i === state.order.length - 1) dn.disabled = true;
          up.onclick = function () { swap(i, i - 1); };
          dn.onclick = function () { swap(i, i + 1); };
          ol.appendChild(el("li", {}, [el("span", { class: "pri", text: (i + 1) + ". " + PRI[p] }), up, dn]));
        });
        fs.appendChild(ol);
      } else {
        var opts = typeof q.opts === "function" ? q.opts() : q.opts;
        if (!opts.some(function (o) { return o[0] === state[q.key]; })) state[q.key] = opts[0][0];
        opts.forEach(function (o) {
          var id = q.key + "-" + o[0];
          var inp = el("input", { type: "radio", name: q.key, id: id, value: o[0] });
          if (state[q.key] === o[0]) inp.checked = true;
          inp.onchange = function () { state[q.key] = o[0]; if (q.key === "os") renderForm(); else render(); };
          fs.appendChild(el("div", { class: "opt" }, [inp, el("label", { for: id, text: o[1] })]));
        });
      }
      form.appendChild(fs);
    });
    render();
  }
  function swap(i, j) {
    var o = state.order; var x = o[i]; o[i] = o[j]; o[j] = x;
    renderForm();
    var b = document.querySelectorAll(".order li")[j];
    if (b) { var btn = b.querySelectorAll("button")[i < j ? 1 : 0]; if (btn && !btn.disabled) btn.focus(); else b.querySelector("button:not([disabled])").focus(); }
  }

  // ---------- the decision ----------
  function before(a, b) { return state.order.indexOf(a) < state.order.indexOf(b); }

  function decide() {
    var r = { stop: null, warn: [], models: [], buildPrecise: false, args: [], mode: "auto", why: [], env: [] };
    var win = state.os === "win", mac = state.os === "mac";

    if (state.hw === "pcother") {
      r.stop = t("Inkwell does not run on this card. Its CUDA kernels are written for compute capability 12.0 only (RTX 50-series, Blackwell); another GPU would need at least a different NVRTC target and retuning. AMD and Intel cards are not supported.",
        "Inkwell non funziona su questa scheda. I suoi kernel CUDA sono scritti solo per la compute capability 12.0 (RTX serie 50, Blackwell); un'altra GPU richiederebbe almeno un target NVRTC diverso e una nuova messa a punto. Le schede AMD e Intel non sono supportate.");
      r.stopSrc = SRC.install; return r;
    }
    if (state.hw === "macintel") {
      r.stop = t("Inkwell does not run on this Mac. It needs an Apple chip (M1 or newer, Metal 3), and with 16 GB only the ultra-fast model fits: with less memory no model has been tried.",
        "Inkwell non funziona su questo Mac. Serve un chip Apple (M1 o successivo, Metal 3), e con 16 GB entra solo il modello ultra-veloce: con meno memoria nessun modello è stato provato.");
      r.stopSrc = SRC.mac; return r;
    }

    if (state.hw === "pc16") {
      var q1 = state.order[0] === "q";
      var c1 = state.order[0] === "c";
      if (q1 || (c1 && before("q", "s"))) {
        r.mode = "auto";
        r.buildPrecise = true;
        r.models.push(MODELS.fast);
        r.why.push({ text: t("Automatic mode: the precise weights for any request whose prompt plus answer fits in 65,536 tokens, the fast weights for longer ones. The precise file agrees with the 8-bit reference on 97.25% of the next tokens, the fast one on 95.92%.",
          "Modalità automatica: i pesi precisi per ogni richiesta in cui prompt e risposta stanno in 65.536 token, quelli veloci per le richieste più lunghe. Il file preciso è d'accordo col riferimento a 8 bit sul 97,25% dei token successivi, quello veloce sul 95,92%."),
          src: [[t("modes", "modalità"), SRC.modes], [t("quality", "qualità"), SRC.quality]] });
        if (before("c", "s")) {
          r.args.push("--ctx auto");
          r.why.push({ text: t("--ctx auto: the fast mode gets the largest context that keeps every weight on the card. Measured on the 16 GB card with the mixed KV: 262,144 tokens (the cap), against 204,800 by default. The precise mode stays at 65,536: its weights do not fit in 16 GB anyway.",
            "--ctx auto: la modalità veloce riceve il contesto più grande che tiene tutti i pesi nella scheda. Misurato sulla scheda da 16 GB con la KV mista: 262.144 token (il massimo), contro i 204.800 predefiniti. La precisa resta a 65.536, perché i suoi pesi in 16 GB non entrano comunque."),
            src: [[t("ctx auto measurement", "misura di ctx auto"), SRC.ctxauto]] });
          r.why.push({ text: t("The price of --ctx auto: it reads the prompt in chunks of 512 tokens. With 8-bit KV, a 98,304-token prompt was read at 1,231 tokens/s in chunks of 512 and at 1,451 in chunks of 1,024; writing was 57.1 tokens/s in both cases. With the mixed KV this was not measured.",
            "Il prezzo di --ctx auto: il prompt viene letto a blocchi di 512 token. Con la KV a 8 bit, un prompt di 98.304 token è stato letto a 1.231 token/s a blocchi di 512 e a 1.451 a blocchi di 1.024; la scrittura era 57,1 token/s in entrambi i casi. Con la KV mista non è stato misurato."),
            src: [[t("ctx auto measurement", "misura di ctx auto"), SRC.ctxauto]] });
        } else {
          r.why.push({ text: t("No --ctx auto: speed comes before context, and the default fast context (204,800 tokens with the mixed KV) leaves room for prompt chunks of 1,024 tokens (the largest context for that chunk is 239,616). --ctx auto would reach 262,144 but with chunks of 512, which read the prompt more slowly (about 15% with 8-bit KV).",
            "Niente --ctx auto: la velocità viene prima del contesto, e il contesto veloce predefinito (204.800 token con la KV mista) lascia spazio a blocchi di lettura da 1.024 token (il contesto più grande per quel blocco è 239.616). --ctx auto arriverebbe a 262.144, ma con blocchi da 512, che leggono il prompt più lentamente (circa il 15% con la KV a 8 bit)."),
            src: [[t("ctx auto measurement", "misura di ctx auto"), SRC.ctxauto]] });
        }
      } else {
        r.mode = "fast";
        r.args.push("--mode fast");
        r.models.push(MODELS.fast);
        r.why.push({ text: t("Fast mode only: every weight stays on the card. At 32K tokens with the mixed KV it reads 1,891 tokens/s and writes 70.3, against 1,327 and 62.3 for the precise mode; the precise file is not opened, so you do not need to build it. The price is quality: 95.92% same next token as the reference, against 97.25%.",
          "Solo modalità veloce: tutti i pesi restano nella scheda. A 32K token con la KV mista legge 1.891 token/s e scrive 70,3, contro 1.327 e 62,3 della precisa; il file preciso non viene aperto, quindi non serve costruirlo. Il prezzo è la qualità: 95,92% di token successivi uguali al riferimento, contro 97,25%."),
          src: [[t("speed", "velocità"), SRC.speed], [t("quality", "qualità"), SRC.quality]] });
        if (before("c", "s")) {
          r.args.push("--ctx auto");
          r.why.push({ text: t("--ctx auto: context comes before speed, so the fast mode takes the largest context that keeps every weight on the card: 262,144 tokens with the mixed KV (measured on the 16 GB card). It reads the prompt in chunks of 512 tokens, about 15% slower than chunks of 1,024 (measured with 8-bit KV).",
            "--ctx auto: il contesto viene prima della velocità, quindi la modalità veloce prende il contesto più grande che tiene tutti i pesi nella scheda: 262.144 token con la KV mista (misurato sulla scheda da 16 GB). Legge il prompt a blocchi di 512 token, circa il 15% più lentamente che a blocchi di 1.024 (misurato con la KV a 8 bit)."),
            src: [[t("ctx auto measurement", "misura di ctx auto"), SRC.ctxauto]] });
        } else {
          r.why.push({ text: t("Default context, 204,800 tokens: it leaves room for prompt chunks of 1,024 tokens. Add --ctx auto if you need 262,144 tokens; it reads the prompt in chunks of 512, about 15% slower (measured with 8-bit KV).",
            "Contesto predefinito, 204.800 token: lascia spazio a blocchi di lettura da 1.024 token. Aggiungi --ctx auto se ti servono 262.144 token; legge il prompt a blocchi di 512, circa il 15% più lentamente (misurato con la KV a 8 bit)."),
            src: [[t("ctx auto measurement", "misura di ctx auto"), SRC.ctxauto]] });
        }
      }
      r.why.push({ text: t("Why not the ultra-fast mode on 16 GB: at 32K tokens it writes 72.5 tokens/s against 70.3, but it reads the prompt more slowly (1,580 against 1,891) and agrees less with the reference (92.3% against 95.9%, about one prediction in 13 differs instead of one in 25). Inkwell uses it by itself only when the fast weights do not fit.",
        "Perché non la modalità ultra-veloce su 16 GB: a 32K token scrive 72,5 token/s contro 70,3, ma legge il prompt più lentamente (1.580 contro 1.891) ed è meno d'accordo col riferimento (92,3% contro 95,9%: cambia circa una previsione su 13 invece di una su 25). Inkwell la usa da sola solo quando i pesi veloci non entrano."),
        src: [[t("speed", "velocità"), SRC.speed], [t("quality", "qualità"), SRC.quality]] });
      r.why.push({ text: t("Memory of the context (KV) left at the default, mix: the latest 8,192 tokens in 8 bits, the older ones in 4. At 49,152 tokens it showed no measurable difference from 16-bit memory (98.4% same next token, against 98.5% for 8 bits), and it takes about half the space of 8 bits: that is what lets the fast mode reach 262,144 tokens instead of 156,672.",
        "Memoria del contesto (KV) lasciata al valore predefinito, mix: gli ultimi 8.192 token a 8 bit, i più vecchi a 4. A 49.152 token non ha mostrato differenze misurabili dalla memoria a 16 bit (98,4% di token successivi uguali, contro 98,5% per gli 8 bit) e occupa circa metà dello spazio degli 8 bit: per questo la veloce arriva a 262.144 token invece di 156.672."),
        src: [[t("KV compression", "compressione della KV"), SRC.kv], [t("ctx auto measurement", "misura di ctx auto"), SRC.ctxauto]] });
      if (state.os === "linux") r.warn.push({ text: t("Linux was measured only under WSL 2 on the same PC: it read the prompt 4-6% and wrote 1-2% more slowly than Windows, and it compiles the kernels again at every start (53 s, under 1 s on Windows). A native Linux install was not measured.",
        "Linux è stato misurato solo in WSL 2 sullo stesso PC: leggeva il prompt il 4-6% e scriveva l'1-2% più lentamente di Windows, e ricompila i kernel a ogni avvio (53 s, meno di 1 s su Windows). Un Linux installato direttamente non è stato misurato."), src: [[t("speed", "velocità"), SRC.speed]] });
    }

    if (state.hw === "pc12") {
      r.mode = "ultra";
      r.args.push("--mode ultra_fast", "--ctx-ultra-fast auto");
      r.models.push(MODELS.ultra);
      r.warn.push({ text: t("Not tested on a 12 GB card. The numbers below come from the 16 GB card: the ultra-fast weights used 11.1 GiB of VRAM with 32K tokens and 12.5 GiB with 128K (mixed KV), and the Windows desktop alone held 1,260-1,410 MiB. So on 12 GB the context will be well below 128K; --ctx-ultra-fast auto computes the largest one from the VRAM that is free at startup. If Inkwell says the model does not fit, close the programs that use the card or lower --ctx-ultra-fast.",
        "Non provata su una scheda da 12 GB. I numeri qui sotto vengono dalla scheda da 16 GB: i pesi ultra-veloci occupavano 11,1 GiB di VRAM con 32K token e 12,5 GiB con 128K (KV mista), e il solo desktop di Windows ne teneva 1.260-1.410 MiB. Quindi su 12 GB il contesto sarà ben sotto i 128K; --ctx-ultra-fast auto calcola il più grande possibile dalla VRAM libera all'avvio. Se Inkwell dice che il modello non entra, chiudi i programmi che usano la scheda o abbassa --ctx-ultra-fast."),
        src: [[t("speed and VRAM", "velocità e VRAM"), SRC.speed], [t("recommended setup", "configurazione consigliata"), SRC.recommended], [t("troubleshooting", "problemi comuni"), SRC.trouble]] });
      r.why.push({ text: t("Ultra-fast mode whatever the order of your priorities: on 12 GB it is the only model that can fit. The fast weights needed 14.5 GiB with 32K tokens and the precise ones 15.4 GiB, both measured on 16 GB. Quality: 92.3% same next token as the reference, against 95.9% for the fast model.",
        "Modalità ultra-veloce qualunque sia l'ordine delle priorità: su 12 GB è l'unico modello che può entrare. I pesi veloci richiedevano 14,5 GiB con 32K token e quelli precisi 15,4 GiB, entrambi misurati su 16 GB. Qualità: 92,3% di token successivi uguali al riferimento, contro 95,9% del modello veloce."),
        src: [[t("speed and VRAM", "velocità e VRAM"), SRC.speed], [t("quality", "qualità"), SRC.quality]] });
    }

    if (state.hw === "mac24") {
      r.warn.push({ text: t("Measured on an M5 Pro with 24 GB (macOS lets the GPU use 17.76 GiB of it). With more memory Inkwell was not measured; --ctx auto sizes the context on the memory macOS allows, up to 262,144 tokens. The precise model has not been tested on a Mac: the best quality measured on a Mac is the fast model's.",
        "Misurato su un M5 Pro con 24 GB (macOS ne lascia usare 17,76 GiB alla GPU). Con più memoria Inkwell non è stato misurato; --ctx auto calcola il contesto sulla memoria che macOS concede, fino a 262.144 token. Il modello preciso non è stato provato su Mac: la qualità migliore misurata su Mac è quella del modello veloce."),
        src: [["macOS", SRC.mac]] });
      if (before("q", "s")) {
        r.mode = "fast";
        r.args.push("--mode fast", "--ctx auto");
        r.models.push(MODELS.fast);
        r.why.push({ text: t("Fast model, because quality comes before speed: its perplexity on 4,000 tokens of the history is 3.6865, against 3.8834 for the ultra-fast one (lower is better). It writes 52.3 tokens/s and reads 573.9, against 56.4 and 555.0.",
          "Modello veloce, perché la qualità viene prima della velocità: la sua perplessità su 4.000 token della storia è 3,6865, contro 3,8834 dell'ultra-veloce (più bassa è meglio). Scrive 52,3 token/s e legge 573,9, contro 56,4 e 555,0."),
          src: [[t("M5 Pro measurements", "misure M5 Pro"), SRC.mac08]] });
      } else {
        r.mode = "ultra";
        r.args.push("--mode ultra_fast", "--ctx-ultra-fast auto");
        r.models.push(MODELS.ultra);
        r.why.push({ text: t("Ultra-fast model, because speed comes before quality: it writes 56.4 tokens/s against 52.3 (+8%), and reads the prompt at about the same speed (555.0 against 573.9). Its perplexity is higher: 3.8834 against 3.6865.",
          "Modello ultra-veloce, perché la velocità viene prima della qualità: scrive 56,4 token/s contro 52,3 (+8%) e legge il prompt a una velocità simile (555,0 contro 573,9). La sua perplessità è più alta: 3,8834 contro 3,6865."),
          src: [[t("M5 Pro measurements", "misure M5 Pro"), SRC.mac08]] });
      }
      r.why.push({ text: t("Context with auto: 262,144 tokens with either model on the M5 Pro (KV mix). The position of context among your priorities changes nothing here: both models reach the cap.",
        "Contesto con auto: 262.144 token con entrambi i modelli sull'M5 Pro (KV mix). La posizione del contesto tra le priorità qui non cambia nulla: entrambi i modelli arrivano al massimo."),
        src: [[t("M5 Pro measurements", "misure M5 Pro"), SRC.mac08]] });
    }

    if (state.hw === "mac16") {
      r.mode = "ultra";
      r.args.push("--ctx-ultra-fast auto");
      r.models.push(MODELS.ultra);
      r.warn.push({ text: t("Measured only once, with Inkwell 0.7.1 on an M1 Pro with 16 GB (macOS lets the GPU use 12.71 GiB): it ran, passed the checks against the CPU and kept 74,752 tokens of context with 16-bit KV, the only format of that version on a Mac. Not measured again with 0.8, which has the mixed KV on Mac too: the context you get may differ.",
        "Misurato una sola volta, con Inkwell 0.7.1 su un M1 Pro con 16 GB (macOS lascia alla GPU 12,71 GiB): funzionava, superava i controlli rispetto alla CPU e teneva 74.752 token di contesto con la KV a 16 bit, l'unico formato di quella versione su Mac. Non rimisurato con la 0.8, che ha anche su Mac la KV mista: il contesto che otterrai può essere diverso."),
        src: [[t("M1 Pro measurement", "misura M1 Pro"), SRC.mac16]] });
      r.why.push({ text: t("Ultra-fast model whatever the order of your priorities: with 16 GB it is the only one that fits. --ctx-ultra-fast auto takes the largest context that fits in the memory macOS allows.",
        "Modello ultra-veloce qualunque sia l'ordine delle priorità: con 16 GB è l'unico che entra. --ctx-ultra-fast auto prende il contesto più grande che sta nella memoria concessa da macOS."),
        src: [["macOS", SRC.mac]] });
    }

    // ---------- access ----------
    if (state.access !== "local") {
      r.args.unshift("--host 0.0.0.0");
      r.env.push(["INKWELL_API_KEY", t("YOUR_KEY", "LA_TUA_CHIAVE"), t("the key, at least 16 characters (Inkwell reads it instead of --api-key, so it does not end up in the command history)", "la chiave, almeno 16 caratteri (Inkwell la legge al posto di --api-key, così non resta nella cronologia dei comandi)")]);
      if (state.access === "netlocal") r.args.push("--local-no-key");
      r.why.push({ text: t("Listening on the network needs a key: without it Inkwell does not start. With a key, every request needs it, also from this computer" + (state.access === "netlocal" ? "; --local-no-key lets the programs of this computer in without it. Use it only if this computer has no reverse proxy or tunnel (nginx, cloudflared, ngrok, ssh -R): through those, the whole internet would look like a local program." : ".") + " The key travels in clear over HTTP: to reach Inkwell from the internet, put a reverse proxy with TLS in front.",
        "Ascoltare sulla rete richiede una chiave: senza, Inkwell non parte. Con la chiave ogni richiesta deve averla, anche da questo computer" + (state.access === "netlocal" ? "; --local-no-key fa entrare senza chiave i programmi di questo computer. Usalo solo se su questo computer non ci sono reverse proxy o tunnel (nginx, cloudflared, ngrok, ssh -R): attraverso quelli, tutta internet sembrerebbe un programma locale." : ".") + " La chiave viaggia in chiaro su HTTP: per raggiungere Inkwell da internet serve davanti un reverse proxy con TLS."),
        src: [[t("access from other machines", "accesso da altre macchine"), SRC.access]] });
    }
    return r;
  }

  // ---------- output ----------
  function shell() { return state.os === "win" ? "ps" : "sh"; }
  function setEnv(name, val) { return shell() === "ps" ? "$env:" + name + ' = "' + val + '"' : "export " + name + '="' + val + '"'; }
  function bin() { return state.os === "win" ? ".\\inkwell.exe" : "./inkwell"; }

  function modelId(r) {
    return { auto: "inkling-2-mini", fast: "inkling-2-mini-fast", ultra: "inkling-2-mini-ultra-fast" }[r.mode];
  }

  function clientSteps(r) {
    var key = state.access !== "local";
    var host = "127.0.0.1";
    var url = "http://" + host + ":8085";
    var keyVal = key ? t("YOUR_KEY", "LA_TUA_CHIAVE") : "inkwell";
    var out = { text: [], code: [], src: [[t("connecting apps", "collegare le app"), SRC.apps]] };
    var other = key ? t(" From another machine, use this computer's network address instead of 127.0.0.1.", " Da un'altra macchina usa l'indirizzo di rete di questo computer al posto di 127.0.0.1.") : "";
    switch (state.use) {
      case "browser":
        out.text.push(t("Open " + url + " in the browser. The Console link at the top shows how the engine works while it answers." + (key ? " The page asks for the key the first time and keeps it in the browser." : ""),
          "Apri " + url + " nel browser. Il link Console in alto mostra come lavora il motore mentre risponde." + (key ? " La pagina chiede la chiave la prima volta e la conserva nel browser." : "")) + other);
        break;
      case "claude":
        out.text.push(t("Claude Code uses the Anthropic Messages API, which Inkwell also serves. Set these variables in the terminal where you start claude. Model names that start with claude- go to the automatic mode; with --mode set on the server, that mode is used. Text only: images and documents are ignored.",
          "Claude Code usa l'API Anthropic Messages, che Inkwell offre anche lei. Imposta queste variabili nel terminale da cui avvii claude. I nomi di modello che iniziano con claude- vanno alla modalità automatica; se il server ha --mode, si usa quella modalità. Solo testo: immagini e documenti vengono ignorati.") + other);
        out.code.push([setEnv("ANTHROPIC_BASE_URL", url), setEnv("ANTHROPIC_AUTH_TOKEN", keyVal) + (key ? "" : t("   # any value", "   # un valore qualsiasi")), setEnv("ANTHROPIC_API_KEY", ""), "claude"].join("\n"));
        break;
      case "pi":
        out.text.push(t("Install Inkpen in pi (pi 0.85 or later). Inkpen registers the inkwell provider by itself: remove the inkwell entry from ~/.pi/agent/models.json if you added one.",
          "Installa Inkpen in pi (pi 0.85 o successivo). Inkpen registra da solo il provider inkwell: togli la voce inkwell da ~/.pi/agent/models.json se l'avevi aggiunta."));
        var pc = ["pi install git:github.com/fullo/inkpen"];
        if (key) pc.unshift(setEnv("INKWELL_API_KEY", keyVal));
        pc.push("pi --model inkwell/" + modelId(r) + " --thinking low");
        out.code.push(pc.join("\n"));
        out.text.push(t("Optional variables: INKWELL_URL (default " + url + "), INKWELL_SESSION (default: a name from the project folder, so every project keeps its own memory on disk). To keep pi inside the project folder, add .pi/inkpen-sandbox.json (Inkpen's sandbox).",
          "Variabili facoltative: INKWELL_URL (predefinita " + url + "), INKWELL_SESSION (predefinita: un nome preso dalla cartella del progetto, così ogni progetto tiene la sua memoria su disco). Per tenere pi dentro la cartella del progetto, aggiungi .pi/inkpen-sandbox.json (la sandbox di Inkpen)."));
        out.text.push(t("Measured with pi on a real coding task (9 December, before 0.8): given whole (8 files), in precise mode at 64K, it compacted the conversation 14 times and was not delivered after 2 h 21 min. Split into 5 pieces of 1-3 files, it was delivered in every mode with no compaction: precise 64K in 25 min 47 s, fast 152K in 15 min 38 s, ultra-fast 256K in 15 min 12 s.",
          "Misurato con pi su un compito di programmazione reale (9 dicembre, prima della 0.8): dato intero (8 file), in modalità precisa a 64K, ha compattato la conversazione 14 volte e dopo 2 h 21 min non era stato consegnato. Diviso in 5 pezzi da 1-3 file, è stato consegnato in tutte le modalità senza compattazioni: precisa 64K in 25 min 47 s, veloce 152K in 15 min 38 s, ultra-veloce 256K in 15 min 12 s."));
        out.src = [["Inkpen", SRC.inkpen], [t("sandbox", "sandbox"), SRC.sandbox], [t("pi measurement", "misura con pi"), SRC.pimaster]];
        break;
      case "unsloth":
        out.text.push(t("In Unsloth Studio's settings, under Connections, add a Custom provider with Base URL " + url + "/v1" + (key ? " and your key as the API key" : "") + ", then Add connection and load the models.",
          "Nelle impostazioni di Unsloth Studio, in Connections, aggiungi un provider Custom con Base URL " + url + "/v1" + (key ? " e la tua chiave come API key" : "") + ", poi Add connection e carica i modelli.") + other);
        break;
      case "openwebui":
        out.text.push(t("Open WebUI talks to Inkwell as an OpenAI-compatible server: add an OpenAI connection with base URL " + url + "/v1, API key " + (key ? "your key" : "any value") + ", model " + modelId(r) + ". The README lists it among the OpenAI-compatible apps; a dedicated test with Open WebUI is not documented in the repository.",
          "Open WebUI parla con Inkwell come con un server compatibile OpenAI: aggiungi una connessione OpenAI con base URL " + url + "/v1, API key " + (key ? "la tua chiave" : "un valore qualsiasi") + ", modello " + modelId(r) + ". Il README la cita tra le app compatibili OpenAI; nel repository non è documentata una prova dedicata con Open WebUI.") + other);
        break;
      case "openai":
        out.text.push(t("Base URL " + url + "/v1, model " + modelId(r) + ", API key " + (key ? "your key" : "any value") + ".",
          "Base URL " + url + "/v1, modello " + modelId(r) + ", API key " + (key ? "la tua chiave" : "un valore qualsiasi") + ".") + other);
        break;
      case "ollama":
        out.text.push(t("Host " + url + " (Inkwell uses port 8085, so Ollama, if you have it, keeps 11434)." + (key ? " Send the key as Authorization: Bearer." : ""),
          "Host " + url + " (Inkwell usa la porta 8085, così Ollama, se c'è, tiene la 11434)." + (key ? " Manda la chiave come Authorization: Bearer." : "")) + other);
        break;
    }
    return out;
  }

  function code(txt) {
    var pre = el("pre", {}, [el("code", { text: txt })]);
    var b = el("button", { type: "button", class: "copy", text: t("Copy", "Copia") });
    b.onclick = function () {
      var done = function () { b.textContent = t("Copied", "Copiato"); setTimeout(function () { b.textContent = t("Copy", "Copia"); }, 1500); };
      if (navigator.clipboard) navigator.clipboard.writeText(txt).then(done, function () {});
    };
    return el("div", { class: "codebox" }, [b, pre]);
  }
  function srcLinks(src) {
    if (!src || !src.length) return null;
    var p = el("p", { class: "src" }, [t("Source: ", "Fonte: ")]);
    src.forEach(function (s, i) { if (i) p.appendChild(document.createTextNode(", ")); p.appendChild(el("a", { href: s[1], text: s[0] })); });
    return p;
  }

  function render() {
    var r = decide();
    var out = document.getElementById("result");
    out.innerHTML = "";
    out.appendChild(el("h2", { text: t("Your configuration", "La tua configurazione") }));
    if (r.stop) {
      out.appendChild(el("div", { class: "box stop" }, [el("p", { text: r.stop }), srcLinks([[t("requirements", "requisiti"), r.stopSrc]])]));
      return;
    }
    r.warn.forEach(function (w) {
      out.appendChild(el("div", { class: "box warn" }, [el("p", {}, [el("strong", { text: t("Not measured: ", "Non misurato: ") }), w.text]), srcLinks(w.src)]));
    });

    // 1. models
    var s1 = el("section", { class: "step" }, [el("h3", { text: t("1. Download", "1. Scarica") })]);
    s1.appendChild(el("p", { html: t("The program from <a href=\"https://github.com/fullo/inkwell/releases\">Releases</a>, then the model into a <code>models</code> folder next to where you start Inkwell:",
      "Il programma da <a href=\"https://github.com/fullo/inkwell/releases\">Releases</a>, poi il modello in una cartella <code>models</code> accanto a dove avvii Inkwell:") }));
    if (state.os === "mac") s1.appendChild(el("p", { html: t("If you downloaded it with a browser, remove the download mark once: <code>xattr -d com.apple.quarantine inkwell</code> (the binary is not signed by Apple).",
      "Se l'hai scaricato col browser, togli una volta il segno di download: <code>xattr -d com.apple.quarantine inkwell</code> (il programma non è firmato da Apple).") }));
    s1.appendChild(code(r.models.map(function (m) { return "hf download unsloth/Inkling-2-Mini-GGUF " + m.file + " --local-dir models"; }).join("\n")));
    s1.appendChild(el("p", { text: r.models.map(function (m) { return m.file + ": " + m.size; }).join("; ") + "." }));
    if (r.buildPrecise) s1.appendChild(el("p", { html: t("For the precise mode, also <a href=\"" + SRC.precise + "\">build the precise file</a> (15.6 GB; about 37 GB more while you build it). Without it the automatic mode uses the fast weights only, and you can start right away.",
      "Per la modalità precisa, <a href=\"" + SRC.precise + "\">costruisci anche il file preciso</a> (15,6 GB; circa 37 GB in più durante la costruzione). Senza, la modalità automatica usa solo i pesi veloci, e puoi partire subito.") }));
    if (state.os !== "mac") s1.appendChild(el("p", { html: t("Inkwell also needs NVRTC 13, NVIDIA's runtime compiler (not the CUDA Toolkit): <a href=\"" + SRC.install + "\">installation, step 2</a>.",
      "Inkwell richiede anche NVRTC 13, il compilatore di NVIDIA (non il CUDA Toolkit): <a href=\"" + SRC.install + "\">installazione, passo 2</a>.") }));
    out.appendChild(s1);

    // 2. start
    var s2 = el("section", { class: "step" }, [el("h3", { text: t("2. Start the server", "2. Avvia il server") })]);
    var lines = [];
    r.env.forEach(function (e) { lines.push(setEnv(e[0], e[1])); });
    if (state.os !== "mac") lines.push("# " + t("only if NVRTC is not found: ", "solo se NVRTC non viene trovato: ") + setEnv("INKWELL_CUDA_LIB_DIR", t("FOLDER_WITH_NVRTC", "CARTELLA_DI_NVRTC")));
    lines.push(bin() + " serve" + (r.args.length ? " " + r.args.join(" ") : ""));
    s2.appendChild(code(lines.join("\n")));
    var vars = r.env.slice();
    if (state.os !== "mac") vars.push(["INKWELL_CUDA_LIB_DIR", "", t("the folder that holds nvrtc64_130_0.dll (Windows) or libnvrtc.so.13 (Linux); needed only if Inkwell stops with an NVRTC error", "la cartella che contiene nvrtc64_130_0.dll (Windows) o libnvrtc.so.13 (Linux); serve solo se Inkwell si ferma con un errore NVRTC")]);
    if (vars.length) {
      var ul = el("ul", {});
      vars.forEach(function (v) { ul.appendChild(el("li", {}, [el("code", { text: v[0] }), ": " + v[2]])); });
      s2.appendChild(ul);
    }
    if (state.access !== "local") s2.appendChild(el("p", { html: t("To make a random key: <code>openssl rand -hex 24</code>.", "Per creare una chiave casuale: <code>openssl rand -hex 24</code>.") }));
    s2.appendChild(el("p", { html: t("Wait for the line <code>inkwell listening on ...</code>. Close games, video players and browser tabs with videos first: they hold graphics memory Inkwell needs, and Inkwell sizes itself on the memory free at startup.",
      "Aspetta la riga <code>inkwell listening on ...</code>. Prima chiudi giochi, lettori video e schede del browser con video: tengono memoria grafica che serve a Inkwell, e Inkwell si dimensiona sulla memoria libera all'avvio.") }));
    out.appendChild(s2);

    // 3. connect
    var c = clientSteps(r);
    var s3 = el("section", { class: "step" }, [el("h3", { text: t("3. Connect your program", "3. Collega il tuo programma") })]);
    s3.appendChild(el("p", { text: c.text[0] }));
    c.code.forEach(function (x) { s3.appendChild(code(x)); });
    c.text.slice(1).forEach(function (x) { s3.appendChild(el("p", { text: x })); });
    s3.appendChild(srcLinks(c.src));
    out.appendChild(s3);

    // why
    var s4 = el("section", { class: "step" }, [el("h3", { text: t("Why these choices", "Perché queste scelte") })]);
    s4.appendChild(el("p", { class: "muted", text: t("Your order: ", "Il tuo ordine: ") + state.order.map(function (p) { return PRI[p].split(" (")[0]; }).join(" → ") }));
    r.why.forEach(function (w) { s4.appendChild(el("div", { class: "why" }, [el("p", { text: w.text }), srcLinks(w.src)])); });
    out.appendChild(s4);
  }

  renderForm();
})();
