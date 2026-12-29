---
name: inkwell
description: Come far lavorare bene Inkwell (il motore di inferenza locale per il modello Inkling-2-Mini, github.com/fullo/inkwell) quando Claude fa da coordinatore. Usala quando devi mandare a Inkwell un compito (codice, testi, analisi), avviare o controllare il server, leggere cache, sessioni e motivi di stop, o quando una risposta di Inkwell si tronca, va in loop o chiede strumenti; anche per far girare Qwen4-35B-A3B e Mistral 5 Nano (sperimentali, dal server). Adattata dall'estensione Inkpen per pi (github.com/fullo/inkpen).
---

# Inkwell: guida per il coordinatore

Inkwell è un server OpenAI-compatibile (`http://127.0.0.1:8085`) con cache di prefisso su disco. Il modello è solo testo.
Due fatti governano quasi tutto:

1. **La cache vale solo per il prefisso.** Inkwell riusa il KV di ogni prompt che *comincia* come uno precedente. Tutto
   ciò che cambia l'inizio (system prompt, livello di ragionamento, modalità) fa rileggere tutto: ~930 token/s in lettura,
   cioè minuti per un contesto grande.
2. **Ogni token generato legge tutto il contesto.** Più è lungo il contesto, più è lenta la generazione. Il materiale va
   tenuto *raggiungibile*, non *caricato*.

## Dove sono gli script

Gli script stanno nella cartella `scripts/` accanto a questo file. Quando carica la skill, Claude Code indica la sua
cartella ("Base directory for this skill"): negli esempi `SKILL_DIR` sta per quella cartella, da scrivere per intero.
Con il plugin installato la cartella è nella cache dei plugin di Claude Code; nel repo di Inkwell è `skills/inkwell/`.
Gli script usano solo la libreria standard di Python 3.9+ e funzionano su macOS, Linux e Windows. Su Windows il
comando di solito è `python` (o `py`) invece di `python3`.

## Avviare e controllare

```bash
# dalla cartella di Inkwell; fast = pesi IQ3, contesto 200K. La LoRA è opzionale.
nohup ./target/release/inkwell serve --mode fast [--lora models/lora-uncensored/adapter_model.safetensors] >> serve.log 2>&1 &
python3 SKILL_DIR/scripts/status.py      # modalità, contesto, sessione in VRAM, attività, sessioni salvate
```

Gli script cercano il server su `http://127.0.0.1:8085`. Un altro indirizzo va in `INKWELL_URL` (o `--url`); se il
server è partito con `--api-key`, la chiave va in `INKWELL_API_KEY`.

- **Lavori lunghi vanno staccati dalla sessione di Claude.** I comandi in background di Claude muoiono quando la sessione
  finisce. Server, coda di richieste e (su macOS) `caffeinate -i -s` vanno lanciati con `nohup … &` dentro uno script di coda. Lo
  script deve saltare ciò che è già fatto (`[ -f out ] || …`), così si può rilanciare.
- Inkwell serve **una richiesta alla volta**. Metti le richieste in coda: due richieste in parallelo si aspettano a
  vicenda e si rubano la VRAM.
- Il nome del modello sceglie la modalità: `…-fast`, `…-precise`, `…-ultra-fast`, oppure `inkling-2-mini` (automatica).
  Con una LoRA caricata il server la applica a tutti. Leggi i nomi validi da `status.py` (`models`).

## Mandare un compito: `scripts/ask.py`

```bash
python3 SKILL_DIR/scripts/ask.py BRIEF.md --context a.js b.js --files-to game --log log/inkwell.jsonl

# un solo file da cambiare, brief da stdin: l'unico blocco di codice della risposta sostituisce src/a.mjs
python3 SKILL_DIR/scripts/ask.py --file src/a.mjs --file test/a.test.mjs --write src/a.mjs <<'BRIEF'
Cosa cambiare in src/a.mjs, con precisione: le funzioni, l'output esatto, le prove che devono passare.
BRIEF
```

Una richiesta dura da pochi secondi a parecchi minuti. Lanciala con il timeout più lungo dello strumento Bash
(600000 ms) o, per lavori più lunghi, staccata come sopra. Lo script aspetta la risposta fino a 2 ore (`--timeout`,
`INKWELL_TIMEOUT`). `python3 SKILL_DIR/scripts/ask.py --help` elenca tutte le opzioni.

Lo script fa le cose che contano:
- mette `cache_control` sul system prompt (checkpoint stabile);
- manda `X-Inkwell-Session` (nome della cartella + hash) così Inkwell salva e riprende il progetto da disco;
- se il loop guard ferma la risposta, riprende una volta con un messaggio breve, **senza cambiare `reasoning_effort`**;
- scrive i blocchi `FILE: percorso` sotto `--files-to`, oppure l'unico blocco della risposta nel file di `--write`;
- legge e scrive in UTF-8 con a capo `\n` su ogni sistema, anche stdin, stdout e stderr (su Windows `·` diventava `Â·`);
- registra tutto (prompt, risposta, ragionamento, usage) nel log di `--log` (o `INKWELL_LOG`);
- esce con 2 se la risposta è troncata o in loop, così uno script di coda può riprovare.

### Regole per i brief (imparate sul campo)

| Problema visto | Regola |
|---|---|
| `finish=tool_calls` con risposta vuota: il modello voleva esplorare i file | Nel system prompt: "non hai strumenti né accesso ai file: tutto quello che ti serve è nel messaggio". |
| `finish=length` a 24K token, tutto speso in ragionamento, nessun file | **Un file per richiesta** (al massimo 2 piccoli). `reasoning_effort: low` per il codice: con `medium` ha ragionato 67K caratteri senza scrivere niente. |
| Richiesta grande (6 classi di nemici in un file) troncata dopo 22 min | Dividi per responsabilità: classe base + 4 piccoli in un file, 2 grandi + fabbrica in un altro. Il secondo riceve il primo come contesto. |
| `inkwell_stop_reason: "loop"` dopo poche centinaia di token, su una correzione | Le correzioni di bug sono il caso peggiore (lo dice la model card). Dai l'osservazione misurata (valori, output della prova), non "controlla X". Se il loop torna, riprova con `--temperature 0.6–0.8`. |
| f-string con backslash su Python 3.9, reintrodotta a ogni riscrittura | Metti i vincoli fissi dell'ambiente nel system prompt, non nel brief: valgono per tutte le richieste. |
| API usata male (formato JSON dell'atlante letto sbagliato) | Allega i file da cui dipende con `--context` e mostra un esempio reale dei dati (prime righe del JSON). |
| Le immagini non servono: il modello è solo testo | Descrivi le immagini in modo neutro e misurabile (colori, dimensioni, righe di fotogrammi). |

Struttura di un brief: compito in parole semplici; decisioni già prese (chi le ha prese); interfacce esatte (nomi,
firme, formati); criteri di accettazione numerati, ognuno verificabile. Il brief è un tetto: ciò che non chiedi non
viene costruito (README, messaggi, casi limite compresi).

## Il ciclo di verifica (dal protocollo di Inkpen)

1. **Prima di scrivere il brief** chiediti cosa esiste già e deve restare, e quale documentazione serve al risultato.
2. **Dopo ogni consegna**: prima le prove eseguibili (avvia, screenshot, console), poi ogni criterio da solo. Ciò che
   fallisce diventa una correzione breve: numero del criterio, cosa si vede (misurato), cosa fare. Al massimo 2 giri per
   parte, poi consegna con l'elenco di ciò che non regge.
3. **Le scelte d'interfaccia** (codici d'uscita, formati, nomi, numerazioni) nessuno le ha decise finché una fonte non
   lo dice esplicitamente: decidile tu nel brief e scrivile, o chiedi al proprietario se sono difficili da cambiare.
4. **Se il proprietario ha detto che Inkwell fa il lavoro, non correggere tu il codice**: rimanda l'errore a Inkwell
   con un brief di correzione e tieni nel log ogni scambio. Il codice infrastrutturale (script di prova, coda, server
   statico) è tuo, e va detto.

## Contesto e cache

- **Stabile prima, nuovo dopo**: system prompt → contratto e documenti fissi → file allegati → richiesta. Se tieni lo
  stesso contratto in testa a tutti i brief di un progetto, Inkwell riusa quel prefisso (guarda `cached` nel log).
- **Non cambiare `reasoning_effort` né modalità a metà lavoro** su una conversazione lunga: rilettura completa (e cambio
  di pesi per la modalità, 15-30 s).
- **Cerca, poi leggi**: allega le parti che servono, non interi corpus. Un libro intero nel contesto rallenta ogni token.
- **Domande laterali**: una richiesta che parte dalla conversazione e poi viene scartata non costa nulla, perché Inkwell
  tiene lo stato prima dell'ultimo messaggio (`side_branches: true`).
- **Checkpoint**: al massimo 4 `cache_control` per richiesta; la risposta li elenca in `usage.inkwell_checkpoints`.

## Leggere la risposta

| Campo | Significato |
|---|---|
| `finish_reason: stop` | risposta completa |
| `finish_reason: length` + `usage.inkwell_stop_reason: "length"` | finiti i `max_tokens`: dividi il compito o abbassa il ragionamento |
| `finish_reason: length` + `inkwell_stop_reason: "loop"` | loop guard (n-gram ripetuti). Riprendi con un messaggio breve, stesso effort; `inkwell_loop_guard: "30:20"` o `"off"` per richiesta |
| `usage.inkwell_loop` | cosa ha visto il loop guard, più token e impostazioni usati davvero (vedi sotto) |
| `finish_reason: tool_calls` | il modello vuole strumenti: ridigli che non ne ha |
| `usage.prompt_tokens_details.cached_tokens` | token riusati dalla cache: se è 0 su un prefisso noto, qualcosa ha cambiato l'inizio |
| `usage.inkwell_queue_s` | secondi di attesa (un'altra richiesta, o il salvataggio di una sessione) |
| `message.reasoning_content` | il ragionamento: leggilo quando la risposta è vuota per capire dove si è perso |

### Dopo un loop: `usage.inkwell_loop`

C'è in ogni risposta dalla 0.9.0 in poi (in Ollama al primo livello; in streaming nell'ultimo chunk
con l'usage, che su `/v1/chat/completions` va chiesto con `"stream_options": {"include_usage": true}`). `ask.py` lo
scrive nel log dentro `usage`; se la risposta era in loop e lo script l'ha ripresa, nel log c'è quello della ripresa.
**C'è stato un loop solo se `fragment` non è `null`**: nelle risposte normali `repeats` è il conteggio più alto visto
e `part` dice dove.

| Campo | Come usarlo |
|---|---|
| `part` | `thinking`: non ha ancora scritto la risposta, nella ripresa dagli la decisione o il dato su cui gira. `answer`: una parte della risposta c'è già, chiedi solo quella che manca |
| `fragment` | il testo ripetuto (n-gram): dice su che cosa si è bloccato. Citalo nella ripresa ("hai già stabilito che…") |
| `repeats` | quante volte è stato visto |
| `started_at_token`, `stopped_at_token` | posizioni tra i token generati (da 1, ragionamento compreso). Quello che sta prima di `started_at_token` non è ripetizione: guardalo prima di buttare la risposta |
| `last_coherent` | ultimi 200 caratteri prima del loop, nella stessa parte: il punto da cui far ripartire il modello. Vuoto se la parte comincia con il loop |
| `tokens` | `prompt`, `cached`, `generated`, `max_context`: se `prompt + generated` è vicino a `max_context`, accorcia il contesto |
| `settings` | modalità, `reasoning_effort`, `temperature`, `top_p` e soglie usate davvero. Con `temperature` bassa riprova a 0.6–0.8; tieni lo stesso effort |

Esempio di ripresa: "Ti sei fermato ripetendo «{fragment}». L'ultima cosa utile era «{last_coherent}». Riparti da lì
e scrivi solo il risultato."

## Sessioni (Inkwell 0.8)

- `X-Inkwell-Session: nome` (1-64 caratteri `A-Za-z0-9._-`): una sessione in VRAM, le altre salvate su disco (~3 s/GB,
  ripresa in ~1-5 s contro minuti di rilettura).
- `GET /v1/inkwell/sessions` elenca le sessioni; `POST /v1/inkwell/sessions/{nome}/suspend` salva subito (prima di
  chiudere); `POST …/pin` `{"pinned": true}` le protegge dallo sfratto; `DELETE` le cancella.
- `--sessions-keep` (default 3) quante sessioni recenti restano su disco.

## Qwen4-35B-A3B (sperimentale)

Inkwell ha un secondo modello, Qwen4-35B-A3B (GGUF `qwen4exp`, file Unsloth in due parti in `models/qwen4/`): MoE
con 256 esperti, 30 strati Gated DeltaNet e 10 di attenzione piena con QSA. Le misure sono in
`docs/measurements/2026-12-28_qwen4-*`.

### Sul PC con CUDA: dal server

`inkwell serve --model` con il primo file del GGUF riconosce Qwen4 da `general.architecture` e serve le stesse API
di Inkling, cioè OpenAI, Anthropic, Ollama e la console. `ask.py`, `status.py`, pi e Inkpen funzionano come con
Inkling. Il modello è `qwen4-35b-a3b`, oppure `qwen4-35b-a3b-uncensored` se il server è partito con `--lora`.

```bash
# dalla cartella di Inkwell; UD-IQ4_XS su una 5060 Ti 16 GB: 13,6 GiB in VRAM, 5,9 GiB di esperti in RAM
nohup ./target/release/inkwell serve --model models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --port 8085 \
      [--lora models/lora-uncensored-qwen4/adapter_model.safetensors] [--ctx 32768] >> serve.log 2>&1 &
python3 SKILL_DIR/scripts/ask.py --model qwen4-35b-a3b --effort low BRIEF.md --write out.py
```

- **Velocità sulla 5060 Ti.** Il prompt si legge a 390-440 token/s (600 a 2K token) e si scrive a 60-72 token/s.
  Al primo avvio c'è un riscaldamento di qualche secondo: il server carica nella VRAM gli esperti usati di più.
- **Ragionamento.** `reasoning_effort` (OpenAI), `thinking` (Anthropic) e `think` (Ollama) vanno sul template di
  Qwen4: `none`/off chiude subito `<think>`, `low`, `high`, `xhigh`. Il ragionamento torna in `reasoning_content`.
- **Tool call.** Il template di Qwen4 converte gli strumenti dell'API (`<tool_call><function=…><parameter=…>`) e
  le risposte arrivano come `tool_calls` standard.
- **LoRA per richiesta.** Con `--lora` caricata, la applico solo quando il nome del modello contiene `uncensored`.
  Cambiare tra le due versioni fa rileggere il prompt.
- **Cache.** Riprendo dallo stato del motore quando il prompt continua i token che ho già letto. Altrimenti riprendo
  dal più lungo snapshot che combacia: ne tengo fino a 8 (6 GB) in RAM. Uno snapshot contiene lo stato ricorrente
  (66 MB) e le righe KV, quindi sopravvive alle richieste estranee. Gli snapshot si prendono alla fine del prompt,
  prima dell'ultimo messaggio e a ogni `cache_control`. Su disco (`--kv-cache-dir`, `--kv-cache-gb`, default 40)
  scrivo dopo la risposta i checkpoint chiesti dal client e, per i prompt di almeno `--kv-cache-min` token
  (default 8192), anche gli altri due. I file sono firmati con il modello, la LoRA, il KV e il contesto, e un server
  riavviato li riprende in meno di un decimo di secondo.
- **KV.** Il default è `INKWELL_KV=mix`: le righe recenti a 8 bit, le vecchie a 4 bit. `INKWELL_KV=q8` ha la qualità
  più vicina a f16 (KLD 0,0085 contro 0,026 di q4), `f16` è esatto. La velocità è la stessa a 32K.
- **Non ci sono ancora** le sessioni `X-Inkwell-Session`: l'header viene ignorato. Il loop guard c'è, con le stesse
  soglie.

### Sul Mac con Metal

Dalla 0.10.0 anche sul Mac `inkwell serve --model` con il file `UD-IQ3_XXS` serve Qwen4 dal server, con le stesse API,
la LoRA per richiesta e la cache su disco. Su un M5 Pro: prompt circa 400 token/s, scrittura circa 55-63 token/s.
A 32K serve la KV `mix` (il default): con `f16` il modello e i buffer superano i 17,76 GiB che macOS dà alla GPU su
24 GB. Misure: `docs/measurements/2026-12-28_qwen4-metal-*`.

### Per misurare: `scripts/qwen4.py`

`scripts/qwen4.py` lancia un processo per richiesta (`inkwell qwen4-gpu`), su CUDA e su Metal: serve per controlli e
misure, non per lavorare. Dalla seconda volta il caricamento dura circa un secondo.

```bash
# dalla cartella di Inkwell; stampa un solo oggetto JSON su stdout
python3 SKILL_DIR/scripts/qwen4.py --chat --effort off --prompt "Spiega in due righe cos'è un MoE" --n 200
python3 SKILL_DIR/scripts/qwen4.py --prompt "The capital of France is" --n 16
python3 SKILL_DIR/scripts/qwen4.py --ids 760,6511,314,9338,369 --check 5      # GPU contro il riferimento CPU
python3 SKILL_DIR/scripts/qwen4.py --prompt-file testo.txt --nll-from 0 --n 1  # perplessità di un testo
python3 SKILL_DIR/scripts/qwen4.py --prompt "..." --lora adapter_model.safetensors
```

| Campo JSON | Significato |
|---|---|
| `ok`, `error` | esito; con `ok: false` c'è anche `log` (coda del log del motore). Codice d'uscita 1 |
| `text`, `ids` | la continuazione generata (testo e token) |
| `prompt_tokens`, `prompt_s`, `gen_tok_s` | lunghezza del prompt, tempo di lettura, velocità di scrittura |
| `check` | con `--check N`: `mean_kld`, `same_top1` su `positions`, `max_dlogit`. Un KLD medio sotto ~0,001 è normale; vicino a 1 è un errore del motore |
| `nll` | con `--nll-from P`: NLL media e perplessità delle previsioni del testo stesso dalla posizione P |
| `memory` | pesi mappati, buffer propri e memoria che Metal dà per allocata |

- `--chat` applica il template di Qwen4 (solo testo). `--effort off` chiude subito `<think>`: risposta senza ragionamento.
  Con `low`/`high` il modello ragiona prima e servono più token (`--n`).
- Il contesto di default è il prompt più `--n` più 16, almeno 4096 (`INKWELL_CTX` per alzarlo). Oltre 2052 token
  l'attenzione QSA sceglie i blocchi; `--dense` li prende tutti (per misurare).
- La LoRA si applica alle uscite dell'attenzione (`self_attn.o_proj`, `linear_attn.out_proj`, 4096→2048), come in Inkling.
- Per i comandi diretti (`inkwell qwen4-gpu`, `qwen4-ref`) e i numeri misurati: `docs/measurements/2026-12-27_qwen4-metal/`
  e, per CUDA, `docs/measurements/2026-12-28_qwen4-*`.

## Mistral 5 Nano (sperimentale, solo PC con CUDA)

`inkwell serve --model` con `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (GGUF `nemochonk`, 53,4 GB, in
`models/mistral5-nano/`) serve Mistral 5 Nano con le stesse API. Il modello è `mistral5-nano`, oppure
`mistral5-nano-uncensored` con `--lora models/lora-uncensored-nano/adapter_model.safetensors`.

- **Velocità sulla 5060 Ti.** Scrittura circa 15 token/s, lettura del prompt circa 60 token/s: quasi tutti gli
  esperti stanno in RAM e vengono copiati quando servono. Va bene per compiti brevi, non per prompt lunghi.
- **Ragionamento.** Il modello ragiona a lungo: con `effort` basso o medio dai almeno 4096 token di `max_tokens`,
  altrimenti il ragionamento consuma tutto e la risposta torna vuota. Il ragionamento torna in `reasoning_content`.
- **Cache, KV, LoRA, strumenti**: come per Qwen4 (file `.n5snap` su disco, KV `mix` di default). Misure:
  `docs/measurements/2026-12-28_nano-*` e `docs/measurements/2026-12-29_nano-*`.

## Altre fonti

- `README.md` di Inkwell (github.com/fullo/inkwell): sezioni API, sessioni, checkpoint, chiave API (`--api-key`, `INKWELL_API_KEY`).
- Inkpen (`github.com/fullo/inkpen`): compattazione in posizione, budget di velocità, `delegate`, sandbox per pi.
