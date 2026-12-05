# Claude Sonnet e Inkling-2-Mini su Inkwell: due piccoli compiti di programmazione (2026-12-05)

*[Read in English](README.md)*

Due piccoli compiti, lo stesso prompt per i due modelli, poi una verifica dei risultati fatta da Claude Opus. Una
sola esecuzione per modello e per compito: il confronto vale per questi campioni, non come media. Tutti i numeri
qui sotto sono misurati in questa prova.

## Impostazione

- **Prompt** (identici per i due modelli, in [prompts/](prompts/)):
  - pelican: `Generate an SVG of a pelican riding a bicycle` (il test del pelicano di Simon Willison);
  - sito: un'istruzione in inglese (un solo file HTML con CSS inline, solo informazioni del README, nessun numero,
    funzione, benchmark, link o affermazione inventati), seguita dal README.md completo di main `d766c6e`.
- **Inkling-2-Mini**: Inkwell **v0.6.0** (tag f6434e1), `inkwell serve --port 8085`, modalità **auto**, che ha
  scelto la **precisa** (NVFP4 ufficiale, contesto 65.536, memoria KV mista, 1,78 GiB di esperti in RAM).
  Richieste su `/v1/chat/completions` con [run_ink.py](run_ink.py), `max_tokens` 32000, campionamento e reasoning
  effort di default (medium). Una richiesta per volta; 775 MiB di VRAM occupati da altri programmi prima della prova
  ([inkling/env.json](inkling/env.json)).
- **Sonnet**: un subagente di Claude Code per compito con il modello `sonnet`, senza strumenti di ricerca; ha
  scritto la risposta su file ([prompts/sonnet_wrapper.txt](prompts/sonnet_wrapper.txt)). La versione esatta del
  modello non è stata registrata.

## Tempi

| compito | Inkling-2-Mini (Inkwell v0.6.0, precisa) | Sonnet |
|---|---|---|
| pelican | 58,1 s; 28 token di prompt; 2.583 token generati (ragionamento compreso) a 44,8 token/s | 14,4 s (durata totale del subagente) |
| sito | 258,7 s; 18.339 token di prompt letti a 727 token/s; 9.968 token generati a 42,7 token/s | 69,8 s (durata totale del subagente) |

I numeri di Inkwell sono i suoi `timings` e `usage` ([inkling/runs.jsonl](inkling/runs.jsonl)). Per Sonnet il
servizio non dà i token/s; la durata comprende la lettura del file del prompt e la scrittura della risposta.

## Risultati

| | Inkling-2-Mini | Sonnet |
|---|---|---|
| pelican | ![pelicano di Inkling](inkling/pelican.svg) | ![pelicano di Sonnet](sonnet/pelican.svg) |
| sito | [inkling/site.html](inkling/site.html), [screenshot](screenshots/inkling_site.jpg) | [sonnet/site.html](sonnet/site.html), [screenshot](screenshots/sonnet_site.jpg) |

## Verifica

| controllo | Inkling-2-Mini | Sonnet |
|---|---|---|
| SVG valido (parser XML) | sì | sì |
| SVG nel browser | pelicano riconoscibile su bici, i due piedi sui pedali, ala, becco con sacca | pelicano riconoscibile su bici, ala sul manubrio, un piede sul pedale e uno sospeso |
| SVG: righe / byte | 51 / 3.357 | 54 / 2.883 |
| HTML: la risposta è solo il file, come chiesto | sì | sì |
| HTML: byte / righe di CSS | 19.405 / 87 | 29.987 / 167 |
| HTML: script, risorse esterne | nessuno | nessuno (solo link) |
| ancore interne rotte, id duplicati | 0, 0 | 0, 0 |
| larghezza 375 px: la pagina sborda? | no (le tabelle scorrono nel loro riquadro) | no (idem) |
| numeri distinti nel testo | 152 | 183 |
| numeri non presenti nel README | 0 | 0 |
| link esterni non presenti nel README | nessun link esterno | 0 (5 link, tutti presi dal README) |

Le frasi con numeri che lo script non trovava in una stessa riga o paragrafo del README sono state controllate a
mano: sono tutte nel README, in punti diversi (per esempio 26.4B / 3.4B, 1,42 GiB, layer 0-19).

Errori di contenuto trovati a mano:

- Inkling: il piè di pagina dice "Every number on this page was measured with Inkwell v0.6.0", ma la pagina
  contiene anche i numeri di llama.cpp. Il README dice "every number about Inkwell ... unless the sentence says
  otherwise". Sonnet ha riportato la frase corretta.
- Inkling: la riga finale "Read less. Read once. Read the whole thing." non è nel README (riusa due titoli di
  sezione). Non contiene dati.
- Entrambi scrivono "reads 24–36% faster and generates 19–40% faster" rispetto a llama.cpp: sono intervalli
  corretti dei valori del README (34/31/24/36 e 19/22/24/40).

## Confronto

- **Fedeltà ai dati:** nessun numero inventato in nessuna delle due pagine. Sonnet copia il README quasi alla
  lettera (17,7 KB di testo, 6 tabelle, installazione e collegamento delle app compresi); Inkling sceglie e
  riassume (8,6 KB di testo, 2 tabelle), con una frase imprecisa nel piè di pagina.
- **HTML/CSS:** entrambi puliti, con variabili CSS, una sola regola `@media`, un solo `h1`, tabelle con `th`.
  Inkling: tema scuro, schede e cifre in evidenza, più vicino a una pagina di prodotto; su telefono il menu occupa
  tre righe in alto. Sonnet: tema chiaro, più vicino a una documentazione, con pulsanti verso Releases.
- **Pelican:** entrambi corretti e leggibili. Quello di Inkling è più grande e curato (raggi, pedivelle, sella,
  piedi su entrambi i pedali); quello di Sonnet tiene il manubrio con l'ala ma ha un piede staccato dal pedale.
- **Tempo:** Sonnet ha finito in circa un quarto del tempo (14 s contro 58 s; 70 s contro 259 s).

## File

- `prompts/`: i due prompt e le istruzioni date ai subagenti Sonnet.
- `inkling/`: risposte, ragionamento (`*_thinking.md`), risposte grezze (`*_raw.json`), tempi (`runs.jsonl`), log
  del server, `env.json`.
- `sonnet/`: risposte.
- `screenshots/`: i quattro risultati nel browser.
