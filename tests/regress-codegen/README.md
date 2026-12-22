# Test fisso di generazione di codice (regressioni)

Scopo: accorgersi se una nuova versione di Inkwell (o di Inkpen, o del modo di usarli) scrive codice peggio di
prima, con un compito vero, sempre uguale e rifattibile. Il compito è quello delle prove del 9/12 sul
configuratore Anne Pro 2 (repo privato `fullo/annepro2-configurator`, issue #17 tap dance): cinque passi guidati,
dalla scrittura del C per QMK fino alla CI su GitHub che compila il keymap per annepro2/c15 e c18.

## Partenza (uguale per ogni giro)

`common/prepare.sh` fa un clone pulito del repo, va a **3a2b865** e ci mette sopra, non registrati,
`src/keycodes.mjs` e `src/model.mjs` di **420bac6**, come il 9/12 (modalita.md, sezione 2). Poi `npm install`.
Ogni giro lavora sul suo ramo `regress/<config>-<data>`: il passo (e) lo pubblica e aspetta la CI sul ramo,
senza pull request. `main` del repo non si tocca. I rami `regress/` si possono cancellare dopo la misura.

## I cinque brief (`briefs/`)

Sono i testi del 9/12 (`F:\claude\ap2r4\bench-fast-[a-e]\task.md`), con `{{BRANCH}}` al posto di `bench/fast-17`:

| | passo | file | controllo |
|---|---|---|---|
| a | `writeKeymap` e `writeRules` | src/keymap-write.mjs | test tap-dance tranne round trip ed export |
| b | `parseKeymap` legge la tabella | src/keymap-parse.mjs | round trip verde |
| c | export.mjs scrive rules.mk | scripts/export.mjs | `npm test` tutto verde |
| d | pannello nella pagina | index.html, src/ui.mjs, src/style.css | `npm test` + `npm run e2e` |
| e | push e CI | — | unit, e2e, export, qmk-baseline, qmk verdi |

Per le configurazioni con Claude Code si aggiunge in coda una nota (`footer.md`): lì non esistono `deliver` e
`ask_supervisor`, quindi la consegna è il messaggio finale.

## Le configurazioni

| | cartella | chi scrive il codice | chi guida |
|---|---|---|---|
| 1 | `c1-claude-skill/` | Inkling, con `ask.py` della skill `inkwell` | Claude Code non interattivo (`claude -p`), modello Claude |
| 2 | `c2-claude-inkling/` | Inkling | Claude Code non interattivo con Inkling come modello (`ANTHROPIC_BASE_URL` → Inkwell `/v1/messages`, `--bare`) |
| 3 | `c3-mcp/` | — | segnaposto: il server MCP di Inkwell non esiste ancora |
| 4 | `c4-pi-inkpen/` | Inkling | pi 1.7.0 + Inkpen + supervisore a file, come il 9/12 |
| 5 | `c5-inkling-sonnet/` | Claude Sonnet (`common/sonnet.mjs`) | Inkling dentro `claude -p --bare`, senza strumenti di modifica: la 1 a ruoli invertiti |
| 6 | `c6-inkling-splits/` | Claude Sonnet | come la 5, ma Inkling riceve il compito intero (`task.md`) e lo divide lui |
| 7 | `c7-claude-splits/` | Claude Sonnet | Claude (il modello della 1) con il compito della 6: il giro di controllo |
| 8 | `c8-inkling-qmk-api/` | Claude Sonnet | come la 6, con in più le righe vere dell'API di QMK (`qmk-api.md`) |

- Una sessione per passo, in tutte le configurazioni (come il 9/12 con pi).
- **Skill della configurazione 1.** È la skill `inkwell` del plugin nella radice del repo (`skills/inkwell/`), la
  stessa che si installa in Claude Code. Il giro del 21/12 ha usato invece una skill **ricostruita** su quel PC,
  che stava in `c1-claude-skill/plugin/` (si legge nel commit 1fb90fa). Claude legge, divide, manda le richieste a
  Inkling con `ask.py --file ... --write ...`, prova e corregge le richieste. Le regole proprie del test sono in
  `c1-claude-skill/footer.md`: se Claude modifica lui il codice lo scrive in `interventions.log`, e quelli sono gli
  interventi della configurazione 1 (dichiarati dal modello, non osservati).
- **Configurazione 4.** pi usa una cartella agente privata del giro (`PI_CODING_AGENT_DIR`), con le impostazioni di
  compattazione del 9/12 (reserveTokens 31.130, keepRecentTokens 8.000) e senza i pacchetti di `~/.pi/agent`:
  la configurazione dell'utente non si tocca. Inkpen è l'ultimo `main` di fullo/inkpen
  (`c4-pi-inkpen/inkpen.sh`; un'altra versione con `RG_INKPEN_REF` o `RG_INKPEN`), e la versione usata finisce in
  `metrics.json` (`pi.inkpen`): va scritta anche nella tabella dei risultati. Fino al 21/12 era fisso su 7cb45ec, del 9/12.
  Modalità issue spenta (niente commenti sull'issue #17).

## Server

Inkwell in modalità veloce (UD-IQ3_XXS), KV 8 bit, contesto 155.648 (152K, il massimo con tutti gli esperti in
VRAM il 9/12), porta 8085:

```
inkwell.exe serve --mode fast --kv q8 --ctx 155648 --port 8085 --model <...>\Inkling-2-Mini-UD-IQ3_XXS.gguf
```

Le richieste passano da `common/proxy.mjs` (porta 8086), che le inoltra uguali a 8085 e scrive una riga per
richiesta in `requests.jsonl`: token, `usage.inkwell_stop_reason`, chiamate di strumento illeggibili.

## Metriche (`metrics.json`, una per giro)

| campo | cosa | da dove |
|---|---|---|
| `pieces_ok` / `pieces` | passi riusciti: a–d = il commit atteso c'è sul ramo; e = CI verde sull'ultimo commit | `git log`, `gh run view` |
| `ci` | run, esito e job della CI | `ci.json` |
| `total_s` | tempo totale del giro, dalla preparazione alla fine dell'ultimo passo (CI inclusa nel passo e) | `meta.json` |
| `inkwell_tokens` | richieste, token letti (prompt), di cui in cache, generati | proxy |
| `stops_loop`, `stops_length`, `inkwell_stop_reason` | stop per loop e per lunghezza, e tutti i motivi di stop | `usage.inkwell_stop_reason` |
| `unreadable_tool_calls` | risposte con l'errore "raw text of the tool call:" di Inkwell | proxy |
| `repaired_tool_calls` | righe "tool call repaired" nel log di Inkwell durante il giro | log del server |
| `interventions` | interventi umani o del coordinatore (c1: righe di interventions.log) | `meta.json` |
| `claude` | (c1, c2) turni, token e costo come li conta Claude Code; in c2 sono token di Inkling | stream-json |
| `timed_out` | il giro ha superato 30 minuti ed è stato fermato | run script |

## I tasti nel simulatore

`tap-sim/run.sh <keymap.c>...` preme i tasti tap dance di un keymap generato, con il codice vero di QMK e senza tastiera (gcc e
curl, per esempio da WSL). La CI compila soltanto: gli errori di comportamento si vedono qui. Non entra nei passi riusciti.

## Come si lancia

Da bash (Git Bash su Windows), con Inkwell già avviato e `gh` autenticato su `fullo/annepro2-configurator`:

```
RG_STAMP=20261221 bash tests/regress-codegen/c4-pi-inkpen/run.sh
RG_STAMP=20261221 bash tests/regress-codegen/c1-claude-skill/run.sh
RG_STAMP=20261221 bash tests/regress-codegen/c2-claude-inkling/run.sh
```

I giri vanno in `RG_RUNS` (default `F:\Claude-Data\F--GitHub-Inference\regress-codegen\runs\<config>-<stamp>`).
Con lo stesso `RG_STAMP` un giro già finito (c'è `metrics.json`) si salta e un passo già finito (c'è `step.json`)
anche. Altre variabili in `common/lib.sh` (limite 30 minuti: `RG_LIMIT_S`).

## Risultati

In `results/`: un file per giornata di giri, con la tabella e i `metrics.json` (primo: [2026-12-21](results/2026-12-21.md); a ruoli invertiti: [2026-12-22](results/2026-12-22.md)).
