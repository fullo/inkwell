# Riletture senza modifiche: simulazione delle regole (21/12/2026)

Rilegge le sessioni di pi già registrate e calcola quando scatterebbe ogni regola. Niente modello e niente GPU.
Dopo un avviso o un blocco le chiamate restano quelle registrate: che cosa avrebbe fatto il modello non si sa.

    node --experimental-strip-types --no-warnings simulate.mjs --md results/table.md
    node --experimental-strip-types --no-warnings simulate.mjs --calls "c4 21/12 d"   # contatori chiamata per chiamata
    node --experimental-strip-types --no-warnings make-cases.mjs                      # riscrive cases.json

Colonne di `--calls`: a, a2, e, b, c, d, d2. Dati: `RG_RUNS` (giri del 21/12) e `RG_OLD` (`F:/claude`, giri 8–12/12).

## Perché nel giro 4 del 21/12 non è scattato niente

- Il giro usava Inkpen `7cb45ec` (9/12 11:44), allora il valore predefinito di `RG_INKPEN` (ora è l'ultimo `main`). `src/progress.ts` è arrivato dopo,
  con `5901f70` (9/12 14:33): **NoProgressWatch non c'era**. Nessun evento, e il giro non ha scritto `loops.jsonl`.
- La 0.6.0 l'avrebbe visto, ma tardi: avviso alla chiamata 116, blocco alla 131. Dopo l'unica modifica (chiamata 12,
  `index.html`) il contatore si azzera 18 volte, e mai per una modifica al repo:
  - 11 `grep`/`sed` di sola lettura con `|` o `;` tra virgolette (`"a\|b"`, `'1,12p;55,100p'`): `isReadOnly` spezza
    il comando anche dentro le virgolette;
  - 4 scritture a vuoto in `/tmp` (`cat > /tmp/x` vuoto, `rm`);
  - 2 `| od -c` e 1 `node --version`, programmi non in elenco.
- Per la stessa ragione contano come modifiche anche `grep -i` (`-i\b`) e un `>` tra virgolette.

## Regole

| | conta | si azzera |
|---|---|---|
| a | letture di fila, `isReadOnly` 0.6.0 | ogni chiamata che non è una lettura |
| a2 | come a, con un parser che rispetta le virgolette | idem |
| e | come a2 | modifica di un file del repo o comando che esegue qualcosa; le scritture a vuoto non contano |
| b | letture dello stesso file | modifica di quel file |
| c | letture dello stesso file | modifica dentro le righe già lette |
| d | letture che non mostrano niente di nuovo (almeno l'80% delle righe già visto) | modifica di un file del repo |
| **d2** | come d | anche un comando che esegue qualcosa (test, node) |

Tutte ripartono da zero dopo una compattazione. Tabella completa: [results/table.md](results/table.md).

La regola d2 a 15/25 e la correzione di `isReadOnly` sono proposte per Inkpen (`src/stale.ts`, `src/shell.ts`). In Inkpen
il blocco cade sulla lettura dopo la soglia: chiamate 45, 46 e 44 nei tre cicli, invece di 42, 45 e 43 della tabella.

## Limiti

- I cicli sono 3, tutti con lo stesso modello e sulla stessa pagina (`src/ui.mjs`): le soglie sono scelte sugli stessi dati.
- Le modifiche fatte con script si riconoscono dal testo del comando, non dal file. In Inkpen è meglio guardare il file.
- Il testo di `c4 21/12 e` manca perché il giro si è fermato al passo d.
- `fast07-b` è consegnato ma era in stallo davvero (chiamate 27–73): lì un avviso è giusto.

`cases.json`: quattro sequenze vere per i test di Inkpen. I nomi sono cambiati e il testo delle righe è sostituito da
numeri (stesso numero = stessa riga). `count` 0 = chiamata non contata; il contatore non si azzera per questo.
`shell.mjs` è il parser, `progress-0.6.0.ts` è la copia di `src/progress.ts` di Inkpen (8cc907a).
