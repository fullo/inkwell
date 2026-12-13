# Contratto della pagina visuale di storia.md

La pagina finale è un file HTML autonomo, pubblicato con GitHub Pages: `docs/index.it.html` in italiano e
`docs/index.html` in inglese, collegati tra loro. Spiega la storia di Inkwell (`docs/storia.md`) con schemi, grafici e
animazioni, per temi: ogni sezione unisce le parti di storia.md, del README e delle misure che parlano della stessa
cosa, senza doppioni. Si costruisce a pezzi:

- `shell.html`: la pagina vuota, con tutto il CSS e tutto il JavaScript, i segnaposto `{{...}}` della lingua e il
  segnaposto `<!-- SECTIONS -->`;
- `sections/it/NN-nome.html` (e poi `sections/en/NN-nome.html`): un frammento per una o più sezioni, che il master
  inserisce al posto del segnaposto.

Ogni frammento usa solo le classi e gli attributi di questo contratto. Niente CDN, niente file esterni, niente
immagini esterne: SVG scritto a mano dentro il frammento.

## Regole del testo (valgono per ogni frammento)

1. Italiano semplice, frasi complete. Niente frecce al posto dei verbi, niente elenchi di frammenti senza verbo.
2. **Ogni numero visibile viene dal testo incollato nel compito** (righe di storia.md, del README o delle misure).
   Non calcolare numeri nuovi, non arrotondare in modo diverso, non inventare esempi numerici. Se il testo dice
   "calcolato", scrivilo anche tu. Ogni misura porta la versione di Inkwell con cui è stata fatta, se il testo la dice
   (per esempio "0.5" o "0.7.4"): la pagina mette accanto numeri di versioni diverse e chi legge deve sapere quale.
3. Scrivi i numeri come storia.md: punto per le migliaia (`1.844`), virgola per i decimali (`0,0004`).
4. I paragoni sono quelli di storia.md (autostrada, catena di montaggio, appunti, cartina, segnalibro, cassieri,
   foglio di calcolo, cucina, biblioteca, due cucine con la stessa porta). Riporta anche il punto in cui il paragone
   smette di funzionare, se storia.md lo dice.
5. I termini tecnici restano quelli di storia.md (prefill, cache KV, tensor core, kernel, SM, warp, ...). Niente
   neologismi, niente traduzioni nuove.
6. La pagina è un oggetto a sé: si capisce senza aprire altri file. I rimandi (`p.fonte`) portano ai documenti su
   GitHub con indirizzi completi `https://github.com/fullo/inkwell/blob/main/...`, quelli indicati nel compito.
7. Una sezione segue l'altra senza salti: se un'idea serve dopo, la sezione che la introduce la spiega; quella dopo
   la richiama in una frase ("come nella sezione 2") invece di spiegarla di nuovo.

## Struttura di un frammento

```html
<section class="chapter" id="cap3" data-title="3. La cache KV">
  <h2><span class="num">3</span> La cache KV: comprimere la memoria prima dei pesi</h2>
  <p class="lead">Il problema in una frase: ...</p>
  ... figure, testo, tabelle ...
  <details class="domanda"><summary>Domanda 3.1 ...</summary><p>...</p></details>
  <p class="fonte">Approfondisci: <a href="https://github.com/fullo/inkwell/blob/main/docs/storia.md#3-la-cache-kv-comprimere-la-memoria-prima-dei-pesi">storia, capitolo 3</a></p>
</section>
```

- `id` unico, solo lettere minuscole, cifre e trattini. `data-title` è il testo breve dell'indice laterale.
- Dentro un frammento si possono usare `<h3>` per i sottotitoli. Niente `<h1>`.
- Nessun `<script>` nei frammenti. Un `<style>` è permesso solo se ogni selettore comincia con `#id-della-sezione`
  e ogni `@keyframes` ha un nome che comincia con l'id della sezione.

## Blocchi di testo

| Classe | Uso |
| --- | --- |
| `p.lead` | "Il problema in una frase" |
| `div.idea` | l'idea principale, con un titolo `<h4>L'idea</h4>` |
| `div.paragone` | il paragone fuori dal mondo AI; dentro, `p.limite` per il punto in cui smette di funzionare |
| `div.formula` | una formula o un conto (testo monospazio grande) |
| `div.qualita` | "Che cosa può andare storto per la qualità" |
| `div.misure` | "Che cosa abbiamo misurato": testo, tabelle `table.dati`, barre |
| `div.no` | cose che non hanno funzionato o che non abbiamo fatto |
| `details.domanda` | le domande, chiuse; la risposta dentro |
| `p.fonte` | il rimando a storia.md |
| `span.calc` | contrassegno "calcolato" accanto a un numero calcolato e non misurato |

## Tabelle

`<table class="dati">` con `<thead>`; le colonne di numeri hanno `class="n"` sulle celle (allineate a destra).

## Barre (grafici semplici, senza JavaScript)

```html
<div class="bars" data-unit="token/s" data-max="1844">
  <div class="bar" data-value="1307" style="--v:0.709"><span class="label">blocchi da 2.048</span><span class="val">1.307</span></div>
  <div class="bar hi" data-value="1844" style="--v:1"><span class="label">meno registri</span><span class="val">1.844</span></div>
</div>
```

- `data-max` è il valore più grande del gruppo (o un valore di storia.md da usare come scala, per esempio un limite).
- `--v` = `data-value / data-max`, con tre decimali. Il master lo controlla con uno script.
- `data-value` usa il punto decimale (`68.5`), il testo di `.val` usa la scrittura di storia.md (`68,5`).
- `.hi` evidenzia una barra; `.alt` usa il secondo colore (per esempio llama.cpp contro Inkwell).
- Per due serie affiancate si usa `<div class="bar-pair"><div class="pair-label">32K, 8 bit</div>` seguito da due `.bar` (per esempio Inkwell e llama.cpp in `.alt`), dentro lo stesso `.bars`, così tutte le barre del gruppo hanno la stessa scala.

## Animazioni a passi

Il JavaScript della shell trasforma ogni `figure.anim` in un'animazione a passi con i pulsanti
indietro / avvia-pausa / avanti e il contatore "passo k di N". Parte da sola quando è visibile, tranne con
`prefers-reduced-motion`.

```html
<figure class="anim" data-steps="3" data-ms="2200">
  <svg viewBox="0 0 640 240" role="img" aria-label="...">
    <g data-step="1"> ... visibile dal passo 1 in poi ... </g>
    <g data-step="2"> ... visibile dal passo 2 in poi ... </g>
    <g data-only="3"> ... visibile solo al passo 3 ... </g>
  </svg>
  <p class="cap" data-only="1">Didascalia del passo 1.</p>
  <p class="cap" data-only="2">Didascalia del passo 2.</p>
  <p class="cap" data-only="3">Didascalia del passo 3.</p>
  <figcaption>Titolo della figura.</figcaption>
</figure>
```

- `data-steps` = numero di passi N (da 2 a 8). `data-ms` facoltativo, durata di un passo (predefinita 2000).
- Ogni passo da 1 a N ha esattamente una `p.cap` con `data-only` uguale a quel passo.
- Un elemento con `data-step="k"` è visibile dal passo k in poi; con `data-only="k"` solo al passo k. Gli elementi
  senza questi attributi sono sempre visibili.
- La shell aggiunge la classe `on` agli elementi visibili; il CSS della shell li fa comparire con una dissolvenza.
- Movimento continuo dentro un passo: le classi di shell `.flow` (tratteggio che scorre lungo un `path` o una `line`,
  per indicare dati che si muovono), `.pulse` (pulsazione leggera), `.blink` (lampeggio lento). Si attivano solo sugli
  elementi visibili.

## Figure statiche

`<figure class="fig">` con dentro un SVG e `<figcaption>`. Ogni SVG ha `viewBox`, `role="img"` e `aria-label`, nessuna
larghezza fissa in pixel (la shell lo adatta alla colonna).

## Colori dentro gli SVG

Non scrivere colori a mano: usa le classi della shell, che funzionano in tema chiaro e scuro.

| Classe | Riempimento / tratto |
| --- | --- |
| `.c-mem` | memoria, VRAM, pesi (blu) |
| `.c-calc` | calcolo, kernel, tensor core (arancio) |
| `.c-kv` | cache KV, conversazione (verde) |
| `.c-ram` | RAM del PC, PCIe, cose lente (rosso) |
| `.c-mute` | sfondo, cose inattive (grigio) |
| `.c-hi` | evidenza (viola) |
| `.stroke` | solo contorno, colore del testo |
| `text` | eredita il colore del testo; `.t-small` per testo piccolo, `.t-bold` per grassetto |
