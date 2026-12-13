# La storia in figure: una pagina scritta da pi su Inkwell (2026-12-13)

*[Read in English](README.md)*

[docs/index.it.html](../../index.it.html) (italiano) e [docs/index.html](../../index.html) (inglese) raccontano
[storia.md](../../storia.md) / [history.md](../../history.md) con schemi, grafici e animazioni a passi. Ognuna è un
file HTML unico, con CSS, JavaScript e SVG dentro il file e nessuna risorsa esterna. I due file sono collegati tra
loro.

## Come è stata fatta

- **Chi l'ha scritta.** pi, con il supervisore di Inkpen (il ciclo di verifica: un compito, un comando di controllo,
  `deliver`, `ask_supervisor`), su Inkwell in modalità veloce con la KV a 8 bit. Inkwell girava su un Mac (M5 Pro)
  della rete locale, pi sul PC. Claude ha fatto da master: ha scritto i compiti e i controlli, ha guardato ogni
  consegna e ha corretto o rimandato indietro quello che non andava.
- **Che cosa contiene la pagina.** La pagina è divisa per temi, non è una copia del documento. Il contenuto delle
  appendici sta dove viene citato, così la pagina ha pochi doppioni.
- **Da dove vengono i numeri.** Ogni numero della pagina viene da storia.md, history.md, dai README o dai file delle
  misure. Ogni compito aveva incollato il testo del suo pezzo, e pi non ha letto altro.
- **I passi.** I compiti in italiano sono stati 19: la shell della pagina più 18 pezzi. Poi ci sono stati 18
  compiti in inglese, ognuno la traduzione di un pezzo italiano già accettato. I termini e le destinazioni dei link
  vengono da history.md e da README.md.
- **I controlli.** Girano su ogni pezzo. [check.mjs](check.mjs) controlla il contratto della pagina in
  [CONTRATTO.md](CONTRATTO.md): ogni numero visibile deve stare nei documenti, ogni link deve andare al repository, e
  non sono ammesse risorse esterne. [en-compare.mjs](en-compare.mjs) controlla che il pezzo inglese abbia la stessa
  struttura e gli stessi numeri di quello italiano, che scriva i numeri all'inglese e che non resti nessuna parola
  italiana. Un render in un browser senza finestra ([render.mjs](render.mjs)) controlla la pagina alla larghezza del
  desktop e del telefono e nel tema scuro. Nessun pezzo deve scorrere di lato, e nessuno deve dare errori in console.

## Che cosa ha dovuto correggere il master

[registro.md](registro.md) è il registro, con una riga per pezzo. Riporta l'ora, i turni di pi, gli errori degli
strumenti e ogni correzione.

- **Pezzi in italiano.** I primi otto sono tornati a pi almeno una volta, con un elenco di correzioni. Dopo, per
  risparmiare tempo, il master ha corretto i pezzi con piccoli script. I problemi tipici erano questi:
  - affermazioni o "perché" che non erano nel testo;
  - figure fuori scala o con scritte sovrapposte;
  - passi di animazione che si accumulavano;
  - tabelle troppo larghe per il telefono;
  - barre di llama.cpp e di Inkwell scambiate.
- **Pezzi in inglese.** Quasi tutti sono passati senza correzioni o con una correzione di forma. Due volte pi si è
  bloccato a chiamare `bash` invece di `edit`. Ogni volta il pezzo è ripartito, e da lì in poi i compiti chiedevano
  modifiche di al massimo 15 righe.
- **Il controllo.** en-compare.mjs segnalava per errore `0.001` e `v0.1.926` come migliaia all'italiana. Tutti e due
  i casi sono corretti nella copia qui.
- **Errore noto del controllo.** check.mjs segnala un errore che è stato accettato: l'etichetta della domanda "13.1"
  è un'etichetta nuova, quindi non è un numero dei documenti.

## File

- [gen-tasks.mjs](gen-tasks.mjs) costruisce i compiti in italiano a partire da intervalli di righe dei documenti.
  [gen-en-tasks.mjs](gen-en-tasks.mjs) costruisce i compiti in inglese.
- [assemble.mjs](assemble.mjs) unisce la shell e i pezzi nelle due pagine.
- Sono copie di riferimento. La cartella di lavoro, con la shell, i pezzi e tutte le consegne, è rimasta fuori dal
  repository.
