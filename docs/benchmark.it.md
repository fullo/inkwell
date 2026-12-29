# Benchmark di Inkwell

*[Read in English](benchmark.md) · [torna al README](../README.it.md) · [configurare Inkwell per il tuo hardware](https://fullo.github.io/inkwell/configure.it.html)*

Questa pagina raccoglie tutti i numeri misurati di **Inkwell 0.8**, come è stato misurato ognuno, e come è cambiata
la velocità da una versione all'altra.

**CUDA.** La macchina: AMD Ryzen 5 3600, 48 GB DDR4, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, driver 621.47),
Windows 11, con 0,35-0,68 GiB di VRAM occupati dal desktop e nessun altro motore in esecuzione. Quasi tutti i numeri
sono stati misurati il 12/12/2026 con il codice della 0.7.4 (`main` a a03ef48): i kernel CUDA della 0.8 sono gli
stessi. Il 13/12/2026 la 0.8 è stata rimisurata: legge e genera entro l'1% da quei numeri da 32K a 256K token, e
nelle richieste pubbliche è stata veloce quanto l'eseguibile della 0.7.4 provato lo stesso pomeriggio
([sezione 4 dei dati della 0.8](measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)). Alcuni numeri
vengono dalla 0.7.0, in casi in cui tutti gli esperti restano nella scheda: lì la 0.7.0 esegue lo stesso codice CUDA
della 0.8, e la riga lo dice. Una parte della 0.8 invece è cambiata: i file della cache su disco hanno dei checksum,
quindi [la ripresa dopo un riavvio](#ripresa-dopo-un-riavvio) dà la 0.7.4 e la 0.8 separatamente. Dati grezzi, comandi
e stato della GPU: [measurements/2026-12-12_v0.7.4-release](measurements/2026-12-12_v0.7.4-release/results.md) e
[measurements/2026-12-13_v0.8-cuda](measurements/2026-12-13_v0.8-cuda/results.md).

**llama.cpp.** Le due build pubbliche più recenti al 12/12/2026, misurate lo stesso giorno sullo stesso PC: la build
ufficiale b13171 (commit 88405c1) e la build b13146 di Unsloth (b13146-mix-b2e591c). Per regola del progetto,
llama.cpp si rimisura solo quando cambia la sua build.

**Mac.** Inkwell 0.8 su un MacBook Pro M5 Pro con 24 GB: [la sezione sul Mac](#su-mac).

Tutti i file, i testi e i comandi che servono per ripetere le misure sono elencati in
[Riprodurre le misure](#riprodurre-le-misure). I numeri delle versioni precedenti sono in
[Versioni precedenti](#versioni-precedenti).

## Come leggere questa pagina

- **token/s** sono, a grandi linee, parole al secondo: un token è circa tre quarti di una parola inglese.
- **Prompt** (prefill) è la velocità con cui Inkwell legge quello che mandate: la conversazione, un documento, un
  libro.
- **Generazione** (decode) è la velocità con cui scrive la risposta.
- **Contesto** è quanto testo c'è già nella memoria del modello quando si misura. Lettura e scrittura rallentano
  quando il contesto cresce, perché ogni token nuovo guarda indietro a tutto il testo.
- **KV** è il modo in cui quella memoria è conservata: `f16` (16 bit, il riferimento), `q8` (8 bit), `q4` (4 bit)
  oppure `mix` (gli ultimi 8.192 token a 8 bit, quelli più vecchi a 4 bit, il valore predefinito).
- **VRAM** è la memoria della scheda video usata; **nella RAM** è la parte del modello che non sta nella scheda e
  resta nella memoria del PC. In questa pagina comprende la tabella degli embedding dei token (0,24 GiB), che resta
  sempre lì.
- **Token più probabile uguale** è quanto spesso il modello, dato lo stesso testo, sceglierebbe lo stesso token
  successivo del riferimento. Più alto è meglio.
- **ΔNLL** è quanto il modello è più "sorpreso" del riferimento dal testo vero, in nat per token. Più basso è meglio;
  +0,001 vuol dire circa lo 0,1% di perplessità in più (e^0,001 ≈ 1,001).

## Versione per versione

Le stesse prove, eseguite con ogni versione che le ha. Una barra c'è solo quando la prova è la stessa: lo stesso
comando, lo stesso file del modello, lo stesso testo e gli stessi bit della KV. Dove una versione non ha quella misura
la barra manca, e niente è stimato. I grafici li disegna `tools/plot_versions.py`, che indica la fonte di ogni numero.
Le etichette dei grafici sono in inglese.

![Inkwell su CUDA, versione per versione](versions_cuda.png)

**CUDA** (RTX 5060 Ti 16 GB, `inkwell matrix` sui sorgenti di llama.cpp v1.1.0, 128 token generati). Fonti: v0.6.0
[measurements/2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md), v0.7.0
[measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/suite/results.md), v0.7.4
[measurements/2026-12-12_v0.7.4-release](measurements/2026-12-12_v0.7.4-release/results.md), v0.8.0
[measurements/2026-12-13_v0.8-cuda](measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed).

- **Quando una parte del modello è nella RAM, ogni versione è più veloce.** La v0.7.0 legge i prompt da 1,5 a 1,9 volte
  più in fretta della v0.6, perché mentre legge copia nella scheda, in blocco, gli esperti tenuti nella RAM. La v0.7.4
  scrive da 1,2 a 1,5 volte più in fretta della v0.7.0, perché mentre scrive la scheda sposta gli esperti che le
  servono (la cache degli esperti). La 0.8 esegue gli stessi kernel CUDA della 0.7.4 e misura lo stesso.
- **Quando tutto sta nella scheda** (il file veloce con la memoria a 4 bit a 32K), ogni versione dalla 0.6 in poi
  legge a 1.869-1.896 token/s e scrive a 70,9-71,5 token/s: queste versioni hanno cambiato quello che succede quando
  il modello non ci sta, non questo caso.
- **0.8.2** (non ancora nel grafico): `matrix` a 32K con la memoria a 8 bit, contro il codice della 0.8.1 nello stesso
  giorno, prompt / generazione in token/s: precisa 1.315 / 61,5 → 1.311 / 61,0, veloce 1.887 / 68,2 → 1.886 / 68,2
  ([dati](measurements/2026-12-21_splitk/results.md)). Con `INKWELL_LOAN=1` il file preciso legge a 1.516 e scrive a
  62,2 ([dati](measurements/2026-12-21_prompt-loan-small/results.md)). La generazione del file preciso cambia con il
  testo generato, perché ogni testo copia dalla RAM un numero diverso di esperti: a 24K 65,1 → 61,2 (131 → 389 esperti
  copiati), a 49K 57,2 → 57,2 (400 → 396); un passo di generazione costa uguale (15,34 → 15,32 ms) e la lettura del
  prompt costa lo 0,3-0,5% ([dati](measurements/2026-12-21_release-0.8.2/results.md)).
- **0.9.0**: non cambia il motore (stessi pesi, kernel e impostazioni predefinite; il testo generato è lo stesso,
  [PR 128](https://github.com/fullo/inkwell/pull/128)) e non ha misure di velocità proprie: per la 0.9.0 valgono i
  numeri della 0.8.2 e, dove indicato, della 0.8.1.
- Non misurati: la 0.8 con il file preciso a 128K. Le versioni 0.7.1-0.7.3 hanno cambiato solo il motore per Mac e
  non sono state misurate su CUDA. Le versioni prima della 0.6 sono state misurate su una copia più vecchia del testo
  (con dentro i percorsi assoluti dei file), quindi non sono confrontabili e non sono disegnate; stanno nella
  [storia](storia.md#linea-del-tempo).

![Inkwell su Mac, versione per versione](versions_metal.png)

**Mac** (M5 Pro 24 GB, KV a 16 bit, `inkwell metal-prefill` con 2.000 token e `inkwell metal-gen` con 128 token dopo
un prompt di 22 token, mediana di tre esecuzioni). Fonti: v0.7.2 e v0.7.3
[measurements/2026-12-12_v0.7.3-mac-m5](measurements/2026-12-12_v0.7.3-mac-m5/results.md) (l'eseguibile della v0.7.2
provato la stessa mattina sullo stesso Mac), v0.8.0
[measurements/2026-12-13_v0.8-mac-m5/readme](measurements/2026-12-13_v0.8-mac-m5/readme/results.md).

- La v0.7.3 legge 1,21 volte più in fretta della v0.7.2 e scrive 1,18 volte più in fretta; la 0.8 legge 1,45 volte più
  in fretta della v0.7.3 (il file veloce; 1,39 volte quello ultra-veloce), perché esegue il prompt sulle unità per le
  matrici dell'M5, e scrive alla stessa velocità.
- Non misurati: la v0.7.1 ha girato solo su un M1 Pro, e la v0.7.4 non è stata misurata sull'M5 Pro.

## Metodo

- **Corpus**: i sorgenti di llama.cpp al tag `v1.1.0` (commit `1715275226`), clonati in `bench/corpus/`; vedi
  [Riprodurre le misure](#riprodurre-le-misure).
- **Velocità**: `inkwell matrix <modello> <kv> <contesto>`: legge <contesto> token del corpus, poi genera 128 token
  scegliendo sempre il più probabile. Nelle righe precise 3 esecuzioni, mediana; nelle righe veloci in cui ogni
  esperto resta nella scheda un'esecuzione per casella (le mediane di 3 esecuzioni della 0.7.0 sono entro lo 0,7% da
  queste).
- **Qualità**: `inkwell ppl --n 32768 --ref ref_q8xl_32k.bin`: i primi 32.768 token del corpus vengono dati al
  modello (teacher forcing) e in ogni posizione la sua previsione viene confrontata con quella di UD-Q8_K_XL con la KV
  f16. Un'esecuzione per riga; la banda di rumore più sotto dice quanto può spostarsi una singola esecuzione.
- **Richieste simili all'uso reale**: cinque richieste pubbliche da 2-5K token e un inizio dei *Promessi sposi*
  (Project Gutenberg), mandate all'API di chat di ogni server con temperatura 0 e 512 token di risposta, file
  preciso, memoria a 8 bit, contesto di 33.792 token, tre giri con i motori alternati; tempi presi dalla risposta del
  server.
- **llama.cpp**: llama-server (`-ngl 999 -fa on -np 1`, tutto il resto al valore predefinito), gli stessi file, lo
  stesso corpus e gli stessi script client, senza cache del prompt, 128 token generati sul corpus, 3 esecuzioni
  alternate, tempi dati dal server. Prima di ogni casella si è cercato il `-ncmoe` più piccolo che lascia 400 MiB di
  VRAM liberi dopo il caricamento: senza, a 256K con `q8_0` entrambe le build riempiono la scheda e il driver di
  Windows sposta il resto nella memoria di sistema condivisa senza dare errore (la build ufficiale allora leggeva a
  circa 50 token/s). `llama-bench` non si usa per la velocità del prompt: a 128K token con la memoria a 8 bit dava 807
  token/s dove llama-server ne leggeva 1.051 (build Unsloth b12858, 4/12/2026).

## Le modalità

| modalità | file | dimensione | per |
|---|---|---|---|
| precisa | `Inkling-2-Mini-official-NVFP4.gguf` (costruito dai pesi ufficiali) | 15,6 GB | conversazioni normali, fino a 65.536 token se non indicato altro |
| precisa (ripiego) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,6 GB | usato quando manca il file qui sopra (non misurato) |
| veloce | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,7 GB | conversazioni lunghe su una scheda da 16 GB |
| ultra-veloce | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,5 GB | pensata per le schede da 12 GB (non provata su una di queste), o quando nient'altro ci sta |

I file sono quelli della revisione 8078d14 di Unsloth; `inkwell verify` ha trovato gli stessi SHA-256 nelle misure
della 0.8 ([sezione 0](measurements/2026-12-13_v0.8-cuda/results.md#0-model-files-rawverify)). Impronte e comandi per
scaricarli: [models.md](measurements/2026-12-09_v0.7-release/models.md).

## Velocità

Token/s, prompt / generazione ([file veloce](measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits),
[modalità precisa](measurements/2026-12-12_v0.7.4-release/results.md#precise-mode-at-32k-and-128k),
[393.216 token](measurements/2026-12-12_v0.7.4-release/results.md#long-contexts); le righe con esperti nella RAM:
[0.8.1](measurements/2026-12-21_v0.8.1-readme/results.md#matrix)). VRAM e RAM sono i valori che il motore ha riportato in ogni esecuzione (`raw/C`,
`raw/modes`).

| pesi | KV | contesto | prompt | generazione | VRAM | nella RAM |
|---|---|---|---|---|---|---|
| NVFP4 ufficiale | mix | 32K | 1.327 | 62,3 | 15,4 GiB | 1,97 GiB |
| NVFP4 ufficiale | q8 | 32K | 1.316 | 59,8 | 15,4 GiB | 2,09 GiB |
| NVFP4 ufficiale | mix | 128K | 1.019 | 49,3 | 15,4 GiB | 2,81 GiB |
| NVFP4 ufficiale | q8 | 128K | 914 | 42,4 | 15,4 GiB | 3,69 GiB |
| UD-IQ3_XXS | q8 | 32K | 1.885 | 68,0 | 14,6 GiB | 0,24 GiB |
| UD-IQ3_XXS | mix | 32K | 1.891 | 70,3 | 14,5 GiB | 0,24 GiB |
| UD-IQ3_XXS | q4 | 32K | 1.896 | 71,1 | 14,4 GiB | 0,24 GiB |
| UD-IQ3_XXS | q8 | 128K | 1.336 | 52,5 | 15,4 GiB | 0,24 GiB |
| UD-IQ3_XXS | mix | 128K | 1.473 | 58,7 | 15,3 GiB | 0,24 GiB |
| UD-IQ3_XXS | q4 | 128K | 1.476 | 60,0 | 15,2 GiB | 0,24 GiB |
| UD-IQ3_XXS | q8 | 256K | 891 | 37,8 | 15,4 GiB | 2,17 GiB (1,93 GiB di esperti) |
| UD-IQ3_XXS | mix | 256K | 929 | 48,8 | 15,2 GiB | 0,24 GiB |
| UD-IQ3_XXS | q4 | 256K | 931 | 50,5 | 15,0 GiB | 0,24 GiB |
| UD-IQ3_XXS | q4 | 393.216 | 774 | 41,4 | | 1,29 GiB |
| UD-IQ2_XXS | mix | 32K | 1.580 | 72,5 | 11,1 GiB | 0,23 GiB |
| UD-IQ2_XXS | q8 | 32K | 1.575 | 69,9 | 11,2 GiB | 0,23 GiB |
| UD-IQ2_XXS | mix | 128K | 1.277 | 60,1 | 12,5 GiB | 0,23 GiB |
| UD-IQ2_XXS | q8 | 128K | 1.251 | 53,6 | 13,4 GiB | 0,23 GiB |

- Righe precise, riga a 256K con la memoria a 8 bit e riga a 393.216: **0.8.1** (20-21/12/2026), mediana di 3
  esecuzioni, dove ci sono esperti nella RAM, la cache degli esperti lavora e i posti elastici della 0.8.1 ne tengono
  alcuni nella KV non ancora usata. Qui il prompt riempie il contesto, quindi i posti escono mentre viene letto:
  aggiungono l'1-4% alla lettura del prompt a 32K e il 12-26% a 128K e 256K, e non cambiano la generazione. Altre righe
  veloci: 0.8 (codice della 0.7.4), un'esecuzione. Righe UD-IQ2_XXS: misurate con la 0.7.0
  ([misura 4](measurements/2026-12-09_v0.7-release/suite/results.md#4-precise-mode-official-nvfp4-3-runs)), dove ogni
  esperto resta nella scheda e la 0.7.0 esegue lo stesso codice CUDA della 0.8.
- **Il file preciso non sta in 16 GB.** Inkwell tiene nella RAM gli esperti usati meno, li copia nella scheda in
  blocco mentre legge un prompt, e mentre scrive la scheda scambia un esperto che serve con quello usato meno di
  recente ([come](../README.it.md#quali-esperti-vanno-nella-ram)).
- La riga precisa a 32K con la memoria a 8 bit qui legge 1.316 e scrive 59,8, e 1.317 / 59,9 nella tabella di
  confronto più sotto: sono due esecuzioni diverse della stessa notte (`raw/modes` e `raw/A`).
- Dalla v0.6 il blocco del prompt (512, 1.024 o 2.048 token) è il più grande che sta nella VRAM libera all'avvio
  (`INKWELL_PT` lo impone), quindi la colonna VRAM è vicina ai 16 GiB.
- **Windows e Linux.** Sullo stesso PC, Ubuntu 24.04 in WSL2 con lo stesso commit, `inkwell matrix` a 32K con la
  memoria a 8 bit: preciso 1.252 / 60,1 su Windows e 1.176 / 59,3 su Linux, veloce 1.888 / 68,0 e 1.817 / 66,8. Linux
  legge il 4-6% e scrive l'1-2% più lentamente, e a ogni avvio compila di nuovo i kernel (53 s, meno di 1 s su
  Windows) ([dati](measurements/2026-12-12_v0.7.4-release/results.md#windows-against-linux)).

## Richieste simili all'uso reale

File preciso, memoria a 8 bit, contesto di 33.792 token, 512 token di risposta, temperatura 0, senza cache del
prompt, tre giri. Cinque richieste pubbliche scritte prima di avviare qualunque motore (la revisione di uno script
Python, una funzione C da una specifica, una traduzione dall'italiano all'inglese, un ragionamento su una tabella CSV,
più turni con strumenti; [le richieste](measurements/2026-12-09_v0.7-release/K/requests/)), e un inizio del capitolo I
dei *Promessi sposi*. Prompt / generazione in token/s (Inkwell 0.8.1: [dati](measurements/2026-12-21_v0.8.1-readme/results.md#requests); llama.cpp,
12/12/2026: [dati](measurements/2026-12-12_v0.7.4-release/results.md#public-requests)).

| | Inkwell 0.8.1 | llama.cpp Unsloth b13146, `-ncmoe 1` | llama.cpp ufficiale b13171, `-ncmoe 1` |
|---|---|---|---|
| media delle cinque richieste pubbliche (1,9K-4,8K token) | **1.394** / **69,9** | 1.375 / 61,1 | 1.328 / 56,8 |
| inizio dei *Promessi sposi* (4.348 token) | 1.392 / **69,1** | **1.444** / 61,5 | 1.355 / 56,6 |

- Sulle cinque richieste Inkwell scrive il 14% più in fretta della build di Unsloth e legge l'1% più in fretta;
  sull'inizio del romanzo scrive il 12% più in fretta e legge il 4% più lentamente. Con la 0.8 (12/12/2026) Inkwell
  leggeva 1.340 / 68,8 e 1.352 / 68,0.
- **Ogni risposta ha raggiunto il limite di 512 token. È stata misurata solo la velocità, non la qualità delle
  risposte.**
- Con la 0.8, il 13/12/2026, le stesse richieste hanno dato 1.285 / 66,6 e 1.307 / 65,7: il 3-4% sotto i suoi numeri
  del 12/12/2026. L'eseguibile della 0.7.4, provato lo stesso pomeriggio alternandolo con la 0.8, era altrettanto lento
  (1.227 / 65,1 contro 1.270 / 66,6 della 0.8, due giri ciascuno), quindi la differenza viene dallo stato del PC quel
  giorno ([dati](measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)).
- Con tutta la prima parte del romanzo (Introduzione e capitoli I-IX, 99.206 token, contesto 131.072) Inkwell ha
  letto il prompt a 1.046 token/s e scritto a 50,7 con la 0.8.1 (media di due esecuzioni, [dati](measurements/2026-12-21_v0.8.1-readme/results.md#requests)).
  Con la 0.8 ha letto a 845 e scritto a 49,7 con la copia in blocco, e ha letto a 414 e scritto a 50,2 senza
  (`INKWELL_NO_STAGE_EXPERTS=1`), media di due esecuzioni
  ([dati](measurements/2026-12-12_v0.7.4-release/results.md#public-book)). llama.cpp non è stato misurato su questa
  richiesta.

## Qualità

Rispetto a UD-Q8_K_XL con la KV f16, 32.768 token, un'esecuzione per casella: token più probabile uguale e ΔNLL in
nat per token ([dati](measurements/2026-12-12_v0.7.4-release/results.md#quality)).

| pesi | modalità | KV f16 | q8 | mix | q4 |
|---|---|---|---|---|---|
| NVFP4 ufficiale | precisa | 97,25% +0,0019 | 97,25% +0,0008 | 97,20% +0,0012 | 96,97% +0,0018 |
| UD-IQ3_XXS | veloce | 95,92% +0,0061 | 95,97% +0,0061 | 95,92% +0,0062 | 95,90% +0,0065 |
| UD-IQ2_XXS | ultra-veloce | 92,21% +0,0263 | 92,28% +0,0257 | 92,26% +0,0261 | 92,07% +0,0274 |

- **Banda di rumore**: il file preciso con la memoria a 8 bit, eseguito tre volte, ha dato 97,25-97,32% e da +0,0008
  a +0,0016. Fino alla 0.8.1, con cui sono state fatte queste prove, la GPU non sommava i numeri in un ordine fisso, quindi le
  differenze sotto circa 0,001 sono rumore. Dopo 600
  token generati, quando la cache ha spostato degli esperti, il file preciso ha dato 97,27% +0,0014 (8 bit) e 97,32%
  +0,0016 (mista).
- **Spostare gli esperti non cambia i numeri che il modello calcola.** Con `INKWELL_NO_SPLITK=1`, che fissa l'ordine
  delle somme, il file preciso con la memoria a 16 bit ha dato 97,32% e +0,00125 in due esecuzioni: le stesse cifre
  della 0.6 e della 0.7.
- **Il solo formato della KV**, a 49.152 token rispetto alla KV f16 con gli stessi pesi (UD-IQ3_XXS, misurato con la
  0.7.0, dove ogni esperto resta nella scheda e la 0.7.0 esegue lo stesso codice CUDA della 0.8;
  [misura 2](measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)):
  q8 98,51% di token più probabile uguale e ΔNLL −0,0001, mix 98,35% e −0,0000 (entrambi nel rumore attorno a zero);
  q4 97,88% e +0,0009 (da +0,0008 a +0,0014 in 3 esecuzioni).
- Il file preciso è il più vicino al riferimento (+0,0019 con la KV f16, circa un terzo di UD-IQ3_XXS); UD-IQ2_XXS
  costa 4,3 volte UD-IQ3_XXS (0,0263 / 0,0061): circa una previsione su 13 è diversa dal riferimento.

## Inkwell e llama.cpp, a pari bit

Stessa scheda, stesso file, il `q8` di Inkwell contro il `q8_0` di llama.cpp e il `q4` contro il `q4_0` (lo stesso
formato: gruppi di 32 valori con una scala a 16 bit). Due build di llama.cpp, perché leggono i prompt a velocità molto
diverse. La causa della differenza non è stata cercata. Prompt / generazione in token/s
([dati](measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits)).

**File veloce (UD-IQ3_XXS).**

| memoria | contesto | Inkwell 0.8 (256K 8 bit: 0.8.1) | llama.cpp Unsloth | llama.cpp ufficiale | Inkwell rispetto a Unsloth (prompt / generazione) |
|---|---|---|---|---|---|
| 8 bit | 32K | 1.885 / 68,0 | 1.393 / 62,2 | 1.136 / 60,2 | 1,35× / 1,09× |
| 8 bit | 128K | 1.336 / 52,5 | 1.060 / 45,6 | 622 / 43,4 | 1,26× / 1,15× |
| 8 bit | 256K | 891 / 37,8 (1,93 GiB di esperti nella RAM) | 715 / 29,4 (`-ncmoe 2`) | 291 / 19,6 (`-ncmoe 8`) | 1,25× / 1,29× |
| 4 bit | 32K | 1.896 / 71,1 | 1.401 / 62,6 | 1.135 / 59,6 | 1,35× / 1,14× |
| 4 bit | 128K | 1.476 / 60,0 | 1.065 / 44,9 | 622 / 43,2 | 1,39× / 1,34× |
| 4 bit | 256K | 931 / 50,5 | 785 / 32,2 | 382 / 31,0 | 1,19× / 1,57× |

Rispetto alla build più veloce (quella di Unsloth in ogni casella) Inkwell legge da 1,19 a 1,39 volte più in fretta
e scrive da 1,09 a 1,57 volte più in fretta.

**File preciso (NVFP4 ufficiale), memoria a 8 bit, 32K token di codice sorgente.** Nessuno dei due motori fa stare
questo file in 16 GB. llama.cpp tiene sulla CPU gli esperti di N layer (`-ncmoe N`; 1 è stato il più veloce in una
prova di entrambe le build, [`raw/scan`](measurements/2026-12-12_v0.7.4-release/results.md#precise-file-32k-tokens-of-source-code));
Inkwell tiene nella RAM gli esperti usati meno (2,09 GiB con la tabella degli embedding) e li sposta come descritto
sopra.

| motore | impostazione | prompt | generazione |
|---|---|---|---|
| Inkwell 0.8.1 | `--kv q8` | 1.317 | **59,9** |
| llama.cpp Unsloth b13146 | `-ncmoe 1` | **1.407** | 53,7 |
| llama.cpp ufficiale b13171 | `-ncmoe 1` | 1.146 | 50,9 |

Rispetto alla build di Unsloth Inkwell legge il 6% più lentamente e scrive il 12% più in fretta; rispetto alla build
ufficiale legge il 15% e scrive il 18% più in fretta (Inkwell 0.8.1, [dati](measurements/2026-12-21_v0.8.1-readme/results.md#against-llamacpp); llama.cpp
del 12/12/2026; la 0.8 leggeva 1.268 / 59,8).

**Gli stessi token di llama.cpp** (0.8, una volta, [sezione 2 dei dati della 0.8](measurements/2026-12-13_v0.8-cuda/results.md#2-comparison-with-llamacpp-once-84-rawllamacmp)).
Tre prompt di circa 480 token (codice, prosa italiana, prosa inglese), il file veloce e quello preciso, KV f16,
temperatura 0. I due motori trasformano ogni prompt negli stessi token. Leggendo i 128 token generati da llama.cpp,
Inkwell mette al primo posto lo stesso token in 124-128 posizioni su 128 (96,9-100%); la differenza media della
log-probabilità di quel token è 0,017-0,043. Dove le due risposte greedy si separano, entrambi i motori mettono in
cima gli stessi due token, a meno di 0,25 di distanza nella log-probabilità, in ordine inverso.

## Inkwell e Strata

[Strata](https://github.com/Niko1221/Strata) è un altro motore che fa girare Inkling-2-Mini, con un modo veloce scritto
per questa scheda (la RTX 5060 Ti 16 GB). Inkwell 0.8.0 (il binario della release) e Strata (server 0.2.35, motore
0.1.83) sono stati misurati il 2026-12-20 sullo stesso PC, con i programmi del desktop che usano la GPU chiusi, le stesse
richieste e lo stesso riferimento di qualità ([dati](measurements/2026-12-20_strata/results.md)). Strata ha usato i suoi
pacchetti: SQ-20, i pesi NVFP4 ufficiali disposti per i suoi kernel, e SQ-15, una ricompressione più piccola. I drafter
e la cache su disco di Strata erano spenti. La KV `fp8` e `k8v8` di Strata è confrontata con la `q8` di Inkwell; Strata
non ha la K a 4 bit, quindi la sua `k8v4` (K a 8 bit, V a 4) è confrontata con la `q4` di Inkwell.

**Pesi ufficiali, contesto da 32K.** Lettura del prompt / generazione in token/s, mediana di 2 giri; "brevi" sono 6
richieste da 1.946 a 4.752 token, "codice" sono 29.990 token di sorgenti. Qualità contro UD-Q8_K_XL sulle stesse 4.096
posizioni del corpus di llama.cpp.

| motore, KV | brevi | codice | stesso primo token | ΔNLL |
|---|---|---|---|---|
| Inkwell, `q8` | 1.368 / **69,0** | 1.380 / **60,5** | **97,83%** | **+0,0013** |
| Strata SQ-20, `fp8` | **2.092** / 66,9 | **1.626** / 59,3 | 95,53% | +0,0051 |
| Inkwell, `q4` | 1.425 / **69,7** | 1.415 / **63,9** | **97,36%** | **+0,0006** |
| Strata SQ-20, `k8v4` | **2.037** / 64,7 | **1.622** / 57,8 | 94,04% | +0,0135 |
| Strata SQ-15, `fp8` | 1.441 / 34,8 | 1.236 / 33,0 | 96,07% | +0,0055 |

- Strata legge i prompt 1,2-1,5 volte più in fretta; Inkwell scrive il 2-11% più in fretta e resta più vicino al
  riferimento, soprattutto a 4 bit.
- **Lo stesso file UD-Q4_K_XL:** Inkwell 728 / 60,6 sulle richieste brevi e 701 / 53,2 sul codice; Strata 518 / 40,4 e
  448 / 16,2.
- **Contesto lungo (131.072), 8 bit:** *I promessi sposi* (99.206 token) Inkwell 819 / 48,2, Strata 381 / 36,6;
  120.000 token di codice Inkwell 553 / 43,6, Strata 325 / 32,4. A 4 bit Inkwell 1.090 / 58,3 e 1.067 / 53,7, Strata
  (`k8v4`) 375 / 38,3 e 321 / 34,8.
- **Un contesto grande con una richiesta breve** (2.115 token): avviato con 262.144 token invece di 32K, Strata
  (`fp8`) passa da 2.010 / 70,1 a 1.440 / 68,4, perché la sua memoria cresce con la conversazione; il modo preciso di
  Inkwell (`q8`) sistema gli esperti per tutto il contesto all'avvio e passa da 1.243 / 69,4 a 485 / 57,9.
- Su questo PC Strata non ottiene mai il suo modo veloce completo (COMPACT chiede 15.534 MiB liberi, Windows ne lascia
  15.158): gira in COMPACT_HYBRID, con tutti gli esperti ancora sulla scheda e parte della KV nella memoria del PC. Con
  la KV tenuta sulla scheda parte al massimo con 10.240 token.

Cosa fa di diverso Strata, e cosa Inkwell potrebbe prenderne, è nella
[storia](storia.md#cosa-abbiamo-imparato-da-strata).

## Contesto lungo

### Ripresa dopo un riavvio

Una conversazione di 130.676 token e una domanda, poi il server viene fermato e riavviato e la stessa conversazione
arriva con una seconda domanda (file veloce;
[dati](measurements/2026-12-12_v0.7.4-release/results.md#resume-after-a-restart); llama.cpp: solo la build
ufficiale). Misurato con la 0.7.4, prima che la cache su disco avesse i checksum:

| | Inkwell 0.7.4, 8 bit | Inkwell 0.7.4, 4 bit | llama.cpp, `q8_0` | llama.cpp, `q4_0` |
|---|---|---|---|---|
| prima richiesta | 124,3 s | 99,0 s | 212,7 s | 212,5 s |
| stato salvato su disco | automatico, 3,04 GB | automatico, 2,73 GB | a mano (`/slots/0?action=save`): 2,66 GB, 6,8 s | a mano: 1,42 GB, 3,9 s |
| avvio del server | 7,2 s | 7,2 s | 9,2 s | 9,1 s |
| risposta dopo il riavvio | 2,9 s | 2,9 s | ripristino 2,1 s + 2,2 s | ripristino 1,6 s + 2,1 s |
| **dall'avvio alla risposta** | **10,1 s** | **10,1 s** | **13,4 s**, con lo slot ripristinato a mano | **12,9 s**, con lo slot ripristinato a mano |
| senza salvataggio e ripristino a mano | uguale | uguale | 221,8 s (rilegge tutto) | 220,6 s |

**Con la 0.8** i file della cache hanno dei checksum XXH64, controllati mentre il file viene letto; il checksum va a
6,2 GB/s su questo PC, circa 0,5 s per il file da 3,04 GB. La ripresa è stata misurata il 13/12/2026, in un
pomeriggio in cui il PC leggeva dal disco i 10,61 GiB dei pesi in 42 s (tra 4,3 e 29 s il 12/12/2026), per entrambe
le versioni. Provate alternandole quel pomeriggio, due esecuzioni ciascuna, con la memoria a 8 bit: la 0.8 ha
risposto dalla cache 15,2 s dopo che il server era pronto e la 0.7.4 12,4 s; dall'avvio alla risposta 70,3-71,7 s
contro 71,6-73,8 s. Queste esecuzioni non separano i checksum dalla lettura del file, e una ripresa pulita della 0.8
non è stata misurata ([dati](measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)).

### Ago nel pagliaio

Un codice di 5 cifre nascosto al 10%, al 50% e al 90% del corpus e chiesto alla fine (`reasoning_effort: low`, 600
token di risposta), gli stessi testi per entrambi i motori, file veloce
([dati](measurements/2026-12-12_v0.7.4-release/results.md#quality)).

- Inkwell **20 su 21**: memoria a 8 bit 9 su 9 da 32K a 128K; memoria a 4 bit 11 su 12 da 32K a 256K, la prova
  mancata a 32K con l'ago al 10% (la risposta non aveva il numero).
- llama.cpp ufficiale b13171 **19 su 21**: ha mancato la prova a 32K con la memoria a 8 bit e l'ago al 10%, e quella
  a 256K con la memoria a 4 bit e l'ago al 90%. Entrambe le volte il ragionamento ha usato tutti i 600 token prima
  della risposta.
- Le prove a 32K ripetute 5 volte ciascuna con Inkwell: memoria a 8 bit 15 su 15, memoria a 4 bit 13 su 15 (28 su
  30). Ogni prova mancata ha esaurito il limite di 600 token mentre ragionava ancora.

### Contesto più grande con tutti i layer nella GPU

Una richiesta corta dopo l'avvio, generazione in token/s (Inkwell 0.8.1: [dati](measurements/2026-12-21_v0.8.1-readme/results.md#large-contexts);
llama.cpp: [dati](measurements/2026-12-12_v0.7.4-release/results.md#long-contexts)):

| | 327.680 token | 393.216 token |
|---|---|---|
| Inkwell 0.8.1, 4 bit | 74,3 (0,39 GiB di esperti nella RAM) | 79,0 (1,02 GiB) |
| Inkwell 0.8.1, 8 bit | 78,8 (2,98 GiB) | 78,7 (4,05 GiB) |
| llama.cpp ufficiale, 4 bit | 67,9 | 68,8 |
| llama.cpp ufficiale, 8 bit | 7,6 (una parte nella memoria di sistema condivisa) | non provato |

Con un prompt corto ogni esperto nella RAM ha un posto elastico nella KV non ancora usata, quindi la 0.8.1 scrive alla
stessa velocità che con tutti i pesi nella scheda (0.8: 75,0 / 72,3 a 4 bit, 58,9 / 51,0 a 8 bit). Con il contesto di
393.216 token pieno e la memoria a 4 bit, Inkwell legge a 774 token/s e scrive a 41,4 (3 esecuzioni, 0.8.1; i posti
sono usciti). llama.cpp non è stato misurato con questi contesti pieni. Con la memoria a 8 bit a 262.144 token la
build ufficiale di llama.cpp è partita e ha generato a 68,2 token/s.

## Controlli

- **GPU contro il riferimento sulla CPU, con dei limiti** (0.8, [sezione 1 dei dati della 0.8](measurements/2026-12-13_v0.8-cuda/results.md#1-gpu-check--pcheck-thresholds-84-rawcheck-rawcheck_limits)).
  `gpu-check` (scrittura, 114 passi) e `pcheck` (lettura del prompt, 33 passi) confrontano la GPU con
  l'implementazione semplice del modello sulla CPU, su un prompt di 82 token, per i tre file e tre formati della KV.
  Dalla 0.8 finiscono con PASS o FAIL rispetto a dei limiti: KL massima 0,35, KL media 0,03, almeno l'85% dei passi con
  lo stesso token in cima. L'esecuzione peggiore senza guasti aveva una KL massima di 0,173 e 30 passi su 33 in
  accordo; tutte le 13 esecuzioni senza guasti sono passate. Due guasti messi apposta (`rmsnorm` e `pos_add` saltati)
  hanno dato FAIL. Altri due (`moe_combine`, `attn_decode`) non hanno cambiato il risultato, quindi il salto non ha
  tolto quei kernel; i limiti non sono stati provati su di loro.
- **Banda della memoria** ([misura 9](measurements/2026-12-05_v0.6/9-checks/results.md), con la v0.6.0 e non
  ripetuta): la scheda legge la sua memoria a 423-429 GB/s (`INKWELL_KBENCH=1 inkwell profile`; la specifica dice
  448 GB/s).
- **Costo della console aperta** (0.8.1, modalità precisa, prompt di 929 token, 256 token generati, 3 esecuzioni,
  [dati](measurements/2026-12-21_v0.8.1-readme/results.md#console-cost)): console chiusa 75,0 token/s, aperta in
  modalità cumulativa 73,9 (−1,5%), aperta token per token senza pausa 71,5 (−4,7%).
- **Chiave API** (0.8, [sezione 3 dei dati della 0.8](measurements/2026-12-13_v0.8-cuda/results.md#3-api-key-pi-and-inkpen-rawauth)):
  401 senza la chiave o con una sbagliata, 403 con un `Origin` estraneo, un server su `0.0.0.0` senza chiave non
  parte; pi con Inkpen ha risposto a un compito passando dalla chiave.

## Su Mac

Inkwell 0.8 su un MacBook Pro M5 Pro con 24 GB (GPU a 20 core, macOS 27.2.1, `main` 6546f23). Tutti i numeri, il
confronto con llama.cpp sullo stesso Mac e i comandi sono nella [sezione macOS del README](../README.it.md#macos-apple-silicon);
i dati grezzi in [measurements/2026-12-13_v0.8-mac-m5/readme](measurements/2026-12-13_v0.8-mac-m5/readme/results.md).

| cosa | veloce `UD-IQ3_XXS` | ultra-veloce `UD-IQ2_XXS` |
|---|---|---|
| lettura del prompt, 2.000 token | 573,9 token/s | 555,0 token/s |
| scrittura, 128 token dopo un prompt corto, mediana di tre esecuzioni | 52,3 token/s | 56,4 token/s |
| contesto con `--ctx auto` / `--ctx-ultra-fast auto` | 262.144 token | 262.144 token |

Il file preciso non è stato misurato su Mac (issue #63).

## Qwen4 e Mistral 5 Nano (0.10.0)

La 0.10.0 aggiunge due motori accanto a quello di Inkling. I loro numeri sono nella
[sezione del README](../README.it.md#altri-modelli-qwen4-e-mistral-5-nano), con il collegamento ai dati grezzi di
ciascuno. In breve, misurati fra il 27 e il 29 dicembre 2026:

| | Qwen4-35B-A3B, PC (CUDA, `UD-IQ4_XS`) | Qwen4-35B-A3B, Mac M5 Pro (Metal, `UD-IQ3_XXS`) | Mistral 5 Nano, PC (CUDA, `MXFP4`) |
|---|---|---|---|
| GPU contro il riferimento CPU, KLD medio | 0,000079 | 0,000558 | 0,00012 (token per token) |
| scrittura, 128 token dopo un prompt corto | 65,7-66,2 token/s | 62,6 token/s | 15,9 token/s |
| lettura del prompt | 441,5 token/s (2.300 token) | 402,4 token/s (2.300 token) | 57,1 token/s (3.138 token) |

Fonti: [qwen4-fused](measurements/2026-12-28_qwen4-fused/README.md),
[qwen4-prefill](measurements/2026-12-28_qwen4-prefill/README.md),
[qwen4-cuda](measurements/2026-12-28_qwen4-cuda/README.md),
[qwen4-metal](measurements/2026-12-27_qwen4-metal/README.md),
[qwen4-metal-decode](measurements/2026-12-28_qwen4-metal-decode/README.md),
[qwen4-metal-prefill](measurements/2026-12-28_qwen4-metal-prefill/README.md),
[nano-gpu](measurements/2026-12-28_nano-gpu/README.md). Non sono stati confrontati con llama.cpp sulla stessa
macchina: per ora il riferimento sono i numeri che pubblicano gli altri motori.

## Versioni precedenti

Una tabella corta per ogni versione precedente, solo con i numeri principali. I dati grezzi, i comandi e le tabelle
complete sono nelle cartelle indicate; cosa è cambiato in ogni versione è nel [changelog](../CHANGELOG.md), e perché
nella [storia](storia.md). I numeri di righe diverse sono confrontabili solo quando la prova è la stessa (vedi
[Versione per versione](#versione-per-versione)). Prompt / generazione in token/s, RTX 5060 Ti 16 GB.

**v0.7.0** (9/12/2026, [measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/suite/results.md),
llama.cpp in [llamacpp/](measurements/2026-12-09_v0.7-release/llamacpp/results.md); la pagina dei benchmark di quella
versione: [benchmark.it.md alla v0.7.0](https://github.com/fullo/inkwell/blob/v0.7.0/docs/benchmark.it.md))

| prova | v0.7.0 | llama.cpp Unsloth b13075 |
|---|---|---|
| preciso NVFP4, memoria a 8 bit, 32K | 1.269 / 45,1 | 1.225 / 47,8 (`-ncmoe 2`) |
| preciso NVFP4, memoria a 8 bit, 128K | 725 / 28,3 | non misurato |
| veloce UD-IQ3_XXS, memoria a 8 bit, 32K / 128K | 1.888 / 68,1 · 1.335 / 52,5 | 1.344 / 59,9 · 1.036 / 43,9 |
| veloce, memoria a 4 bit, 256K | 937 / 50,5 | 800 / 31,3 |
| veloce, memoria a 8 bit, 256K | 777 / 31,0 (1,93 GiB di esperti nella RAM) | non misurato |
| cinque richieste pubbliche, preciso, media | 1.278 / 63,1 | 1.121 / 52,3 |
| ripresa di una conversazione di 128K, dall'avvio alla risposta | 9,2 s | 13,0 s con lo slot a mano (ufficiale v1.1.1) |
| ago nel pagliaio, 21 prove | 19 su 21 | 21 su 21 (ufficiale v1.1.1) |
| qualità, preciso, KV f16 | 97,34% di token più probabile uguale, +0,0015 | |

**v0.6.0** (5/12/2026, [measurements/2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md); la pagina dei
benchmark di quella versione: [benchmark.it.md alla v0.6.0](https://github.com/fullo/inkwell/blob/v0.6.0/docs/benchmark.it.md))

| prova | v0.6.0 | llama.cpp Unsloth b12858 |
|---|---|---|
| veloce UD-IQ3_XXS, memoria a 8 bit, 32K / 128K | 1.861 / 68,5 · 1.321 / 52,7 | 1.389 / 57,6 · 1.068 / 42,6 |
| veloce, memoria a 4 bit, 32K / 128K | 1.869 / 71,5 · 1.461 / 60,3 | 1.428 / 58,4 · 1.075 / 43,0 |
| veloce, memoria a 4 bit / 8 bit, 256K | 923 / 50,5 · 409 / 29,9 (1,82 GiB di esperti nella RAM) | |
| preciso NVFP4, memoria a 8 bit, 32K / 128K | 811 / 44,8 · 485 / 28,0 | 1.336 / 49,2 (`-ncmoe 2`) a 32K |

**v0.2-v0.5** (dal 2/12 al 4/12/2026). Queste misure usavano una copia più vecchia del testo, con dentro i percorsi
assoluti dei file, quindi non sono confrontabili con le righe qui sopra. File veloce, memoria a 4 bit, `inkwell
matrix`, fonti in `tools/plot_history.py`:

| versione | 32K | 128K | 256K |
|---|---|---|---|
| v0.2-v0.3 | 471 / 56,2 | 388 / 38,5 | 310 / 26,9 |
| v0.4 | 906 / 56,1 | 639 / 38,6 | 462 / 27,1 |
| v0.5 | 1.094 / 63,0 | 941 / 52,1 | 789 / 42,7 |
| llama.cpp Unsloth b12858 | 1.389 / 57,5 | 1.028 / 40,8 | 693 / 30,7 |

L'intera pagina dei benchmark di quelle versioni, con il confronto con llama.cpp della v0.4 e la qualità sul testo
vecchio, è nella [storia alla v0.8.0](https://github.com/fullo/inkwell/blob/v0.8.0/docs/storia.md#appendice-la-pagina-dei-benchmark-prima-della-06);
le misure di llama.cpp del 4/12/2026 sono in [measurements/2026-12-04_llamacpp](measurements/2026-12-04_llamacpp/).

## Riprodurre le misure

Tutto quello che c'è in questa pagina può essere ripetuto da chiunque abbia lo stesso tipo di scheda: i file del
modello sono pubblici, i testi sono pubblici (i sorgenti di llama.cpp, cinque richieste scritte per la 0.7, un romanzo
dal Project Gutenberg) e ogni comando è nel repository. Cosa serve:

1. **Il motore.** `cargo build --release` al tag `v0.8.0`.
2. **I file del modello**, alle revisioni esatte e con il loro SHA-256:
   [models.md](measurements/2026-12-09_v0.7-release/models.md). Contiene i comandi `hf download` e il comando che
   costruisce il file preciso dai pesi ufficiali. `inkwell verify <file>` controlla un file con queste impronte.
3. **llama.cpp**, se volete il confronto: le build e gli SHA-256 dei loro archivi sono all'inizio dei
   [risultati della 0.7.4](measurements/2026-12-12_v0.7.4-release/results.md).
4. **I testi.** `bench/bench.ps1 corpus` (oppure `bench/bench.sh corpus`) scarica il corpus e controlla il commit. Le
   richieste sono in [K/requests](measurements/2026-12-09_v0.7-release/K/requests/) con il loro SHA-256;
   `public/scripts/prepare_promessi.py` (in [measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/public/results.md))
   scarica *I promessi sposi* e controlla il suo SHA-256.

Quale script dà quale numero:

| numeri | script |
|---|---|
| tutto quello che c'è in [measurements/2026-12-12_v0.7.4-release](measurements/2026-12-12_v0.7.4-release/results.md) | `scripts/rel.sh <fase>`, fasi `scan A B C256q8 C ppl noise niah niah7b niah_llama resume resume_llama maxctx maxctx_llama console s393k modes publong`; `scripts/rel_p2.sh` (il secondo gruppo, ridotto); `scripts/linux.sh` (Windows contro Linux) |
| velocità della 0.8 rispetto alla 0.7.4 | `scripts/speed.sh`, `scripts/b_ab.sh` e `scripts/resume_ab.sh` in [measurements/2026-12-13_v0.8-cuda](measurements/2026-12-13_v0.8-cuda/results.md) |
| limiti di gpu-check / pcheck, guasti | `scripts/check.sh`, `check_limits.sh`, `check_fault.sh` (stessa cartella) |
| gli stessi token di llama.cpp | `scripts/llamacmp.sh`, `llama_side.py`, `compare.py` (stessa cartella) |
| la chiave API, pi e Inkpen | `scripts/auth.sh`, `auth_pi.sh` (stessa cartella) |
| Inkwell e Strata | `scripts/run_d.sh` (richieste e qualità), `run_e.sh` (128K), `run_f.sh` (contesto più grande), `make_ref.py` (il riferimento di qualità per Strata) in [measurements/2026-12-20_strata](measurements/2026-12-20_strata/results.md) |
| il Mac | `run.sh` in [measurements/2026-12-13_v0.8-mac-m5/readme](measurements/2026-12-13_v0.8-mac-m5/readme/results.md) |
| i grafici delle versioni | `python -I tools/plot_versions.py docs` |

`bench/bench.sh` (Linux, macOS, Git Bash) e `bench\bench.ps1` (Windows PowerShell) eseguono le misure del motore
nello stesso modo su qualunque macchina e scrivono i risultati in `bench/results/<data>_<commit>/`:

```powershell
cargo build --release
.\bench\bench.ps1 speed -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # velocità del prompt e della generazione
.\bench\bench.ps1 ref -ModelRef models\Inkling-2-Mini-UD-Q8_K_XL.gguf               # una volta: il riferimento per la qualità
.\bench\bench.ps1 quality -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf              # token più probabile uguale e ΔNLL
.\bench\bench.ps1 noise -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # quanto si sposta la ppl tra esecuzioni
.\bench\bench.ps1 niah -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                 # ago nel pagliaio a 128K
.\bench\bench.ps1 all -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                  # tutto quello sopra tranne ref
```

```bash
cargo build --release
MODEL=models/Inkling-2-Mini-UD-IQ3_XXS.gguf bench/bench.sh all
MODEL_REF=models/Inkling-2-Mini-UD-Q8_K_XL.gguf bench/bench.sh ref
```

Che cosa rende i numeri confrontabili tra macchine ed esecuzioni:

- **Corpus fisso.** Il testo è l'albero dei sorgenti di llama.cpp al tag `v1.1.0` (commit `1715275226`), clonato in
  `bench/corpus/` senza conversione dei fine riga; gli script controllano il commit e che nessun file sia cambiato. I
  file sono indicati rispetto alla cartella del corpus con `/`, così il testo è lo stesso su Windows e su Linux.
- **Più esecuzioni.** Ogni velocità è misurata `-Repeat` / `REPEAT` volte (3 se non indicato altro); il riepilogo dà
  la mediana e l'intervallo (min-max). Una singola esecuzione può sbagliare del 10% (un programma in sottofondo, la
  frequenza della GPU): guardate l'intervallo prima di fidarvi di una differenza.
- **Una banda di rumore per la qualità.** `noise` ripete la stessa esecuzione di ppl (3 volte se non indicato altro,
  KV q4). Fino alla 0.8.1 la GPU non sommava i numeri in un ordine fisso, quindi il ΔNLL si sposta di circa ±0,0005
  tra esecuzioni identiche; due build il cui ΔNLL differisce meno della banda sono uguali. `INKWELL_NO_SPLITK=1` fissa
  l'ordine e rende la ppl ripetibile cifra per cifra. Dalla 0.8.2 le somme divise vengono sommate in un ordine fisso
  anche con le impostazioni normali: due prove di `gpu-check`, `pcheck` e di una conversazione greedy danno gli stessi
  byte ([dati](measurements/2026-12-21_splitk/results.md); `noise` e la ppl non sono state rifatte).
- **Il riferimento si ricostruisce, non si distribuisce.** `ref` esegue UD-Q8_K_XL con la KV f16 sui primi 32.768
  token del corpus e salva le sue previsioni in `bench/corpus/ref_q8xl_32k.bin` (256 KB). Serve quel file da 23 GB una
  volta.
- **L'ambiente viene registrato.** `env.json` contiene il commit di Inkwell (e se l'albero aveva modifiche), il
  modello, il corpus, il nome della GPU, il driver, le frequenze massime, la temperatura e ogni altro programma che usa
  la GPU (gli script avvisano quando ce n'è uno).
- **Un programma pesante alla volta.** Chiudete giochi e altri motori, e controllate la VRAM occupata da altri
  programmi prima di ogni esecuzione: sul PC delle misure un gioco lasciato aperto occupava 6,6 GB.

Impostazioni: `-Kvs` / `KVS` (predefinito `q8 mix q4`), `-Ctxs` / `CTXS` (predefinito `32768 131072`), `-NiahCtx` /
`NIAH_CTX`, `-Inkwell` / `INKWELL` (predefinito `target/release/inkwell`), `-Out` / `OUT`. I percorsi non indicati
vengono da `inkwell.json`.

I singoli comandi funzionano anche da soli:

```powershell
inkwell matrix <modello.gguf> mix 32768 <etichetta>     # una riga JSON: velocità di prompt e generazione, VRAM, RAM
inkwell ppl --model <ref.gguf> --n 32768 --kv f16 --save ref.bin
inkwell ppl --model <modello.gguf> --n 32768 --kv mix --ref ref.bin
inkwell niah --ctx 131072 --depths 0.1,0.5,0.9 --kv mix
```

Il corpus si imposta con `--corpus`, `INKWELL_CORPUS` oppure `corpus` in `inkwell.json`. I numeri misurati sul corpus
vecchio (la copia di llama.cpp di Unsloth, con i percorsi assoluti dei file nel testo) non sono confrontabili con
quelli degli script.
