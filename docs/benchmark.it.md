# Benchmark di Inkwell

*[Read in English](benchmark.md) · [torna al README](../README.it.md)*

Ogni numero di questa pagina è stato misurato con **Inkwell v0.7.0** (il motore del branch `perf/stage-experts` a
f4d8d76) su una sola macchina: AMD Ryzen 5 3600, 48 GB DDR4, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, driver 621.47),
Windows 11, con 0,9-1,8 GB di VRAM occupati dal desktop e nessun altro motore in esecuzione. Ogni misura ha una
cartella con l'output grezzo, i comandi esatti e l'ambiente:
[measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/suite/results.md). I numeri di llama.cpp
vengono da due build pubbliche misurate il 10/12/2026 sullo stesso PC: la release ufficiale v1.1.1 e la build b13075 di
Unsloth ([dati](measurements/2026-12-09_v0.7-release/llamacpp/results.md)). Tutti i file, i testi e i comandi che
servono per ripeterli sono elencati in [Riprodurre le misure](#riprodurre-le-misure). Le tabelle delle versioni
precedenti sono nella storia ([appendice](storia.md#appendice-la-pagina-dei-benchmark-prima-della-06)) e, per la
v0.6, in [measurements/2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md).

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
  resta nella memoria del PC. In questa pagina comprende la tabella degli embedding dei token (0,23-0,24 GiB), che
  resta sempre lì.
- **Token più probabile uguale** è quanto spesso il modello, dato lo stesso testo, sceglierebbe lo stesso token
  successivo del riferimento. Più alto è meglio.
- **ΔNLL** è quanto il modello è più "sorpreso" del riferimento dal testo vero, in nat per token. Più basso è meglio;
  +0,001 vuol dire circa lo 0,1% di perplessità in più (e^0,001 ≈ 1,001).

## Metodo

- **Corpus**: i sorgenti di llama.cpp al tag `v1.1.0` (commit `1715275226`), clonati in `bench/corpus/`; vedi
  [Riprodurre le misure](#riprodurre-le-misure).
- **Velocità**: `bench/bench.ps1 speed` oppure `inkwell matrix <modello> <kv> <contesto>`: legge <contesto> token del
  corpus, poi genera 128 token scegliendo sempre il più probabile. 3 esecuzioni per configurazione, mediana e
  intervallo.
- **Qualità**: `inkwell ppl --n 32768 --ref ref_q8xl_32k.bin`: i primi 32.768 token del corpus vengono dati al
  modello (teacher forcing) e in ogni posizione la sua previsione viene confrontata con quella di UD-Q8_K_XL con la KV
  f16. Un'esecuzione per riga; la banda di rumore più sotto dice quanto può spostarsi una singola esecuzione.
- **Richieste simili all'uso reale**: cinque richieste pubbliche da 2-5K token e un inizio dei *Promessi sposi*
  (Project Gutenberg), mandate all'API di chat di ogni server con temperatura 0 e 512 token di risposta, due
  esecuzioni, tempi presi dalla risposta del server.
- **llama.cpp**: llama-server (`-ngl 999 -fa on -np 1`, tutto il resto al valore predefinito), gli stessi file, lo
  stesso corpus e gli stessi script client, senza cache del prompt, 128 token generati sul corpus, 3 richieste, tempi
  dati dal server. `llama-bench` non si usa per la velocità del prompt: a 128K token con la memoria a 8 bit dava 807
  token/s dove llama-server ne leggeva 1.051 (build Unsloth b12858, 4/12/2026).

## Le modalità

| modalità | file | dimensione | per |
|---|---|---|---|
| precisa | `Inkling-2-Mini-official-NVFP4.gguf` (costruito dai pesi ufficiali) | 15,6 GB | conversazioni normali, fino a 65.536 token se non indicato altro |
| precisa (ripiego) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,6 GB | usato quando manca il file qui sopra (non misurato con la v0.7) |
| veloce | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,7 GB | conversazioni lunghe su una scheda da 16 GB |
| ultra-veloce | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,5 GB | pensata per le schede da 12 GB (non provata su una di queste), o quando nient'altro ci sta |

Il file UD-IQ3_XXS è stato sostituito su Hugging Face il 23/11/2026 con uno che ha gli stessi pesi in una
disposizione nuova; queste misure usano quello attuale (revisione 8078d14). I due file, le loro impronte (SHA-256) e
le differenze sono in [models.md](measurements/2026-12-09_v0.7-release/models.md).

## Velocità

Token/s, mediana di 3 esecuzioni ([veloce 32K/128K](measurements/2026-12-09_v0.7-release/suite/results.md#0-fast-mode-ud-iq3_xxs-3-runs),
[veloce 256K](measurements/2026-12-09_v0.7-release/suite/results.md#3-fast-mode-with-256k-tokens-3-runs),
[precisa e ultra-veloce](measurements/2026-12-09_v0.7-release/suite/results.md#4-precise-mode-official-nvfp4-3-runs)).
VRAM e RAM sono i valori riportati dal motore in ogni esecuzione (`*/speed_runs.jsonl`).

| pesi | KV | contesto | prompt | generazione | VRAM | nella RAM |
|---|---|---|---|---|---|---|
| NVFP4 ufficiale | mix | 32K | 1.310 | 46,6 | 15,5 GiB | 1,97 GiB |
| NVFP4 ufficiale | q8 | 32K | 1.269 | 45,1 | 15,5 GiB | 2,09 GiB |
| NVFP4 ufficiale | mix | 128K | 915 | 35,9 | 15,5 GiB | 2,81 GiB |
| NVFP4 ufficiale | q8 | 128K | 725 | 28,3 | 15,5 GiB | 3,69 GiB |
| UD-IQ3_XXS | q8 | 32K | 1.888 | 68,1 | 14,7 GiB | 0,24 GiB |
| UD-IQ3_XXS | mix | 32K | 1.890 | 70,3 | 14,6 GiB | 0,24 GiB |
| UD-IQ3_XXS | q4 | 32K | 1.894 | 71,1 | 14,5 GiB | 0,24 GiB |
| UD-IQ3_XXS | q8 | 128K | 1.335 | 52,5 | 15,5 GiB | 0,24 GiB |
| UD-IQ3_XXS | mix | 128K | 1.474 | 58,7 | 15,4 GiB | 0,24 GiB |
| UD-IQ3_XXS | q4 | 128K | 1.477 | 59,9 | 15,3 GiB | 0,24 GiB |
| UD-IQ3_XXS | q8 | 256K | 777 | 31,0 | | 1,93 GiB di esperti |
| UD-IQ3_XXS | mix | 256K | 935 | 48,7 | | nessun esperto |
| UD-IQ3_XXS | q4 | 256K | 937 | 50,5 | | nessun esperto |
| UD-IQ3_XXS | q4 | 393.216 | 758 | 36,9 | | 1,04 GiB di esperti |
| UD-IQ2_XXS | mix | 32K | 1.580 | 72,5 | 11,1 GiB | 0,23 GiB |
| UD-IQ2_XXS | q8 | 32K | 1.575 | 69,9 | 11,2 GiB | 0,23 GiB |
| UD-IQ2_XXS | mix | 128K | 1.277 | 60,1 | 12,5 GiB | 0,23 GiB |
| UD-IQ2_XXS | q8 | 128K | 1.251 | 53,6 | 13,4 GiB | 0,23 GiB |

- **La modalità precisa non sta in 16 GB.** La v0.7 sceglie quali esperti restano nella RAM secondo quanto vengono
  usati, e li copia nella scheda in blocco mentre legge un prompt
  ([il README spiega come](../README.it.md#quali-esperti-vanno-nella-ram)). Rispetto alla v0.6 la lettura del prompt
  in modalità precisa è da 1,5 a 1,6 volte più veloce su questo corpus; la generazione su questo corpus guadagna
  l'1-2%. Su altri testi la generazione guadagna di più: vedi
  [Richieste simili all'uso reale](#richieste-simili-alluso-reale).
- Con la memoria a 8 bit a 256K neanche i pesi veloci stanno più nella scheda: 1,93 GiB di esperti vanno nella RAM, e
  la copia in blocco rende la lettura del prompt 1,9 volte più veloce che con la v0.6 (777 contro 409).
- Quando tutto sta nella scheda (veloce e ultra-veloce fino a 128K), la v0.7 è entro il 2% dalla v0.6.
- La prima esecuzione precisa mix 32K ha generato a 51,6 e le altre due a 46,4 e 46,6; la causa non è nota.
- Dalla v0.6 il blocco di lettura del prompt (512, 1.024 o 2.048 token) è il più grande che sta nella VRAM libera
  all'avvio (`INKWELL_PT` lo impone), per questo la colonna VRAM è vicina a 16 GiB.

## Richieste simili all'uso reale

File preciso, KV q8, contesto di 33.792 token, 512 token di risposta, temperatura 0, senza cache del prompt, due
esecuzioni ciascuna. Cinque richieste pubbliche scritte prima di avviare qualunque motore (revisione di uno script
Python, una funzione C da una specifica, una traduzione dall'italiano all'inglese, ragionamento su una tabella CSV,
più turni con strumenti; [misura K](measurements/2026-12-09_v0.7-release/K/results.md)), e un inizio del capitolo I dei
*Promessi sposi* ([public](measurements/2026-12-09_v0.7-release/public/results.md)). Prompt / generazione in token/s.

| | Inkwell 0.7 | llama.cpp Unsloth b13075, `-ncmoe 2` | llama.cpp ufficiale v1.1.1, `-ncmoe 2` |
|---|---|---|---|
| media delle cinque richieste pubbliche (1,9K-4,8K token) | 1.278 / 63,1 | 1.121 / 52,3 | 1.052 / 51,0 |
| inizio dei *Promessi sposi* (4.348 token) | 1.323 / 52,9 | 1.210 / 52,1 | 1.103 / 50,6 |

- Sulle cinque richieste Inkwell genera il 21% più in fretta della build di Unsloth; sull'inizio del romanzo il 2%.
  Il vantaggio in generazione dipende dal testo. L'1,84% delle scelte di esperti delle cinque richieste è andato a
  esperti nella RAM; per il romanzo questa quota non è stata registrata.
- **Tutte le risposte hanno raggiunto il limite di 512 token. È stata misurata solo la velocità, non la qualità delle
  risposte.**
- Con tutta la prima parte del romanzo (Introduzione e capitoli I-IX, 99.206 token, contesto 131.072) Inkwell ha letto
  il prompt a 771 token/s con la copia in blocco e a 420 senza (`INKWELL_NO_STAGE_EXPERTS=1`); la richiesta intera ha
  impiegato 144 s invece di 252 s. llama.cpp non è stato misurato su questa richiesta.

## Qualità

Rispetto a UD-Q8_K_XL con la KV f16, 32.768 token ([misura 1](measurements/2026-12-09_v0.7-release/suite/results.md#1-quality)):

| pesi | modalità | KV | token più probabile uguale | ΔNLL (nat/token) |
|---|---|---|---|---|
| NVFP4 ufficiale | precisa | f16 | 97,34% | +0,0015 |
| NVFP4 ufficiale | precisa | q8 | 97,38% | +0,0018 |
| NVFP4 ufficiale | precisa | mix | 97,21% | +0,0018 |
| NVFP4 ufficiale | precisa | q4 | 96,97% | +0,0027 |
| UD-IQ3_XXS | veloce | f16 | 95,94% | +0,0058 |
| UD-IQ3_XXS | veloce | q8 | 95,84% | +0,0063 |
| UD-IQ3_XXS | veloce | mix | 95,97% | +0,0060 |
| UD-IQ3_XXS | veloce | q4 | 95,81% | +0,0062 |
| UD-IQ2_XXS | ultra-veloce | f16 | 92,16% | +0,0259 |
| UD-IQ2_XXS | ultra-veloce | q8 | 92,20% | +0,0257 |
| UD-IQ2_XXS | ultra-veloce | mix | 92,24% | +0,0261 |
| UD-IQ2_XXS | ultra-veloce | q4 | 92,14% | +0,0271 |

- **Banda di rumore**: la stessa esecuzione ripetuta 3 volte (UD-IQ3_XXS, q4) ha dato ΔNLL +0,0056, +0,0067 e
  +0,0066. La GPU non somma i numeri in un ordine fisso, quindi le differenze sotto circa 0,001 sono rumore: per
  UD-IQ3_XXS i quattro formati della KV non si distinguono a 32K token. Tutte le differenze dalla v0.6 (al massimo
  0,0007) stanno dentro questa banda.
- **La v0.7 non cambia i numeri che il modello calcola**: sposta pesi tra la RAM e la scheda. Con
  `INKWELL_NO_SPLITK=1`, che fissa l'ordine delle somme, la ppl precisa della v0.7 è identica alla v0.6 cifra per
  cifra, con gli esperti scelti secondo l'uso ([misura H](measurements/2026-12-08_v0.7-hot-experts/results.md#c-quality-with-inkwell_no_splitk1-f16-1-run-each))
  e con la copia in blocco accesa o spenta ([misura I](measurements/2026-12-09_v0.7-stage-experts/results.md#2-correctness-ppl-with-inkwell_no_splitk1-rawppl)).
- **Il solo formato della KV**, a 49.152 token rispetto alla KV f16 con gli stessi pesi (UD-IQ3_XXS,
  [misura 2](measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)):
  q8 98,51% di token più probabile uguale e ΔNLL −0,0001, mix 98,35% e −0,0000 (entrambi entro il rumore attorno a
  zero); q4 97,88% e +0,0009 (da +0,0008 a +0,0014 in 3 esecuzioni).
- Il file preciso è il più vicino al riferimento (+0,0015 con la KV f16, circa un quarto di UD-IQ3_XXS); UD-IQ2_XXS
  costa 4,5 volte UD-IQ3_XXS (0,0259 / 0,0058): circa una previsione su 13 è diversa da quella del riferimento.

## Inkwell e llama.cpp, a pari bit

Stessa scheda, stesso file, il `q8` di Inkwell contro il `q8_0` di llama.cpp e il `q4` contro il `q4_0` (lo stesso
formato: gruppi di 32 valori con una scala a 16 bit). Due build di llama.cpp, perché leggono i prompt a velocità molto
diverse: la release ufficiale v1.1.1 (b12977, commit 1579b02) e la build b13075 di Unsloth (b13075-mix-55ce265), che
è la b13075 di llama.cpp con le aggiunte di Unsloth. La causa della differenza non è stata indagata. Prompt /
generazione in token/s, mediana di 3 ([dati](measurements/2026-12-09_v0.7-release/llamacpp/results.md)).

**File veloce (UD-IQ3_XXS).**

| memoria | contesto | Inkwell 0.7 | llama.cpp Unsloth | llama.cpp ufficiale | Inkwell rispetto a Unsloth (prompt / generazione) |
|---|---|---|---|---|---|
| 8 bit | 32K | 1.888 / 68,1 | 1.344 / 59,9 | 1.072 / 57,2 | 1,40× / 1,14× |
| 8 bit | 128K | 1.335 / 52,5 | 1.036 / 43,9 | 600 / 42,6 | 1,29× / 1,20× |
| 4 bit | 32K | 1.894 / 71,1 | 1.366 / 59,1 | 1.071 / 57,4 | 1,39× / 1,20× |
| 4 bit | 128K | 1.477 / 59,9 | 1.064 / 43,4 | 603 / 42,3 | 1,39× / 1,38× |
| 4 bit | 256K | 937 / 50,5 | 800 / 31,3 | 379 / 31,2 | 1,17× / 1,61× |
| 8 bit | 256K | 777 / 31,0 (1,93 GiB di esperti nella RAM) | non misurato | non misurato | |

**File preciso (NVFP4 ufficiale), memoria a 8 bit, 32K token di codice sorgente.** Nessuno dei due motori fa stare
questo file in 16 GB. llama.cpp tiene sulla CPU gli esperti di N layer (`-ncmoe N`; 2 è il valore più veloce che ci
sta); Inkwell tiene nella RAM gli esperti usati meno e li copia in blocco mentre legge un prompt.

| motore | impostazione | prompt | generazione |
|---|---|---|---|
| Inkwell 0.7 | `--kv q8` | **1.269** | 45,1 |
| llama.cpp Unsloth | `-ncmoe 2` | 1.225 | **47,8** |
| llama.cpp Unsloth | `-ncmoe 3` | 1.096 | 45,0 |
| llama.cpp ufficiale | `-ncmoe 2` | 986 | 46,9 |
| llama.cpp ufficiale | `-ncmoe 3` | 901 | 43,7 |
| llama.cpp ufficiale | `-ncmoe 0` | 21 | 9,7 (non ci sta, lavora dalla RAM) |

Su questo testo Inkwell legge il prompt il 4% più in fretta della build di Unsloth e il 29% più in fretta di quella
ufficiale, e **entrambe le build di llama.cpp generano più in fretta** (del 6% e del 4%). Sulle richieste più brevi
della sezione precedente Inkwell è avanti in tutte e due. `-ncmoe 1` non è stato provato. La build Unsloth più vecchia
usata per il confronto della v0.6 (b12858) qui faceva 1.336 / 49,2, più veloce di Inkwell 0.7 in tutte e due.

## Contesto lungo

- **Ripresa dopo un riavvio** ([misura 6](measurements/2026-12-09_v0.7-release/suite/results.md#6-resume-after-a-restart-130676-tokens-one-run);
  llama.cpp: solo build ufficiale): una conversazione di 130.676 token e una domanda, poi il server viene fermato e
  riavviato e la stessa conversazione arriva con una seconda domanda.

  | | Inkwell, 8 bit | llama.cpp, 8 bit | Inkwell, 4 bit | llama.cpp, 4 bit |
  |---|---|---|---|---|
  | prima richiesta | 123,7 s | 220,3 s | 97,9 s | 219,8 s |
  | stato salvato su disco | automatico, 3,04 GB | a mano (`/slots/0?action=save`): 6,7 s | automatico, 2,73 GB | a mano: 3,6 s |
  | **dall'avvio alla risposta** | **9,2 s** (ripristino 0,77 s dentro la richiesta) | **13,0 s**, con lo slot ripristinato a mano | **9,2 s** (ripristino 0,62 s) | **12,6 s**, con lo slot ripristinato a mano |
  | senza salvataggio e ripristino a mano | uguale | 229,1 s (rilegge tutto) | uguale | 229,3 s |

  Il riavvio impiega 1,3 s in più che con la v0.6 (7,9 s), soprattutto nell'avvio del server; la causa non è stata
  misurata. Con la memoria a 4 bit il file della cache è più grande del necessario: ogni checkpoint salva l'anello
  della finestra scorrevole dimensionato per 1.024 posizioni più un blocco di prompt, dove 1.024 basterebbero per
  riprendere.
- **Ago nel pagliaio** ([misura 7](measurements/2026-12-09_v0.7-release/suite/results.md#7-needle-in-a-haystack-ud-iq3_xxs-19-of-21-06-21-of-21)):
  un codice di 5 cifre nascosto al 10%, al 50% e al 90% del corpus, chiesto alla fine (`reasoning_effort: low`, 600
  token di risposta), gli stessi testi per i due motori. I tempi sono quelli dell'intera richiesta.

  | | 32K | 64K | 128K | 256K |
  |---|---|---|---|---|
  | Inkwell 0.7, 8 bit | **2/3** (26-31 s) | 3/3 (53-55 s) | 3/3 (116-120 s) | - |
  | llama.cpp ufficiale, 8 bit | 3/3 (34-39 s) | 3/3 (83-84 s) | 3/3 (224-229 s) | - |
  | Inkwell 0.7, 4 bit | **2/3** (27-31 s) | 3/3 (54 s) | 3/3 (113-114 s) | 3/3 (283-289 s) |
  | llama.cpp ufficiale, 4 bit | 3/3 (34-36 s) | 3/3 (80-83 s) | 3/3 (222-225 s) | 3/3 (698-708 s) |

  Inkwell 19 su 21, llama.cpp 21 su 21. Le prove a 32K sono state poi ripetute 5 volte ciascuna, salvando il motivo
  dell'arresto ([7b](measurements/2026-12-09_v0.7-release/suite/results.md#7b-the-32k-needle-tests-repeated-5-runs-each)):
  la v0.6 ha trovato 29 su 30, la v0.7 28 su 30. Tutti i 6 errori si sono fermati al limite di 600 token, con il
  codice giusto già nel ragionamento e la risposta visibile non ancora cominciata. Questi conteggi sono troppo vicini
  per mostrare una differenza tra le due versioni; non dimostrano che non ce ne sia.
- **Contesto più grande con tutti i layer nella GPU** ([misura 8](measurements/2026-12-09_v0.7-release/suite/results.md#8-largest-contexts-ud-iq3_xxs-one-short-request-one-run)),
  una richiesta breve dopo l'avvio:

  | | contesto | si avvia | esperti nella RAM | generazione, prompt corto |
  |---|---|---|---|---|
  | Inkwell 0.7, 4 bit | 327.680 | sì | 0,39 GiB | 73,1 token/s |
  | Inkwell 0.7, 4 bit | 393.216 | sì | 1,02 GiB | 58,0 token/s |
  | Inkwell 0.7, 8 bit | 327.680 | sì | 2,98 GiB | 36,6 token/s |
  | Inkwell 0.7, 8 bit | 393.216 | sì | 4,05 GiB | 31,7 token/s |
  | llama.cpp ufficiale, 4 bit | 327.680 | sì | - | 61,1 token/s |
  | llama.cpp ufficiale, 4 bit | 393.216 | sì | - | 60,2 token/s |
  | llama.cpp ufficiale, 8 bit | 262.144 | sì | - | 64,1 token/s |
  | llama.cpp ufficiale, 8 bit | 327.680 | sì | - | 10,1 token/s |

  Con il contesto di 393.216 token pieno e la memoria a 4 bit, Inkwell legge a 758 token/s e genera a 36,9
  ([misura 11](measurements/2026-12-09_v0.7-release/suite/results.md#11-fast-mode-with-393216-tokens-q4-3-runs)).
  llama.cpp non è stato misurato con questi contesti pieni.

## Controlli

[Misura 9](measurements/2026-12-05_v0.6/9-checks/results.md), con la v0.6.0 e non ripetuta con la v0.7: la scheda legge
la sua memoria a 423-429 GB/s (`INKWELL_KBENCH=1 inkwell profile`, la scheda tecnica dice 448 GB/s). Rispetto al
riferimento CPU su un prompt di 25 token: KL mediana 0,0012 per token generando un token alla volta (`gpu-check`),
0,014 alla fine di una lettura del prompt a blocchi (`pcheck`); il token greedy è diverso in 2 posizioni su 41,
entrambe quasi alla pari.

[Misura 10](measurements/2026-12-09_v0.7-release/suite/results.md#10-cost-of-an-open-console-929-token-prompt-256-generated-3-runs):
con un prompt di 929 token e 256 token generati, una console aperta costa l'1,5% della velocità di generazione in
modalità cumulativa e il 4,4% in modalità token per token senza pausa.

## Riprodurre le misure

Chiunque abbia lo stesso tipo di scheda può ripetere tutto quello che c'è in questa pagina: i file del modello sono
pubblici, i testi sono pubblici (i sorgenti di llama.cpp, cinque richieste scritte per questa release, un romanzo di
Project Gutenberg) e ogni comando è nel repository. Che cosa serve:

1. **Il motore.** `cargo build --release` al tag `v0.7.0`.
2. **I file del modello**, alle revisioni esatte e con il loro SHA-256:
   [models.md](measurements/2026-12-09_v0.7-release/models.md). Contiene i comandi `hf download` e il comando che
   costruisce il file preciso dai pesi ufficiali.
3. **llama.cpp**, se volete il confronto: le due build, con i link e lo SHA-256 degli archivi, sono nello stesso
   [models.md](measurements/2026-12-09_v0.7-release/models.md).
4. **I testi.** `bench/bench.ps1 corpus` (o `bench/bench.sh corpus`) scarica il corpus e ne controlla il commit. Le
   richieste di K sono in [K/requests](measurements/2026-12-09_v0.7-release/K/requests/) con il loro SHA-256;
   `public/scripts/prepare_promessi.py` scarica *I promessi sposi* e ne controlla lo SHA-256.

Quale comando dà quale numero:

| misura | che cosa | comando |
|---|---|---|
| 0, 4 | velocità delle tre modalità a 32K e 128K | `bench/bench.ps1 speed` ([comandi](measurements/2026-12-09_v0.7-release/suite/results.md#how-to-reproduce)) |
| 1 | qualità rispetto a UD-Q8_K_XL | `bench/bench.ps1 ref`, poi `quality` e `noise` |
| 2, 3, 6, 7, 8, 10 | costo della KV, 256K, ripresa, ago, contesti più grandi, console | gli script nelle stesse cartelle di [2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md), invariati |
| 7b | le prove dell'ago a 32K, 5 esecuzioni ciascuna | `suite/7b-niah32k/niah_repeat.py` |
| 11 | 393.216 token con la memoria a 4 bit | il comando della 3 con `q4 393216` |
| K | cinque richieste pubbliche, Inkwell e llama.cpp | `public/scripts/replay.py` ([comandi](measurements/2026-12-09_v0.7-release/K/results.md#how-to-reproduce)) |
| public | *I promessi sposi*, capitolo I e i primi nove capitoli | `public/scripts/public_requests.py` ([comandi](measurements/2026-12-09_v0.7-release/public/results.md#how-to-reproduce)) |
| llama.cpp | le stesse prove di velocità, ago, ripresa e contesti più grandi | `llamacpp/scripts/ll_speed.py` e gli script qui sopra ([comandi](measurements/2026-12-09_v0.7-release/llamacpp/results.md#how-to-reproduce)) |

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
  KV q4). La GPU non somma i numeri in un ordine fisso, quindi il ΔNLL si sposta di circa ±0,0005 tra esecuzioni
  identiche; due build il cui ΔNLL differisce meno della banda sono uguali. `INKWELL_NO_SPLITK=1` fissa l'ordine e
  rende la ppl ripetibile cifra per cifra.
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
