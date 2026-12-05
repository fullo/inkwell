# Benchmark di Inkwell

*[Read in English](benchmark.md) · [torna al README](../README.it.md)*

Ogni numero di questa pagina è stato misurato con **Inkwell v0.6.0** (tag f6434e1; lo stesso motore di main 20d3f0e)
su una sola macchina: AMD Ryzen 5 3600, 48 GB DDR4, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, driver 621.47), Windows
11, con 0,9-1,4 GB di VRAM occupati dal desktop e nessun altro motore in esecuzione. Ogni misura ha una cartella con
l'output grezzo, i comandi esatti e l'ambiente: [measurements/2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md). I numeri di llama.cpp
vengono da llama-server build b12858 e riportano la loro data. Le tabelle delle versioni precedenti sono nella storia
([appendice](storia.md#appendice-la-pagina-dei-benchmark-prima-della-06)).

## Come leggere questa pagina

- **token/s** sono, più o meno, parole al secondo: un token è circa tre quarti di una parola inglese.
- **Prompt** (prefill) è la velocità con cui Inkwell legge quello che gli mandate: la conversazione, un documento, un
  libro.
- **Generazione** (decode) è la velocità con cui scrive la risposta.
- **Contesto** è quanto testo c'è già nella memoria del modello al momento della misura. Lettura e scrittura
  rallentano man mano che il contesto cresce, perché ogni token nuovo guarda indietro a tutto quel testo.
- **KV** è il modo in cui quella memoria è conservata: `f16` (16 bit, il riferimento), `q8` (8 bit), `q4` (4 bit) o
  `mix` (gli ultimi 8.192 token a 8 bit, i più vecchi a 4 bit, il valore predefinito).
- **VRAM** è la memoria della scheda video usata; **esperti in RAM** è la parte del modello che non ci sta e viene
  letta dalla memoria del PC via PCIe. La tabella degli embedding (0,23-0,46 GiB) sta sempre in RAM e non è contata.
- **Stesso token top-1** è quanto spesso il modello, dato lo stesso testo, sceglierebbe lo stesso token successivo del
  riferimento. Più alto è meglio.
- **ΔNLL** è quanto il modello è più "sorpreso" del riferimento dal testo vero, in nat per token. Più basso è meglio;
  +0,001 vuol dire circa lo 0,1% di perplessità in più (e^0,001 ≈ 1,001).

## Metodo

- **Corpus**: i sorgenti di llama.cpp al tag `v1.1.0` (commit `1715275226`), clonati in `bench/corpus/`; vedi
  [Riprodurre le misure](#riprodurre-le-misure).
- **Velocità**: `bench/bench.ps1 speed` oppure `inkwell matrix <modello> <kv> <contesto>`: legge <contesto> token del
  corpus, poi genera 128 token in modo greedy. 3 prove per configurazione, mediana e intervallo.
- **Qualità**: `inkwell ppl --n 32768 --ref ref_q8xl_32k.bin`: i primi 32.768 token del corpus vengono dati al modello
  (teacher forcing) e a ogni posizione la sua previsione viene confrontata con quella di UD-Q8_K_XL con KV f16. Una
  prova per riga; la banda di rumore più sotto dice quanto può spostarsi una prova.
- **llama.cpp**: llama-server (`-fa on -ngl 999 -np 1`), lo stesso file e lo stesso corpus, `cache_prompt: false`,
  128 token generati, 3 richieste, tempi presi dal log del server. Per la velocità del prompt non si usa
  `llama-bench`: a 128K token con la memoria a 8 bit ha dato 807 token/s dove llama-server ne leggeva 1.051
  (4/12/2026).

## Le modalità

| modalità | file | dimensione | per |
|---|---|---|---|
| precisa | `Inkling-2-Mini-official-NVFP4.gguf` (costruito dai pesi ufficiali) | 15,6 GB | le conversazioni normali, fino a 65.536 token se non indicato altro |
| precisa (riserva) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,6 GB | usato quando manca il file sopra (non misurato con la 0.6) |
| veloce | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,7 GB | conversazioni lunghe su una scheda da 16 GB |
| ultra-veloce | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,5 GB | pensata per schede da 12 GB (non provata su una di queste), o quando nient'altro ci sta |

## Velocità

Token/s, mediana di 3 prove ([veloce 32K/128K](measurements/2026-12-05_v0.6/0-same-bit-iq3/README.md), [veloce 256K](measurements/2026-12-05_v0.6/3-speed256k/results.md),
[precisa e ultra-veloce](measurements/2026-12-05_v0.6/4-speed-modes/results.md)).

| pesi | KV | contesto | prompt | generazione | VRAM | esperti in RAM |
|---|---|---|---|---|---|---|
| NVFP4 ufficiale | mix | 32K | 813 | 45,7 | 15,1 GiB | 1,42 GiB |
| NVFP4 ufficiale | q8 | 32K | 811 | 44,8 | 15,2 GiB | 1,42 GiB |
| NVFP4 ufficiale | mix | 128K | 610 | 35,4 | 15,2 GiB | circa 2,1 GiB |
| NVFP4 ufficiale | q8 | 128K | 485 | 28,0 | 15,0 GiB | circa 3,2 GiB |
| UD-IQ3_XXS | q8 | 32K | 1.861 | 68,5 | 14,4 GiB | nessuno |
| UD-IQ3_XXS | mix | 32K | 1.864 | 70,8 | 14,3 GiB | nessuno |
| UD-IQ3_XXS | q4 | 32K | 1.869 | 71,5 | 14,2 GiB | nessuno |
| UD-IQ3_XXS | q8 | 128K | 1.321 | 52,7 | 15,2 GiB | nessuno |
| UD-IQ3_XXS | mix | 128K | 1.458 | 59,0 | 15,1 GiB | nessuno |
| UD-IQ3_XXS | q4 | 128K | 1.461 | 60,3 | 15,0 GiB | nessuno |
| UD-IQ3_XXS | q8 | 256K | 409 | 29,9 | 15,1-15,3 GiB | 1,82 GiB |
| UD-IQ3_XXS | mix | 256K | 921 | 48,8 | 15,0 GiB | nessuno |
| UD-IQ3_XXS | q4 | 256K | 923 | 50,5 | 14,9 GiB | nessuno |
| UD-IQ2_XXS | mix | 32K | 1.554 | 72,4 | 11,1 GiB | nessuno |
| UD-IQ2_XXS | q8 | 32K | 1.549 | 69,9 | 11,3 GiB | nessuno |
| UD-IQ2_XXS | mix | 128K | 1.259 | 60,0 | 12,0 GiB | nessuno |
| UD-IQ2_XXS | q8 | 128K | 1.243 | 54,0 | 13,3-13,7 GiB | nessuno |

- La modalità precisa non sta in 16 GB: una parte degli esperti viene letta dalla RAM via PCIe, e diventa di più man
  mano che il contesto cresce e la KV prende il loro posto. A 128K la memoria mista genera il 26% più in fretta di
  quella a 8 bit (35,4 contro 28,0) perché lascia nella scheda circa 1 GiB di esperti in più.
- Con la memoria a 8 bit a 256K non ci stanno più nemmeno i pesi veloci: 1,82 GiB di esperti vanno in RAM e la
  generazione scende a 29,9 token/s. Con la memoria a 4 bit o mista tutto resta nella scheda.
- Dalla 0.6 il blocco del prompt (512, 1.024 o 2.048 token) è il più grande che sta nella VRAM libera all'avvio
  (`INKWELL_PT` lo impone), per questo la colonna VRAM è vicina a 16 GiB.

## Qualità

Rispetto a UD-Q8_K_XL con KV f16, 32.768 token ([misura 1](measurements/2026-12-05_v0.6/1-quality/results.md)):

| pesi | modalità | KV | stesso token top-1 | ΔNLL (nat/token) |
|---|---|---|---|---|
| NVFP4 ufficiale | precisa | f16 | 97,28% | +0,0011 |
| NVFP4 ufficiale | precisa | q8 | 97,30% | +0,0019 |
| NVFP4 ufficiale | precisa | mix | 97,24% | +0,0019 |
| NVFP4 ufficiale | precisa | q4 | 97,04% | +0,0024 |
| UD-IQ3_XXS | veloce | f16 | 95,92% | +0,0057 |
| UD-IQ3_XXS | veloce | q8 | 95,93% | +0,0056 |
| UD-IQ3_XXS | veloce | mix | 95,92% | +0,0059 |
| UD-IQ3_XXS | veloce | q4 | 95,87% | +0,0060 |
| UD-IQ2_XXS | ultra-veloce | f16 | 92,26% | +0,0262 |
| UD-IQ2_XXS | ultra-veloce | q8 | 92,28% | +0,0262 |
| UD-IQ2_XXS | ultra-veloce | mix | 92,24% | +0,0267 |
| UD-IQ2_XXS | ultra-veloce | q4 | 92,18% | +0,0274 |

- **Banda di rumore**: la stessa prova ripetuta 3 volte (UD-IQ3_XXS, q4) ha dato ΔNLL da +0,0056 a +0,0066. La GPU
  non somma i numeri in un ordine fisso, quindi differenze sotto circa 0,001 sono rumore: per UD-IQ3_XXS i quattro
  formati della KV non si distinguono a 32K token.
- **Il solo formato della KV**, a 49.152 token rispetto alla KV f16 con gli stessi pesi (UD-IQ3_XXS,
  [misura 2](measurements/2026-12-05_v0.6/2-kvcost/results.md)): q8 98,51% di token top-1 uguale e ΔNLL −0,0003, mix 98,31% e −0,0002
  (entrambi dentro il rumore attorno a zero); q4 97,85% e +0,0007 (da +0,0001 a +0,0015 in 3 prove).
- Il file preciso è il più vicino al riferimento (+0,0011 con KV f16, un quinto di UD-IQ3_XXS); UD-IQ2_XXS costa 4,6
  volte UD-IQ3_XXS: circa una previsione su 13 è diversa dal riferimento.

## Inkwell e llama.cpp, a pari bit

Stessa scheda, stesso file, `q8` di Inkwell contro `q8_0` di llama.cpp e `q4` contro `q4_0` (lo stesso formato:
gruppi di 32 valori con una scala a 16 bit). Prompt / generazione in token/s.

**File veloce (UD-IQ3_XXS).** Inkwell: mediana di 3 prove. llama.cpp: mediana di 3 richieste il 5/12/2026 (32K,
128K) e prima richiesta il 4/12/2026 (256K) ([dati](measurements/2026-12-05_v0.6/0-same-bit-iq3/README.md),
[llama.cpp 4/12/2026](measurements/2026-12-04_llamacpp/README.md)).

| memoria | contesto | Inkwell 0.6 | llama.cpp | Inkwell più veloce del (prompt / generazione) |
|---|---|---|---|---|
| 8 bit | 32K | 1.861 / 68,5 | 1.389 / 57,6 | 34% / 19% |
| 8 bit | 128K | 1.321 / 52,7 | 1.068 / 42,6 | 24% / 24% |
| 8 bit | 256K | 409 / 29,9 (1,82 GiB di esperti in RAM) | 60 / 3,8 (\*) | |
| 4 bit | 32K | 1.869 / 71,5 | 1.428 / 58,4 | 31% / 22% |
| 4 bit | 128K | 1.461 / 60,3 | 1.075 / 43,0 | 36% / 40% |
| 4 bit | 256K | 923 / 50,5 | 693 / 30,1 (\*\*) | 33% / 68% |

(\*) Con la memoria a 8 bit a 256K llama.cpp non sta nella scheda con tutti i layer sulla GPU e lavora dalla RAM:
misurato con `llama-bench` il 2/12/2026, una sola prova; leggere 262.144 token a 60 token/s richiede più di un'ora,
quindi non è stato misurato di nuovo. (\*\*) Prima di tre richieste: llama-server ha letto il secondo e il terzo
prompt da 256K a 365 e 201 token/s (384, 734 e 1.311 s per richiesta), generazione 30,7. La causa non è stata
cercata.

**File preciso (NVFP4 ufficiale), memoria a 8 bit, 32K token.** Nessuno dei due motori fa stare questo file in 16 GB;
llama.cpp tiene sulla CPU gli esperti di N layer (`-ncmoe N`), Inkwell legge una parte degli esperti dalla RAM via
PCIe ([misura 5](measurements/2026-12-05_v0.6/5-llama-nvfp4/results.md), [5b](measurements/2026-12-05_v0.6/5b-llama-ncmoe/results.md)):

| motore | impostazione | prompt | generazione |
|---|---|---|---|
| Inkwell 0.6 | `--kv q8` | 811 | 44,8 |
| llama.cpp | `-ncmoe 2` (la sua più veloce) | 1.336 | 49,2 |
| llama.cpp | `-ncmoe 3` | 1.202 | 46,4 |
| llama.cpp | `-ncmoe 4` | 1.076 | 43,6 |
| llama.cpp | `-ncmoe 6` | 926 | 39,8 |
| llama.cpp | `-ncmoe 8` | 628 | 30,9 |
| llama.cpp | `-ncmoe 0` | 112 | 6,6 (non ci sta, lavora dalla RAM) |

Sul file preciso llama.cpp con l'impostazione migliore legge il 65% più in fretta e genera il 10% più in fretta di
Inkwell 0.6.

## Contesto lungo

- **Ripresa dopo un riavvio** ([misura 6](measurements/2026-12-05_v0.6/6-resume/results.md)): una conversazione di 130.676 token e una
  domanda, poi il server viene fermato e riavviato e arriva la stessa conversazione con una seconda domanda.

  | | Inkwell, 8 bit | llama.cpp, 8 bit | Inkwell, 4 bit | llama.cpp, 4 bit |
  |---|---|---|---|---|
  | prima richiesta | 125,0 s | 131,5 s | 98,4 s | 130,6 s |
  | stato salvato su disco | automatico, 3,04 GB | a mano (`/slots/0?action=save`): 6,4 s, 2,66 GB | automatico, 2,73 GB | a mano: 3,6 s, 1,42 GB |
  | avvio del server | 5,2 s | 11,0 s | 5,2 s | 11,0 s |
  | ripristino | automatico, 0,71 s dentro la richiesta | a mano (`action=restore`): 2,1 s | automatico, 0,55 s | a mano: 1,7 s |
  | risposta (Inkwell: ripristino compreso) | 2,7 s | 3,0 s | 2,7 s | 3,8 s |
  | **dall'avvio alla risposta** | **7,9 s** | **16,1 s** | **7,9 s** | **16,5 s** |
  | senza salvataggio e ripristino a mano | uguale | 139,9 s (rilegge tutto) | uguale | 139,6 s |

  llama.cpp misurato il 4/12/2026. Con la memoria a 4 bit il file della cache della 0.6 è più grande del necessario:
  ogni checkpoint salva l'anello della finestra scorrevole dimensionato per 1.024 posizioni più un blocco di prompt da
  2.048 token, mentre per riprendere ne basterebbero 1.024.
- **Ago nel pagliaio** ([misura 7](measurements/2026-12-05_v0.6/7-niah/results.md)): un codice di 5 cifre nascosto al 10%, 50% e 90% del
  corpus, chiesto alla fine (`reasoning_effort: low`, 600 token di risposta), gli stessi testi per i due motori.

  | | 32K | 64K | 128K | 256K |
  |---|---|---|---|---|
  | Inkwell 0.6, 8 bit | 3/3 (26-28 s) | 3/3 (53-54 s) | 3/3 (117-120 s) | - |
  | llama.cpp, 8 bit (4/12/2026) | 3/3 | 3/3 | 3/3 (129-132 s) | - |
  | Inkwell 0.6, 4 bit | 3/3 (27-28 s) | 3/3 (51-53 s) | 3/3 (116-117 s) | 3/3 (290-294 s) |
  | llama.cpp, 4 bit (4/12/2026) | 3/3 | 3/3 | 3/3 (134-138 s) | 3/3 (384, 734, 1.311 s) |

  21 su 21 per entrambi. I tempi sono l'intera richiesta.
- **Contesto massimo con tutti i layer sulla GPU** ([misura 8](measurements/2026-12-05_v0.6/8-maxctx/results.md)), una richiesta corta dopo
  l'avvio:

  | | contesto | si avvia | esperti in RAM | generazione, prompt corto |
  |---|---|---|---|---|
  | Inkwell 0.6, 4 bit | 327.680 | sì | 0,24 GiB | 73,9 token/s |
  | Inkwell 0.6, 4 bit | 393.216 | sì | 0,97 GiB | 58,6 token/s |
  | Inkwell 0.6, 8 bit | 327.680 | sì | 2,76 GiB | 38,5 token/s |
  | Inkwell 0.6, 8 bit | 393.216 | sì | 3,83 GiB | 32,0 token/s |
  | llama.cpp, 4 bit (3/12/2026) | 327.680 | sì | - | non misurato |
  | llama.cpp, 4 bit (3/12/2026) | 393.216 | rifiutato | - | - |
  | llama.cpp, 8 bit (4/12/2026) | 262.144 e 327.680 | sì, con "failed to fit params to free device memory": lavora dalla RAM | - | 5,9 token/s |

## Controlli

[Misura 9](measurements/2026-12-05_v0.6/9-checks/results.md): la scheda legge la sua memoria a 423-429 GB/s (`INKWELL_KBENCH=1 inkwell profile`;
la scheda tecnica dice 448 GB/s). Rispetto alla reference CPU su un prompt di 25 token: KL mediana 0,0012 per token
generando un token alla volta (`gpu-check`), 0,014 alla fine di una lettura del prompt a blocchi (`pcheck`); il token
greedy è diverso in 2 posizioni su 41, entrambe quasi alla pari.

[Misura 10](measurements/2026-12-05_v0.6/10-console/results.md): con un prompt di 929 token e 256 token generati, una console aperta costa lo
0,9% della velocità di generazione in modalità cumulativa e il 4,2% in modalità token per token senza pausa.

## Riprodurre le misure

`bench/bench.sh` (Linux, macOS, Git Bash) e `bench\bench.ps1` (PowerShell su Windows) fanno le stesse misure nello stesso
modo su qualsiasi macchina e scrivono i risultati in `bench/results/<data>_<commit>/`:

```powershell
cargo build --release
.\bench\bench.ps1 speed -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # velocità di prompt e generazione
.\bench\bench.ps1 ref -ModelRef models\Inkling-2-Mini-UD-Q8_K_XL.gguf               # una volta: il riferimento di qualità
.\bench\bench.ps1 quality -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf              # stesso token top-1 e ΔNLL
.\bench\bench.ps1 noise -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # quanto si muove la ppl tra due giri
.\bench\bench.ps1 niah -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                 # ago nel pagliaio a 128K
.\bench\bench.ps1 all -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                  # tutto tranne ref
```

```bash
cargo build --release
MODEL=models/Inkling-2-Mini-UD-IQ3_XXS.gguf bench/bench.sh all
MODEL_REF=models/Inkling-2-Mini-UD-Q8_K_XL.gguf bench/bench.sh ref
```

Cosa rende i numeri confrontabili tra macchine e tra un giro e l'altro:

- **Corpus fisso.** Il testo sono i sorgenti di llama.cpp al tag `v1.1.0` (commit `1715275226`), clonati in
  `bench/corpus/` senza conversione dei fine riga; gli script controllano il commit e che nessun file sia cambiato. I file
  sono indicati con il percorso relativo alla cartella del corpus e con `/`, così il testo è lo stesso su Windows e Linux.
- **Più giri.** Ogni velocità si misura `-Repeat` / `REPEAT` volte (di default 3); il riepilogo dà la mediana e
  l'intervallo (min-max). Un singolo giro può sbagliare del 10% (un programma in background, il clock della GPU):
  prima di fidarsi di una differenza, guardare l'intervallo.
- **Una banda di rumore per la qualità.** `noise` ripete la stessa misura di ppl (di default 3 volte, KV q4). La GPU
  non somma i numeri in un ordine fisso, quindi il ΔNLL si muove di circa ±0,0005 tra giri identici; due versioni con
  ΔNLL che differiscono meno della banda sono uguali.
- **Il riferimento si rigenera, non si distribuisce.** `ref` esegue UD-Q8_K_XL con KV f16 sui primi 32.768 token del
  corpus e salva le sue previsioni in `bench/corpus/ref_q8xl_32k.bin` (256 KB). Serve quel file da 23 GB una volta sola.
- **L'ambiente viene registrato.** `env.json` contiene il commit di Inkwell (e se c'erano modifiche), il modello, il
  corpus, il nome della GPU, il driver, i clock massimi, la temperatura e gli altri programmi che usano la GPU (gli
  script avvisano quando ce n'è uno).

Impostazioni: `-Kvs` / `KVS` (di default `q8 mix q4`), `-Ctxs` / `CTXS` (di default `32768 131072`), `-NiahCtx` /
`NIAH_CTX`, `-Inkwell` / `INKWELL` (di default `target/release/inkwell`), `-Out` / `OUT`. I percorsi non indicati si
prendono da `inkwell.json`.

I singoli comandi funzionano anche da soli:

```powershell
inkwell matrix <modello.gguf> mix 32768 <etichetta>     # una riga JSON: velocità di prompt e generazione, VRAM, RAM
inkwell ppl --model <riferimento.gguf> --n 32768 --kv f16 --save rif.bin
inkwell ppl --model <modello.gguf> --n 32768 --kv mix --ref rif.bin
inkwell niah --ctx 131072 --depths 0.1,0.5,0.9 --kv mix
```

Il corpus si indica con `--corpus`, `INKWELL_CORPUS` o `corpus` in `inkwell.json`. I numeri misurati con il corpus
precedente (la copia di llama.cpp di Unsloth, con i percorsi assoluti dei file nel testo) non sono confrontabili con
quelli degli script.
