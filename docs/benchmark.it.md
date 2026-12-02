# Benchmark di Inkwell

*[Read in English](benchmark.md) · [torna al README](../README.it.md)*

Ogni numero di questa pagina è stato misurato su una sola macchina: AMD Ryzen 5 3600, 48 GB DDR4, **NVIDIA RTX 5060
Ti 16 GB** (Blackwell, driver 621.24), Windows 11. Un'altra scheda, o la stessa scheda con altri programmi che occupano
VRAM, dà numeri diversi; l'[endpoint del profilo](../README.it.md#per-chi-scrive-harness) permette a un harness di
leggere quelli della sua macchina.

## Come leggere questa pagina

- **token/s** sono, a grandi linee, parole al secondo: un token è circa tre quarti di una parola inglese (un po' meno
  in italiano).
- **Prompt** (prefill) è quanto in fretta Inkwell legge ciò che gli mandate: la conversazione, un documento, un libro.
- **Generazione** (decode) è quanto in fretta scrive la risposta.
- **Contesto** è quanto testo c'è già nella memoria del modello quando si misura. Lettura e scrittura rallentano man
  mano che il contesto cresce, perché ogni token nuovo riguarda tutto quanto.
- **KV** è come quella memoria è salvata: `f16` (16 bit, il riferimento), `q8` (8 bit), `q4` (4 bit) o `mix` (gli
  ultimi 8.192 token a 8 bit, i più vecchi a 4 bit, il default).
- **VRAM** è la memoria video usata; **pesi in RAM** è la parte del modello che non ci stava e viene letta dalla
  memoria del PC via PCIe (più lenta). Comprende sempre la tabella degli embedding (0,2-0,5 GiB), che resta in RAM
  per scelta.
- **Stesso token top-1** è quanto spesso il modello, dato lo stesso testo, sceglierebbe lo stesso token successivo
  del riferimento a 8 bit (UD-Q8_K_XL, in pratica il modello originale). Più alto è meglio.
- **ΔNLL** è quanto il modello è più "sorpreso" del riferimento dal testo vero, in nat per token. Più basso è
  meglio; +0,001 vuol dire circa lo 0,1% di perplexity in più, +0,02 circa il 2%.

## Le modalità

| modalità | file | dimensione | per |
|---|---|---|---|
| precisa | `Inkling-2-Mini-official-NVFP4.gguf` (costruito dai pesi ufficiali) | 15,6 GB | le risposte migliori; conversazioni normali |
| precisa (riserva) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,6 GB | usata se manca il file sopra |
| veloce | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,7 GB | conversazioni molto lunghe su una scheda da 16 GB |
| ultra-veloce | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,5 GB | schede da 12 GB, o quando nient'altro ci sta |

## Metodo

- **Velocità**: `inkwell matrix <modello> <kv> <contesto>` riempie il contesto con un corpus di codice (i sorgenti
  di llama.cpp), misura la velocità del prompt su tutto il contesto, poi genera 128
  token in modo greedy e misura la velocità di generazione con quel contesto in memoria. Una prova per
  configurazione, salvo dove indicato.
- **Qualità**: `inkwell ppl --n 32768 --ref q8xl_32k.bin`: i primi 32.768 token dello stesso corpus vengono dati al
  modello (teacher forcing) e a ogni posizione la sua previsione è confrontata con quella che UD-Q8_K_XL aveva fatto
  con KV f16, salvata prima. Il corpus si ripete dopo circa 12K token, quindi una parte è facile da prevedere: i
  numeri assoluti sono bassi, contano le differenze tra configurazioni.
- **Confronto con llama.cpp**: `llama-bench` della versione di llama.cpp inclusa in Unsloth Studio (b12858, CUDA
  13), sugli stessi file GGUF, flash attention attiva, KV q8_0, 512 token di prompt e 128 generati, con il contesto
  vuoto e con 32K token già nella KV (`-d 32768`), 2 ripetizioni.

## Riepilogo (KV mista, 32K token di contesto)

| modalità | pesi | VRAM | prompt | generazione | stesso token top-1 | ΔNLL |
|---|---|---|---|---|---|---|
| precisa | NVFP4 ufficiale | 15,5 GiB | 256 token/s | 39,5 token/s | 97,7% | +0,0015 |
| veloce | IQ3_XXS | 13,9 GiB | 465 token/s | 55,3 token/s | 96,6% | +0,0048 |
| ultra-veloce | IQ2_XXS | 9,8 GiB | 470 token/s | 57,0 token/s | 93,4% | +0,0212 |

- La modalità **precisa** dà le risposte più accurate a circa 40 token/s, con 2 GB del modello letti dalla RAM.
- La modalità **veloce** è più rapida del 40% e sta tutta nella scheda, al prezzo di 3-4 volte l'errore in più.
- La modalità **ultra-veloce** è veloce quanto la veloce ma usa 4 GB di VRAM in meno, quindi gira sulle schede da
  12 GB; il suo errore in più è circa 4 volte quello della veloce. Usatela quando le altre non ci stanno.

## Inkwell e llama.cpp

![Inkwell e llama.cpp sugli stessi file](speed_vs_llamacpp.png)

Stessi file, stessa scheda, token/s. Tutti e due con KV q8 (la KV mista predefinita di Inkwell è un po' più veloce). Per i file che non stanno in 16 GB llama.cpp tiene sulla CPU gli esperti di alcuni layer (`-ncmoe N`, è mostrato il migliore dei valori provati) e Inkwell legge parte degli esperti dalla RAM via PCIe.

| pesi | prompt (512 token): llama.cpp | Inkwell | generazione, contesto vuoto: llama.cpp | Inkwell | generazione, 32K in memoria: llama.cpp | Inkwell |
|---|---|---|---|---|---|---|
| IQ2_XXS | 1740 | 531 | 76,3 | 71,1 | 66,9 | 56,3 |
| IQ3_XXS | 1927 | 506 | 67,2 | 66,9 | 59,7 | 54,5 |
| Q4_K_XL (`-ncmoe 8`) | 641 | 247 | 15,6 | 21,7 | 20,9 | 19,4 |
| NVFP4 ufficiale (`-ncmoe 6`) | 575 | 273 | 33,4 | 48,9 | 31,7 | 39,3 |

- **Modalità precisa: Inkwell è più veloce.** Sul file NVFP4 ufficiale Inkwell genera a 49 token/s con il contesto vuoto e a 39 con 32K token in memoria, llama.cpp a 33 e 32: Inkwell legge gli esperti NVFP4 in modo nativo e ne tiene in RAM solo circa 2 GB. Su Q4_K_XL i due sono vicini (22 contro 16 con il contesto vuoto, 19 contro 21 a 32K).
- **Modalità veloce e ultra-veloce: più o meno pari, llama.cpp un po' avanti.** Con il contesto vuoto i due generano alla stessa velocità su IQ3_XXS (67 token/s) e entro il 7% su IQ2_XXS; con 32K token in memoria llama.cpp è più veloce del 10-20%.
- **Lettura dei prompt: llama.cpp è da 2 a 4 volte più veloce** (1.900 contro 500 token/s su IQ3_XXS, 575 contro 273 su NVFP4). I suoi kernel per il prompt usano i tensor core direttamente sui pesi quantizzati; quelli di Inkwell li espandono ancora prima in float a 32 bit. È la cosa principale da migliorare; in pratica la cache su disco la nasconde per i prompt letti più di una volta (un libro, un codice, un system prompt lungo).

Una versione precedente di questa pagina diceva che Inkwell leggeva i prompt 6 volte più in fretta di llama.cpp: quel confronto (78 token/s per llama.cpp) non era misurato con `llama-bench` sulla GPU ed era sbagliato.

## Velocità e memoria, tutte le configurazioni

| pesi | modalità | KV | contesto | prompt (token/s) | generazione (token/s) | VRAM (GiB) | pesi in RAM (GiB) |
|---|---|---|---|---|---|---|---|
| NVFP4 ufficiale | precisa | f16 | 32K | 200 | 33,2 | 15,8 | 2,6 |
| NVFP4 ufficiale | precisa | q8 | 32K | 256 | 39,3 | 15,6 | 1,9 |
| NVFP4 ufficiale | precisa | mix | 32K | 256 | 39,5 | 15,5 | 1,9 |
| NVFP4 ufficiale | precisa | q4 | 32K | 257 | 39,8 | 15,4 | 1,9 |
| NVFP4 ufficiale | precisa | mix | 128K | 192 | 26,8 | 15,7 | 2,6 |
| Q4_K_XL | precisa (riserva) | f16 | 32K | 180 | 17,8 | 15,2 | 4,6 |
| Q4_K_XL | precisa (riserva) | q8 | 32K | 214 | 19,4 | 15,4 | 3,9 |
| Q4_K_XL | precisa (riserva) | mix | 32K | 216 | 19,6 | 15,5 | 3,9 |
| Q4_K_XL | precisa (riserva) | q4 | 32K | 242 | 20,4 | 15,5 | 3,5 |
| Q4_K_XL | precisa (riserva) | mix | 128K | 170 | 15,9 | 15,5 | 4,6 |
| Q4_K_XL | precisa (riserva) | q4 | 128K | 170 | 16,1 | 15,3 | 4,6 |
| IQ3_XXS | veloce | f16 | 32K | 466 | 49,7 | 14,6 | 0,2 |
| IQ3_XXS | veloce | q8 | 32K | 462 | 54,5 | 14,6 | 0,2 |
| IQ3_XXS | veloce | mix | 32K | 465 | 55,3 | 13,9 | 0,2 |
| IQ3_XXS | veloce | q4 | 32K | 471 | 56,2 | 13,4 | 0,2 |
| IQ3_XXS | veloce | q8 | 128K | 381 | 36,5 | 15,1 | 0,2 |
| IQ3_XXS | veloce | mix | 128K | 387 | 37,8 | 14,2 | 0,2 |
| IQ3_XXS | veloce | q4 | 128K | 388 | 38,5 | 14,1 | 0,2 |
| IQ3_XXS | veloce | mix | 256K | 314 | 26,7 | 15,3 | 0,2 |
| IQ3_XXS | veloce | q4 | 256K | 310 | 26,9 | 15,2 | 0,2 |
| IQ2_XXS | ultra-veloce | f16 | 32K | 478 | 54,0 | 10,4 | 0,2 |
| IQ2_XXS | ultra-veloce | q8 | 32K | 467 | 56,3 | 9,9 | 0,2 |
| IQ2_XXS | ultra-veloce | mix | 32K | 470 | 57,0 | 9,8 | 0,2 |
| IQ2_XXS | ultra-veloce | q4 | 32K | 473 | 57,5 | 9,7 | 0,2 |
| IQ2_XXS | ultra-veloce | mix | 128K | 385 | 37,9 | 10,7 | 0,2 |
| IQ2_XXS | ultra-veloce | q4 | 128K | 387 | 39,5 | 10,5 | 0,2 |
| IQ2_XXS | ultra-veloce | mix | 256K | 312 | 26,5 | 12,8 | 0,2 |
| IQ2_XXS | ultra-veloce | q4 | 256K | 311 | 27,4 | 12,9 | 0,2 |

Le righe NVFP4 ufficiale sono mediane di 3 prove a PC fermo (GPU occupata meno del 5% e VRAM del desktop stabile a
1,4-1,6 GB per 10 minuti prima di ogni serie). Intervalli: generazione 39,2-39,3, 39,5-39,5, 39,8-39,8 e 26,6-26,8
token/s, prompt 256, 256-257, 257 e 192 token/s; KV f16 32,0-33,4 e 199-201, misurata in una sessione separata
alternando UD-Q4_K_XL (17,5, intervallo 16,2-17,6).

### Velocità e lunghezza del contesto

![Velocità rispetto alla lunghezza del contesto](context_scaling.png)

La generazione rallenta col crescere del contesto perché ogni token nuovo legge la memoria delle 8 visite ad
attenzione globale: a 256K token sono quasi tanti dati (2,3 GB con la KV mista) quanti i pesi letti per token
(2,8 GB). Comprimere la KV rende i contesti lunghi un po' più veloci, non più lenti, perché c'è meno da leggere. I
pesi ultra-veloci (linea tratteggiata) seguono da vicino quelli veloci: oltre i 128K è la KV, non i pesi, a decidere
la velocità.

### Velocità e memoria per modalità

![Velocità e memoria di ogni modalità a 32K](modes_32k.png)

- **Precisa, Q4_K_XL**: il file non sta in 16 GB, quindi 3,5-4,6 GB di esperti restano in RAM e si leggono via PCIe
  a ogni token: si perdono circa due terzi della velocità di generazione (18-20 token/s).
- **Precisa, NVFP4 ufficiale**: gli stessi esperti, con anche gli ultimi quattro layer convertiti in NVFP4, lasciano
  in RAM solo circa 2 GB: il doppio della velocità (33-40 token/s).
- **Veloce e ultra-veloce**: tutto sta in VRAM, quindi la generazione va a 50-57 token/s. Il file ultra-veloce lascia
  liberi 4 GB di VRAM su una scheda da 16 GB.
- In modalità precisa la KV compressa è più veloce e precisa quanto f16: lascia più VRAM agli esperti.

## Qualità, tutte le configurazioni

| pesi | modalità | KV | stesso token top-1 | ΔNLL medio (nat/token) |
|---|---|---|---|---|
| NVFP4 ufficiale | precisa | f16 | 97,6% | +0,0011 |
| NVFP4 ufficiale | precisa | q8 | 97,6% | +0,0006 |
| NVFP4 ufficiale | precisa | mix | 97,7% | +0,0015 |
| NVFP4 ufficiale | precisa | q4 | 97,2% | +0,0022 |
| Q4_K_XL | precisa (riserva) | f16 | 98,7% | +0,0006 |
| Q4_K_XL | precisa (riserva) | q8 | 98,6% | +0,0001 |
| Q4_K_XL | precisa (riserva) | mix | 98,6% | +0,0009 |
| Q4_K_XL | precisa (riserva) | q4 | 98,1% | +0,0015 |
| IQ3_XXS | veloce | f16 | 96,6% | +0,0046 |
| IQ3_XXS | veloce | q8 | 96,6% | +0,0047 |
| IQ3_XXS | veloce | mix | 96,6% | +0,0048 |
| IQ3_XXS | veloce | q4 | 96,5% | +0,0063 |
| IQ2_XXS | ultra-veloce | f16 | 93,4% | +0,0208 |
| IQ2_XXS | ultra-veloce | q8 | 93,3% | +0,0208 |
| IQ2_XXS | ultra-veloce | mix | 93,4% | +0,0212 |
| IQ2_XXS | ultra-veloce | q4 | 93,2% | +0,0221 |

![Qualità di ogni configurazione](quality.png)

- **Q4_K_XL** è in pratica il modello a 8 bit: i suoi esperti sono i pesi NVFP4 originali, più i layer 20-23 in Q8_0.
- **NVFP4 ufficiale**, che tiene in NVFP4 anche i layer 20-23, costa circa 0,0006 nat per token in più: un quarto di
  quanto costa IQ3_XXS.
- **IQ3_XXS** costa circa 0,005 nat per token, e la KV a 4 bit aggiunge 0,0015.
- **IQ2_XXS** costa circa 0,021 nat per token: 4,5 volte IQ3_XXS. Una previsione su 15 è diversa da quella del
  modello a 8 bit (una su 30 per IQ3_XXS, una su 40 per NVFP4). Va bene per chiacchierare e per le bozze; per
  ragionamenti lunghi, codice e fatti meglio le altre modalità.
- La KV a 8 bit e quella mista sono nel rumore di misura rispetto a f16 con tutti i pesi; quella a 4 bit costa un po'
  di più.

## Richiamo su contesto lungo

Needle in a haystack: un numero nascosto al 10%, 50% e 90% di un testo lungo fatto di codice e documentazione (i
sorgenti di llama.cpp), poi chiesto alla fine. Con i pesi veloci e la KV mista: 3/3 a 32K, 64K e 128K token e 1/1 a
256K (837 s per leggere 262K token).

## Prompt lunghi e cache su disco

Leggere da zero un prompt di 27.600 token ha richiesto 68 s; ricaricarlo dalla cache su disco 0,27 s, e l'intera
richiesta 4,9 s invece di 68.

## Riprodurre le misure

```powershell
inkwell matrix <modello.gguf> mix 32768 <etichetta>     # una riga JSON: velocità di prompt e generazione, VRAM, RAM
inkwell ppl --model <riferimento.gguf> --n 32768 --kv f16 --save rif.bin
inkwell ppl --model <modello.gguf> --n 32768 --kv mix --ref rif.bin
inkwell niah --ctx 131072 --depths 0.1,0.5,0.9 --kv mix
```

Il corpus si indica con `--corpus`, `INKWELL_CORPUS` o `corpus` in `inkwell.json`.
