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

## Cosa vogliono dire questi numeri in una giornata di lavoro

Le tabelle di questa pagina misurano la velocità. In una sessione vera conta anche quanto spesso un testo già letto va
riletto, e che qualità si riesce a tenere quando la conversazione è lunga. Questo calcolo usa solo numeri misurati più
sotto il 2026-12-04, sul file IQ3_XXS e la stessa scheda, e confronta i due motori con la memoria allo stesso numero di
bit; le ipotesi sono scritte. Il grafico si rigenera con `python -I tools/plot_session.py docs/session.png`.

![Una giornata su un codice grande e la memoria a 256K token](session.png)

**Ipotesi.** Una giornata con Claude Code su un codice grande: la conversazione cresce fino a 131.072 token (128K), il
modello scrive in tutto 24.000 token (per esempio 30 risposte da circa 800 token, ragionamento compreso), e la
sessione viene ripresa 3 volte dopo un riavvio (dopo pranzo, dopo un riavvio del PC, la mattina dopo). Per semplicità
si usano per tutta la giornata le velocità misurate a 128K token: prima nella giornata la conversazione è più corta,
quindi i tempi veri sono un po' più bassi per tutti e due i motori. Una ripresa è il tempo dall'avvio del server alla
risposta, misurato con una conversazione da 128K token.

| | Inkwell, 8 bit | llama.cpp, 8 bit | Inkwell, 4 bit | llama.cpp, 4 bit |
|---|---|---|---|---|
| leggere 128K token una volta | 131.072 / 907 = 145 s | 131.072 / 1.051 = 125 s | 131.072 / 941 = 139 s | 131.072 / 1.028 = 128 s |
| scrivere 24.000 token | 24.000 / 45,2 = 531 s | 24.000 / 41,8 = 574 s | 24.000 / 52,1 = 461 s | 24.000 / 40,8 = 588 s |
| 3 riprese | 3 × 9,3 = 28 s | 3 × 139,9 = 420 s; 3 × (6,4 + 16,1) = 68 s con lo slot salvato a mano | 3 × 8,2 = 25 s | 3 × 139,6 = 419 s; 3 × (3,6 + 16,5) = 60 s con lo slot a mano |
| **totale** | **704 s (11,7 min)** | **1.119 s (18,6 min)**; 767 s (12,8 min) con lo slot a mano | **625 s (10,4 min)** | **1.135 s (18,9 min)**; 776 s (12,9 min) con lo slot a mano |

- llama.cpp legge la conversazione una volta 11-20 s più in fretta; Inkwell scrive le risposte della giornata 43-127 s
  più in fretta, perché a 128K token genera l'8-28% più veloce.
- Ogni ripresa costa a Inkwell 8-9 s e a llama.cpp 140 s. Salvando lo slot a mano prima di ogni spegnimento llama.cpp
  scende a 20-23 s per ripresa (salvataggio, avvio, ripristino, risposta), comunque dietro. Quel salvataggio è una
  chiamata HTTP specifica di llama-server: Claude Code e pi non la fanno, e un crash la salta.

**La qualità della memoria, in pratica.** Il ΔNLL misura quanto il modello diventa meno sicuro della parola giusta;
+0,0017 (memoria a 4 bit) è circa lo 0,17% di perplessità in più, invisibile in una singola risposta. Per avere una
scala, va confrontato con gli altri costi misurati qui: passare dai pesi a 4 bit a quelli a 3 bit costa +0,0046, la
memoria a 4 bit circa un terzo, quella a 8 bit (+0,0004) circa un decimo. (Questi costi sono stati misurati sul corpus
precedente; gli script di [Riprodurre le misure](#riprodurre-le-misure) li rimisurano su quello fisso.) A 256K token, a
pari bit: con la memoria a 4 bit Inkwell scrive a 42,7 token/s e llama.cpp a 30,7; con quella a 8 bit llama.cpp non
sta più nella scheda (3,8 token/s in scrittura, 60 in lettura: 73 minuti per rileggere 256K token, calcolati), mentre
Inkwell sposta 2 GB di esperti nella RAM e scrive a 26,4 token/s. Inkwell ha anche la memoria mista (+0,0005, circa
0,1 GB più dei 4 bit), che a 256K scrive a 38,8 token/s; llama.cpp non ha questo formato.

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
| precisa | NVFP4 ufficiale | 15,3 GiB | 522 token/s | 39,5 token/s | 97,5% | +0,0011 |
| veloce | IQ3_XXS | 13,3 GiB | 897 token/s | 55,6 token/s | 96,6% | +0,0047 |
| ultra-veloce | IQ2_XXS | 9,8 GiB | 844 token/s | 58,3 token/s | 93,3% | +0,0207 |

- La modalità **precisa** dà le risposte più accurate a circa 40 token/s, con 2 GB del modello letti dalla RAM.
- La modalità **veloce** è più rapida del 40% e sta tutta nella scheda, al prezzo di 3-4 volte l'errore in più.
- La modalità **ultra-veloce** è veloce quanto la veloce ma usa 3,5 GB di VRAM in meno, quindi gira sulle schede da
  12 GB; il suo errore in più è circa 4 volte quello della veloce. Usatela quando le altre non ci stanno.

## Inkwell e llama.cpp

![Inkwell e llama.cpp sugli stessi file](speed_vs_llamacpp.png)

Misurato con Inkwell 0.4 il 2026-12-02; la 0.5 e la 0.6 leggono i prompt più in fretta: i numeri a pari bit sono in [Inkwell 0.6 e llama.cpp](#inkwell-06-e-llamacpp-a-pari-bit) e in [Contesto lungo](#contesto-lungo-inkwell-e-llamacpp). Stessi file, stessa scheda, token/s. Tutti e due con KV q8 (la KV mista predefinita di Inkwell è un po' più veloce). Per i file che non stanno in 16 GB llama.cpp tiene sulla CPU gli esperti di alcuni layer (`-ncmoe N`, è mostrato il migliore dei valori provati) e Inkwell legge parte degli esperti dalla RAM via PCIe.

| pesi | prompt (512 token): llama.cpp | Inkwell | generazione, contesto vuoto: llama.cpp | Inkwell | generazione, 32K in memoria: llama.cpp | Inkwell |
|---|---|---|---|---|---|---|
| IQ2_XXS | 1740 | 1014 | 76,3 | 70,9 | 66,9 | 57,6 |
| IQ3_XXS | 1927 | 1068 | 67,2 | 67,1 | 59,7 | 55,0 |
| Q4_K_XL (`-ncmoe 8`) | 641 | 410 | 15,6 | 21,9 | 20,9 | 19,7 |
| NVFP4 ufficiale (`-ncmoe 6`) | 575 | 633 | 33,4 | 48,9 | 31,7 | 39,2 |

- **Modalità precisa: Inkwell è più veloce.** Sul file NVFP4 ufficiale Inkwell genera a 49 token/s con il contesto vuoto e a 39 con 32K token in memoria, llama.cpp a 33 e 32, e legge anche i prompt un po' più in fretta (633 contro 575): Inkwell legge gli esperti NVFP4 in modo nativo e ne tiene in RAM solo circa 2 GB. Su Q4_K_XL i due generano più o meno alla stessa velocità (22 contro 16 con il contesto vuoto, 20 contro 21 a 32K).
- **Modalità veloce e ultra-veloce: più o meno pari, llama.cpp un po' avanti.** Con il contesto vuoto i due generano alla stessa velocità su IQ3_XXS (67 token/s) e entro il 7% su IQ2_XXS; con 32K token in memoria llama.cpp è più veloce dell'8-16%.
- **Lettura dei prompt sui file piccoli: llama.cpp è circa 1,7 volte più veloce** (1.927 contro 1.068 token/s su IQ3_XXS). Dalla 0.4 anche Inkwell moltiplica numeri a 8 bit sui tensor core, e questo ha raddoppiato la velocità dei suoi prompt; i kernel di llama.cpp sono più rifiniti (caricamento asincrono dei pesi nel chip, tile tarate per ogni tipo). La cache su disco nasconde la differenza per i prompt letti più di una volta (un libro, un codice, un system prompt lungo).

Le versioni prima della 0.4 leggevano i prompt a circa metà della velocità mostrata qui. Una versione precedente di questa pagina diceva che Inkwell leggeva i prompt 6 volte più in fretta di llama.cpp: quel confronto (78 token/s per llama.cpp) non era misurato con `llama-bench` sulla GPU ed era sbagliato.

## Inkwell 0.6 e llama.cpp, a pari bit

Stesso file (UD-IQ3_XXS), stessa scheda, misurato il 2026-12-05 senza nient'altro sulla GPU (1,1-1,2 GB di VRAM usati
da Windows durante le prove), un motore alla volta.
- **Inkwell 0.6** (commit 20d3f0e): `bench/bench.ps1 speed`, mediana di 3 prove, prompt preso dal corpus dei sorgenti
  di llama.cpp v1.1.0, 128 token generati.
- **llama.cpp**: llama-server b12858 (CUDA, flash attention attiva, `-ngl 999`, `-np 1`). Mediana di 3 richieste,
  tempi dati dal server stesso. Il prompt è lo stesso albero di sorgenti come id di token, con la cache dei prompt
  spenta e 128 token generati.

Memoria allo stesso numero di bit: `q8` di Inkwell contro `q8_0`, `q4` contro `q4_0` (lo stesso formato: gruppi di 32
valori con una scala a 16 bit). Token/s.

| memoria | contesto | prompt: Inkwell 0.6 | prompt: llama.cpp | generazione: Inkwell 0.6 | generazione: llama.cpp |
|---|---|---|---|---|---|
| 8 bit | 32K | **1.861** (+34%) | 1.389 | **68,5** (+19%) | 57,6 |
| 8 bit | 128K | **1.321** (+24%) | 1.068 | **52,7** (+24%) | 42,6 |
| 4 bit | 32K | **1.869** (+31%) | 1.428 | **71,5** (+22%) | 58,4 |
| 4 bit | 128K | **1.461** (+36%) | 1.075 | **60,3** (+40%) | 43,0 |
| mista (solo Inkwell) | 32K | 1.864 | — | 70,8 | — |
| mista (solo Inkwell) | 128K | 1.458 | — | 59,0 | — |

Qualità di questa versione:
- ppl ΔNLL rispetto a UD-Q8_K_XL con memoria a 8 bit / mista / a 4 bit: +0,0058 / +0,0056 / +0,0056. La banda di
  rumore delle prove ripetute va da +0,0057 a +0,0067.
- Test dell'ago a 128K: 3 su 3.

Che cosa è cambiato nella 0.6, e che cosa è stato provato e scartato, è nella
[storia, capitolo 7](storia.md#7-la-06-ogni-parte-del-token-e-cosa-non-ha-funzionato). I contesti più lunghi qui sotto
(256K, 393K) e i tempi dopo un riavvio sono misurati con la 0.5.

## Contesto lungo: Inkwell e llama.cpp

![Inkwell e llama.cpp con un contesto lungo](longctx.png)

Stesso file (UD-IQ3_XXS), stessa scheda, misurato il 2026-12-04: Inkwell 0.5 e llama.cpp dalla build b12858 di Unsloth
(CUDA 13, flash attention attiva, `-ngl 999`). Ogni confronto usa la memoria allo stesso numero di bit per tutti e due
i motori: `q8` di Inkwell e `q8_0` di llama.cpp, `q4` e `q4_0`, sono lo stesso formato (gruppi di 32 valori con una
scala a 16 bit), quindi la stessa qualità. Tutti e due leggono lo stesso testo, i sorgenti di llama.cpp a un commit
fisso (il corpus di [Riprodurre le misure](#riprodurre-le-misure)). Nessun altro programma usava la GPU.

- **Velocità**, prompt / generazione in token/s. Inkwell: `inkwell matrix`, mediana di 2 giri. llama.cpp: i tempi che
  llama-server stampa per ogni richiesta durante i test dell'ago (mediana di 3 richieste).

  | contesto | Inkwell, 8 bit | llama.cpp, 8 bit | Inkwell, 4 bit | llama.cpp, 4 bit | Inkwell, mista (solo Inkwell) |
  |---|---|---|---|---|---|
  | 32K | 1.097 / 60,4 | 1.386 / 57,3 | 1.094 / 63,0 | 1.389 / 57,5 | 1.099 / 56,3 |
  | 64K | non misurato | 1.256 / 51,5 | non misurato | 1.259 / 51,2 | non misurato |
  | 128K | 907 / 45,2 | 1.051 / 41,8 | 941 / 52,1 | 1.028 / 40,8 | 867 / 50,6 |
  | 256K | 202 / 26,4 (2,1 GB di esperti nella RAM) | 60 / 3,8 (\*) | 789 / 42,7 | 693 / 30,7 (\*\*) | 785 / 38,8 |

  A pari bit llama.cpp legge i prompt nuovi il 26% più in fretta a 32K e il 9-16% a 128K; Inkwell scrive il 5-10% più
  in fretta a 32K, l'8-28% a 128K e il 39% a 256K, e a 256K legge anche più in fretta. La colonna mista è stata
  misurata una volta, con lo stesso codice, il 2026-12-04.

  **Perché llama-server e non llama-bench.** `llama-bench` misura i prompt in un programma a parte; a 128K token con
  la memoria a 8 bit ha dato 807 token/s, mentre llama-server ha letto la stessa lunghezza a 1.051 in tre richieste su
  tre. Gli altri punti coincidono entro qualche percento (llama-bench, prompt / generazione: 1.451 / 58,9 e
  1.430 / 57,1 a 32K, 1.084 / 41,7 a 128K con la memoria a 4 bit, 797 / 30,4 a 256K). llama-server è il programma che
  si usa davvero, quindi si confrontano i suoi numeri.

  (\*) La memoria a 8 bit a 256K non sta nella scheda con tutti i layer sulla GPU e finisce nella memoria di sistema:
  misurato con `llama-bench` il 2026-12-02 e non più, perché leggere 256K token a 60 token/s richiede più di un'ora per
  giro.

  (\*\*) **llama-server rallenta a 256K.** Sullo stesso server, le tre domande dell'ago a 256K token (ognuna un prompt
  nuovo da 261K token, `cache_prompt: false`) sono state lette a 693, poi 365, poi 201 token/s, e hanno richiesto 384,
  734 e 1.311 s; la generazione è rimasta intorno a 30,5 token/s. La causa non è stata indagata; la cache dei prompt
  del server nella memoria di sistema (`--cache-ram`, attiva di default) è un sospetto probabile. La tabella riporta la
  prima richiesta. Inkwell ha letto gli stessi tre prompt in 337-345 s ciascuno.
- **Qualità della memoria**: il costo di ogni formato, misurato da Inkwell su 48K token rispetto alla memoria a 16 bit
  sul corpus precedente: 8 bit +0,0004, mista +0,0005, 4 bit +0,0017 nat per token. Per i formati a 8 e 4 bit lo
  stesso numero vale per llama.cpp, perché il formato è lo stesso. La memoria mista (gli ultimi 8.192 token a 8 bit, i
  più vecchi a 4 bit) esiste solo in Inkwell: costa quasi quanto gli 8 bit e occupa circa 0,1 GB più dei 4 bit (VRAM a
  256K: 15,3 contro 15,2 GiB).
- **Ago nel pagliaio**: un numero nascosto al 10%, 50% e 90% di un testo fatto di codice e documentazione, chiesto
  alla fine, gli stessi testi per i due motori (`reasoning_effort: low`, 600 token per rispondere):

  | | 32K | 64K | 128K | 256K |
  |---|---|---|---|---|
  | Inkwell, 8 bit | 3/3 | 3/3 | 3/3 (162-187 s l'una) | - |
  | llama.cpp, 8 bit | 3/3 | 3/3 | 3/3 (129-132 s) | - |
  | Inkwell, 4 bit | 3/3 | 3/3 | 3/3 (141-144 s) | 3/3 (337-345 s) |
  | llama.cpp, 4 bit | 3/3 | 3/3 | 3/3 (134-138 s) | 3/3 (384, 734, 1.311 s) |

  21 su 21 per tutti e due. La memoria a 8 bit a 256K è stata lasciata fuori: llama.cpp non ci sta, e Inkwell
  leggerebbe con 2 GB di esperti nella RAM.
- **Ripresa dopo un riavvio**: un prompt da 128K token e una domanda, poi il server si ferma e riparte e arriva lo
  stesso prompt con una seconda domanda.

  | | Inkwell, 8 bit | llama.cpp, 8 bit | Inkwell, 4 bit | llama.cpp, 4 bit |
  |---|---|---|---|---|
  | prima richiesta | 151,5 s | 131,5 s | 144,6 s | 130,6 s |
  | stato salvato su disco | in automatico, 3,04 GB | a mano (`/slots/0?action=save`): 6,4 s, 2,66 GB | in automatico, 1,97 GB | a mano: 3,6 s, 1,42 GB |
  | avvio del server | 6,3 s | 11,0 s | 5,8 s | 11,0 s |
  | ripristino | in automatico, 0,8 s dentro la richiesta | a mano (`action=restore`): 2,1 s | in automatico | a mano: 1,7 s |
  | risposta | 3,0 s | 3,0 s | 2,5 s | 3,8 s |
  | **dall'avvio alla risposta** | **9,3 s** | **16,1 s** | **8,2 s** | **16,5 s** |
  | senza salvataggio e ripristino a mano | uguale | 139,9 s (rilegge tutto) | uguale | 139,6 s |
- **Contesto massimo con tutti i layer sulla GPU** (una richiesta breve dopo l'avvio):

  | | contesto | parte | esperti nella RAM | generazione, prompt breve |
  |---|---|---|---|---|
  | Inkwell, 4 bit | 327.680 | sì | 0,24 GB | 65,7 token/s |
  | Inkwell, 4 bit | 393.216 | sì | 0,97 GB | 53,2 token/s |
  | Inkwell, 8 bit | 327.680 | sì | 2,76 GB | 35,9 token/s |
  | Inkwell, 8 bit | 393.216 | sì | 3,83 GB | 30,2 token/s |
  | llama.cpp, 4 bit (2026-12-03) | 327.680 | sì | - | - |
  | llama.cpp, 4 bit (2026-12-03) | 393.216 | rifiutato | - | - |
  | llama.cpp, 8 bit | 262.144 e 327.680 | sì, con "failed to fit params to free device memory": gira dalla memoria di sistema | - | 5,9 token/s |

## Cosa abbiamo provato da llama.cpp

Per ridurre il distacco nella lettura dei prompt abbiamo provato una alla volta queste tecniche di llama.cpp, sulla
stessa macchina e con il file IQ3_XXS dove non indicato (velocità del prompt in token/s; un blocco da 512 token
misurato kernel per kernel con `inkwell pprof`).

| tecnica | in Inkwell | risultato |
|---|---|---|
| prodotti di matrici sui tensor core int8, pesi decompressi dentro il kernel (gli MMQ di llama.cpp) | **adottata nella 0.4** | prompt da 512 token 506 → 1.068; qualità invariata entro il rumore |
| colonne delle matrici piccole (router, controller del loop) divise su tutti gli SM | **adottata nella 0.4** | quei prodotti 78 → 25 ms per blocco da 512 token |
| MoE raggruppato per esperto, i pesi di ogni esperto letti una volta per gruppo di token (`mul_mat_id`) | già presente dalla 0.1 | lanciare solo le tile degli esperti attivi: nessun cambiamento |
| FlashAttention fusa sui tensor core | già presente dalla 0.1 | l'attenzione è circa il 3% del tempo del prompt; a llama.cpp dà +52% a 4K token (1.114 → 1.698) |
| CUDA graphs per il prompt | non serve | lanciare i ~1.800 kernel di un blocco costa pochi ms su ~470 |
| tile più larghe (64 o 128 righe di attivazioni invece di 32) | provata, non adottata | nessun guadagno; i prodotti densi fino al 30% più lenti |
| memoria condivisa a doppio buffer, passi da 64 colonne, 8 warp | adottata in parte | il doppio buffer da solo: nessun cambiamento; passi da 64 colonne e 8 warp: -18% di tempo |
| un prodotto k32 per scala per i tipi con una scala ogni 32 valori, prodotti lanciati insieme prima della scala | provata, non adottata | entro ±3% |
| blocchi di prompt da 1.024 token invece di 512 | **da adottare come opzione** | 897 → 991 a 32K su IQ3_XXS, 522 → 602 su NVFP4, stessa qualità, 0,4 GB di VRAM in più (circa 45K token di contesto in meno); llama.cpp guadagna il 14% allo stesso modo (`-ub 512` → `1024`: 1.698 → 1.940) |

Cosa ha fatto la 0.5 con un profiler dei kernel (Nsight Compute): i kernel di attenzione usavano dal 3 al 25% della
banda di memoria della scheda (letture byte per byte della memoria compressa, conflitti di banco nella memoria
condivisa, una griglia di generazione dimensionata sul contesto massimo invece che su quello attuale) e le
moltiplicazioni degli esperti aspettavano la memoria a ogni passo. Dopo la riscrittura (letture vettoriali, `ldmatrix`,
due blocchi per SM, chiavi divise in onde intere, letture lanciate due passi prima) un prompt da 128K token si legge
circa 1,5 volte più in fretta e la generazione a 128K è circa 1,35 volte più veloce. Cosa resta: fino a 128K token
llama.cpp legge ancora i prompt nuovi il 9-26% più in fretta su IQ3_XXS.

## Velocità e memoria, tutte le configurazioni

| pesi | modalità | KV | contesto | prompt (token/s) | generazione (token/s) | VRAM (GiB) | pesi in RAM (GiB) |
|---|---|---|---|---|---|---|---|
| NVFP4 ufficiale | precisa | f16 | 32K | 442 | 33,6 | 15,2 | 2,6 |
| NVFP4 ufficiale | precisa | q8 | 32K | 520 | 39,2 | 15,5 | 1,9 |
| NVFP4 ufficiale | precisa | mix | 32K | 522 | 39,5 | 15,3 | 1,9 |
| NVFP4 ufficiale | precisa | q4 | 32K | 525 | 39,8 | 15,2 | 1,9 |
| NVFP4 ufficiale | precisa | mix | 128K | 364 | 26,8 | 15,5 | 2,6 |
| Q4_K_XL | precisa (riserva) | f16 | 32K | 320 | 18,2 | 15,2 | 4,6 |
| Q4_K_XL | precisa (riserva) | q8 | 32K | 360 | 19,7 | 15,4 | 3,9 |
| Q4_K_XL | precisa (riserva) | mix | 32K | 360 | 19,7 | 15,2 | 3,9 |
| Q4_K_XL | precisa (riserva) | q4 | 32K | 389 | 20,4 | 15,5 | 3,5 |
| Q4_K_XL | precisa (riserva) | mix | 128K | 277 | 16,0 | 15,7 | 4,6 |
| Q4_K_XL | precisa (riserva) | q4 | 128K | 278 | 16,1 | 15,3 | 4,6 |
| IQ3_XXS | veloce | f16 | 32K | 927 | 52,9 | 13,9 | 0,2 |
| IQ3_XXS | veloce | q8 | 32K | 890 | 55,0 | 13,4 | 0,2 |
| IQ3_XXS | veloce | mix | 32K | 897 | 55,6 | 13,3 | 0,2 |
| IQ3_XXS | veloce | q4 | 32K | 906 | 56,1 | 13,2 | 0,2 |
| IQ3_XXS | veloce | q8 | 128K | 625 | 36,6 | 15,0 | 0,2 |
| IQ3_XXS | veloce | mix | 128K | 607 | 36,7 | 14,2 | 0,2 |
| IQ3_XXS | veloce | q4 | 128K | 639 | 38,6 | 14,0 | 0,2 |
| IQ3_XXS | veloce | mix | 256K | 460 | 26,7 | 15,3 | 0,2 |
| IQ3_XXS | veloce | q4 | 256K | 462 | 27,1 | 15,2 | 0,2 |
| IQ2_XXS | ultra-veloce | f16 | 32K | 873 | 55,3 | 10,4 | 0,2 |
| IQ2_XXS | ultra-veloce | q8 | 32K | 840 | 57,6 | 9,9 | 0,2 |
| IQ2_XXS | ultra-veloce | mix | 32K | 844 | 58,3 | 9,8 | 0,2 |
| IQ2_XXS | ultra-veloce | q4 | 32K | 854 | 58,9 | 9,7 | 0,2 |
| IQ2_XXS | ultra-veloce | mix | 128K | 612 | 39,1 | 10,7 | 0,2 |
| IQ2_XXS | ultra-veloce | q4 | 128K | 614 | 39,9 | 10,5 | 0,2 |
| IQ2_XXS | ultra-veloce | mix | 256K | 446 | 27,3 | 11,8 | 0,2 |
| IQ2_XXS | ultra-veloce | q4 | 256K | 448 | 27,8 | 11,7 | 0,2 |

Una prova per configurazione, a PC fermo.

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
| NVFP4 ufficiale | precisa | f16 | 97,6% | +0,0008 |
| NVFP4 ufficiale | precisa | q8 | 97,6% | +0,0018 |
| NVFP4 ufficiale | precisa | mix | 97,5% | +0,0011 |
| NVFP4 ufficiale | precisa | q4 | 97,2% | +0,0015 |
| Q4_K_XL | precisa (riserva) | f16 | 98,4% | +0,0009 |
| Q4_K_XL | precisa (riserva) | q8 | 98,4% | +0,0005 |
| Q4_K_XL | precisa (riserva) | mix | 98,4% | +0,0009 |
| Q4_K_XL | precisa (riserva) | q4 | 98,1% | +0,0013 |
| IQ3_XXS | veloce | f16 | 96,5% | +0,0046 |
| IQ3_XXS | veloce | q8 | 96,6% | +0,0044 |
| IQ3_XXS | veloce | mix | 96,6% | +0,0047 |
| IQ3_XXS | veloce | q4 | 96,5% | +0,0050 |
| IQ2_XXS | ultra-veloce | f16 | 93,3% | +0,0211 |
| IQ2_XXS | ultra-veloce | q8 | 93,4% | +0,0208 |
| IQ2_XXS | ultra-veloce | mix | 93,3% | +0,0207 |
| IQ2_XXS | ultra-veloce | q4 | 93,3% | +0,0224 |

![Qualità di ogni configurazione](quality.png)

- **Q4_K_XL** è in pratica il modello a 8 bit: i suoi esperti sono i pesi NVFP4 originali, più i layer 20-23 in Q8_0.
- **NVFP4 ufficiale**, che tiene in NVFP4 anche i layer 20-23, resta vicino: 97,2-97,6% di token top-1 uguali contro
  98,1-98,4% di Q4_K_XL, e una perdita in più di 0,0008-0,0018 nat per token, un terzo o meno di quanto costa IQ3_XXS.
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
