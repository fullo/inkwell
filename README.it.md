# Inkwell

**Leggere un libro intero o un intero codice sorgente con un modello locale, su una scheda video da 16 GB,
conservando quanta più qualità del modello la scheda permette.**

*[Read in English](README.md)*

**Non sapete quali opzioni usare?** [Configurare Inkwell](https://fullo.github.io/inkwell/configure.it.html) fa cinque domande (sistema, scheda o Mac, programma, priorità, rete) e scrive il comando di avvio e le variabili, con la misura dietro ogni scelta.

**Non sapete come funziona un motore di inferenza?** [La storia delle strategie di Inkwell](docs/storia.md) spiega ogni idea partendo da zero, con schemi, paragoni con la vita di tutti i giorni, domande e un esercizio da provare sul vostro PC.

**Da dove vengono i numeri.** I numeri sul motore CUDA di Inkwell in questo README sono quelli di **Inkwell 0.8**
sulla macchina descritta [più sotto](#macchina). Quasi tutti sono stati misurati il 12/12/2026 con il codice della
0.7.4: i kernel CUDA della 0.8 sono gli stessi, e la 0.8, rimisurata il 13/12/2026, legge e genera entro l'1% da quei
numeri da 32K a 256K token; nelle cinque richieste pubbliche è stata veloce quanto l'eseguibile della 0.7.4 provato lo
stesso pomeriggio ([dati della 0.8](docs/measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)). Alcuni
numeri sono stati misurati con la 0.7.0 in casi in cui tutti gli esperti restano nella scheda, dove la 0.7.0 esegue lo
stesso codice CUDA della 0.8; ognuno lo dice. Una parte invece è cambiata: dalla 0.8 i file della cache su disco hanno
dei checksum, quindi i tempi di ripresa dopo un riavvio sono quelli della 0.7.4 e lo dicono; i numeri della 0.8 sono
in [la cache su disco](#contesto-lungo-compressione-della-kv-e-cache-su-disco). Ogni misura ha la sua cartella con
l'output grezzo, i comandi esatti e lo stato della GPU durante la prova:
[docs/measurements/2026-12-12_v0.7.4-release](docs/measurements/2026-12-12_v0.7.4-release/results.md) e
[docs/measurements/2026-12-13_v0.8-cuda](docs/measurements/2026-12-13_v0.8-cuda/results.md). Come è cambiata la
velocità da una versione all'altra: [benchmark.it.md](docs/benchmark.it.md#versione-per-versione). I numeri di llama.cpp vengono dalle due build pubbliche più
recenti al 12/12/2026, misurate lo stesso giorno sullo stesso PC: la build ufficiale b13171 e la build b13146 di
Unsloth ([dati](docs/measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits)). Il confronto
con [Strata](#misurato-contro-strata) è stato misurato il 2026-12-20 con il binario della release 0.8.0
([dati](docs/measurements/2026-12-20_strata/results.md)). Ogni prova usa file
e testi pubblici, quindi chiunque può ripeterla: [come](docs/benchmark.it.md#riprodurre-le-misure). La **0.8.1** aggiunge i
[posti elastici per gli esperti](#quali-esperti-vanno-nella-ram), che cambiano solo le prove con esperti nella RAM:
ogni numero di Inkwell di questo README con esperti in RAM è stato rimisurato con la 0.8.1 il 20-21/12/2026
([dati](docs/measurements/2026-12-21_v0.8.1-readme/results.md); i posti stessi: [dati](docs/measurements/2026-12-20_elastic-experts/results.md)).
Con tutti gli esperti nella scheda la 0.8.1 esegue il codice della 0.8, quindi quei numeri restano. La **0.8.2** rende
più piccoli i checkpoint della cache su disco ([numeri più sotto](#contesto-lungo-compressione-della-kv-e-cache-su-disco)) e fa sì che la
lettura del prompt dia gli stessi bit a ogni prova; le velocità della 0.8.1 sono state rimisurate con il codice della
0.8.2 e restano entro lo 0,5% nella lettura del prompt (32K token, memoria a 8 bit: precisa 1.315 → 1.311 token/s,
veloce 1.887 → 1.886; [dati](docs/measurements/2026-12-21_splitk/results.md), [controllo](docs/measurements/2026-12-21_release-0.8.2/results.md)), quindi i numeri della 0.8.1 restano. La **0.9.0** non
cambia il motore (pesi, kernel, impostazioni predefinite) e non ha misure di velocità proprie: ogni numero qui è quello delle versioni indicate sopra. La **0.10.0** aggiunge i motori di [Qwen4 e Mistral 5 Nano](#altri-modelli-qwen4-e-mistral-5-nano) e lascia
invariato quello di Inkling: `gpu-check`, `pcheck` e `logprobs` di Inkling danno byte per byte l'uscita del
binario della release 0.9.0 ([dati](docs/measurements/2027-01-02_inkling-010/README.md)), quindi i numeri di Inkling restano. I numeri delle
versioni precedenti di Inkwell stanno solo nel [changelog](CHANGELOG.md) e nella [storia](docs/storia.md).

**Su Mac.** Dalla 0.7.1 Inkwell ha un motore per i Mac con chip Apple (Metal). I numeri del Mac sono stati misurati
con **Inkwell 0.8** (main 6546f23) su un M5 Pro con 24 GB: [docs/measurements/2026-12-13_v0.8-mac-m5/readme](docs/measurements/2026-12-13_v0.8-mac-m5/readme/results.md).
Il confronto con llama.cpp sullo stesso Mac, a parità di bit della KV (llama.cpp misurato il 12 dicembre):
[docs/measurements/2026-12-12_llamacpp-mac-m5](docs/measurements/2026-12-12_llamacpp-mac-m5/results.md).

## Perché esiste Inkwell

I modelli locali sono ormai abbastanza bravi per lavorare su materiale vero: un libro di 300 pagine per un corso, i
sorgenti di un'applicazione, una specifica lunga. La parte difficile non è il modello, è la memoria. Per rispondere
su un libro il modello deve averlo tutto nel suo contesto nello stesso momento, e su una scheda video per uso
domestico non c'è abbastanza spazio sia per il modello sia per tanto testo. La strada solita è rimpicciolire
qualcosa: un modello più compresso, una finestra più corta, oppure il documento a pezzi, uno alla volta. Un modello
più compresso è d'accordo meno spesso con l'originale (la [tabella della qualità](#benchmark) misura quanto), e con
una finestra più corta o con i pezzi il modello non vede mai il testo intero nello stesso momento.

Inkwell è un motore di inferenza costruito per questo solo lavoro, per un solo modello
([Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) su una sola classe di schede (NVIDIA RTX
50, 16 GB). La sua regola è spendere la memoria dove costa meno qualità:

- **tenere gli esperti nel formato in cui il modello è stato pubblicato** (NVFP4) finché la conversazione sta nella
  modalità precisa (65.536 token se non indicato altro). Il checkpoint ufficiale ha gli esperti dei layer 20-23 in
  MXFP8; il file preciso di Inkwell li converte in NVFP4 così che una parte maggiore del modello stia nella scheda
  ([come](#il-gguf-preciso-dai-pesi-ufficiali));
- **quando i pesi precisi non stanno tutti nella scheda, tenere nella scheda gli esperti che lavorano di più**: quelli
  usati meno aspettano nella RAM del PC e, mentre si legge un prompt, vengono copiati nella scheda una volta per
  layer ([come](#quali-esperti-vanno-nella-ram));
- **comprimere la memoria della conversazione (la cache KV) prima dei pesi**: a 49.152 token la memoria a 8 bit e
  quella mista non costano niente di misurabile rispetto alla memoria a 16 bit, e quella a 4 bit costa +0,0009 nat
  per token ([misurato con la v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)).
  Solo 8 dei 48 passaggi nei layer, quelli che guardano tutto il testo, la conservano;
- **non leggere due volte lo stesso testo**: lo stato dopo un prompt lungo viene salvato su disco; dopo un riavvio,
  una conversazione di 128K token ha ricevuto la risposta dalla cache su disco 2,9 s dopo che il server era
  pronto, con la 0.7.4 ([ripresa](docs/measurements/2026-12-12_v0.7.4-release/results.md#resume-after-a-restart));
- **cambiare pesi da solo** solo quando una conversazione non sta più nella modalità precisa, e spiegare agli harness
  come tenere i prompt riutilizzabili.

### Misurato contro llama.cpp

Stessa scheda, stesso file GGUF, con la memoria allo stesso numero di bit per i due motori: il `q8` di Inkwell contro
il `q8_0` di llama.cpp, il `q4` contro il `q4_0`, che sono lo stesso formato (gruppi di 32 valori con una scala a 16
bit), quindi la stessa qualità. Due build di llama.cpp, perché nella lettura dei prompt sono molto diverse: la release
ufficiale b13171 e la build b13146 di Unsloth, che legge i prompt da 1,2 a 2,1 volte più in fretta di quella
ufficiale ([dati](docs/measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits)).

- **Modalità veloce (UD-IQ3_XXS): Inkwell è più veloce di entrambe le build in ogni prova.** Rispetto alla build di
  Unsloth, la più veloce delle due, legge i prompt da 1,19 a 1,39 volte più in fretta e genera da 1,09 a 1,57 volte
  più in fretta, da 32K a 256K token.
- **Modalità precisa (NVFP4 ufficiale): Inkwell genera più in fretta; nella lettura la build di Unsloth è avanti fino al 6%.**
  Nessuno dei due motori fa stare questo file in una scheda da 16 GB; entrambi tengono alcuni esperti nella RAM del PC
  (llama.cpp con `-ncmoe 1`, qui la sua impostazione più veloce; Inkwell li sposta fra la RAM e la scheda secondo
  quello che serve al testo). Su 32K token di codice sorgente Inkwell genera il 12% più in fretta della build di
  Unsloth e il 18% più in fretta di quella ufficiale; legge il 6% più lentamente della build di Unsloth e il 15% più
  in fretta di quella ufficiale. Su cinque richieste pubbliche
  brevi (2-5K token: revisione di codice, una funzione C, una traduzione, una tabella, strumenti) genera il 14% più in
  fretta e legge l'1% più in fretta della build di Unsloth; su un inizio dei *Promessi sposi* genera il 12% più in
  fretta e legge il 4% più lentamente (Inkwell 0.8.1, [dati](docs/measurements/2026-12-21_v0.8.1-readme/results.md#against-llamacpp); llama.cpp misurato il
  12/12/2026, [dati](docs/measurements/2026-12-12_v0.7.4-release/results.md#precise-file-32k-tokens-of-source-code)).
- **Ripresa dopo un riavvio: Inkwell non chiede niente al client.** Con la 0.7.4 una conversazione di 128K token ha
  ricevuto la risposta 10,1 s dopo l'avvio del server, con la memoria a 8 o a 4 bit; la 0.8 controlla anche il file
  mentre lo legge ([la cache su disco](#contesto-lungo-compressione-della-kv-e-cache-su-disco)). llama.cpp (build ufficiale) l'ha riletta in
  222 s, oppure ha impiegato 13,4 / 12,9 s quando lo slot era stato salvato e ripristinato a mano
  ([dati](docs/measurements/2026-12-12_v0.7.4-release/results.md#resume-after-a-restart)).
- **Contesto lungo:** entrambi i motori si avviano con 393.216 token e la memoria a 4 bit; con un prompt corto
  Inkwell genera a 79,0 token/s e llama.cpp (ufficiale) a 68,8. Con la memoria a 8 bit e 327.680 token Inkwell
  genera a 78,8 e llama.cpp a 7,6 ([Inkwell 0.8.1](docs/measurements/2026-12-21_v0.8.1-readme/results.md#large-contexts), [llama.cpp](docs/measurements/2026-12-12_v0.7.4-release/results.md#long-contexts)).
- **Trovare un dato in un testo lungo:** ago nel pagliaio, 21 prove da 32K a 256K token: Inkwell 20 su 21,
  llama.cpp (ufficiale) 19 su 21. Ogni errore si è fermato al limite di 600 token di risposta mentre il modello stava
  ancora ragionando; ripetendo 5 volte ogni caso, le prove a 32K hanno trovato il dato 28 volte su 30 con Inkwell
  ([dettagli](#verifiche)).

Chi lavora su un codice sorgente grande aspetta anche che il modello rilegga il progetto. Seguono tre casi, con i
numeri delle misure qui sopra; dove un numero è calcolato da quelle misure, la formula è scritta. Per misurare la
vostra macchina nello stesso modo, lanciate `bench/bench.ps1` (Windows) o `bench/bench.sh`
([come](docs/benchmark.it.md#riprodurre-le-misure)).

**1. Riprendere una sessione di Claude Code su un codice sorgente grande.** Claude Code legge file ed esegue
comandi, e la conversazione arriva a 128K token. Poi il server viene riavviato, o il PC spento, o la mattina dopo
riprendete con `claude --resume`. Claude Code rimanda tutta la conversazione. Misurato con una conversazione di
130.676 token, avvio del server compreso:

- Inkwell la trova nella sua cache su disco e risponde in **10,1 s** con la memoria a 8 o a 4 bit (misurato con la
  0.7.4; la 0.8 controlla anche il file, vedete [la cache su disco](#contesto-lungo-compressione-della-kv-e-cache-su-disco));
- llama.cpp (build ufficiale) la rilegge da capo: **222 s** (8 bit). Ha impiegato 13,4 s quando lo slot era stato
  salvato a mano prima dello spegnimento (`/slots/0?action=save`, 6,8 s) e ripristinato dopo l'avvio. Salvataggio e
  ripristino sono chiamate HTTP di llama-server ([la sua documentazione](https://github.com/ggml-org/llama.cpp/tree/master/tools/server));
  un client scritto per le API di OpenAI o di Anthropic non le fa.

In una giornata, con queste ipotesi: la conversazione è lunga 131.072 token per tutta la giornata (si usano per tutto
il tempo le velocità misurate a 128K, quindi i tempi veri sono un po' più bassi per entrambi), il modello scrive
24.000 token in tutto e la sessione viene ripresa 3 volte. Tempo = 131.072 / velocità del prompt + 24.000 / velocità
di generazione + 3 × tempo di ripresa. Il tempo di ripresa di Inkwell è quello della 0.7.4. llama.cpp è la build ufficiale, l'unica di cui è stata misurata la ripresa.

| attesa in una giornata | Inkwell, 8 bit | llama.cpp, 8 bit | Inkwell, 4 bit | llama.cpp, 4 bit |
|---|---|---|---|---|
| leggere il codice una volta | 131.072 / 1.336 = 98 s | 131.072 / 622 = 211 s | 131.072 / 1.476 = 89 s | 131.072 / 622 = 211 s |
| scrivere le risposte | 24.000 / 52,5 = 457 s | 24.000 / 43,4 = 553 s | 24.000 / 60,0 = 400 s | 24.000 / 43,2 = 556 s |
| 3 riprese | 3 × 10,1 = 30 s | 3 × 221,8 = 665 s (3 × 20,2 = 61 s con lo slot a mano) | 3 × 10,1 = 30 s | 3 × 220,6 = 662 s (3 × 16,8 = 50 s con lo slot a mano) |
| **totale** | **585 s (9,8 min)** | **1.429 s (23,8 min)**; 825 s (13,8 min) con lo slot a mano | **519 s (8,7 min)** | **1.429 s (23,8 min)**; 817 s (13,6 min) con lo slot a mano |

La ripresa di llama.cpp con lo slot a mano è il salvataggio prima dello spegnimento più il tempo misurato
dall'avvio alla risposta (6,8 + 13,4 s a 8 bit, 3,9 + 12,9 s a 4 bit). Con la build di Unsloth le prime due righe
sarebbero più corte: 131.072 / 1.060 = 124 s e 24.000 / 45,6 = 526 s a 8 bit.

**2. Lo stesso codice sorgente con 256K token in memoria.** Il formato della memoria cambia sia la qualità sia la
velocità:

- qualità, a 49.152 token rispetto alla memoria a 16 bit con gli stessi pesi
  ([misurato con la v0.7.0, lo stesso codice nella 0.8](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)):
  memoria a 8 bit e mista, nessuna differenza misurabile; memoria a 4 bit, +0,0009 nat per token (tra +0,0008 e
  +0,0014 in tre esecuzioni), e circa il 2,1% dei token previsti è diverso dall'esecuzione a 16 bit (1,5-1,7% con la
  memoria a 8 bit e mista);
- velocità a 262.144 token ([dati](docs/measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits)), prompt / generazione in token/s: Inkwell 8 bit
  891 / 37,8 (1,93 GiB di esperti nella RAM, 0.8.1), mista 929 / 48,8, 4 bit 931 / 50,5 (tutto nella scheda). llama.cpp
  4 bit: build di Unsloth 785 / 32,2, quella ufficiale 382 / 31,0. Con la memoria a 8 bit llama.cpp non ci sta con
  tutti i layer nella GPU: il driver di Windows sposta il resto nella memoria di sistema condivisa senza dare errore, e
  la build ufficiale legge allora a circa 50 token/s. Con alcuni esperti sulla CPU legge 715 / 29,4 (build di Unsloth,
  `-ncmoe 2`) e 291 / 19,6 (ufficiale, `-ncmoe 8`).

La **memoria mista** (gli ultimi 8.192 token a 8 bit, quelli più vecchi a 4 bit) esiste solo in Inkwell.

**3. Un progetto oltre i 300K token** ([dati](docs/measurements/2026-12-12_v0.7.4-release/results.md#long-contexts)).
Con tutti i layer nella GPU, Inkwell si avvia con 327.680 e 393.216 token: con la memoria a 4 bit 0,39 e 1,02 GiB di
esperti vanno nella RAM e un prompt corto genera a 74,3 e 79,0 token/s; con la memoria a 8 bit 2,98 e 4,05 GiB
(78,8 e 78,7 token/s: con una conversazione breve ogni esperto in RAM ha un posto elastico nella KV non usata). Con il
contesto di 393.216 token pieno e la memoria a 4 bit Inkwell legge a 774 token/s e genera a 41,4 (3 prove; Inkwell
0.8.1, [dati](docs/measurements/2026-12-21_v0.8.1-readme/results.md#large-contexts)). Anche llama.cpp (ufficiale) si avvia con 327.680 e 393.216 token e la memoria a 4 bit
(prompt corto: 67,9 e 68,8 token/s), e con 327.680 token e la memoria a 8 bit genera a 7,6 token/s, perché una parte
sta nella memoria di sistema condivisa; con questi contesti pieni non è stato misurato.

### La tabella del confronto

![Inkwell e llama.cpp con un contesto lungo](docs/longctx.png)

Prompt / generazione in token/s, 12/12/2026 ([dati](docs/measurements/2026-12-12_v0.7.4-release/results.md)). Inkwell 0.8, misurato con il codice della 0.7.4
(gli stessi kernel CUDA): `inkwell matrix`; una esecuzione nelle righe veloci dove ogni esperto resta nella scheda e
il codice è quello della 0.7.0. Le righe precise, 256K con la memoria a 8 bit e il contesto più grande, dove ci sono
esperti nella RAM, sono della **0.8.1**, misurata il 20-21/12/2026 ([dati](docs/measurements/2026-12-21_v0.8.1-readme/results.md)), mediana di 3 esecuzioni. La
riga della ripresa è della 0.7.4 (dalla 0.8 i file della cache hanno dei checksum).
llama.cpp: i tempi riportati da llama-server, lo stesso corpus, mediana di 3 esecuzioni alternate con l'altra build;
prima di ogni casella si è cercato il `-ncmoe` più piccolo che lascia 400 MiB di VRAM liberi (0 ovunque, salvo dove
è scritto).

| una RTX 5060 Ti 16 GB, stesso file | Inkwell 0.8 / 0.8.1 | llama.cpp, Unsloth b13146 | llama.cpp, ufficiale b13171 |
|---|---|---|---|
| **file veloce** (UD-IQ3_XXS), **memoria a 8 bit**, 32K token | 1.885 / 68,0 | 1.393 / 62,2 | 1.136 / 60,2 |
| memoria a 8 bit, 128K token | 1.336 / 52,5 | 1.060 / 45,6 | 622 / 43,4 |
| memoria a 8 bit, 256K token | 891 / 37,8 (1,93 GiB di esperti nella RAM, 0.8.1) | 715 / 29,4 (`-ncmoe 2`) | 291 / 19,6 (`-ncmoe 8`) |
| **memoria a 4 bit**, 32K token | 1.896 / 71,1 | 1.401 / 62,6 | 1.135 / 59,6 |
| memoria a 4 bit, 128K token | 1.476 / 60,0 | 1.065 / 44,9 | 622 / 43,2 |
| memoria a 4 bit, 256K token | 931 / 50,5 | 785 / 32,2 | 382 / 31,0 |
| memoria mista (solo Inkwell), 32K / 128K / 256K | 1.891 / 70,3, 1.473 / 58,7, 929 / 48,8 | non ha questo formato | non ha questo formato |
| **file preciso** (NVFP4 ufficiale), memoria a 8 bit, 32K token di codice sorgente | 1.317 / 59,9 (0.8.1) | 1.407 / 53,7 (`-ncmoe 1`) | 1.146 / 50,9 (`-ncmoe 1`) |
| file preciso, cinque richieste pubbliche da 2-5K token, media | 1.394 / 69,9 (0.8.1) | 1.375 / 61,1 | 1.328 / 56,8 |
| una conversazione di 128K token dopo un riavvio, avvio del server compreso | 10,1 s a 8 e 4 bit, automatico (0.7.4) | non misurato | 13,4 s e 12,9 s con lo slot salvato e ripristinato a mano; 222 s altrimenti |
| ago nel pagliaio, da 32K a 256K, profondità 10/50/90% | 20 su 21 (vedi [Verifiche](#verifiche)) | non misurato | 19 su 21 |
| contesto più grande con tutti i layer nella GPU, memoria a 4 bit, prompt corto | 393.216 token, 79,0 token/s (0.8.1) | non misurato | 393.216 token, 68,8 token/s |

Tutti i numeri di questa tabella sono stati misurati il 12/12/2026, sullo stesso PC con gli stessi file; i numeri
della 0.8 del 13/12/2026 sono entro l'1% da questi ([dati della 0.8](docs/measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)). Le richieste sono in [K/requests](docs/measurements/2026-12-09_v0.7-release/K/requests/).

### Misurato contro Strata

[Strata](https://github.com/Niko1221/Strata) è un altro motore per Inkling-2-Mini, con un modo veloce per questa
scheda. Inkwell 0.8.0 (il binario della release) e Strata (server 0.2.35, motore 0.1.83, il suo pacchetto SQ-20 dei
pesi NVFP4 ufficiali) sono stati misurati il 2026-12-20 sullo stesso PC, con le stesse richieste e lo stesso
riferimento di qualità; i drafter di Strata erano spenti ([dati](docs/measurements/2026-12-20_strata/results.md),
[dettagli](docs/benchmark.it.md#inkwell-e-strata)). Lettura del prompt / generazione in token/s; la memoria a 8 bit
di Inkwell contro la FP8 di Strata, la memoria a 4 bit di Inkwell contro la `k8v4` di Strata (K a 8 bit, V a 4:
Strata non ha la K a 4 bit).

| una RTX 5060 Ti 16 GB, pesi ufficiali | Inkwell 0.8, 8 bit | Strata, FP8 | Inkwell 0.8, 4 bit | Strata, `k8v4` |
|---|---|---|---|---|
| sei richieste da 2-5K token, mediana | 1.368 / **69,0** | **2.092** / 66,9 | 1.425 / **69,7** | **2.037** / 64,7 |
| 30K token di codice sorgente | 1.380 / **60,5** | **1.626** / 59,3 | 1.415 / **63,9** | **1.622** / 57,8 |
| *I promessi sposi*, 99K token (contesto 128K) | **819 / 48,2** | 381 / 36,6 | **1.090 / 58,3** | 375 / 38,3 |
| 120K token di codice sorgente (contesto 128K) | **553 / 43,6** | 325 / 32,4 | **1.067 / 53,7** | 321 / 34,8 |
| stesso primo token / ΔNLL contro UD-Q8_K_XL | **97,83% / +0,0013** | 95,53% / +0,0051 | **97,36% / +0,0006** | 94,04% / +0,0135 |

Fino a circa 30K token Strata legge i prompt da 1,2 a 1,5 volte più in fretta; Inkwell scrive più in fretta, resta
più vicino al riferimento e con 100-120K token di testo legge da 1,7 a 3,3 volte più in fretta. Con lo stesso file UD-Q4_K_XL
Inkwell è più veloce in ogni colonna (richieste brevi 728 / 60,6 contro 518 / 40,4).

<a id="macchina"></a>
> Inkwell è un progetto indipendente. Non è affiliato né approvato da Thinking Machines (che ha creato Inkling) né da
> Unsloth (che pubblica le quantizzazioni GGUF che esegue), e non ha legami con Strata. Tutte le misure sono state fatte su una sola macchina: AMD
> Ryzen 5 3600, 48 GB di RAM, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, sm_120, driver 621.47), Windows 11, con
> 0,4-0,7 GB di VRAM occupati dal desktop e nessun altro motore in esecuzione.

## In sintesi

- riprende una conversazione di 128K token dopo un riavvio, da solo e con qualunque client: 10,1 s con la 0.7.4
  (llama.cpp: 222 s, oppure 13,4 s con uno slot salvato e ripristinato a mano);
- in modalità veloce legge i prompt da 1,19 a 1,39 volte più in fretta e genera da 1,09 a 1,57 volte più in fretta
  della build di llama.cpp più veloce tra quelle misurate, da 32K a 256K token, con la memoria allo stesso numero di
  bit; in modalità precisa genera dal 12 al 14% più in fretta di quella build e legge fra il 6% più lentamente e l'1%
  più in fretta, secondo il testo;
- tiene **262.144 token nella scheda** con la memoria a 4 bit o mista, e si avvia con **393.216** (1,02 GiB di
  esperti nella RAM con la memoria a 4 bit);
- ha trovato il dato nascosto in 20 prove su 21 dell'ago nel pagliaio, da 32K a 256K token (llama.cpp: 19 su 21);
  ogni errore ha esaurito i token di risposta mentre il modello ragionava;
- ha una modalità precisa con il 97,25% di token più probabile uguale e +0,0019 nat per token rispetto al riferimento
  a 8 bit (memoria a 16 bit; 97,20% e +0,0012 con la memoria mista);
- ha una modalità ultra-veloce che usa 11,1 GiB di VRAM con 32K token (misurato con la v0.7.0), pensata per le schede da 12 GB (non provata su
  una di queste);
- parla le API di **OpenAI, Ollama e Anthropic**, quindi funziona con app di chat, agenti che scrivono codice e
  Claude Code;
- funziona sui **Mac con chip Apple** (M1 e successivi): su un M5 Pro con 24 GB, in modalità veloce, legge il
  prompt a 573,9 token/s, scrive 52,3 token/s e tiene 262.144 token di contesto ([macOS](#macos-apple-silicon)).

## Indice

- [Configurazione consigliata](#configurazione-consigliata) (cominciate da qui se non siete sviluppatori)
- [Installazione](#installazione)
- [macOS (Apple Silicon)](#macos-apple-silicon)
- [Problemi comuni](#problemi-comuni)
- [Collegare le app](#collegare-le-app): chat nel browser, client OpenAI e Ollama, Claude Code, pi, Unsloth Studio
- [Usare Inkwell da Claude Code](#usare-inkwell-da-claude-code): la skill `inkwell`, Claude passa i compiti a Inkwell
- [Modelli](#modelli)
- [Altri modelli: Qwen4 e Mistral 5 Nano](#altri-modelli-qwen4-e-mistral-5-nano)
- [Modalità precisa, veloce e ultra-veloce](#modalità-precisa-veloce-e-ultra-veloce)
- [Contesto lungo: compressione della KV e cache su disco](#contesto-lungo-compressione-della-kv-e-cache-su-disco)
- [Console didattica](#console-didattica)
- [Riferimento](#riferimento): comandi, opzioni, endpoint HTTP, variabili d'ambiente
- [Per chi scrive harness](#per-chi-scrive-harness)
- [Perché è preciso e veloce](#perché-è-preciso-e-veloce): le idee alla base di Inkwell, in parole semplici
- [Come funziona](#come-funziona)
- [Benchmark](#benchmark)
- [Verifiche](#verifiche)
- [Limiti](#limiti)
- [Ringraziamenti](#ringraziamenti) e [Licenza](#licenza)

## Configurazione consigliata

Se volete solo un assistente privato sul vostro PC, questa è la configurazione da copiare. Tutti i valori qui sotto
sono già quelli predefiniti, quindi non dovete scrivere nessuna opzione.

**Vi serve:** Windows 11 (il sistema provato), una scheda NVIDIA della serie RTX 50 da 16 GB (per esempio la RTX
5060 Ti 16 GB) con un driver per CUDA 13, 12 GB liberi su disco per il modello veloce più fino a 40 GB per la cache
su disco (`--kv-cache-gb`), circa 65 GB mentre costruite il modello preciso, e un browser.

| impostazione | consigliata | perché |
|---|---|---|
| programma | l'ultima [release](https://github.com/fullo/inkwell/releases) | niente da compilare |
| modello veloce | `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11,7 GB) | sta tutto nella scheda (14,5 GiB di VRAM con 32K token e la memoria mista); contesto di 204.800 token se non indicato altro |
| con una scheda da 12 GB | `Inkling-2-Mini-UD-IQ2_XXS.gguf` (8,5 GB) al suo posto | prende da solo il posto del modello veloce (11,1 GiB di VRAM con 32K token, misurato con la v0.7.0; non provato su una scheda da 12 GB) |
| modello preciso | `Inkling-2-Mini-official-NVFP4.gguf` (15,6 GB, [da costruire una volta](#il-gguf-preciso-dai-pesi-ufficiali)) | il più vicino al riferimento a 8 bit (97,25% di token top-1 uguale, contro 95,92% del modello veloce); facoltativo, potete saltarlo per partire prima |
| modalità | automatica | precisa nelle conversazioni normali, veloce quando una conversazione diventa molto lunga |
| compressione della memoria (`--kv`) | `mix` | a 49K token nessuna differenza misurabile dalla memoria a 16 bit (v0.7.0), e occupa circa metà della memoria a 8 bit |
| livello di ragionamento | `medium` | il valore predefinito; un livello più basso scrive meno token di ragionamento |
| indirizzo | `http://127.0.0.1:8085` | raggiungibile solo dal vostro PC; Ollama, se lo avete, mantiene la sua porta |

**Passi:**

1. Seguite i passi 1-3 di [Installazione](#installazione) (programma, NVRTC, modelli). Il passo 4 (il modello
   preciso) può aspettare.
2. Chiudete giochi, lettori video e schede del browser con video: occupano memoria della scheda video che serve a
   Inkwell.
3. Aprite PowerShell nella cartella di Inkwell ed eseguite `.\inkwell.exe serve`. Aspettate la riga
   `inkwell listening on ...`.
4. Aprite `http://127.0.0.1:8085` nel browser e cominciate a scrivere.

Per fermarlo premete `Ctrl+C` nella finestra di PowerShell.

Su Mac seguite invece [macOS (Apple Silicon)](#macos-apple-silicon). Per un'altra scheda, un altro programma o altre
priorità, [Configurare Inkwell](https://fullo.github.io/inkwell/configure.it.html) dà il comando adatto al vostro caso.

## Installazione

I passi sono per Windows; su Linux cambia solo il passo 2. Sulla macchina su cui Inkwell è stato misurato:
Windows 11, RTX 5060 Ti 16 GB (driver 621.47), 48 GB di RAM.

**Requisiti**

- Una GPU NVIDIA con compute capability 12.0 (serie RTX 50, Blackwell) e un driver con supporto CUDA 13 (580 o
  successivo, [note di rilascio di CUDA 13.0](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)).
- Una CPU x86 a 64 bit con AVX2.
- NVRTC 13, il compilatore runtime di NVIDIA (passo 2). Il CUDA Toolkit **non** serve.
- Disco: 11,7 GB per la modalità veloce. La modalità precisa aggiunge 15,6 GB, più circa 37 GB durante la
  costruzione (i pesi ufficiali, 19,5 GB, e UD-Q4_K_XL come modello di partenza, 17,6 GB), che poi si possono
  cancellare.

**1. Procuratevi il programma.** Scaricate l'archivio per il vostro sistema da
[Releases](https://github.com/fullo/inkwell/releases) e scompattatelo: `inkwell-v<versione>-x86_64-pc-windows-msvc.zip`
per Windows, `inkwell-v<versione>-x86_64-unknown-linux-gnu.tar.gz` per Linux (glibc 2.35 o successiva, anche in
WSL 2). Oppure compilatelo con Rust 1.85 o successivo (nemmeno qui serve il CUDA Toolkit); il programma è poi
`target\release\inkwell.exe`:

```powershell
git clone https://github.com/fullo/inkwell
cd inkwell
cargo build --release
```

`.cargo/config.toml` compila per il Ryzen 5 3600 (`target-cpu=znver2`); su un'altra CPU cambiate o togliete quella
riga. I binari pubblicati funzionano su qualunque CPU x86-64 con AVX2.

**2. NVRTC.** Inkwell compila i kernel all'avvio con NVRTC 13. Su Windows cerca `nvrtc64_130_0.dll` nel `PATH`,
nella cartella indicata da `INKWELL_CUDA_LIB_DIR` e nel PyTorch di Unsloth Studio
(`%USERPROFILE%\.unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib`). Se non c'è in nessuno di questi posti,
installate il pacchetto Python di NVIDIA e indicatelo a Inkwell:

```powershell
pip install --target $HOME\nvrtc "nvidia-cuda-nvrtc>=13,<14"
$env:INKWELL_CUDA_LIB_DIR = "$HOME\nvrtc\nvidia\cu13\bin\x86_64"   # la cartella che contiene nvrtc64_130_0.dll
```

Su Linux Inkwell carica `libnvrtc.so.13` dal percorso delle librerie (un'installazione di CUDA 13 in
`/usr/local/cuda` viene trovata) o da `INKWELL_CUDA_LIB_DIR`:

```bash
python3 -m venv ~/nvrtc && ~/nvrtc/bin/pip install "nvidia-cuda-nvrtc>=13,<14"
export INKWELL_CUDA_LIB_DIR=$(echo ~/nvrtc/lib/python3*/site-packages/nvidia/cu13/lib)
```

In WSL tenete i modelli nel file system Linux: Microsoft
[lo consiglia](https://learn.microsoft.com/en-us/windows/wsl/filesystems#file-storage-and-performance-across-file-systems)
perché leggere da Linux i file di Windows (`/mnt/c`, `/mnt/f`) è più lento.

**3. Scaricate i modelli** da [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
in una cartella `models` accanto a quella da cui avviate Inkwell, per esempio con la CLI di Hugging Face
(`pip install -U huggingface_hub`):

```powershell
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ3_XXS.gguf --local-dir models
```

Con questo solo file Inkwell funziona solo in modalità veloce. Con una scheda da 12 GB scaricate invece
`Inkling-2-Mini-UD-IQ2_XXS.gguf` (8,5 GB): quando i pesi veloci non stanno nella VRAM libera, Inkwell usa questo al
loro posto ([modalità ultra-veloce](#modalità-precisa-veloce-e-ultra-veloce)). Un file già nella cache di Hugging Face viene trovato
senza copiarlo (vedi [dove Inkwell cerca i pesi](#dove-inkwell-cerca-i-pesi)).

**4. Costruite il modello preciso** (facoltativo, consigliato). Scaricate UD-Q4_K_XL e i pesi ufficiali, poi
convertiteli come descritto in [Il GGUF preciso dai pesi ufficiali](#il-gguf-preciso-dai-pesi-ufficiali).

**5. Avviate il server** dalla cartella che contiene `models`:

```powershell
.\inkwell.exe serve
```

Risponde su `http://127.0.0.1:8085`, accanto a Ollama se lo avete (Ollama resta sulla porta 11434). Carica per primi
i pesi precisi e scrive `inkwell listening on ...` quando è pronto. `--mode fast` o
`--mode precise` (o `--mode ultra_fast`) fissano la modalità; la scelta automatica è spiegata in
[Modalità](#modalità-precisa-veloce-e-ultra-veloce).

**6. Verificate che funzioni.** Aprite `http://127.0.0.1:8085` nel browser, oppure eseguite questo in una seconda
finestra di PowerShell:

```powershell
$body = @{ model = "inkling-2-mini"; max_tokens = 300; reasoning_effort = "low"; messages = @(@{ role = "user"; content = "Saluta in tre parole." }) } | ConvertTo-Json -Depth 4
(Invoke-RestMethod -Uri http://127.0.0.1:8085/v1/chat/completions -Method Post -ContentType "application/json" -Body $body).choices[0].message
```

La risposta arriva in `content`, il ragionamento in `reasoning_content`. Poi [collegate le vostre app](#collegare-le-app).

## macOS (Apple Silicon)

Su Mac, Inkwell lavora sulla parte grafica del chip Apple attraverso Metal. Il programma, le opzioni e le API sono
gli stessi di Windows; sotto c'è un secondo motore scritto per Metal (`src/metal/`), controllato con la stessa
reference CPU del motore CUDA.

**Requisiti**

- Un Mac con chip Apple, M1 o successivo (il motore richiede Metal 3). I Mac con processore Intel non sono supportati.
- Niente da installare: né Xcode né strumenti per sviluppatori. I kernel li compila macOS all'avvio di Inkwell.
- Memoria: sul Mac la parte grafica divide la memoria con il resto del sistema, e macOS gliene lascia usare solo una
  parte (il valore che macOS indica come `recommendedMaxWorkingSetSize`: 17,76 GiB sull'M5 Pro con 24 GB). Con 24 GB
  entrano sia il modello veloce (`Inkling-2-Mini-UD-IQ3_XXS.gguf`, 11,7 GB) sia l'ultra-veloce. Con 16 GB entra solo
  il modello ultra-veloce (`Inkling-2-Mini-UD-IQ2_XXS.gguf`, 8,5 GB): vedete la [configurazione minima di
  riferimento](#configurazione-minima-di-riferimento-16-gb). Il modello preciso non è stato provato su Mac.

**1. Scaricate il programma.** Scaricate `inkwell-v<versione>-aarch64-apple-darwin.tar.gz` dalle
[Release](https://github.com/fullo/inkwell/releases) ed estraetelo. L'eseguibile non è firmato da Apple, quindi macOS
blocca una copia scaricata con il browser; togliete una volta il segno di download, nella cartella estratta (solo se
l'avete scaricato con il browser: `curl` e `gh` non mettono il segno):

```bash
xattr -d com.apple.quarantine inkwell
```

Oppure compilatelo (Rust 1.85 o successivo; bastano i Command Line Tools): `cargo build --release`.

**2. Scaricate il modello** in una cartella `models` accanto a dove avviate Inkwell:

```bash
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ2_XXS.gguf --local-dir models
```

**3. Avviate il server** con il contesto più grande che entra:

```bash
./inkwell serve --ctx-ultra-fast auto
```

Sull'M5 Pro con 24 GB sono 262.144 token con entrambi i modelli (0.8, KV `mix`). Su un Mac in cui
entra il modello veloce, `./inkwell serve --ctx auto` fa lo stesso per quello. Poi aprite `http://127.0.0.1:8085`, oppure provatelo con `curl`:

```bash
curl -s http://127.0.0.1:8085/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"inkling-2-mini","max_tokens":300,"reasoning_effort":"low","messages":[{"role":"user","content":"Saluta in tre parole."}]}'
```

**Cosa cambia rispetto al motore CUDA**

- Tutti i pesi restano nella memoria che la GPU può usare: non c'è una RAM in cui spostare gli esperti meno usati.
  Senza `--ctx` il contesto veloce è il più grande, fino a 204.800 token, che ci sta; un `--ctx` che non ci sta parte
  comunque, con un messaggio.
- Il prompt si legge a blocchi di 2.048, 1.024 o 512 token, il più grande che ci sta accanto al contesto
  (`INKWELL_METAL_PT` lo fissa, da 16 a 2048).

La memoria del contesto (cache KV) ha i formati del motore CUDA, con la stessa disposizione: `--kv mix` di
default, `q8`, `q4`, `f16`.

**Misure su un M5 Pro con 24 GB** (GPU a 20 core, macOS 27.2.1, Inkwell 0.8, main 6546f23;
[dati grezzi e comandi](docs/measurements/2026-12-13_v0.8-mac-m5/readme/results.md); v0.7.3: [le sue misure](docs/measurements/2026-12-12_v0.7.3-mac-m5/results.md)):

| cosa | veloce `UD-IQ3_XXS` | ultra-veloce `UD-IQ2_XXS` |
|---|---|---|
| lettura del prompt, 2.000 token | 573,9 token/s (v0.7.3: 395,3) | 555,0 token/s (v0.7.3: 398,8) |
| scrittura, 128 token dopo un prompt breve, mediana di tre prove | 52,3 token/s (v0.7.3: 52,3) | 56,4 token/s (v0.7.3: 56,4) |
| contesto con `--ctx auto` / `--ctx-ultra-fast auto` | 262.144 token (v0.7.3: uguale) | 262.144 token |
| ago nel pagliaio, KV `q8` e `mix` | trovato a 32.543 token (3 profondità); a 261.918–261.919 token con la v0.7.3, non rimisurato | — |
| stesso token più probabile della reference CPU | 13 posizioni su 13, logit entro 0,0034 | 13 su 13, entro 0,0036 |
| perplessità di 4.000 token di `docs/storia.md`, a blocchi / un token alla volta, KV f16 | 3,6865 / 3,6841 | 3,8834 / 3,8867 |
| idem, KV q8 | 3,6856 / 3,6863 | 3,8835 / 3,8917 |

**A confronto con llama.cpp sull'M5 Pro** (llama.cpp v1.1.1, build ufficiale b12977; le tabelle del PC qui sopra usano la build
ufficiale più recente b13171; Inkwell 0.8, main 6546f23; modello veloce `UD-IQ3_XXS`, le stesse richieste ai due server, 128 token scritti, mediana di tre
prove; llama.cpp [misurato il 12 dicembre](docs/measurements/2026-12-12_llamacpp-mac-m5/results.md), Inkwell
[il 13 dicembre](docs/measurements/2026-12-13_v0.8-mac-m5/readme/results.md)). Si confrontano
solo formati della KV con gli stessi bit. Su Metal la flash attention di llama.cpp non esegue l'attenzione di
Inkling 2, quindi con `-fa on` il suo log mostra l'attenzione sulla CPU (98 parti del grafo contro 2 con `-fa off`;
vedete anche [unslothai/unsloth#22768](https://github.com/unslothai/unsloth/pull/22768)). Per questo i 16 bit sono
misurati con `-fa off`, entrambi i motori sulla GPU; gli 8 bit in llama.cpp richiedono `-fa on`, con l'attenzione
sulla CPU.

| token/s, lettura del prompt / scrittura | Inkwell, KV a 16 bit | llama.cpp, KV a 16 bit (`-fa off`) | Inkwell, KV a 8 bit | llama.cpp, KV `q8_0` (`-fa on`) |
|---|---|---|---|---|
| prompt breve (30 token), scrittura | **51,7** | 37,5 | **51,9** | 22,2 |
| prompt di 2.020 token | **570,3** / **45,3** | 447,1 / 34,8 | **569,9** / **43,8** | 146,5 / 13,6 |
| prompt di 32.021 token | **407,3** / **29,2** | 289,2 / 26,2 | **393,6** / **21,9** | 33,6 / 4,8 |
| ago nel pagliaio, 32K token, 3 profondità | 3 su 3 | 3 su 3 | 3 su 3 | 3 su 3 |

A 16 bit Inkwell scrive da 1,11 a 1,38 volte più veloce, e dalla 0.8 legge anche più in fretta: 1,28 volte a
2.020 token, 1,41 volte a 32.021 (con la v0.7.3 llama.cpp leggeva 2.020 token 1,14 volte più veloce). Il modello ultra-veloce dà lo stesso quadro (nei dati
grezzi).

<a id="configurazione-minima-di-riferimento-16-gb"></a>
**Configurazione minima di riferimento: 16 GB.** Un Mac con 16 GB è per Inkwell quello che una scheda da 12 GB è su
PC: entra solo il modello ultra-veloce (`UD-IQ2_XXS`), e non è usato per i numeri pubblici qui sopra. È stato provato
una volta, con **Inkwell v0.7.1** su un M1 Pro con 16 GB (KV a 16 bit, l'unico formato di quella versione su Mac):
funziona, passa gli stessi controlli contro la CPU e tiene 74.752 token di contesto. Velocità e il resto:
[docs/measurements/2026-12-11_v0.7.1-mac](docs/measurements/2026-12-11_v0.7.1-mac/results.md). Non è stato misurato di
nuovo con la v0.7.3 né con la 0.8.

I comandi solo per Mac che hanno dato questi numeri: `inkwell metal-test --model F` (ogni kernel contro la CPU),
`metal-gen --model F --tokens N` (velocità di scrittura; con `INKWELL_METAL_PROFILE=1` il tempo di ogni kernel),
`metal-prefill --model F --tokens N` (il prompt letto a blocchi contro un token alla volta) e
`metal-ppl --model F --file TESTO --tokens N` (la perplessità dei due modi).

## Problemi comuni

- **Generazione lenta in modalità precisa.** I pesi precisi non stanno in 16 GB: all'avvio Inkwell scrive
  `weights in RAM (PCIe): N least used experts (K in the looped layers; ...), X GiB (free VRAM ...)` e, mentre legge
  i prompt, `prompt reading: experts in RAM copied to VRAM once per layer, 2 x N MB of staging buffers`. Più VRAM
  occupano gli altri programmi, più esperti finiscono in RAM e più va piano. Browser, giochi e lettori video occupano VRAM: chiudeteli, oppure usate
  `--mode fast`.
- **Dopo un po' rallenta.** Inkwell si dimensiona sulla VRAM libera al momento dell'avvio e non ne lascia quasi. Se
  un programma ne chiede dopo, Windows deve spostare memoria e la velocità cala. Chiudete
  quel programma e riavviate il server.
- **`the model does not fit even with every expert in RAM: lower --ctx`.** Abbassate `--ctx` / `--ctx-precise`,
  oppure usate una `--kv` più compressa (`q4`).
- **NVRTC non trovato.** L'avvio si ferma con un errore su NVRTC prima di `kernels compiled in ...`. Impostate
  `INKWELL_CUDA_LIB_DIR` sulla cartella che contiene `nvrtc64_130_0.dll` ([passo 2](#installazione)).
- **`inkwell.json` ignorato.** Il file si legge dalla cartella corrente, e un percorso con `\` singoli non è JSON
  valido: in quel caso Inkwell usa i valori predefiniti senza avvisare. Scrivete i percorsi con `/` oppure con `\`
  doppi.

## Collegare le app

Inkwell avviato senza `--api-key` (il caso predefinito, in ascolto solo su questa macchina) non chiede chiavi API: se
un'app ne vuole una, va bene qualunque valore. Con `--api-key` ([accesso da altre macchine](#accesso-da-altre-macchine))
ogni app deve mandare quella chiave nel suo campo della chiave API.

| app | come collegarla |
|---|---|
| il browser | `http://127.0.0.1:8085`: chat in streaming, ragionamento in un riquadro a scomparsa, statistiche di velocità |
| app compatibili con OpenAI (Open WebUI, Continue, l'SDK `openai`, ...) | base URL `http://127.0.0.1:8085/v1`, modello `inkling-2-mini` |
| app compatibili con Ollama | host `http://127.0.0.1:8085` |
| Claude Code | API Anthropic, vedi sotto |
| pi | vedi sotto |
| Unsloth Studio | vedi sotto |

**Claude Code** usa l'API Anthropic Messages, che Inkwell espone anch'essa (`POST /v1/messages` con streaming,
ragionamento e uso dei tool, più `/v1/messages/count_tokens`). In PowerShell:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8085"
$env:ANTHROPIC_AUTH_TOKEN = "inkwell"   # un valore qualunque
$env:ANTHROPIC_API_KEY = ""
claude
```

I nomi di modello che iniziano con `claude-` vanno sulla modalità automatica (come `inkling-2-mini`). Il primo turno
legge il system prompt e le definizioni dei tool di Claude Code; i turni successivi usano la cache. Solo testo: immagini e documenti nei messaggi vengono ignorati.

**[pi](https://github.com/badlogic/pi-mono)**: con [Inkpen](https://github.com/fullo/inkpen), l'estensione di pi
fatta per Inkwell, eseguite `pi install git:github.com/fullo/inkpen` e saltate la voce qui sotto: Inkpen registra da
solo il provider `inkwell`, e una voce `inkwell` in `models.json` va tolta. Senza Inkpen, aggiungete a
`~/.pi/agent/models.json`

```json
"inkwell": {
  "api": "openai-completions",
  "apiKey": "inkwell",
  "baseUrl": "http://127.0.0.1:8085/v1",
  "compat": { "supportsDeveloperRole": false, "maxTokensField": "max_tokens" },
  "models": [{ "id": "inkling-2-mini", "name": "Inkling 2 Mini (Inkwell)", "input": ["text"],
               "reasoning": true, "contextWindow": 204800, "maxTokens": 16384 }]
}
```

poi eseguite `pi --model inkwell/inkling-2-mini --thinking low`.

**Unsloth Studio**: nelle sue impostazioni, alla voce **Connections**, aggiungete un provider **Custom** (la
descrizione di Studio dice che funziona con qualunque endpoint compatibile con OpenAI) con Base URL
`http://127.0.0.1:8085/v1`, poi **Add connection** e caricate i modelli.

Le chiamate ai tool seguono il chat template del modello (`<|content_invoke_tool_json|>`) e diventano tool call
OpenAI, Ollama o Anthropic; i risultati tornano allo stesso modo. L'elenco completo degli endpoint è in
[Riferimento](#endpoint-http).

## Usare Inkwell da Claude Code

Questo è diverso dalla sezione sopra: qui Claude resta il modello di Claude Code e manda i compiti a Inkwell.
La skill `inkwell` spiega a Claude come passare i compiti a un Inkwell locale e come controllare cosa torna indietro.
Copre i brief, la cache di prefisso, le sessioni e cosa fare quando una risposta si tronca o va in loop. I suoi due
script, `ask.py` e `status.py`, chiedono solo Python 3.9 o successivo e funzionano su macOS, Linux e Windows.

Installatela dal marketplace:

```bash
claude plugin marketplace add fullo/claude-plugins-marketplace
claude plugin install inkwell@fullo-plugins
```

Per aggiornarla:

```bash
claude plugin update inkwell@fullo-plugins
```

Senza il marketplace, potete caricare il plugin direttamente da una copia di questo repo, per una sessione:
`claude --plugin-dir /percorso/di/inkwell`. La skill e le sue istruzioni sono in
[skills/inkwell/SKILL.md](skills/inkwell/SKILL.md).

## Modelli

Inkwell esegue i GGUF di Inkling-2-Mini pubblicati da Unsloth in
[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), in entrambi i formati di Unsloth
(`inkling2` e `inkling2_loop`).

Inkling-2-Mini è un modello mixture-of-experts da 26,4 miliardi di parametri (3,4 attivi, 128 esperti, 8 per token)
con un'architettura insolita: 24 layer, di cui i layer 6-17 vengono eseguiti tre volte per token (48 visite), niente
RoPE (al suo posto un bias di posizione relativa appreso), convoluzioni causali corte su K, V e sulle uscite dei
blocchi, attention sink, "attention residuals" (ogni layer legge una miscela appresa dei blocchi precedenti) e un
controller a basso rango che passa al giro successivo del loop un messaggio dal giro precedente. Inkwell implementa
esattamente questo modello, quindi ogni kernel è specializzato per lui. Altri due modelli hanno motori propri: vedi
[Altri modelli](#altri-modelli-qwen4-e-mistral-5-nano). Il numero di parametri e il
loop sono nell'[annuncio ufficiale](https://thinkingmachines.ai/news/inkling-2-mini/); gli altri dettagli vengono
dall'implementazione di Unsloth in llama.cpp (`src/models/inkling2*.cpp`), da cui Inkwell è stato portato.

| file | dimensione | ruolo | sta in 16 GB |
|---|---|---|---|
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,7 GB | modalità **veloce** | sì: 14,5 GiB di VRAM con 32K token e la memoria mista |
| `Inkling-2-Mini-official-NVFP4.gguf` | 15,6 GB | modalità **precisa**: tutti gli esperti in NVFP4, costruito dai pesi ufficiali (vedi sotto) | no: 1,42 GiB di esperti in RAM con 32K token, circa 2,1 GiB con 128K (memoria mista) |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,6 GB | modalità precisa se il file sopra manca: gli stessi pesi, ma gli esperti dei layer 20-23 in Q8_0 | no (non misurato) |
| `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,5 GB | modalità **ultra-veloce**, pensata per schede da 12 GB (esperti a circa 2 bit) | sì: 11,1 GiB di VRAM con 32K token, 12,5 GiB con 128K (memoria mista; misurato con la v0.7.0) |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22,9 GB | riferimento di qualità | no |

Tipi supportati: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, IQ4_XS,
NVFP4 e Q2_0 (il tipo a 2 bit di Unsloth: 64 valori in 18 byte). MXFP4 e i tipi a 1 bit diversi da IQ1_S non sono
supportati. Funzionano i fine-tune
esportati da Unsloth come GGUF fuso con questi tipi. Il proiettore per le immagini (`mmproj`) e il drafter DSpark non
sono usati.

### Il GGUF preciso dai pesi ufficiali

Il checkpoint ufficiale ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini))
ha gli esperti dei layer 0-19 in NVFP4 e quelli dei layer 20-23 in MXFP8. UD-Q4_K_XL di Unsloth contiene già gli
esperti NVFP4 ufficiali bit per bit (e copie Q8_0/BF16/F32 di tutto il resto), ma tiene i layer 20-23 in Q8_0.
`tools/convert_official.py` ricostruisce il file con quei quattro layer riquantizzati da MXFP8 a NVFP4, così il file
è più piccolo di 2,0 GB (15,6 contro 17,6 GB) e ne sta di più nella scheda. Con la 0.8 è d'accordo con UD-Q8_K_XL sul
97,25% dei token successivi con la memoria a 16 bit ([Benchmark](#benchmark)); UD-Q4_K_XL non è stato misurato.

Servono UD-Q4_K_XL come modello per metadati e tokenizer, i pesi ufficiali (il convertitore legge solo
`model-00001-of-00001.safetensors`) e un Python con numpy, torch e `gguf`. Quello di Unsloth Studio
(`%USERPROFILE%\.unsloth\studio\unsloth_studio\Scripts\python.exe`) li ha tutti e tre.

```powershell
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini model-00001-of-00001.safetensors --local-dir models\Inkling-2-Mini-official
python tools\convert_official.py --official models\Inkling-2-Mini-official --template models\Inkling-2-Mini-UD-Q4_K_XL.gguf --out models\Inkling-2-Mini-official-NVFP4.gguf --verify
```

Dopo la conversione si possono cancellare `models\Inkling-2-Mini-official` e
UD-Q4_K_XL: UD-Q4_K_XL serve solo come riserva se il file NVFP4 manca. Corrispondenza dei tensori, formati e misure:
[docs/official-nvfp4.md](docs/official-nvfp4.md).

### Dove Inkwell cerca i pesi

In quest'ordine:

1. le opzioni `--model` / `--model-precise` / `--model-ultra-fast`;
2. le variabili `INKWELL_MODEL` / `INKWELL_MODEL_PRECISE` / `INKWELL_MODEL_ULTRA_FAST`;
3. un file `inkwell.json` nella cartella da cui avviate Inkwell;
4. la cartella `models/`, in base al nome del file;
5. le cache di Hugging Face (`HF_HUB_CACHE`, `HF_HOME/hub`, `~/.cache/huggingface/hub`).

`model` è la modalità veloce, `model_precise` quella precisa, `model_ultra_fast` quella ultra-veloce. `inkwell.json` è JSON, quindi i percorsi vanno scritti
con `/` oppure con `\` doppi:

```json
{
  "model": "D:/llm/Inkling-2-Mini-UD-IQ3_XXS.gguf",
  "model_precise": "D:/llm/Inkling-2-Mini-official-NVFP4.gguf",
  "corpus": "D:/llm/corpus.txt"
}
```

(`corpus` serve solo ai comandi di sviluppo `ppl`, `niah` e `matrix`.)

## Altri modelli: Qwen4 e Mistral 5 Nano

Dalla 0.10.0 `inkwell serve` esegue anche altri due modelli mixture-of-experts. Legge `general.architecture` nel
GGUF passato con `--model` e avvia il motore di quella famiglia; non serve altro. Questi due motori servono per prove
locali e per il lavoro sui corsi, accanto a Inkling. Sono più nuovi e hanno meno misure del motore di Inkling: ogni
numero qui sotto viene dalla cartella a cui rimanda, misurato fra il 27 e il 29 dicembre 2026 con il codice di questa
versione.

| | Qwen4-35B-A3B | Mistral 5 Nano (Preview) |
|---|---|---|
| architettura del GGUF | `qwen4exp` | `nemochonk` |
| file usato | Unsloth [`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) sul PC (20,5 + 11,5 GB), `UD-IQ3_XXS` sul Mac | ggml-org [`MXFP4`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) (53,4 GB, esperti in MXFP4, il resto Q8_0) |
| motori | CUDA (PC) e Metal (Mac) | solo CUDA (il PC: il file non entra nella memoria dei Mac) |
| nomi dei modelli in `/v1/models` | `qwen4-35b-a3b`, `qwen4-35b-a3b-uncensored` | `mistral5-nano`, `mistral5-nano-uncensored` |
| contesto predefinito di `serve` | 32.768 (`--ctx`) | 32.768 (`--ctx`) |

Le stesse cose di Inkling: gli endpoint OpenAI, Anthropic e Ollama, le chiamate agli strumenti nel template di chat di
ciascun modello, il ragionamento trasmesso a parte rispetto alla risposta, il controllo dei loop, la chiave API, i
checkpoint in memoria e la cache su disco (`--kv-cache-dir`), la KV a 8/4 bit (`--kv`, predefinita `mix`) e la LoRA
"uncensored" accesa per singola richiesta dal nome del modello (`--lora FILE`). pi e Inkpen sono stati provati con
entrambi sul PC ([Qwen4](docs/measurements/2026-12-28_qwen4-clients/README.md),
[Nano](docs/measurements/2026-12-29_nano-server/README.md)); Inkpen 0.7.1 legge il loro contesto dal profilo del
server. Non ancora: la telemetria degli esperti nella console, le sessioni con nome (`X-Inkwell-Session`) e
`inkwell chat`.

```
inkwell serve --model models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --lora models/lora-uncensored-qwen4/adapter_model.safetensors
inkwell serve --model models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --lora models/lora-uncensored-nano/adapter_model.safetensors
```

**Come sono stati verificati.** Come per Inkling, ogni modello ha un riferimento su CPU scritto a partire
dall'implementazione di llama.cpp (`inkwell qwen4-ref`, `inkwell mistral5-ref`), confrontato con llama.cpp su CPU, e
ogni motore GPU è confrontato con quel riferimento token per token.

| verifica | Qwen4 | Nano |
|---|---|---|
| riferimento CPU contro llama.cpp, perplessità | 4,066 = 4,066 (387 token; [dati](docs/measurements/2026-12-27_qwen4-oracle/README.md)) | 4,246 contro 4,247 e 4,250 (371 token; KLD 0,0019, llama.cpp contro sé stesso 0,0027; [dati](docs/measurements/2026-12-28_nano-oracle/README.md)) |
| GPU contro il riferimento CPU, KLD medio | CUDA 0,000079, stesso primo token 93/93 ([dati](docs/measurements/2026-12-28_qwen4-cuda/README.md)); Metal 0,000558, 93/93 ([dati](docs/measurements/2026-12-27_qwen4-metal/README.md)) | CUDA 0,00012 token per token, 0,00004 con il prompt a blocchi ([dati](docs/measurements/2026-12-28_nano-gpu/README.md)) |
| stessi logit a ogni esecuzione | 10 su 10 ([dati](docs/measurements/2026-12-28_qwen4-determinism/README.md)) | 10 su 10 (stessa cartella) |
| KV a 8 bit / 4 bit, KLD contro la CPU | CUDA 0,0085 / 0,026 ([dati](docs/measurements/2026-12-28_qwen4-kv/README.md)); Metal 0,0056 / 0,022 ([dati](docs/measurements/2026-12-28_qwen4-metal-kv/README.md)) | 0,0005 / 0,0034 ([dati](docs/measurements/2026-12-29_nano-kv/README.md)) |

**Velocità.** Mediane di tre esecuzioni a macchina ferma, oppure l'intervallo delle esecuzioni dove è indicato.

| | Qwen4, PC (CUDA) | Qwen4, Mac M5 Pro (Metal) | Nano, PC (CUDA) |
|---|---|---|---|
| generazione, "The capital of France is", greedy, 128 token | 65,7-66,2 tok/s ([dati](docs/measurements/2026-12-28_qwen4-fused/README.md), [build ripetibile](docs/measurements/2026-12-28_qwen4-determinism/README.md)) | 62,6 tok/s ([dati](docs/measurements/2026-12-28_qwen4-metal-decode/README.md)) | 15,9 tok/s con contesto 4096, 15,3 a 32K con KV `mix` ([dati](docs/measurements/2026-12-28_nano-gpu/README.md), [32K](docs/measurements/2026-12-29_nano-kv/README.md)) |
| lettura del prompt | 441,5 tok/s su 2.300 token (blocchi da 512, il valore predefinito; 607,8 con `INKWELL_Q4_PT=2048`; [dati](docs/measurements/2026-12-28_qwen4-prefill/README.md)) | 402,4 tok/s su 2.300 token ([dati](docs/measurements/2026-12-28_qwen4-metal-prefill/README.md)) | 60,9 tok/s su 371 token, 57,1 su 3.138 ([dati](docs/measurements/2026-12-28_nano-gpu/README.md)) |
| ripresa dalla cache su disco dopo un riavvio | prompt di 432 token: 416 token ripresi in 0,07 s ([dati](docs/measurements/2026-12-28_qwen4-checkpoints/README.md)) | 0,03 s ([dati](docs/measurements/2026-12-28_qwen4-metal-server/README.md)) | 106 token ripresi in 0,09 s ([dati](docs/measurements/2026-12-29_nano-server/README.md)) |

Sul PC entrambi i motori tengono parte degli esperti nella memoria di sistema e li spostano con una cache LRU, come
fa il motore di Inkling. Qwen4 tiene in VRAM 7.056 dei suoi 10.240 esperti (13,66 GiB in VRAM, 5,05 GiB di esperti
in RAM; [dati](docs/measurements/2026-12-28_qwen4-expert-lru/README.md)). A 32K il Nano tiene in VRAM circa 2.850 dei suoi
14.336 esperti (13,82 GiB) e copia gli altri dal file mappato quando vengono scelti: la sua generazione è limitata da
quelle copie, non dall'attenzione ([dati](docs/measurements/2026-12-29_nano-kv/README.md)). Sul Mac, Qwen4 a 32K con
KV `mix` occupa 16,03 GiB di pesi mappati e 1,00 GiB di buffer propri, sotto i 17,76 GiB che la GPU può usare; con la
KV f16 il primo blocco viene rifiutato, quindi lì serve `mix`
([dati](docs/measurements/2026-12-28_qwen4-metal-server/README.md)).

**La LoRA "uncensored".** Qwen4:
[OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA)
(rango 2), perplessità +1,05% sul riferimento CPU ([dati](docs/measurements/2026-12-27_qwen4-lora/README.md)); su 16
prompt di cybersecurity rifiuti completi 3 → 0 e parziali 1 → 0 sul Mac
([dati](docs/measurements/2026-12-27_qwen4-metal/README.md)). Nano:
[OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA)
(rango 3, commit 2855216), perplessità 4,248 → 4,286 (+0,9%); sugli stessi 16 prompt nessun rifiuto completo, con o
senza LoRA, e rifiuti parziali 4 → 0; su questi prompt il ragionamento ha bisogno di circa 4.096 token
([dati](docs/measurements/2026-12-29_nano-server/lora.md)).

**Altri file GGUF.** Il 28 dicembre Unsloth ha pubblicato nuovi file "Dynamic 3.5" di Qwen4; `UD-IQ4_XS` non è
cambiato, e la seconda parte (11,5 GB) è lo stesso file in tutte le cartelle. Il motore CUDA della 0.10.0 carica
anche `UD-Q3_K_XL` (19,4 GB, esperti in parte IQ3_S) e `UD-Q4_K_XL` (25,1 GB). Misurati sul PC il 2 gennaio 2027 con
il codice della 0.10.0 ([dati](docs/measurements/2027-01-02_qwen4-ud35/README.md)):

| | `UD-IQ4_XS` | `UD-Q3_K_XL` | `UD-Q4_K_XL` |
|---|---|---|---|
| GPU contro il riferimento CPU, KLD medio, 387 token | 0,000976 | 0,000555 | 0,000112 |
| perplessità, 387 token / NLL da 2052 su 2.300 token | 4,073 / 0,8841 | 4,165 / 0,9025 | 4,180 / 0,8666 |
| generazione, 128 token (3 esecuzioni) | 58,5-59,1 tok/s | 61,4-62,2 tok/s | 54,8-55,0 tok/s |
| lettura del prompt, 2.300 token | 435-441 tok/s | 475-483 tok/s | 352-353 tok/s |
| esperti nella memoria di sistema / RAM libera minima durante l'esecuzione | 5,55 / 11,6 GiB | 4,67 / 13,4 GiB | 9,98 / 2,9 GiB |

Nel controllo da 93 token `UD-Q3_K_XL` si allontana dalla CPU in una sola posizione (KLD medio 0,0013): lì il router
del layer 24 ha due esperti distanti 0,000013, e GPU e CPU ne tengono uno diverso; fino a quella posizione i due
coincidono, quindi i kernel IQ3_S calcolano quello che calcola la CPU
([dati](docs/measurements/2027-01-02_qwen4-ud35/README.md)). `UD-Q4_K_XL` lascia meno di 3 GiB di RAM liberi su
un PC da 48 GB. `UD-IQ3_XXS` su CUDA non è stato misurato.

## Modalità precisa, veloce e ultra-veloce

In VRAM sta un solo insieme di pesi alla volta. Con il nome di modello `inkling-2-mini` sceglie il server
(`src/server.rs`):

```mermaid
flowchart LR
    R[richiesta] --> F{prompt + il minore tra max_tokens e 8192<br/>sta in ctx-precise?}
    F -- sì --> P[precisa: NVFP4 ufficiale<br/>in RAM gli esperti meno usati<br/>prima si comprime la KV]
    F -- no --> V{i pesi veloci stanno<br/>nella VRAM libera?}
    V -- sì --> Q[veloce: UD-IQ3_XXS<br/>tutta in VRAM<br/>contesto 204.800 se non indicato]
    V -- no --> U[ultra-veloce: UD-IQ2_XXS<br/>8,5 GB, per schede da 12 GB]
    C[conversazione già<br/>sui pesi veloci] -.resta.-> Q
```

- La KV viene compressa prima che i pesi perdano precisione: la modalità precisa usa sempre la KV compressa
  (`--kv`), e passa ai pesi veloci solo una richiesta il cui prompt più `max_tokens` (contato fino a 8.192) non sta
  nel contesto preciso (65.536 token se non indicato altro).
- Una conversazione che prosegue sui pesi veloci resta lì se ha almeno 4.096 token iniziali in comune con quella già
  caricata e il nome del modello non chiede la modalità precisa.
- Cambiare pesi libera la VRAM e carica l'altro file.
- I nomi di modello `inkling-2-mini-fast`, `inkling-2-mini-precise` e `inkling-2-mini-ultra-fast` impongono una
  modalità: qualunque nome che contiene `ultra`, `precis`, oppure `fast` / `veloc` impone quella modalità. Con
  `--mode fast` o `--mode ultra_fast` il file preciso non viene nemmeno aperto.
- **Ultra-veloce** usa UD-IQ2_XXS (8,5 GB; esperti a circa 2 bit). All'avvio Inkwell controlla la VRAM libera: se i
  pesi veloci più i buffer e 32K token di KV non ci stanno, al loro posto vanno i pesi ultra-veloci, con il contesto
  più grande che ci sta (al massimo 262.144; `--ctx-ultra-fast` lo imposta). Sulla scheda da 16 GB, con 32K token e
  la memoria mista, genera 72,5 token/s contro 70,3 della modalità veloce e usa 11,1 GiB di VRAM contro 14,6
  ([misurato con la v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md); entrambe restano nella scheda, quindi la 0.8 esegue lo stesso codice), ma è meno
  d'accordo con il riferimento: 92,3% di token più probabile uguale contro 95,9%, cioè circa una previsione su 13 è
  diversa, contro una su 25 ([qualità](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)). Si usa solo quando la chiedete o quando
  nient'altro ci sta. È stata costruita per le schede da 12 GB ma non è stata provata su una di queste.

## Contesto lungo: compressione della KV e cache su disco

La KV cresce solo negli 8 passaggi con attenzione globale per token (layer 5 e 23, e 11 e 17 in ciascuno dei tre
passaggi del loop). Gli altri 40 passaggi usano una finestra scorrevole di 1.024 token, tenuta in un anello di 1.024
posizioni più un blocco di prompt per passaggio: circa 250 MB con blocchi da 512 token e circa 500 MB con blocchi da
2.048 token (40 × (1.024 + blocco) × 4 KB).

| `--kv` | byte per token | a 49.152 token, rispetto a `f16` con gli stessi pesi ([misurato con la v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)) |
|---|---|---|
| `f16` | 32 KB | riferimento |
| `q8` | 17 KB | nessuna differenza misurabile (98,5% di token più probabile uguale) |
| `mix[:N]` | 9 KB + un anello fisso | nessuna differenza misurabile (98,4% di token più probabile uguale): gli ultimi N token (8.192 se non indicato) a 8 bit, i più vecchi a 4 bit |
| `q4` | 9 KB | ΔNLL +0,0009 (da +0,0008 a +0,0014 in 3 prove), 97,9% di token più probabile uguale |

Entrambi i formati compressi usano gruppi di 32 valori con una scala f16. La tabella degli embedding (una riga letta
per token) sta nella memoria host bloccata (pinned), e quando pesi + KV + buffer superano la VRAM gli esperti meno
usati passano nella memoria host bloccata, uno per uno ([perché proprio quelli](#quali-esperti-vanno-nella-ram));
mentre scrive, la GPU scambia un esperto scelto che sta in RAM con quello in VRAM usato meno di recente; la lettura
del prompt li copia nella VRAM una volta per layer. `INKWELL_HOST_GB` impone la quantità.

**Cache KV su disco.** Dopo ogni prompt lungo il server salva il suo stato: le righe della KV dei layer con
attenzione globale (condivise) e dei checkpoint ai confini tra messaggi (gli anelli della finestra scorrevole,
l'anello a 8 bit della KV mista e gli stati delle convoluzioni). Un prompt successivo che inizia allo stesso modo
ricarica il prefisso salvato più lungo invece di rileggerlo. Misurato dopo un riavvio
con una conversazione di 130.676 token ([ripresa](docs/measurements/2026-12-12_v0.7.4-release/results.md#resume-after-a-restart)): la prima
richiesta dopo il riavvio, ripristino dello stato dal disco compreso, ha richiesto 2,9 s con la 0.7.4, sia con la
memoria a 8 bit sia con quella a 4 bit, dove leggere il testo aveva richiesto 124,3 e 99,0 s; i file occupano 3,04 GB e 2,73 GB. Dalla 0.8 i file
hanno anche dei checksum XXH64, controllati durante la lettura (circa 0,5 s per il file da 3,04 GB, ai 6,2 GB/s misurati
su questo PC). Il 13/12/2026 la ripresa è stata rimisurata, ma quel giorno il PC leggeva lentamente i pesi dal disco
con entrambe le versioni (42 s invece di 4-29 s), quindi non è un confronto netto: avviate lo stesso pomeriggio, due prove
ciascuna, la 0.8 ha risposto dalla cache 15,2 s dopo che il server era pronto e la 0.7.4 12,4 s; le due prove non
separano i checksum dalla lettura del file ([dati](docs/measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)).

```mermaid
flowchart LR
    subgraph prompt
      A[system + file di memoria] --> B[libro / documenti] --> C[conversazione] --> D[turno nuovo]
    end
    A -.checkpoint.-> K[(kvcache/*.inkv)]
    B -.checkpoint.-> K
    C -.checkpoint.-> K
    K -- ricarica il prefisso più lungo --> E[prefill solo del turno nuovo]
```

**Sessioni (progetti).** In 16 GB entra una sola KV lunga, quindi Inkwell tiene una sessione nella VRAM e le altre su
disco. Un client può dare un nome alla sessione con l'intestazione `X-Inkwell-Session: <nome>` (da 1 a 64 lettere,
cifre, `.`, `_`, `-`), per esempio il nome del progetto. Quando arriva una richiesta di un'altra sessione, Inkwell
prima salva nella cache su disco la KV che sta nella VRAM, poi serve la richiesta nuova (dal suo stato salvato, se
c'è); senza nome succede lo stesso quando un prompt sovrascriverebbe almeno 2.048 token della KV nella VRAM. Il
salvataggio dopo un prompt lungo avviene dopo l'invio della risposta, non prima; per una sessione con nome avviene
subito solo se la richiesta ha letto almeno 16.384 token nuovi, altrimenti quando un'altra sessione prende la VRAM. Una richiesta che nel frattempo
aspetta riporta i secondi in `usage.inkwell_queue_s`, e `/v1/inkwell/profile` dice cosa sta facendo il motore
(`activity`) e quale sessione è nella VRAM (`session`). Misurato prima di questa modifica, con `main` cd4e0db
([sessioni](docs/measurements/2026-12-13_sessions/results.md)): il salvataggio richiede circa 3 s per GB (8,3 s per
116.569 token a 8 bit, un file di 2,80 GB), una ripresa 0,8-0,9 s dalla cache dei file di Windows e al massimo 5,1 s
dal disco, contro 110,3 s per rileggere il prompt. La KV si ritrova sempre dai suoi token: un nome non fa mai
riusare a Inkwell una KV calcolata su un altro testo.

**Checkpoint più piccoli (0.8.2).** Un checkpoint ora tiene solo le ultime 1.024 posizioni (la finestra) di ogni
anello della finestra scorrevole, non tutto l'anello di finestra + blocco del prompt. Misurato con il file veloce e
tre checkpoint per file ([dati](docs/measurements/2026-12-21_ckpt-ring/results.md#4-size-and-time-on-disk-rawsizes-scriptssessionspy-scriptssizes_tablepy)):
a 116.569 token il file passa da 2,80 a 2,54 GB con la memoria a 8 bit e da 2,60 a 1,59 GB con quella a 4 bit; con
la memoria a 4 bit il salvataggio richiede 4,5 s invece di 7,3 s e la lettura del file a freddo 2,9 s invece di 4,7 s.
Un file scritto con un blocco del prompt ora si carica anche in un motore che legge i prompt con un altro. I file della
0.8.1 e precedenti non corrispondono al nuovo formato: vengono saltati e il prompt viene riletto (nessun errore).

## Console didattica

Aprite `http://127.0.0.1:8085/console` (o il link **Console** in alto nella chat) per vedere come lavora il motore
mentre risponde. Serve a capire come funziona un modello a esperti (mixture of experts), non solo a tenerlo
d'occhio.

![La console didattica: il percorso di un token, la mappa del routing, memoria e scheda video](docs/console.png)

Nell'immagine: Inkwell 0.7 in modalità precisa con un contesto di 64K, token per token senza pausa. I segni arancioni
sulla mappa sono gli esperti tenuti in RAM.

- **Il percorso di un token.** Ogni token fa 48 passaggi: i layer 0-5, i layer 6-17 tre volte (il loop), poi i
  18-23. Sono segnati i passaggi con attenzione globale e quelli con alcuni esperti in RAM; in modalità token per token
  sotto ogni passaggio compaiono gli 8 esperti scelti.
- **Mappa del routing.** Una riga per passaggio, una colonna per esperto (128): quante volte il router ha scelto
  ciascun esperto, nell'ultima richiesta o dall'ultimo azzeramento, separando prefill e generazione. Ogni esperto
  tenuto in RAM è segnato, così si vede quanto spesso il router lo sceglie.
- **Token per token.** La generazione viene rallentata di proposito (una pausa da 0 a 2 s, a scelta) per poterla
  seguire con gli occhi. Cliccando un token si vedono gli esperti di ogni passaggio e i cinque token successivi tra
  cui il modello stava scegliendo, con le probabilità.
- **Prefill e generazione**, con i token/s e una stima della banda di memoria usata, rispetto a 420 GB/s (su questa
  scheda sono stati misurati 423-429 GB/s, [misura 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md)).
- **Memoria**: la VRAM divisa tra pesi, cache KV e altri programmi; gli esperti in RAM e il traffico PCIe che
  causano.
- **Scheda video**: carico, potenza, temperatura, frequenze e PCIe, letti dal driver (NVML, caricato la prima volta
  che una console chiede i dati).

**Costo.** I kernel che registrano il routing entrano nei grafi CUDA solo mentre una console interroga il server
(negli ultimi 5 s); i grafi vengono registrati di nuovo tra una richiesta e l'altra, quindi il routing compare dalla
richiesta successiva all'apertura della pagina. Le cinque alternative di ogni token si calcolano solo nella modalità
token per token. Dopo 30 s senza mouse né tastiera la pagina va in pausa e smette di interrogare il server (il
pulsante Riprendi la riattiva). Con la console chiusa non cambia nulla, e non si applica nemmeno la pausa tra i token.
Misurato in modalità precisa con un prompt di 929 token e 256 token generati, mediana di 3 richieste
(0.8.1, [costo della console](docs/measurements/2026-12-21_v0.8.1-readme/results.md#console-cost)): console chiusa 75,0 token/s, aperta in modalità
cumulativa 73,9 (−1,5%), aperta in modalità token per token senza pausa 71,5 (−4,7%).
Sul Mac (M5 Pro, modalità veloce, prompt di 1.342 token, 256 token, mediana di 3,
[misure](docs/measurements/2026-12-13_v0.8-mac-m5/results.md#5-console-on-the-mac-60)): console chiusa 44,68 token/s,
aperta in modalità cumulativa 44,46 (−0,5%), aperta in modalità token per token senza pausa 43,86 (−1,8%).

## Riferimento

### Comandi

| comando | cosa fa |
|---|---|
| `inkwell serve` | server HTTP: web GUI, API OpenAI, Ollama e Anthropic, modalità automatiche, cache della KV su disco |
| `inkwell chat` | chat interattiva nel terminale |
| `inkwell gen --prompt TESTO` | una risposta, con i tempi |
| `inkwell tokenize TESTO` | id dei token |

Opzioni di `serve`:

| opzione | default | significato |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8085` | indirizzo di ascolto; un indirizzo che non è di loopback (`0.0.0.0`, un indirizzo della rete locale) richiede `--api-key` ([accesso da altre macchine](#accesso-da-altre-macchine)) |
| `--api-key` | nessuna (o `INKWELL_API_KEY`) | chiave che i client mandano come `Authorization: Bearer CHIAVE` o `x-api-key: CHIAVE`; almeno 16 caratteri; con una chiave ogni richiesta deve averla, anche da questa macchina |
| `--local-no-key` | spento | con `--api-key`: i programmi di questa macchina non hanno bisogno della chiave (non con un proxy o un tunnel sulla macchina) |
| `--cors-origin` | nessuna | origini web ammesse oltre alle pagine del server, separate da virgole (`*`: qualunque) |
| `--allowed-host` | nessuno | nomi accettati nell'header `Host` delle richieste senza chiave, oltre a `localhost` e agli indirizzi IP |
| `--max-body-mb` | `32` | corpo massimo di una richiesta; oltre si riceve 413 |
| `--model` | IQ3_XXS trovata da sola | pesi della modalità veloce |
| `--model-precise` | NVFP4 ufficiale trovata da sola, altrimenti Q4_K_XL | pesi della modalità precisa (se manca: solo veloce) |
| `--model-ultra-fast` | IQ2_XXS trovata da sola | pesi della modalità ultra-veloce (usati se quelli veloci non ci stanno) |
| `--mode` | `auto` | `auto`, `fast`, `precise` o `ultra_fast` |
| `--ctx` | `204800` | contesto della modalità veloce, in token; `auto`: il più grande che lascia tutti i pesi in VRAM (al massimo 262144) |
| `--ctx-precise` | `65536` | contesto della modalità precisa; `auto` come sopra (65536 se i pesi non stanno comunque in VRAM) |
| `--ctx-ultra-fast` | quello che ci sta, al massimo 262144 | contesto della modalità ultra-veloce; `auto` lo calcola con la formula del motore |
| `--kv` | `mix` | formato della KV: `f16`, `q8`, `q4`, `mix[:N]` |
| `--effort` | `medium` | livello di ragionamento predefinito: `none`, `minimal`, `low`, `medium`, `high`, `max` (o `xhigh`, uguale) o 0-0,99 |
| `--max-tokens` | `32768` | lunghezza della risposta quando la richiesta non indica `max_tokens` (prima: tutto il contesto) |
| `--loop-guard` | `30:20` | ferma la generazione quando una sequenza di 30 token è tornata 20 volte nel ragionamento, o 40 volte nella risposta (`off` lo spegne); per singola richiesta: `inkwell_loop_guard` |
| `--kv-cache-dir` | `kvcache` | cartella della cache della KV su disco |
| `--kv-cache-gb` | `40` | spazio massimo della cache (si cancellano prima i file usati meno di recente); `0` la disattiva |
| `--kv-cache-min` | `8192` | i prompt più corti non vengono salvati |
| `--sessions-keep` | `3` | sessioni con nome usate per ultime i cui file la cache tiene prima degli altri: quando è piena se ne vanno prima i file anonimi, poi le altre sessioni, dalla usata meno di recente; mai le sessioni fissate |
| `--profile` | `inkwell-profile.json` | profilo misurato servito agli harness (vedi [Per chi scrive harness](#per-chi-scrive-harness)) |

Opzioni di `chat` e `gen`: `--model`, `--ctx` (default 32768), `--kv` (default `mix`), `--temp` (default 1,0;
0 = greedy), `--top-p` (1,0), `--seed`, `--effort` (0,9 se non indicato: un numero da 0 a 0,99, oppure un nome come in `serve`), `--think` (mostra il ragionamento), `--system TESTO`
(chat), `--prompt TESTO` e `--n` (massimo di token generati, gen).

Comandi di sviluppo (vedi `src/main.rs`): `ppl` (perplexity teacher-forced su un corpus, con accordo top-1
rispetto a un riferimento salvato; opzioni `--model`, `--corpus`, `--n`, `--kv`, `--save`, `--ref`), `niah` (ago nel
pagliaio; opzioni `--ctx`, `--depths`, `--kv`, `--effort`), `matrix` (velocità e memoria di una configurazione),
`bench`, `dbench`, `profile`, `pprof` (tempi per kernel di un blocco di prompt), `vbench`, `specbench`, `gpu-check` e
`pcheck` (GPU contro la reference CPU), `ref` (reference CPU), `inspect`, `dequant`, `dequant-raw`. Su macOS anche
`metal-test`, `metal-gen`, `metal-prefill` e `metal-ppl` ([macOS](#macos-apple-silicon)).

### Accesso da altre macchine

Di default Inkwell ascolta su `127.0.0.1` e lo raggiunge solo questa macchina. Per usarlo dalla rete locale (un agente
su un altro PC, un telefono) fatelo ascoltare sulla rete e dategli una chiave; senza chiave non parte:

```
openssl rand -hex 24          # una volta: una chiave casuale
inkwell serve --host 0.0.0.0 --api-key CHIAVE
```

I client mandano la chiave come `Authorization: Bearer CHIAVE` (client OpenAI e Ollama: è il loro campo "API key") o
come `x-api-key: CHIAVE` (Anthropic); per Inkpen impostate `INKWELL_API_KEY=CHIAVE` nell'ambiente di pi. La GUI e la
console la chiedono la prima volta che l'API risponde 401 e la tengono nel browser.

- **Con una chiave, ogni richiesta deve averla, anche quelle da questa macchina.** Dietro un reverse proxy o un tunnel
  sulla stessa macchina (nginx, cloudflared, ngrok, `ssh -R`) ogni client di internet arriva a Inkwell da 127.0.0.1, e
  niente nella richiesta lo distingue da un programma locale. Su una macchina senza proxy né tunnel, `--local-no-key`
  fa entrare di nuovo senza chiave i programmi di questa macchina. Una richiesta che dichiara di essere stata inoltrata
  (`X-Forwarded-For`, `Forwarded`, `Via`, `X-Real-IP`, `CF-Connecting-IP`...) ha sempre bisogno della chiave.
- **Senza chiave** (Inkwell in ascolto su `127.0.0.1`) risponde solo a questa macchina, e solo con un `Host` che sia
  `localhost` o un indirizzo IP (`--allowed-host` aggiunge dei nomi): un sito il cui nome punta a 127.0.0.1 (DNS
  rebinding) viene rifiutato.
- **Pagine web**: una richiesta che porta un `Origin` è accettata solo dalle pagine di Inkwell stesso o dalle origini
  date con `--cors-origin`; qualunque altra pagina viene rifiutata prima che il server faccia qualcosa.
  `--cors-origin '*'` è accettato solo insieme a una chiave.
- **Limiti**: al massimo 64 richieste aperte insieme (oltre: 503), un corpo di al massimo 32 MB (`--max-body-mb`, oltre:
  413).
- **Cosa resta scoperto**: la libreria HTTP (tiny_http) dà un thread a ogni connessione e legge la riga della richiesta
  e le intestazioni senza limiti di tempo né di dimensione, prima che Inkwell le veda. La chiave viaggia in chiaro su
  HTTP. Per esporre Inkwell a internet mettete davanti un reverse proxy con TLS, timeout e limiti di connessioni, e
  tenete la chiave (senza `--local-no-key`).

### Endpoint HTTP

| endpoint | note |
|---|---|
| `GET /` | web GUI |
| `POST /v1/chat/completions` | OpenAI Chat Completions: streaming (SSE), tool, `reasoning_effort`, `reasoning_content`, `stop`, `seed`, `stream_options.include_usage` |
| `GET /v1/models` | `inkling-2-mini` (automatico), `inkling-2-mini-fast`, `inkling-2-mini-precise`, `inkling-2-mini-ultra-fast` |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages (per Claude Code): streaming SSE, `thinking`, `tool_use` / `tool_result`; solo testo |
| `POST /api/chat`, `POST /api/generate` | Ollama: streaming NDJSON, `think`, `tools`, `options.temperature / top_p / seed / num_predict / stop` |
| `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `GET /api/version` | metadati Ollama |
| `GET /v1/inkwell/profile` | profilo misurato e stato attuale, per gli harness |
| `GET /v1/inkwell/sessions` | sessioni con nome della cache su disco: file, byte, token, ultimo uso, fissata, protetta, nella VRAM |
| `POST /v1/inkwell/sessions/{nome}/suspend` | salva subito quella sessione, se è quella nella VRAM (per esempio prima di chiudere il client) |
| `POST /v1/inkwell/sessions/{nome}/pin` | `{"pinned": true}` tiene i suoi file qualunque cosa decida la pulizia; `false` li libera |
| `DELETE /v1/inkwell/sessions/{nome}` | cancella i file di quella sessione |
| `GET /console` | la [console didattica](#console-didattica) |
| `GET /v1/inkwell/telemetry?since=N` | tutto ciò che la console disegna, in JSON; solo i token successivi a `N` |
| `POST /v1/inkwell/console` | `{"mode": "cumulative" \| "token", "delay_ms": 400, "reset": true}` |

### Variabili d'ambiente

| variabile | significato |
|---|---|
| `INKWELL_MODEL`, `INKWELL_MODEL_PRECISE`, `INKWELL_MODEL_ULTRA_FAST`, `INKWELL_CORPUS` | percorsi predefiniti (vedi [dove Inkwell cerca i pesi](#dove-inkwell-cerca-i-pesi)) |
| `INKWELL_KV` | formato della KV dei comandi di sviluppo (`f16` se non indicato); `serve`, `chat` e `gen` usano invece `--kv` |
| `INKWELL_PT` | impone il blocco del prompt (512, 1.024 o 2.048 token; se non indicato, il più grande che sta nella VRAM libera; con `INKWELL_LOAN=1` ed esperti in RAM, 1.024) |
| `INKWELL_LOAN` | `1`: presta agli esperti in RAM i buffer della lettura del prompt mentre si generano i token, e legge i prompt a blocchi di 1.024 token (CUDA, 0.8.2, spento se non indicato). File preciso, memoria a 8 bit, 32K: prompt 1.315 → 1.516 token/s, generazione 61,6 → 62,2, turni corti non più lenti, ma durante la lettura di un prompt qualche esperto in più resta in RAM ([dati](docs/measurements/2026-12-21_prompt-loan-small/results.md)). `INKWELL_LOAN_FILL=1` riempie i posti prestati tutti insieme, `INKWELL_LOAN_SMALL` fissa il blocco più grande che li lascia agli esperti (256) |
| `INKWELL_HOST_GB` | forza questi GB di esperti nella RAM della CPU |
| `INKWELL_EXPERT_PROFILE` | file con la frequenza d'uso degli esperti, che decide quali vanno nella RAM della CPU al caricamento; `off` ci mette tensori di esperti interi, come faceva la v0.6 (se non indicato: il profilo incluso nel programma, `profiles/inkling-2-mini-experts.json`) |
| `INKWELL_EXPERT_PREFILL_WEIGHT` | peso della lettura del prompt in quella scelta (4 se non indicato) |
| `INKWELL_STAGE_MB` | dimensione di ciascuno dei due buffer in VRAM in cui la lettura del prompt copia gli esperti in RAM (128 se non indicato; 0 = senza limite) |
| `INKWELL_NO_STAGE_EXPERTS` | niente copia: anche la lettura del prompt legge gli esperti in RAM via PCIe, come la generazione |
| `INKWELL_NO_ELASTIC` | niente posti elastici per gli esperti (CUDA, 0.8.1): se non indicato, con esperti in RAM, la parte della cache KV che la conversazione non ha ancora raggiunto tiene copie degli esperti in RAM più usati, che escono man mano che il contesto cresce. `INKWELL_ELASTIC_LOG=1` stampa ogni cambio |
| `INKWELL_NO_EXPERT_LRU` | lascia ogni esperto dove l'ha messo il profilo al caricamento. Se non indicato (CUDA), la GPU gestisce i posti degli esperti in VRAM come una cache: mentre scrive, un esperto scelto che sta nella RAM prende il posto di quello in VRAM usato meno di recente |
| `INKWELL_EMBED_GPU` | tiene la tabella degli embedding in VRAM |
| `INKWELL_CUDA_LIB_DIR` | cartella di `nvrtc64_130_0.dll` (Windows) o `libnvrtc.so.13` (Linux) |
| `INKWELL_METAL_PT` | macOS: blocco di prompt, da 16 a 2.048 token (se non indicato: il più grande tra 2.048, 1.024 e 512 che entra accanto al contesto, lasciando 1 GiB) |
| `INKWELL_METAL_GEMV_R`, `INKWELL_METAL_GEMV_TG` | macOS: righe di un prodotto matrice-vettore per simdgroup (1, 2 o 4; 2 se non indicato) e i threadgroup a cui punta (512 se non indicato); `1` e `256` sono i kernel della v0.7.2 |
| `INKWELL_METAL_FLUSH` | macOS: quando il lavoro di un token parte verso la GPU mentre lo si sta ancora preparando: se non indicato dopo il secondo strato, `1` dopo ogni strato, `0` solo alla fine (v0.7.2) |
| `INKWELL_METAL_PROFILE` | macOS: `metal-gen` e `metal-prefill` misurano il tempo di ogni kernel (più lento: ogni kernel gira da solo); `profile` e `pprof` lo fanno sempre |
| `INKWELL_METAL_PROF` | macOS: come il profilo misura i kernel: se non indicato con i timestamp della GPU all'inizio e alla fine di un encoder per kernel, `cb` un command buffer per kernel (prima della 0.8: aggiunge a ogni kernel il costo di un command buffer) |
| `INKWELL_METAL_ATTN_T` | macOS, M5 e successivi: l'attenzione dei prompt gira sulle unità di matrice di Metal 4 con operandi f32 (`gemmt_attn_b`), il default dalla 0.8 (prompt di 32.000 token +11%, [misure](docs/measurements/2026-12-13_v0.8-mac-m5/results.md)); `0` usa `attn_mma_b` come prima |
| `INKWELL_METAL_ICB` | macOS: `1` prepara una volta sola i kernel di un token (indirect command buffer) e li ripete per ogni token, come fa il grafo CUDA; spento se non indicato: sul M5 Pro scrive l'1-2% più lento con la stessa NLL ([misure](docs/measurements/2026-12-13_v0.8-mac-m5/results.md)) |
| `INKWELL_METAL_GEMVS` | macOS: `1` accende il prodotto matrice-vettore per le matrici corte (scrittura circa 2% più veloce, perplessità un token alla volta 3,8872 invece di 3,8796) |
| altre variabili `INKWELL_METAL_*` in `src/metal/` | macOS: percorsi di codice precedenti, tenuti per confronti e controlli |
| `INKWELL_CTX` | contesto del comando `bench` |
| `INKWELL_SKIP=k1,k2` | salta questi kernel (misure per ablazione: i risultati diventano spazzatura) |
| `INKWELL_NO_GRAPH`, `INKWELL_NO_PGRAPH`, `INKWELL_NO_PDL` | disattivano il graph della generazione, i graph dei blocchi piccoli, il programmatic dependent launch |
| `INKWELL_NO_GEMVT`, `INKWELL_NO_STAGE`, `INKWELL_RPC` | GEMV per blocchi piccoli disattivata, staging delle righe degli esperti disattivato, righe per CTA |
| `INKWELL_Q8_DENSE`, `INKWELL_ATTN_V1`, `INKWELL_ATTN_NO_TC`, `INKWELL_ATTN_B_OLD`, `INKWELL_SAMPLE_V1`, `INKWELL_V1`, `INKWELL_SEQ_PREFILL` | percorsi di codice precedenti, tenuti per i confronti |
| `INKWELL_GEMM_F32`, `INKWELL_NO_SPLITK`, `INKWELL_QBN_E`, `INKWELL_QBN_D` | lettura del prompt: la GEMM in float della 0.3 invece dei tensor core int8, niente split-K per le matrici piccole (dalla 0.8.2 non serve per avere risultati ripetibili: le somme divise vengono sommate in un ordine fisso), righe di attivazioni per tile (esperti, dense) |
| `INKWELL_KBENCH`, `INKWELL_PPROF` | micro-benchmark dei kernel in `profile` / `vbench` |
| altre variabili `INKWELL_*` in `src/` | interruttori di sviluppo e di misura (ablazioni, varianti dei kernel); non servono nell'uso normale |

## Per chi scrive harness

`GET /v1/inkwell/profile` restituisce la versione di Inkwell (`version`, anche in `/health` e nella console), la modalità attuale, i contesti di ogni modalità, il formato della KV, i file
della cache su disco, le velocità e i costi misurati di ogni modalità su questa macchina (da `--profile`) e le regole
qui sotto. `vram` contiene il piano fatto all'avvio: la VRAM libera e, per ogni modalità, il contesto, se con quel
contesto tutti i pesi restano in VRAM, e il contesto più grande che lo permette per ogni blocco di lettura del prompt
(2.048, 1.024 e 512 token). `engine` contiene quello che il motore caricato ha ottenuto davvero: contesto, blocco di
lettura e GiB di esperti in RAM. Un contesto riservato non costa velocità finché tutti i pesi sono in VRAM (a
rallentare la generazione sono i token che contiene), quindi un harness può prendere il contesto così com'è e
scegliere solo quando compattare.

`--ctx auto` chiede il più grande di quei contesti. Misurato sulla scheda da 16 GB
([docs/measurements/2026-12-09_ctx-auto](docs/measurements/2026-12-09_ctx-auto/results.md), v0.7.0; il piano non è cambiato fino alla 0.8): 156.672 token per la
modalità veloce con la KV a 8 bit (163.840 manda già 18 esperti in RAM), 262.144 con la KV mista e per la modalità
ultra-veloce; nella modalità precisa nessun contesto lascia tutti i pesi in VRAM, quindi `auto` dà 65.536. `auto`
dimensiona il contesto per blocchi di lettura da 512 token, e i blocchi più piccoli leggono il prompt più lentamente:
con i pesi veloci e 8 bit, un prompt di 98.304 token viene letto a 1.231 token/s in blocchi da 512 e a 1.451 in blocchi
da 1.024 (la generazione è 57,1 token/s con entrambi). `INKWELL_PT=1024` insieme a `--ctx auto` dà invece il contesto
più grande per il blocco da 1.024 (131.072 token a 8 bit).

**Cosa cambia dalla v0.7 in poi per un harness.** Un agente legge token nuovi a ogni giro (risultati degli strumenti, file,
il riassunto dopo una compattazione), quindi la lettura del prompt conta quanto la generazione. In modalità precisa la
v0.7 legge i prompt 1,5-1,8 volte più in fretta della v0.6 con gli stessi pesi, e dalla 0.7.4 (quindi anche nella 0.8) genera più in fretta ogni
volta che ci sono esperti nella RAM: 59,8 token/s a 32K, 42,4 a 128K e 50,7 su un libro di 99.206 token, con la
memoria a 8 bit (0.8.1, [dati](docs/measurements/2026-12-21_v0.8.1-readme/results.md)). Dalla 0.8.1 la parte non usata della KV tiene anche copie degli
esperti in RAM, quindi anche la lettura del prompt è più veloce. Come è stato misurato, e un caso reale in cui Claude affida pezzi di
un compito di programmazione a pi con Inkwell, sono nel
[capitolo 8 della storia](docs/storia.md#8-la-07-gli-esperti-che-servono-di-più-restano-sulla-scheda). La lezione di
quel caso: pezzi da 1-3 file, ciascuno con i suoi test e le righe di documentazione necessarie, sono stati completati
con tutti i test verdi; lo stesso compito dato intero non è arrivato in fondo.

1. Mettere prima il contenuto stabile (system prompt, file di memoria, il libro) e aggiungere i turni nuovi in fondo:
   il prefisso viene riusato dalla VRAM o dal disco.
2. Non modificare né riordinare i messaggi precedenti: invalida la cache dal primo cambiamento in poi.
3. Usare `inkling-2-mini` e lasciare al server la scelta dei pesi; restare sotto il contesto della modalità precisa
   quando conta la precisione.
4. Un turno successivo legge solo i suoi token nuovi; pianificare la compattazione con le velocità di prefill del
   profilo.
5. Il `generation_config.json` del modello imposta la temperatura 1,0; il top_p predefinito di Inkwell è 1,0.

**Gestire le conversazioni lunghe.** La cache aiuta solo finché l'inizio del prompt resta identico byte per byte: se
si modifica o si riassume un messaggio vecchio, tutto ciò che viene dopo va riletto.

- Quando la conversazione va compattata, tenete intatti il system prompt e i primi messaggi e riassumete solo il
  blocco centrale; i turni nuovi restano in fondo.
- Tenete le decisioni prese in chat (stile, perimetro, nomi, cose da evitare) in un blocco di regole fisse subito dopo
  il system prompt, che sopravvive a ogni compattazione. Un harness può offrire al modello uno strumento come
  `salva_regola`, con la conferma dell'utente, per registrarle.
- Una regola nuova può stare all'inizio in fondo alla conversazione (costa poco: non si rilegge niente) e passare nel
  blocco delle regole alla compattazione successiva, quando il blocco centrale viene riletto comunque. Aggiungetela
  in coda al blocco invece di riscriverlo: tutto ciò che viene prima del primo cambiamento mantiene la sua cache.
- Convertite le pagine web da HTML a Markdown prima di passarle al modello: i tag spariscono, quindi lo stesso testo
  occupa meno token.

**Checkpoint su richiesta.** Inkwell salva uno stato ripristinabile alla fine di un prompt lungo e ad alcuni confini
tra messaggi, ma un harness sa meglio dove la conversazione verrà tagliata. Mettete `"cache_control": {"type":
"ephemeral"}` su un messaggio (API OpenAI e Ollama), o su un blocco di contenuto o un tool (API Anthropic, come fa già
Claude Code), e Inkwell tiene lo stato subito dopo quel messaggio, in memoria e su disco. La risposta elenca le
posizioni che ne hanno uno in `usage.inkwell_checkpoints` (`inkwell_checkpoints` nelle risposte Ollama). Al massimo 4
segni per richiesta; un segno dentro una parte già in cache ma senza stato salvato viene riletto una volta per crearlo (se questo
vuol dire rileggere al massimo 8.192 token).
Segnate la fine di ciò che terrete quando compattate: il prompt successivo che inizia allo stesso modo riparte da lì.

**Che cosa è successo in un loop.** Quando la guardia dei loop ferma una generazione, il client vede un normale stop
per lunghezza e `usage.inkwell_stop_reason: "loop"`. `usage.inkwell_loop` (`inkwell_loop` nelle risposte Ollama) dice
il resto:

```json
"inkwell_loop": {
  "part": "answer",
  "fragment": "The quick brown fox jumps over the lazy dog.\nThe quick brown fox jumps over the lazy dog.\nThe quick brown ",
  "repeats": 40,
  "started_at_token": 299,
  "stopped_at_token": 835,
  "last_coherent": "",
  "tokens": {"prompt": 44, "cached": 0, "generated": 835, "max_context": 32768},
  "settings": {"mode": "fast", "reasoning_effort": "none", "temperature": 0.0, "top_p": 1.0,
               "loop_guard": {"ngram": 30, "thinking": 20, "answer": 40}}
}
```

- `part` è `thinking` (ragionamento) o `answer` (risposta); `fragment` è la sequenza ripetuta e `repeats` quante volte
  è stata vista.
- `started_at_token` e `stopped_at_token` contano i token generati a partire da 1, ragionamento compreso: la
  differenza è quanto è costato il loop.
- `last_coherent` contiene fino a 200 caratteri scritti in quella parte subito prima del loop: è vuoto quando la parte
  comincia con il loop, come qui.
- `tokens` e `settings` sono quelli usati davvero dalla richiesta, valori predefiniti compresi. `reasoning_effort` è
  un nome, o un numero quando non corrisponde a nessun nome; `loop_guard` è `null` quando la guardia è spenta.

Ogni altra risposta ha lo stesso oggetto con `fragment`, `last_coherent` e le due posizioni a `null`; `repeats` è
allora il conteggio più alto visto (1: niente è tornato; 0: meno token di una sequenza) e `part` dove è stato visto.
Per sapere se c'è stato un loop guardate `fragment`, non `part`. In streaming l'oggetto è nell'ultimo chunk o evento
con l'usage; su `/v1/chat/completions` va chiesto con `"stream_options": {"include_usage": true}`. Il testo di un loop
nel ragionamento c'è anche quando il client non ha chiesto di vedere il ragionamento.

**Le richieste a margine non costano.** Una richiesta che si stacca dalla conversazione e poi viene scartata (una
domanda "a proposito", un riassunto) prima non lasciava niente da cui ripartire, e il turno dopo rileggeva tutto.
Ora Inkwell tiene lo stato subito prima dell'ultimo messaggio di ogni prompt, che è proprio dove una richiesta così
si stacca: il turno successivo della conversazione principale riparte da lì (`"side_branches": true` nel profilo).

Un profilo di esempio, misurato sulla macchina descritta sopra, è in
[docs/inkwell-profile.example.json](docs/inkwell-profile.example.json): copiatelo in `inkwell-profile.json` accanto
all'eseguibile (o passate `--profile`) dopo aver misurato la vostra macchina.

## Perché è preciso e veloce

Questa sezione spiega con parole semplici le idee su cui si basa Inkwell. L'architettura è in
[Come funziona](#come-funziona), le misure in [Benchmark](#benchmark).

### Velocità: scrivere testo è limitato dalle letture in memoria

Per scrivere un token la scheda deve leggere i pesi degli esperti scelti dal router, i pesi comuni a tutti i token e
la memoria della conversazione (la cache KV) dei layer globali. I calcoli su quei numeri costano poco rispetto a
leggerli. Questa scheda legge la sua memoria a 423-429 GB/s
([misura 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); la scheda tecnica dice 448 GB/s,
[TechPowerUp](https://www.techpowerup.com/gpu-specs/geforce-rtx-5060-ti-16-gb.c4246)), quindi meno byte legge un
token, più in fretta viene scritto. Quanti byte legge un token è stato misurato con Nsight Compute durante il lavoro
sulla 0.6: vedi [la storia, capitolo 7](docs/storia.md#7-la-06-ogni-parte-del-token-e-cosa-non-ha-funzionato). La velocità viene da tre cose:

- **Leggere meno.** I pesi sono salvati in formati compatti (2-4 bit per valore) ed espansi solo dentro il chip,
  proprio dove servono. Anche la memoria della conversazione è compressa.
- **Leggere una volta sola.** Più passi che leggerebbero e scriverebbero ciascuno la memoria sono uniti in un passo
  solo (un *kernel fuso*): per esempio mescolare i layer precedenti, normalizzare e proiettare.
- **Non aspettare.** Tutto il calcolo di un token viene registrato una volta come grafo CUDA e poi rieseguito; il
  token successivo viene scelto sulla scheda e resta lì, quindi tra un token e l'altro la scheda non aspetta il
  processore.

Leggere un prompt è diverso: tutti i suoi token vengono elaborati insieme, quindi ogni peso letto dalla memoria serve
a molti token e il limite diventa il calcolo. Inkwell trasforma i pesi compressi in interi a 8 bit dentro il chip e li
moltiplica sui tensor core della scheda. In modalità veloce legge i prompt da 1,19 a 1,39 volte più in fretta della
build di llama.cpp più veloce tra quelle misurate, da 32K a 256K token (a pari bit). In modalità precisa una parte
degli esperti sta nella RAM: Inkwell li copia nella scheda in blocco mentre legge un prompt, e legge 32K token di
codice sorgente a 1.317 token/s contro 1.407 della build di llama.cpp di Unsloth e 1.146 di quella ufficiale
([Misurato contro llama.cpp](#misurato-contro-llamacpp)). La cache su disco evita di leggere due volte lo stesso testo: un libro o un
system prompt lungo si legge una volta e poi si ripristina dal disco.

### Precisione: da dove vengono gli errori e come Inkwell li limita

Ogni compressione arrotonda i numeri. La perdita si misura con due numeri, sempre rispetto al file Unsloth più grande
(UD-Q8_K_XL, 8 bit) con la memoria a 16 bit, su 32.768 token dei sorgenti di llama.cpp
([qualità](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)):

- **stesso token top-1**: quanto spesso il modello compresso sceglierebbe lo stesso token successivo del riferimento;
- **ΔNLL**: quanto il modello compresso è più "sorpreso" dal testo vero, in media, in nat per token. +0,001 vuol dire
  circa lo 0,1% di perplessità in più (e^0,001 ≈ 1,001).

Le scelte di Inkwell:

1. **Usare il formato in cui il modello è stato pubblicato.** Gli esperti di Inkling-2-Mini sono pubblicati in
   NVFP4 (layer 0-19), un formato a 4 bit con una scala ogni 16 valori. Inkwell esegue NVFP4 direttamente, quindi il
   file preciso tiene quegli esperti bit per bit ([docs/official-nvfp4.md](docs/official-nvfp4.md)). Con la memoria
   a 16 bit: file preciso 97,25% di token top-1 uguale e +0,0019; il file veloce a 3 bit 95,92% e +0,0061; il file
   ultra-veloce a 2 bit 92,21% e +0,0263 ([qualità](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)). Tre prove del file preciso con la memoria a
   8 bit hanno dato 97,25-97,32% e da +0,0008 a +0,0016, quindi le differenze più piccole di circa 0,001 non sono
   differenze.
2. **Comprimere la memoria prima dei pesi.** A 49.152 token la memoria a 8 bit e quella mista non mostrano differenze
   misurabili rispetto alla memoria a 16 bit, e quella a 4 bit costa +0,0009 (da +0,0008 a +0,0014 in tre prove,
   [misurato con la v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)); il file veloce costa
   +0,0042 più di quello preciso (0,0061 − 0,0019, con la memoria a 16 bit). Per questo la modalità automatica tiene i pesi precisi e comprime prima la KV;
   passa a pesi più piccoli solo quando la conversazione non ci sta più.
3. **Tenere il passato recente a 8 bit.** Nella memoria mista gli ultimi 8.192 token restano a 8 bit; solo i più
   vecchi passano a 4 bit.
4. **Comprimere solo ciò che cresce.** Dei 48 passaggi per token, 40 guardano solo gli ultimi 1.024 token. Solo 8
   passaggi tengono tutta la conversazione, quindi 262.144 token con la memoria a 4 bit occupano 262.144 × 9.216 byte
   = 2,4 GB.
5. **Somme a 32 bit.** Le somme vengono accumulate in virgola mobile a 32 bit. Ogni kernel è confrontato con
   un'implementazione CPU semplice del modello (`src/model.rs`): su un prompt di prova di 25 token la divergenza KL
   mediana tra le due è 0,0012 per token in generazione, e 0,014 alla fine di una lettura del prompt a blocchi
   (misurato con la v0.6.0, [misura 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); non ripetuto con la 0.7.x).
6. **Lo stesso stato, non uno nuovo.** La cache su disco salva lo stato esatto dopo un prompt lungo. Ripristinarlo dà
   al modello la stessa memoria che aveva, invece di ricalcolarla.
7. **Spostare i pesi, non cambiarli.** Quando i pesi precisi non stanno nella VRAM, alcuni esperti restano nella RAM
   del PC, ma sono gli stessi byte: con la riduzione split-K spenta (`INKWELL_NO_SPLITK=1`, che fa le somme in un
   ordine fisso) i numeri di qualità della 0.8 (misurati con il codice della 0.7.4), con la cache che sposta gli esperti, sono identici a quelli della
   0.6, cifra per cifra (97,32% e +0,00125 con la memoria a 16 bit, due prove; [qualità](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)).
   Dalla 0.8.2 le somme divise vengono sommate in un ordine fisso anche con lo split-K acceso, quindi due prove danno
   gli stessi byte con le impostazioni normali ([dati](docs/measurements/2026-12-21_splitk/results.md)).

### Quali esperti vanno nella RAM

Il file preciso pesa 15,6 GB e la scheda ne ha 16, da dividere con la cache KV e con i buffer di lavoro: con 32K token
e la memoria a 8 bit 1,64 GiB di esperti (392) non ci stanno. Aspettano nella memoria del PC (RAM), che la scheda raggiunge attraverso il bus
PCIe. Quel bus è molto più lento della memoria della scheda: circa 13-14 GB/s su questo PC
([misura I](docs/measurements/2026-12-09_v0.7-stage-experts/results.md#1-bandwidth-inkwell-profile-inkwell_kbench1-inkwell_kvq8-rawbw)), contro 423-429 GB/s. Con la
v0.6 ogni GiB in RAM costava circa 5 ms per token generato
([misura A](docs/measurements/2026-12-08_v0.6-v07pre/A-host-gb/results.md)). La velocità dipende da due domande:
quali esperti vanno in RAM, e come la scheda li legge.

**Quali.** In ogni layer il modello sceglie 8 dei suoi 128 esperti per ogni token, e non li sceglie in modo uniforme.
In 48 richieste di 8 tipi (codice in tre linguaggi, scrittura di un corso, analisi di documenti, tabelle di dati,
inglese tecnico, uso di strumenti), l'11% degli esperti meno usati ha ricevuto circa l'1% delle scelte
([misura F](docs/measurements/2026-12-08_v0.6-v07pre/F-tasks/analysis.md)). Fino alla v0.6 Inkwell mandava in RAM
layer interi, quindi un esperto usato di rado e uno molto usato finivano insieme. Dalla v0.7 manda singoli esperti,
prima quelli che costano meno. Un profilo incluso nel programma (`profiles/inkling-2-mini-experts.json`) conta quante
volte è stato scelto ogni esperto; il costo di un esperto per byte è quante volte viene scelto per ogni token generato
più un termine per la lettura del prompt, spiegato sotto. Pensate a una piccola biblioteca: i libri chiesti ogni giorno
restano sul bancone, quelli che nessuno chiede vanno in magazzino, uno per uno, invece di interi scaffali.

**Il loop rende alcuni esperti tre volte più cari.** Inkling-2-Mini percorre i layer 6-17 tre volte per ogni token.
Quando legge un prompt, un blocco di 512 token usa quasi tutti i 128 esperti di ogni layer, quindi un esperto in RAM in
uno di quei layer attraversa il bus tre volte per blocco, anche se la generazione lo sceglie di rado. Per questo il
costo per byte aggiunge `INKWELL_EXPERT_PREFILL_WEIGHT` (4 se non indicato, il migliore tra 0, 1 e 4) × le visite del
suo layer ÷ la dimensione del blocco. Con il peso 4, 35 degli esperti in RAM stanno nei layer del loop, invece di 101
([misura H2](docs/measurements/2026-12-08_v0.7-hot-experts/results.md)).

**Come vengono letti.** In generazione un token ha bisogno solo di pochi esperti per layer. I posti degli esperti in
VRAM funzionano come una cache, gestita dalla GPU dentro il CUDA graph: dopo il router di ogni layer un piccolo kernel
segna come usati gli 8 esperti scelti e, per ognuno che sta ancora in RAM, lo scambia con l'esperto in VRAM dello
stesso formato e della stessa dimensione usato meno di recente, in qualsiasi layer. L'esperto che esce prende il posto
in RAM di quello che entra, quindi l'uso di RAM e VRAM non cambia, e i pesi si spostano soltanto: la GPU calcola gli
stessi numeri (perplessità e ago nel pagliaio misurati invariati). I tre passaggi del loop trovano poi l'esperto in
VRAM. In modalità precisa a 64K con la memoria a 8 bit è arrivato dalla RAM lo 0,22-0,60% delle scelte in ogni turno di
una sessione di programmazione e di una che cambia argomento, e la scrittura è andata a 65,6-67,8 token/s (mediana di 3 prove) in ogni turno di
entrambe ([misura](docs/measurements/2026-12-12_expert-lru/results.md), con il codice della 0.7.4 compilato prima della
sua release, lo stesso codice CUDA della 0.8).

**Posti elastici (0.8.1).** La cache KV viene riservata per tutto il contesto al caricamento, ma una conversazione più
corta ne lascia vuota la parte finale. Dalla 0.8.1 quella parte dei grandi flussi della KV tiene posti in più della
stessa cache, riempiti al caricamento con gli esperti in RAM più usati. Un esperto in uno di questi posti conserva il
suo posto in RAM: riempire un posto è una copia in una sola direzione, liberarlo non sposta nessun byte. Un posto esce
prima che la KV arrivi a 4.096 token da lui, e torna quando comincia una conversazione più corta. Con 262.144 token
riservati (file preciso, memoria a 8 bit) 935 dei 1.279 esperti in RAM trovano un posto, e una richiesta breve passa
da 483 / 57,8 a 1.389 / 70,2 token/s, circa la velocità di un contesto di 32K; con 32K riservati solo 98 su 388, e le
richieste brevi leggono il prompt circa il 6% più velocemente ([misura](docs/measurements/2026-12-20_elastic-experts/results.md)).
L'idea viene da [Strata](docs/measurements/2026-12-20_strata/results.md#5-what-strata-does-differently-sources-at-1503ce9),
che presta agli esperti la parte libera della sua KV. `INKWELL_NO_ELASTIC=1` la spegne.

`INKWELL_NO_EXPERT_LRU=1` lascia gli esperti
dove li ha messi il profilo al caricamento. Nella lettura del prompt servono quasi tutti, molte volte, quindi Inkwell copia nella
VRAM gli esperti in RAM di ogni layer una volta per blocco, con un unico trasferimento in blocco (DMA) su una seconda
coda della scheda, mentre la scheda calcola il layer precedente. Due buffer di 128 MB si alternano: uno viene letto
mentre l'altro si riempie. L'idea viene da llama.cpp, che copia sulla scheda i pesi tenuti in RAM prima di elaborare un
gruppo di almeno 32 token (`ggml-cuda.cu`, [`offload_op`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu)).
Il collegamento non è più veloce (14,1 GB/s per la copia contro 13,0 per la lettura diretta, misura I): il guadagno
viene dal leggere ogni byte una volta per blocco invece di molte volte. Il prezzo sono i due buffer, che spingono in
RAM circa 0,2 GiB di esperti in più, quindi la generazione può essere più lenta di qualche punto percentuale.

Cosa dà, modalità precisa con la memoria a 8 bit, prompt / generazione in token/s:

| prova | esperti in RAM | 0.8 (codice della 0.7.4) | 0.8.1 |
|---|---|---|---|
| 32K token di codice sorgente | 2,09 GiB | 1.268 / 59,8 | 1.317 / 59,9 |
| 128K token di codice sorgente | 3,69 GiB | 724 / 42,6 | 914 / 42,4 |
| *I promessi sposi*, 99.206 token, una richiesta, contesto di 128K | | 845 / 49,7 con la copia, 414 / 50,2 senza | 1.046 / 50,7 con la copia |

Fonti: 0.8 [file preciso](docs/measurements/2026-12-12_v0.7.4-release/results.md#precise-file-32k-tokens-of-source-code), [modalità precisa](docs/measurements/2026-12-12_v0.7.4-release/results.md#precise-mode-at-32k-and-128k)
e [libro pubblico](docs/measurements/2026-12-12_v0.7.4-release/results.md#public-book) (con e senza la copia, `INKWELL_NO_STAGE_EXPERTS=1`, media di due prove; la
colonna della RAM conta anche la tabella degli embedding dei token, 0,24 GiB); 0.8.1 [dati](docs/measurements/2026-12-21_v0.8.1-readme/results.md) (le
stesse prove, mediana di 3, il libro media di 2). La copia raddoppia la velocità di lettura del prompt e non cambia la
generazione; nella 0.8.1 i posti elastici aggiungono il 4% a 32K e il 24-26% a 128K, dove il prompt comincia in una KV
ancora vuota. Che cosa ha dato ogni passo, versione per versione, è nel
[capitoli 8](docs/storia.md#8-la-07-gli-esperti-che-servono-di-più-restano-sulla-scheda) e
[11](docs/storia.md#11-la-074-gli-esperti-si-spostano-mentre-il-modello-scrive) della storia e nel [changelog](CHANGELOG.md).

## Come funziona

```mermaid
flowchart TB
    subgraph host [CPU]
      T[tokenizer<br/>BPE a byte] --> S[server / chat]
      S --> W[thread di lavoro<br/>un motore alla volta]
      D[(cache KV su disco)] <--> W
    end
    subgraph gpu [GPU, un solo stream CUDA]
      W -->|prompt| PF[prefill a blocchi<br/>da 512-2.048 token]
      W -->|ogni token| G[CUDA graph:<br/>l'intero forward]
      PF --> KV[(KV cache<br/>f16 / q8 / q4 / mista)]
      G --> KV
      G --> SMP[campionamento su GPU]
      SMP -->|il token resta sulla GPU| G
    end
    RAM[(RAM pinned:<br/>embedding, esperti fuori VRAM)] -. PCIe .-> G
```

Scelte di progetto (ognuna sta nei file sorgente indicati):

| parte | Inkwell |
|---|---|
| ambito | una famiglia di modelli (Inkling-2-Mini), una generazione di GPU (compute capability 12.0) |
| grafo | l'intero token è un solo CUDA graph; token e posizione stanno in memoria del device, quindi la generazione non aspetta la CPU (`src/gpu.rs`) |
| kernel | compilati all'avvio con NVRTC: nessun CUDA Toolkit (`src/*.cu`) |
| MoE in generazione | prodotti interi dp4a con le righe degli esperti caricate in shared memory, router e top-k fusi |
| prefill | prodotti tra matrici sui tensor core int8 con dequantizzazione al volo, esperti raggruppati (ognuno letto una volta per blocco), attenzione sui tensor core (`src/prefill.rs`) |
| loop, attention residuals, bias relativo, convoluzioni | kernel fusi (miscela sulla profondità + RMS norm, convoluzione + clip + scrittura KV, SITU dentro la proiezione down, ...) |
| KV cache | f16, q8, q4 e mista 8/4 bit, solo dove cresce (le 8 visite globali) |
| prompt lunghi | riuso del prefisso in memoria e su disco, con checkpoint ai confini dei messaggi (`src/kvdisk.rs`) |
| pesi più grandi della VRAM | esperti in RAM pinned letti dalla GPU via PCIe |

La scheda legge la sua memoria a 423-429 GB/s ([misura 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md)).
Dove va il tempo di un token, kernel per kernel, è nella
[storia, capitolo 7](docs/storia.md#7-la-06-ogni-parte-del-token-e-cosa-non-ha-funzionato).

### Cose provate e lasciate spente

- **Decodifica speculativa.** Il codice (accettazione esatta a qualunque temperatura, ripristino dello stato
  ricorrente) è in `src/spec.rs` ed è disattivato. Le sue misure non sono state conservate, quindi qui non se ne
  riportano.
- **Attivazioni int8 nelle proiezioni dense.** Disattivate se non indicato altro (`INKWELL_Q8_DENSE`).
- Cosa è stato provato per la 0.6 e lasciato da parte, con i numeri misurati, è nella
  [storia, capitolo 7](docs/storia.md#7-la-06-ogni-parte-del-token-e-cosa-non-ha-funzionato).

## Benchmark

Il metodo e il significato di ogni colonna sono in **[docs/benchmark.it.md](docs/benchmark.it.md)**, con un grafico della
velocità versione per versione; i dati grezzi sono in [docs/measurements/2026-12-12_v0.7.4-release](docs/measurements/2026-12-12_v0.7.4-release/results.md)
(il codice della 0.7.4, gli stessi kernel CUDA della 0.8) e [docs/measurements/2026-12-13_v0.8-cuda](docs/measurements/2026-12-13_v0.8-cuda/results.md)
(la 0.8; quelli della v0.7.0, per le misure non
ripetute, in [docs/measurements/2026-12-09_v0.7-release](docs/measurements/2026-12-09_v0.7-release/suite/results.md)), e
[come rifare ogni misura](docs/benchmark.it.md#riprodurre-le-misure) elenca i file, le loro impronte e i comandi.
L'essenziale, su una RTX 5060 Ti 16 GB con la memoria mista e 32K token di contesto:

| modalità | pesi | VRAM | prompt | generazione | stesso token top-1 | ΔNLL |
|---|---|---|---|---|---|---|
| precisa | NVFP4 ufficiale | 15,4 GiB (1,97 GiB nella RAM: esperti e tabella degli embedding) | 1.327 token/s | 62,3 token/s | 97,20% | +0,0012 |
| veloce | UD-IQ3_XXS | 14,5 GiB | 1.891 token/s | 70,3 token/s | 95,92% | +0,0062 |
| ultra-veloce | UD-IQ2_XXS | 11,1 GiB | 1.580 token/s | 72,5 token/s | 92,26% | +0,0261 |

- Velocità e VRAM ([dati](docs/measurements/2026-12-12_v0.7.4-release/results.md)): precisa, 0.8.1, mediana di 3 prove ([dati](docs/measurements/2026-12-21_v0.8.1-readme/results.md#matrix)); veloce, una prova (lo stesso codice della 0.7.0, che
  aveva misurato 1.890 / 70,3 come mediana di 3); ultra-veloce, misurata con la v0.7.0
  ([misura 4](docs/measurements/2026-12-09_v0.7-release/suite/results.md)), dove la 0.8 esegue lo stesso codice.
- Qualità: una prova per riga rispetto a UD-Q8_K_XL con la memoria a 16 bit ([qualità](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)). Tre prove
  della modalità precisa con la memoria a 8 bit hanno dato ΔNLL tra +0,0008 e +0,0016: le differenze più piccole di
  circa 0,001 sono rumore.
- Dalla 0.6 il blocco del prompt (512, 1.024 o 2.048 token) è il più grande che sta nella VRAM libera all'avvio;
  `INKWELL_PT` lo impone. Un blocco più grande occupa più VRAM, ed è per questo che la colonna VRAM è vicina a 16 GiB.

Il confronto con llama.cpp è in [Misurato contro llama.cpp](#misurato-contro-llamacpp). Quali tecniche di llama.cpp
sono state provate, adottate o lasciate da parte è in
[Cosa abbiamo provato da llama.cpp](docs/storia.md#cosa-abbiamo-provato-da-llamacpp) (nella storia).

## Verifiche

- `src/model.rs` è un'implementazione CPU in f32 del modello, scritta per essere leggibile. `gpu-check` e `pcheck`
  confrontano la GPU con essa passo per passo: su un prompt di 25 token la divergenza KL mediana è 0,0012 per token
  generando un token alla volta e 0,014 alla fine di una lettura del prompt a blocchi; il token greedy è diverso in 2
  posizioni su 41, entrambe quasi alla pari (misurato con la v0.6.0, [misura 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); non ripetuto con la 0.7.x).
- Ogni dequantizzatore è verificato bit per bit contro `gguf-py` (`tools/check_dequant.py`).
- Richiamo su contesto lungo: ago nel pagliaio nei sorgenti di llama.cpp, profondità 10%, 50% e 90%, modalità
  veloce ([qualità](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)): 20 su 21. Tutte le prove da 64K a 256K token hanno trovato l'ago; a 32K la prova
  con la memoria a 4 bit e l'ago al 10% ha dato una risposta senza il numero. Ripetute 5 volte ciascuna, le prove a
  32K l'hanno trovato 28 volte su 30: in ogni errore il modello aveva esaurito il limite di 600 token mentre ragionava
  ancora. llama.cpp b13171 ha trovato 19 su 21 nelle stesse prove: ha mancato la prova a 32K con la memoria a 8 bit e
  l'ago al 10%, e quella a 256K con la memoria a 4 bit e l'ago al 90%, entrambe per lo stesso motivo.

## Limiti

- I kernel puntano solo alla compute capability 12.0; altre GPU richiedono almeno un altro target NVRTC e nuove
  tarature.
- Una richiesta alla volta (le richieste fanno la coda).
- Un solo utente: Inkwell è fatto per una persona sulla sua macchina. Le sessioni tengono separati i progetti di
  quella persona; non isolano persone diverse fra loro.
- Solo testo: niente immagini.
- Tutte le misure di questo README sono state fatte su Windows 11, tranne quelle della sezione macOS, fatte su un
  M5 Pro (e, come riferimento minimo, su un M1 Pro con la v0.7.1). Gli eseguibili per Linux sono pubblicati, ma su
  Linux non è stata fatta nessuna misura.
- Su Mac: la modalità precisa non è stata provata; la 0.8 è stata misurata solo su un M5 Pro; lì llama.cpp è stato confrontato con i modelli
  veloce e ultra-veloce fino a 32K token; l'eseguibile non è firmato da Apple.
- La modalità ultra-veloce è pensata per le schede da 12 GB ma non è stata provata su una di queste.
- Qwen4 e Mistral 5 Nano: niente telemetria nella console, niente sessioni con nome, niente `inkwell chat`; il Nano
  gira solo su CUDA; Qwen4 `UD-IQ3_XXS` su CUDA non è stato misurato.

## Ringraziamenti

- Inkling-2-Mini di [Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/).
- Quantizzazioni GGUF di [Unsloth](https://unsloth.ai/docs/models/inkling-2-mini).
- L'architettura è stata portata dall'implementazione di Unsloth in llama.cpp (`src/models/inkling2*.cpp`); le tabelle
  di quantizzazione in `src/tables.rs` vengono da ggml (licenza MIT, gli autori di ggml).

## Licenza

MIT, vedi [LICENSE](LICENSE). I pesi del modello non fanno parte di questo repository e mantengono le loro licenze.
