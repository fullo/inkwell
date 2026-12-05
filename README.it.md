# Inkwell

**Leggere un libro intero o un intero codice con un modello locale, su una scheda video da 16 GB, e avere
risposte il più vicine possibile al modello completo.**

*[Read in English](README.md)*

**Non sai come funziona un motore di inferenza?** [La storia delle strategie di Inkwell](docs/storia.md) spiega ogni idea partendo dalle basi, con schemi, paragoni di tutti i giorni, domande e un esercizio da provare sul tuo PC.

## Perché esiste Inkwell

I modelli locali sono ormai abbastanza bravi da lavorare su materiale vero: un libro di 300 pagine per un corso, i
sorgenti di un'applicazione, una specifica lunga. La parte difficile non è il modello, è la memoria. Per rispondere
bene su un libro il modello deve tenerlo tutto in mente insieme, e su una scheda consumer non c'è mai spazio
abbastanza per il modello e per tutto quel testo. La via d'uscita solita è rimpicciolire qualcosa: un modello più
compresso, una finestra più corta, o il documento dato a pezzi uno alla volta. Ognuna di queste scelte fa tirare a
indovinare il modello, ed è da lì che nascono le allucinazioni.

Inkwell è un motore di inferenza costruito per questo solo lavoro, per un solo modello
([Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) su una sola classe di schede (NVIDIA RTX
50, 16 GB). La sua regola è spendere la memoria dove costa meno qualità:

- **tenere i pesi nel formato in cui il modello è stato pubblicato** (NVFP4) quando la conversazione ci sta, così
  le risposte sono quelle del modello originale;
- **comprimere la memoria della conversazione prima dei pesi**: gli ultimi 8.192 token restano a 8 bit, i più
  vecchi passano a 4 bit, e solo 8 delle 48 visite di layer che guardano tutto il testo lo conservano;
- **non rileggere mai due volte lo stesso libro**: lo stato dopo un prompt lungo si salva su disco e si ricarica in
  circa un secondo;
- **cambiare pesi da solo** solo quando una conversazione non ci sta più, e spiegare agli harness come tenere i
  prompt riutilizzabili.

### Quando la velocità pura non è quello che conta

Misurato a pari bit con llama.cpp sulla stessa scheda e con lo stesso file (UD-IQ3_XXS, memoria a 8 bit contro 8, a 4
contro 4), Inkwell 0.6:

- **legge e scrive più in fretta**: i prompt il 31-34% più veloci a 32K token e il 24-36% a 128K, la generazione il
  19-22% più veloce a 32K e il 24-40% a 128K (misurato con la 0.6); a 256K scrive il 65% più in
  fretta (llama.cpp misurato il 2026-12-04);
- **tiene 256K e perfino 384K token nella scheda**, dove llama.cpp con la memoria a 8 bit non ci sta più (3,8
  token/s) e con quella a 4 bit rifiuta i 384K;
- **dopo un riavvio è di nuovo pronto in metà tempo, da solo**: 8-9 s per una conversazione da 128K token, contro
  16 s di llama.cpp con uno slot salvato a mano prima dello spegnimento e 140 s senza;
- **trova un'informazione nascosta nel testo con la stessa affidabilità**: 21 test dell'ago su 21 per entrambi i
  motori, da 32K a 256K.

Fino alla 0.5 **llama.cpp leggeva i prompt nuovi più in fretta** fino a 128K token (circa il 26% a 32K). Dalla 0.6
li legge più in fretta Inkwell, a tutte le lunghezze misurate: 1.861 contro 1.389 token/s a 32K con la memoria a 8
bit, 1.461 contro 1.075 a 128K con quella a 4 bit. Come, e che cosa non ha funzionato, è nella
[storia](docs/storia.md#7-la-06-ogni-parte-del-token-e-cosa-non-ha-funzionato).

Chi lavora su un codice grande non passa la giornata a contare token al secondo: aspetta che il modello rilegga il
progetto, e deve potersi fidare di quello che risponde. Seguono tre casi concreti; i numeri vengono solo dalle misure
in [docs/benchmark.it.md](docs/benchmark.it.md), e quando un numero è calcolato da quelle misure è scritto. Per
misurare la propria macchina nello stesso modo ci sono `bench/bench.ps1` (Windows) e `bench/bench.sh`
([come](docs/benchmark.it.md#riprodurre-le-misure)).

![Una giornata su un codice grande e la memoria a 256K token](docs/session.png)

**1. Riprendere una sessione di Claude Code su un codice grande.** Durante la giornata Claude Code legge file e lancia
comandi, e la conversazione cresce fino a 128K token. Poi si va a pranzo e si spegne il PC, o si riavvia il server, o
la mattina dopo si riparte con `claude --resume`. Claude Code rimanda tutta la conversazione. Misurato con una
conversazione da 128K token, avvio del server compreso:

- Inkwell la trova nella cache su disco e risponde in **9,3 s** con la memoria a 8 bit, **8,2 s** con quella a 4 bit,
  senza che nessuno faccia niente;
- llama.cpp la rilegge da capo: **140 s ogni volta**. Arriva a 16 s solo se qualcuno salva lo slot a mano
  (`/slots/0?action=save`, 6,4 s a 8 bit) prima di ogni spegnimento e lo ripristina dopo l'avvio. Né Claude Code né
  pi lo fanno, e un crash o un riavvio non previsto lo salta comunque.

In una giornata tipo i conti tornano così (calcolati dalle velocità misurate a 128K token, supponendo che la
conversazione arrivi a 128K token, che il modello scriva in tutto 24.000 token e che la sessione venga ripresa 3
volte; il calcolo è in [docs/benchmark.it.md](docs/benchmark.it.md#cosa-vogliono-dire-questi-numeri-in-una-giornata-di-lavoro)):

| attesa in una giornata | Inkwell, memoria a 8 bit | llama.cpp, memoria a 8 bit | Inkwell, memoria a 4 bit | llama.cpp, memoria a 4 bit |
|---|---|---|---|---|
| leggere il codice una volta | 2,4 min | 2,1 min | 2,3 min | 2,1 min |
| scrivere le risposte | 8,9 min | 9,6 min | 7,7 min | 9,8 min |
| 3 riprese dopo un riavvio | 28 s | 7,0 min (68 s con lo slot salvato a mano) | 25 s | 7,0 min (60 s con lo slot salvato a mano) |
| **totale** | **11,7 min** | **18,6 min** (12,8 con lo slot a mano) | **10,4 min** | **18,9 min** (12,9 con lo slot a mano) |

Inkwell è avanti anche quando lo slot viene salvato a mano ogni volta: a 128K scrive più in fretta e le sue riprese
non costano quasi niente. La lettura più veloce fa risparmiare a llama.cpp 10-20 secondi al giorno.

**2. Lo stesso codice con 256K token in memoria: qualità e velocità.** La memoria della conversazione (la KV) si può
tenere a 8 o a 4 bit, e la versione a 4 bit costa qualità: ΔNLL +0,0017 contro +0,0004 degli 8 bit. Il ΔNLL misura
quanto il modello diventa meno sicuro della parola giusta. Da solo +0,0017 è poco, invisibile in una singola risposta;
conta perché si somma all'errore dei pesi e si accumula nelle risposte lunghe. Per avere una scala: la memoria a 4 bit
costa circa un terzo di quanto costa passare dai pesi a 4 bit a quelli a 3 bit (+0,0046). Nel codice la differenza
pesa più che in una chat, perché un token sbagliato può essere il nome di una funzione o un argomento. (Questi costi
sono stati misurati sul corpus precedente; vedi le [note della v0.5](CHANGELOG.md).)

A 256K token, a pari bit:

- **memoria a 4 bit**: ci stanno tutti e due; Inkwell scrive a 42,7 token/s, llama.cpp a 30,7 (il 39% più veloce per
  Inkwell);
- **memoria a 8 bit**: in 16 GB llama.cpp non ci sta più, la scrittura scende a 3,8 token/s e rileggere 256K token
  richiede 73 minuti (calcolati dai 60 token/s misurati). Inkwell sposta 2 GB di esperti nella RAM e continua a
  lavorare: 26,4 token/s in scrittura, 202 in lettura.

Inkwell ha anche un terzo formato che llama.cpp non ha, la **memoria mista**: gli ultimi 8.192 token a 8 bit, i più
vecchi a 4 bit. Costa ΔNLL +0,0005, vicino agli 8 bit, occupa circa 0,1 GB più dei 4 bit e resta nella scheda: a 256K
token scrive a 38,8 token/s e legge a 785.

**3. Un progetto oltre i 300K token.** Con tutti i layer sulla GPU, llama.cpp con la memoria a 4 bit parte a 327K
token e rifiuta i 393K; con quella a 8 bit parte a 256K e 327K solo finendo nella memoria di sistema, a 5,9 token/s.
Inkwell con la memoria a 4 bit parte a 327K e 393K spostando nella RAM 0,24 e 0,97 GB di esperti, e scrive a 65,7 e
53,2 token/s con un prompt breve; con quella a 8 bit parte anche lui, con 2,8 e 3,8 GB nella RAM (35,9 e 30,2
token/s).

**Quando la velocità conta davvero.** Una conversazione breve, una sola domanda su un testo che non si rileggerà, un
prompt ogni volta nuovo: fino alla 0.5 lì llama.cpp leggeva il prompt più in fretta; dalla 0.6 lo legge più in
fretta Inkwell (1.861 contro 1.389 token/s a 32K con la memoria a 8 bit). Sui pesi
precisi (NVFP4 ufficiali), che Inkwell usa da solo finché la conversazione sta in 64K token, è Inkwell il più veloce:
43,1 token/s con 32K token in memoria (memoria mista) contro i 31,7 di llama.cpp (memoria a 8 bit, misurati il
2026-12-02).

### Cosa si ottiene, sulla stessa scheda e con lo stesso file di llama.cpp

![Inkwell e llama.cpp con un contesto lungo](docs/longctx.png)

Stesso file (UD-IQ3_XXS), stessa scheda, llama.cpp b12858 (llama-server). Le velocità di Inkwell sono misurate il
2026-12-05 con la 0.6, senza nient'altro sulla GPU, e così quelle di llama.cpp a 32K e 128K; llama.cpp a 256K e le
righe sotto le velocità sono misurate il 2026-12-04 (con Inkwell 0.5 per il riavvio e l'ago). Ogni riga confronta i
due motori con la memoria allo stesso numero di bit (lo stesso formato: gruppi di 32 valori con una scala a 16 bit,
quindi la stessa qualità). Prompt / generazione in token/s.

| una RTX 5060 Ti 16 GB, stesso file IQ3_XXS | Inkwell | llama.cpp |
|---|---|---|
| **memoria a 8 bit** (ΔNLL +0,0004), 32K token | 1.861 / 68,5 | 1.389 / 57,6 |
| memoria a 8 bit, 128K token | 1.321 / 52,7 | 1.068 / 42,6 |
| memoria a 8 bit, 256K token | 412 / 30,1 (2 GB di esperti nella RAM) | 60 / 3,8: non sta nella scheda (\*) |
| **memoria a 4 bit** (ΔNLL +0,0017), 32K token | 1.869 / 71,5 | 1.428 / 58,4 |
| memoria a 4 bit, 128K token | 1.461 / 60,3 | 1.075 / 43,0 |
| memoria a 4 bit, 256K token | 929 / 50,7 | 693 / 30,7 (\*\*) |
| memoria mista (solo Inkwell; ΔNLL +0,0005), 32K / 128K / 256K | 1.864 / 70,8, 1.458 / 59,0, 928 / 49,0 | non ha questo formato |
| una conversazione da 128K token dopo un riavvio, avvio del server compreso | 9,3 s a 8 bit, 8,2 s a 4 bit, in automatico | 16,1 s e 16,5 s con lo slot salvato e ripristinato a mano; 140 s altrimenti |
| ago nel pagliaio, da 32K a 256K, profondità 10/50/90% | 21 su 21 | 21 su 21 |
| contesto massimo con tutti i layer sulla GPU | 393K token a 4 e a 8 bit (qualche esperto nella RAM) | 327K a 4 bit (393K rifiutato); a 8 bit finisce nella memoria di sistema (5,9 token/s) |
| **pesi precisi** (NVFP4 ufficiali), 32K token: generazione | 43,1 (memoria mista) | 31,7 (memoria a 8 bit, 2026-12-02) |

Le velocità di llama.cpp vengono dal log di llama-server durante i test dell'ago, perché è il programma che si usa
davvero e i suoi numeri erano quelli stabili; `llama-bench` dava 807 token/s a 128K con la memoria a 8 bit, molto meno
dei 1.051 del server. (\*) llama.cpp con la memoria a 8 bit a 256K è stato misurato con `llama-bench` il 2026-12-02: la
lettura richiede più di un'ora per giro, quindi non è stato rimisurato. (\*\*) Prima richiesta; con 256K token
llama-server rallenta nelle richieste successive (365, poi 201 token/s in lettura). Il confronto completo è in
[docs/benchmark.it.md](docs/benchmark.it.md#contesto-lungo-inkwell-e-llamacpp).

> Inkwell è un progetto indipendente: non è affiliato né approvato da Thinking Machines (autori di Inkling) né da
> Unsloth (autori delle quantizzazioni GGUF che esegue). È stato scritto e misurato su una macchina precisa:
> AMD Ryzen 5 3600, 48 GB di RAM, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, sm_120), Windows 11.

## In sintesi

- riprende una conversazione lunga in pochi secondi anche dopo un riavvio, da solo e con qualunque client (9,3 s per
  128K token con la memoria a 8 bit, avvio del server compreso, contro 140 s di llama.cpp, o 16 s con uno slot salvato
  a mano);
- a pari bit legge e scrive più in fretta di llama.cpp: i prompt il 31-36% e la generazione il 19-40% più veloci a
  32K e 128K token (0.6), la generazione il 65% più veloce a 256K (llama.cpp misurato il 2026-12-04);
- tiene **256K token nella scheda** con la memoria a 4 bit o mista e parte con **393K**, dove llama.cpp con la memoria
  a 8 bit non ci sta più a 256K e con quella a 4 bit rifiuta i 393K;
- ha trovato l'informazione nascosta in 21 test "ago nel pagliaio" su 21, da 32K a 256K token (come llama.cpp);
- ha una modalità precisa che resta entro **0,001 nat per token** dal riferimento a 8 bit, ed è più veloce di
  llama.cpp su quel file (43 contro 32 token/s con 32K token in memoria);
- ha una modalità ultra-veloce per le **schede da 12 GB** (meno di 10 GB di VRAM con 32K token di contesto);
- parla le API di **OpenAI, Ollama e Anthropic**, quindi funziona con app di chat, agenti per il codice e Claude Code.

## Indice

- [Configurazione consigliata](#configurazione-consigliata) (cominciate da qui se non siete sviluppatori)
- [Installazione](#installazione)
- [Problemi comuni](#problemi-comuni)
- [Collegare le app](#collegare-le-app): chat nel browser, client OpenAI e Ollama, Claude Code, pi, Unsloth Studio
- [Modelli](#modelli)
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
5060 Ti 16 GB) con il driver aggiornato, 12 GB liberi su disco (circa 65 GB mentre costruite il modello preciso) e un
browser.

| impostazione | consigliata | perché |
|---|---|---|
| programma | l'ultima [release](https://github.com/fullo/inkwell/releases) | niente da compilare |
| modello veloce | `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11,7 GB) | sta tutto nella scheda, fino a 256K token di contesto |
| con una scheda da 12 GB | `Inkling-2-Mini-UD-IQ2_XXS.gguf` (8,5 GB) al suo posto | prende da solo il posto del modello veloce |
| modello preciso | `Inkling-2-Mini-official-NVFP4.gguf` (15,6 GB, [da costruire una volta](#il-gguf-preciso-dai-pesi-ufficiali)) | meno errori; facoltativo, potete saltarlo per partire prima |
| modalità | automatica | precisa nelle conversazioni normali, veloce quando una conversazione diventa molto lunga |
| compressione della memoria (`--kv`) | `mix` | quasi nessuna perdita di qualità, e lascia spazio a conversazioni più lunghe |
| livello di ragionamento | `medium` (`low` per gli agenti che scrivono codice) | un buon equilibrio tra velocità e accuratezza |
| indirizzo | `http://127.0.0.1:8085` | raggiungibile solo dal vostro PC; Ollama, se lo avete, mantiene la sua porta |

**Passi:**

1. Seguite i passi 1-3 di [Installazione](#installazione) (programma, NVRTC, modelli). Il passo 4 (il modello
   preciso) può aspettare.
2. Chiudete giochi, lettori video e schede del browser con video: occupano memoria della scheda video che serve a
   Inkwell.
3. Aprite PowerShell nella cartella di Inkwell ed eseguite `.\inkwell.exe serve`. Aspettate la riga
   `inkwell listening on ...` (circa un minuto).
4. Aprite `http://127.0.0.1:8085` nel browser e cominciate a scrivere.

Per fermarlo premete `Ctrl+C` nella finestra di PowerShell.

## Installazione

I passi sono per Windows; su Linux cambia solo il passo 2. Sulla macchina su cui Inkwell è stato sviluppato:
Windows 11, RTX 5060 Ti 16 GB (driver 621.24), 48 GB di RAM.

**Requisiti**

- Una GPU NVIDIA con compute capability 12.0 (serie RTX 50, Blackwell) e un driver con supporto CUDA 13 (R580 o
  successivo).
- Una CPU x86 a 64 bit con AVX2.
- NVRTC 13, il compilatore runtime di NVIDIA (passo 2). Il CUDA Toolkit **non** serve.
- Disco: 11,7 GB per la modalità veloce. La modalità precisa aggiunge 15,6 GB, più circa 37 GB durante la
  costruzione (i pesi ufficiali, 19,5 GB, e UD-Q4_K_XL come modello di partenza, 17,6 GB), che poi si possono
  cancellare.

**1. Procuratevi il programma.** Scaricate l'archivio per il vostro sistema da
[Releases](https://github.com/fullo/inkwell/releases) e scompattatelo: `inkwell-<versione>-x86_64-pc-windows-msvc.zip`
per Windows, `inkwell-<versione>-x86_64-unknown-linux-gnu.tar.gz` per Linux (glibc 2.35 o successiva, anche in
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

In WSL tenete i modelli nel file system Linux: leggerli da `/mnt/c` o `/mnt/f` richiede minuti.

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
i pesi precisi (circa un minuto) e scrive `inkwell listening on ...` quando è pronto. `--mode fast` o
`--mode precise` fissano la modalità; la scelta automatica è spiegata in [Modalità](#modalità-veloce-e-precisa).

**6. Verificate che funzioni.** Aprite `http://127.0.0.1:8085` nel browser, oppure eseguite questo in una seconda
finestra di PowerShell:

```powershell
$body = @{ model = "inkling-2-mini"; max_tokens = 300; reasoning_effort = "low"; messages = @(@{ role = "user"; content = "Saluta in tre parole." }) } | ConvertTo-Json -Depth 4
(Invoke-RestMethod -Uri http://127.0.0.1:8085/v1/chat/completions -Method Post -ContentType "application/json" -Body $body).choices[0].message
```

La risposta arriva in `content`, il ragionamento in `reasoning_content`. Poi [collegate le vostre app](#collegare-le-app).

## Problemi comuni

- **Generazione lenta in modalità precisa.** I pesi precisi non stanno in 16 GB: all'avvio Inkwell scrive
  `weights in RAM (PCIe): N expert tensors, X GiB (free VRAM ...)`. Più VRAM occupano gli altri programmi, più
  esperti finiscono in RAM e più va piano. Browser, giochi e lettori video occupano VRAM: chiudeteli, oppure usate
  `--mode fast`.
- **Dopo un po' rallenta.** Inkwell si dimensiona sulla VRAM libera al momento dell'avvio e non ne lascia quasi. Se
  un programma ne chiede dopo, Windows deve spostare memoria e la velocità può crollare di parecchie volte. Chiudete
  quel programma e riavviate il server.
- **`the model does not fit even with every expert in RAM: lower --ctx`.** Abbassate `--ctx` / `--ctx-precise`,
  oppure usate una `--kv` più compressa (`q4`).
- **NVRTC non trovato.** L'avvio si ferma con un errore su NVRTC prima di `kernels compiled in ...`. Impostate
  `INKWELL_CUDA_LIB_DIR` sulla cartella che contiene `nvrtc64_130_0.dll` ([passo 2](#installazione)).
- **`inkwell.json` ignorato.** Il file si legge dalla cartella corrente, e un percorso con `\` singoli non è JSON
  valido: in quel caso Inkwell usa i valori predefiniti senza avvisare. Scrivete i percorsi con `/` oppure con `\`
  doppi.

## Collegare le app

Inkwell non chiede chiavi API: se un'app ne vuole una, va bene qualunque valore.

| app | come collegarla |
|---|---|
| il browser | `http://127.0.0.1:8085`: chat in streaming, ragionamento in un riquadro a scomparsa, statistiche di velocità |
| app compatibili con OpenAI (Open WebUI, Continue, l'SDK `openai`, ...) | base URL `http://127.0.0.1:8085/v1`, modello `inkling-2-mini` |
| app compatibili con Ollama | host `http://127.0.0.1:8085` |
| Claude Code | API Anthropic, vedi sotto |
| pi | vedi sotto |
| Unsloth Studio | vedi sotto |

**Claude Code** usa l'API Anthropic Messages, che Inkwell espone anch'essa (`POST /v1/messages` con streaming,
ragionamento e uso dei tool, più `/v1/messages/count_tokens`). Provato con Claude Code vero: un compito che ha
eseguito Glob, poi Read, e ha risposto correttamente. In PowerShell:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8085"
$env:ANTHROPIC_AUTH_TOKEN = "inkwell"   # un valore qualunque
$env:ANTHROPIC_API_KEY = ""
claude
```

I nomi di modello che iniziano con `claude-` vanno sulla modalità automatica (come `inkling-2-mini`). Il primo turno
impiega circa 45-70 s per leggere il system prompt e le definizioni dei tool di Claude Code (circa 20K token); i turni
successivi usano la cache. Solo testo: immagini e documenti nei messaggi vengono ignorati.

**[pi](https://github.com/badlogic/pi-mono)**: aggiungete a `~/.pi/agent/models.json`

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

## Modelli

Inkwell esegue i GGUF di Inkling-2-Mini pubblicati da Unsloth in
[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), in entrambi i formati di Unsloth
(`inkling2` e `inkling2_loop`).

Inkling-2-Mini è un modello mixture-of-experts da 26,4 miliardi di parametri (3,4 attivi, 128 esperti, 8 per token)
con un'architettura insolita: 24 layer, di cui i layer 6-17 vengono eseguiti tre volte per token (48 visite), niente
RoPE (al suo posto un bias di posizione relativa appreso), convoluzioni causali corte su K, V e sulle uscite dei
blocchi, attention sink, "attention residuals" (ogni layer legge una miscela appresa dei blocchi precedenti) e un
controller a basso rango che passa al giro successivo del loop un messaggio dal giro precedente. Inkwell implementa
esattamente questo modello e nient'altro, quindi ogni kernel è specializzato per lui.

| file | dimensione | ruolo | sta in 16 GB |
|---|---|---|---|
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,7 GB | modalità **veloce** | sì, restano ~2 GB per la KV |
| `Inkling-2-Mini-official-NVFP4.gguf` | 15,6 GB | modalità **precisa**: tutti gli esperti in NVFP4, costruito dai pesi ufficiali (vedi sotto) | no: 2-3 GB di esperti restano in RAM |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,6 GB | modalità precisa se il file sopra manca: gli stessi pesi, ma gli esperti dei layer 20-23 in Q8_0 | no: 3-5 GB di esperti restano in RAM |
| `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,5 GB | modalità **ultra-veloce**, per schede da 12 GB (esperti a circa 2 bit) | sì, con spazio per 256K token |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22,9 GB | riferimento di qualità | no |

Tipi supportati: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, IQ4_XS,
NVFP4 e Q2_0 (il tipo a 2 bit di Unsloth: 64 valori in 18 byte). MXFP4 e i tipi a 1 bit diversi da IQ1_S non sono
supportati. Funzionano i fine-tune
esportati da Unsloth come GGUF fuso con questi tipi. Il proiettore per le immagini (`mmproj`) e il drafter DSpark non
sono usati.

### Il GGUF preciso dai pesi ufficiali

Il checkpoint ufficiale ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini))
ha gli esperti dei layer 0-19 in NVFP4 e quelli dei layer 20-23 in MXFP8. UD-Q4_K_XL di Unsloth contiene già gli
esperti NVFP4 ufficiali bit per bit (e copie Q8_0/BF16/F32 di tutto il resto), ma tiene i layer 20-23 in Q8_0: 4 GiB
che non stanno accanto al resto. `tools/convert_official.py` ricostruisce il file con quei quattro layer
riquantizzati da MXFP8 a NVFP4:

- 1,9 GiB in meno;
- circa il doppio della velocità su una scheda da 16 GB (39,5 contro 19,6 token/s a 32K con la KV mista);
- una piccola perdita di qualità: stesso token top-1 di UD-Q8_K_XL nel 97,6% dei casi invece del 98,4% (con KV
  f16), e più o meno la stessa perdita in più (ΔNLL +0,0008 contro +0,0009).

Servono UD-Q4_K_XL come modello per metadati e tokenizer, i pesi ufficiali (il convertitore legge solo
`model-00001-of-00001.safetensors`) e un Python con numpy, torch e `gguf`. Quello di Unsloth Studio
(`%USERPROFILE%\.unsloth\studio\unsloth_studio\Scripts\python.exe`) li ha tutti e tre.

```powershell
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini model-00001-of-00001.safetensors --local-dir models\Inkling-2-Mini-official
python tools\convert_official.py --official models\Inkling-2-Mini-official --template models\Inkling-2-Mini-UD-Q4_K_XL.gguf --out models\Inkling-2-Mini-official-NVFP4.gguf --verify
```

Su GPU ci vogliono pochi minuti. Dopo la conversione si possono cancellare `models\Inkling-2-Mini-official` e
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

## Modalità precisa, veloce e ultra-veloce

In VRAM sta un solo insieme di pesi alla volta. Con il nome di modello `inkling-2-mini` sceglie il server:

```mermaid
flowchart LR
    R[richiesta] --> F{prompt + max_tokens<br/>entra in ctx-precise?}
    F -- sì --> P[precisa: NVFP4 ufficiale<br/>esperti NVFP4, in parte in RAM<br/>prima si comprime la KV]
    F -- no --> V{i pesi veloci stanno<br/>nella VRAM libera?}
    V -- sì --> Q[veloce: UD-IQ3_XXS<br/>tutta in VRAM<br/>fino a ~300K token]
    V -- no --> U[ultra-veloce: UD-IQ2_XXS<br/>8,5 GB, per schede da 12 GB]
    C[conversazione già<br/>sui pesi veloci] -.resta.-> Q
```

- Si comprime la KV prima di ridurre la precisione dei pesi: la modalità precisa usa sempre la KV compressa (`--kv`),
  e solo una conversazione che non entra nel suo contesto (65.536 token di default) passa ai pesi veloci.
- Una conversazione che prosegue sui pesi veloci resta lì.
- Il cambio di pesi libera la VRAM e carica l'altro file in 15-30 s.
- I nomi di modello `inkling-2-mini-fast`, `inkling-2-mini-precise` e `inkling-2-mini-ultra-fast` forzano una
  modalità.
- La modalità **ultra-veloce** usa UD-IQ2_XXS (8,5 GB; esperti a circa 2 bit). All'avvio Inkwell controlla la VRAM
  libera: se i pesi veloci, più i buffer e 32K token di KV, non ci stanno, al loro posto vanno i pesi ultra-veloci,
  con il contesto più grande che ci sta (al massimo 256K; `--ctx-ultra-fast` lo fissa). Su una scheda da 16 GB è
  veloce quanto la modalità veloce (58 token/s a 32K) con 3,5 GB di VRAM in meno, ma sbaglia di più (una previsione su
  15 è diversa da quella del modello a 8 bit, contro una su 30 della veloce), quindi si usa solo se richiesta o
  quando nient'altro ci sta.

## Contesto lungo: compressione della KV e cache su disco

La KV cresce solo nelle 8 visite ad attenzione globale per token (layer 5 e 23, e 11 e 17 in ciascuno dei tre giri
del loop); le altre 40 visite usano una finestra di 1024 token e occupano ~250 MB fissi.

| `--kv` | byte per token | costo in qualità (48K token, rispetto a f16) |
|---|---|---|
| `f16` | 32 KB | riferimento |
| `q8` | 17 KB | ΔNLL +0,0004 |
| `mix[:N]` | 9 KB + un anello fisso | ΔNLL +0,0005: gli ultimi N token (default 8192) a 8 bit, i più vecchi a 4 bit |
| `q4` | 9 KB | ΔNLL +0,0017 |

I formati quantizzati usano gruppi di 32 valori con una scala f16. La tabella degli embedding (si legge una riga per
token) sta in memoria pinned della CPU; quando pesi + KV + buffer superano la VRAM, gli esperti dei layer visitati una
sola volta per token passano in RAM pinned e la GPU li legge via PCIe (`INKWELL_HOST_GB` forza la quantità).

**Cache della KV su disco.** Dopo ogni prompt lungo il server salva lo stato: le righe KV dei layer globali (condivise)
e dei checkpoint ai confini dei messaggi (gli anelli della finestra scorrevole, l'anello a 8 bit della KV mista e gli
stati delle convoluzioni). Un prompt successivo che inizia allo stesso modo ricarica il prefisso più lungo invece di
rifare il prefill: 27.600 token in 0,27 s invece di 68 s.

```mermaid
flowchart LR
    subgraph prompt
      A[system + file di memoria] --> B[libro / documenti] --> C[conversazione] --> D[nuovo turno]
    end
    A -.checkpoint.-> K[(kvcache/*.inkv)]
    B -.checkpoint.-> K
    C -.checkpoint.-> K
    K -- ricarica il prefisso più lungo --> E[prefill solo del nuovo turno]
```

## Console didattica

Aprite `http://127.0.0.1:8085/console` (o il link **Console** in alto nella chat) per vedere come lavora il motore
mentre risponde. Serve a capire come funziona un modello a esperti (mixture of experts), non solo a tenerlo
d'occhio.

![La console didattica: il percorso di un token, la mappa del routing, memoria e scheda video](docs/console.png)

- **Il percorso di un token.** Ogni token fa 48 passaggi: i layer 0-5, i layer 6-17 tre volte (il loop), poi i
  18-23. Sono segnati i passaggi con attenzione globale e quelli con gli esperti in RAM; in modalità token per token
  sotto ogni passaggio compaiono gli 8 esperti scelti.
- **Mappa del routing.** Una riga per passaggio, una colonna per esperto (128): quante volte il router ha scelto
  ciascun esperto, nell'ultima richiesta o dall'ultimo azzeramento, separando prefill e generazione. Ogni layer ha i
  suoi esperti preferiti, ed è per questo che tenerne solo una parte in VRAM funziona.
- **Token per token.** La generazione viene rallentata di proposito (una pausa da 0 a 2 s, a scelta) per poterla
  seguire con gli occhi. Cliccando un token si vedono gli esperti di ogni passaggio e i cinque token successivi tra
  cui il modello stava scegliendo, con le probabilità.
- **Prefill e generazione**, con i token/s e una stima della banda di memoria usata, rispetto ai ~420 GB/s misurati
  su questa scheda.
- **Memoria**: la VRAM divisa tra pesi, cache KV e altri programmi; gli esperti in RAM e il traffico PCIe che
  causano.
- **Scheda video**: carico, potenza, temperatura, frequenze e PCIe, letti dal driver (NVML, caricato all'avvio).

**Costo.** I kernel che registrano il routing entrano nei grafi CUDA solo mentre una console interroga il server
(negli ultimi 5 s); i grafi vengono registrati di nuovo tra una richiesta e l'altra, quindi il routing compare dalla
richiesta successiva all'apertura della pagina. Le cinque alternative di ogni token si calcolano solo nella modalità
token per token. Dopo 30 s senza mouse né tastiera la pagina va in pausa e smette di interrogare il server (il
pulsante Riprendi la riattiva), quindi una console dimenticata aperta non costa nulla. Con la console chiusa non
cambia nulla, e non si applica nemmeno la pausa tra i token. Misurato sulla v0.4.1 (modalità veloce, mediana di 3
prove, generazione in token/s): chiusa 55,8, cumulata 55,5 (-0,5 %), token per token senza pausa 55,9 con un prompt
di 1.128 token; da 41,3 a 40,9 (-1,1 %) con un prompt di 18 mila token. Tutto dentro il rumore tra una prova e
l'altra (due prove a console chiusa differiscono fino al 6 %). Lettura del prompt invariata.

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
| `--host`, `--port` | `127.0.0.1`, `8085` | indirizzo di ascolto |
| `--model` | IQ3_XXS trovata da sola | pesi della modalità veloce |
| `--model-precise` | NVFP4 ufficiale trovata da sola, altrimenti Q4_K_XL | pesi della modalità precisa (se manca: solo veloce) |
| `--model-ultra-fast` | IQ2_XXS trovata da sola | pesi della modalità ultra-veloce (usati se quelli veloci non ci stanno) |
| `--mode` | `auto` | `auto`, `fast`, `precise` o `ultra_fast` |
| `--ctx` | `204800` | contesto della modalità veloce, in token |
| `--ctx-precise` | `65536` | contesto della modalità precisa |
| `--ctx-ultra-fast` | quello che ci sta, al massimo 262144 | contesto della modalità ultra-veloce |
| `--kv` | `mix` | formato della KV: `f16`, `q8`, `q4`, `mix[:N]` |
| `--effort` | `medium` | livello di ragionamento predefinito: `none`, `minimal`, `low`, `medium`, `high`, `max` o 0-0,99 |
| `--max-tokens` | `32768` | lunghezza della risposta quando la richiesta non indica `max_tokens` (prima: tutto il contesto) |
| `--loop-guard` | `30:20` | ferma la generazione quando una sequenza di 30 token è tornata 20 volte nel ragionamento, o 40 volte nella risposta (`off` lo spegne); per singola richiesta: `inkwell_loop_guard` |
| `--kv-cache-dir` | `kvcache` | cartella della cache della KV su disco |
| `--kv-cache-gb` | `40` | spazio massimo della cache (si cancellano prima i file usati meno di recente); `0` la disattiva |
| `--kv-cache-min` | `8192` | i prompt più corti non vengono salvati |
| `--profile` | `inkwell-profile.json` | profilo misurato servito agli harness (vedi [Per chi scrive harness](#per-chi-scrive-harness)) |

Opzioni di `chat` e `gen`: `--model`, `--ctx` (default 32768), `--kv` (default `mix`), `--temp` (default 1,0;
0 = greedy), `--top-p` (1,0), `--seed`, `--effort` (0,9), `--think` (mostra il ragionamento), `--system TESTO`
(chat), `--prompt TESTO` e `--n` (massimo di token generati, gen).

Comandi di sviluppo (argomenti posizionali, vedi `src/main.rs`): `ppl` (perplexity teacher-forced su un corpus, con
accordo top-1 rispetto a un riferimento salvato), `niah` (needle-in-a-haystack), `matrix` (velocità e memoria di una
configurazione), `bench`, `profile`, `pprof` (tempi per kernel di un blocco di prompt da 512 token), `vbench`, `specbench`, `gpu-check` e `pcheck` (GPU contro la reference CPU), `ref`
(reference CPU), `inspect`, `dequant`.

### Endpoint HTTP

| endpoint | note |
|---|---|
| `GET /` | web GUI |
| `POST /v1/chat/completions` | OpenAI Chat Completions: streaming (SSE), tool, `reasoning_effort`, `reasoning_content`, `stop`, `seed`, `stream_options.include_usage` |
| `GET /v1/models` | `inkling-2-mini` (automatico), `inkling-2-mini-fast`, `inkling-2-mini-precise`, `inkling-2-mini-ultra-fast` |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages (per Claude Code): streaming SSE, `thinking`, `tool_use` / `tool_result`; solo testo |
| `POST /api/chat`, `POST /api/generate` | Ollama: streaming NDJSON, `think`, `tools`, `options.temperature / top_p / seed / num_predict / stop` |
| `GET /api/tags`, `/api/show`, `/api/ps`, `/api/version` | metadati Ollama |
| `GET /v1/inkwell/profile` | profilo misurato e stato attuale, per gli harness |
| `GET /console` | la [console didattica](#console-didattica) |
| `GET /v1/inkwell/telemetry?since=N` | tutto ciò che la console disegna, in JSON; solo i token successivi a `N` |
| `POST /v1/inkwell/console` | `{"mode": "cumulative" \| "token", "delay_ms": 400, "reset": true}` |

### Variabili d'ambiente

| variabile | significato |
|---|---|
| `INKWELL_MODEL`, `INKWELL_MODEL_PRECISE`, `INKWELL_MODEL_ULTRA_FAST`, `INKWELL_CORPUS` | percorsi predefiniti (vedi [dove Inkwell cerca i pesi](#dove-inkwell-cerca-i-pesi)) |
| `INKWELL_KV` | formato della KV quando non c'è `--kv`: `f16`, `q8`, `q4`, `mix[:N]` |
| `INKWELL_HOST_GB` | forza questi GB di esperti nella RAM della CPU |
| `INKWELL_EMBED_GPU` | tiene la tabella degli embedding in VRAM |
| `INKWELL_CUDA_LIB_DIR` | cartella di `nvrtc64_130_0.dll` (Windows) o `libnvrtc.so.13` (Linux) |
| `INKWELL_CTX` | contesto del comando `bench` |
| `INKWELL_SKIP=k1,k2` | salta questi kernel (misure per ablazione: i risultati diventano spazzatura) |
| `INKWELL_NO_GRAPH`, `INKWELL_NO_PGRAPH`, `INKWELL_NO_PDL` | disattivano il graph della generazione, i graph dei blocchi piccoli, il programmatic dependent launch |
| `INKWELL_NO_GEMVT`, `INKWELL_NO_STAGE`, `INKWELL_RPC` | GEMV per blocchi piccoli disattivata, staging delle righe degli esperti disattivato, righe per CTA |
| `INKWELL_Q8_DENSE`, `INKWELL_ATTN_V1`, `INKWELL_ATTN_NO_TC`, `INKWELL_ATTN_B_OLD`, `INKWELL_SAMPLE_V1`, `INKWELL_V1`, `INKWELL_SEQ_PREFILL` | percorsi di codice precedenti, tenuti per i confronti |
| `INKWELL_GEMM_F32`, `INKWELL_NO_SPLITK`, `INKWELL_QBN_E`, `INKWELL_QBN_D` | lettura del prompt: la GEMM in float della 0.3 invece dei tensor core int8, niente split-K per le matrici piccole, righe di attivazioni per tile (esperti, dense) |
| `INKWELL_KBENCH`, `INKWELL_PPROF` | micro-benchmark dei kernel in `profile` / `vbench` |

## Per chi scrive harness

`GET /v1/inkwell/profile` restituisce la modalità attuale, i contesti di ogni modalità, il formato della KV, i file
della cache su disco, le velocità e i costi misurati di ogni modalità su questa macchina (da `--profile`) e queste
regole:

1. Mettere prima il contenuto stabile (system prompt, file di memoria, il libro) e aggiungere i turni nuovi in fondo:
   il prefisso viene riusato dalla VRAM o dal disco.
2. Non modificare né riordinare i messaggi precedenti: invalida la cache dal primo cambiamento in poi.
3. Usare `inkling-2-mini` e lasciare al server la scelta dei pesi; restare sotto il contesto della modalità precisa
   quando conta la precisione.
4. I turni brevi costano poco (un turno da 4 token costa ~36 ms di prefill); pianificare la compattazione con le
   velocità di prefill del profilo.
5. I valori di campionamento consigliati per il modello sono temperatura 1,0 e top_p 1,0; `reasoning_effort: low` è
   un buon default per l'uso dei tool.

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
- Convertite le pagine web da HTML a Markdown prima di passarle al modello: lo stesso contenuto occupa molti meno
  token, quindi si legge più in fretta e lascia più spazio nel contesto.

**Checkpoint su richiesta.** Inkwell salva uno stato ripristinabile alla fine di un prompt lungo e ad alcuni confini
tra messaggi, ma un harness sa meglio dove la conversazione verrà tagliata. Mettete `"cache_control": {"type":
"ephemeral"}` su un messaggio (API OpenAI e Ollama), o su un blocco di contenuto o un tool (API Anthropic, come fa già
Claude Code), e Inkwell tiene lo stato subito dopo quel messaggio, in memoria e su disco. La risposta elenca le
posizioni che ne hanno uno in `usage.inkwell_checkpoints` (`inkwell_checkpoints` nelle risposte Ollama). Al massimo 4
segni per richiesta; un segno dentro una parte già in cache ma senza stato salvato viene riletto una volta per crearlo (se questo
vuol dire rileggere al massimo 8.192 token).
Segnate la fine di ciò che terrete quando compattate: il prompt successivo che inizia allo stesso modo riparte da lì.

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

### Velocità: generare testo è un problema di memoria, non di calcolo

Per scrivere una parola (un token) il modello deve leggere i suoi pesi: per Inkling-2-Mini circa 2,8 GB a token,
anche se ogni volta usa solo 8 dei suoi 128 esperti. La scheda video legge la sua memoria a circa 420 GB/s, quindi
non potrebbe mai superare circa 150 token al secondo, per quanto veloce sia nei calcoli. I calcoli costano poco; è la
lettura che costa. La velocità viene quindi da tre cose:

- **Leggere meno.** I pesi sono salvati in formati compatti (2-4 bit per valore) e vengono espansi solo dentro il
  chip, nel punto in cui servono. Anche la memoria della conversazione (la cache KV) è compressa.
- **Leggere una volta sola.** Diversi passaggi che un motore generico esegue uno dopo l'altro, ognuno leggendo e
  scrivendo la memoria, sono fusi in un solo passaggio (un *kernel fuso*): per esempio miscelare i layer precedenti,
  normalizzare e proiettare.
- **Non aspettare mai.** Tutto il calcolo di un token è registrato una volta come CUDA graph e poi rieseguito; il
  token successivo viene scelto sulla scheda e resta lì. Il processore del PC non è nel ciclo, quindi la scheda non
  resta mai ferma ad aspettarlo.

Leggere un prompt è diverso: lì tutti i token vengono elaborati insieme, quindi ogni peso letto dalla memoria serve a
centinaia di token e il limite diventa il calcolo. Tutti e due i motori trasformano i pesi compressi in numeri a 8 bit
dentro il chip e li moltiplicano sui tensor core della scheda (Inkwell dalla 0.4, che ha raddoppiato la velocità dei
suoi prompt; la 0.5 l'ha resa ancora più veloce, circa 1,2 volte a 32K e 1,5 volte a 128K, e la 0.6 di 1,7 volte a
32K). Fino alla 0.5 llama.cpp, con kernel rifiniti negli anni, leggeva ancora più in fretta i prompt nuovi fino a 128K
token; dalla 0.6 è più veloce Inkwell a tutte le lunghezze misurate (il 31-36% a 32K e 128K, con la memoria allo
stesso numero di bit), e lo è anche sul file preciso. La cache su disco nasconde la differenza per il testo letto più di una volta:
un libro o un system prompt lungo si legge una volta e poi si ricarica in una frazione di secondo.

In generazione, dove il limite è la memoria, Inkwell pareggia llama.cpp sui file piccoli (67 token/s su IQ3_XXS per
tutti e due, con un contesto corto) ed è più veloce sul file preciso, che legge in modo nativo e che sta meglio nella
scheda (49 contro 33 token/s, 39 contro 32 con 32K token in memoria). I numeri sono in
[docs/benchmark.it.md](docs/benchmark.it.md#inkwell-e-llamacpp).

### Precisione: da dove vengono gli errori e come Inkwell li evita

Un file più piccolo è più veloce ma rende il modello un po' meno sicuro: ogni compressione arrotonda i numeri.
Misuriamo la perdita con due numeri, sempre rispetto al file a 8 bit (UD-Q8_K_XL, in pratica l'originale):

- **stesso token top-1**: quanto spesso il modello compresso sceglierebbe la stessa parola successiva del
  riferimento;
- **ΔNLL**: quanto il modello compresso è più "sorpreso" dal testo vero, in media, in nat per token. +0,001 vuol dire
  circa lo 0,1% di perplexity in più: invisibile in una singola risposta, ma si somma sui testi lunghi.

Le scelte di Inkwell, in ordine di importanza:

1. **Usare il formato in cui il modello è stato pubblicato.** Gli esperti di Inkling-2-Mini sono pubblicati in
   NVFP4, un formato a 4 bit con una scala ogni 16 valori. Inkwell esegue NVFP4 in modo nativo, quindi la modalità
   precisa usa quegli esperti bit per bit, senza un secondo arrotondamento. Risultato: 98,4% di token top-1 uguali e
   ΔNLL +0,0009 con UD-Q4_K_XL, contro 96,6% e +0,0046 del file a 3 bit. Il
   [file convertito dai pesi ufficiali](#il-gguf-preciso-dai-pesi-ufficiali) salva in NVFP4 anche gli ultimi quattro
   layer per stare meglio nella scheda: 97,6% e +0,0008, al doppio della velocità.
2. **Comprimere la memoria prima dei pesi.** La memoria di una conversazione si può tenere a 8 bit, o mista 8/4 bit,
   quasi senza costo (ΔNLL +0,0004 e +0,0005 a 48K token), mentre passare i pesi da 4 a 3 bit costa circa dieci volte
   tanto (+0,0046). Per questo la modalità automatica tiene i pesi precisi e comprime prima la KV; passa a pesi più
   piccoli solo quando la conversazione non ci sta più.
3. **Tenere nitido il passato recente.** Nella KV mista gli ultimi 8.192 token, quelli che il modello guarda di più,
   restano a 8 bit; solo i più vecchi passano a 4 bit.
4. **Comprimere solo ciò che cresce.** Delle 48 visite di layer per token, 40 guardano solo gli ultimi 1.024 token e
   occupano 250 MB fissi. Solo 8 visite tengono tutta la conversazione, quindi 256K token di contesto occupano circa
   2,3 GB invece di decine.
5. **Calcoli esatti dove contano.** Le somme sono accumulate in virgola mobile a 32 bit; le proiezioni dense tengono
   ingressi a 32 bit (gli ingressi a 8 bit sono stati provati: stessa velocità, più deriva). Ogni kernel è confrontato
   con un'implementazione CPU semplice del modello (divergenza KL circa 0,0015 per token).
6. **Lo stesso stato, non uno nuovo.** La cache su disco salva lo stato esatto dopo un prompt lungo. Ricaricare un
   libro dà al modello la stessa memoria che aveva, in una frazione di secondo, invece di ricalcolarla.

In breve: dove Inkwell è più veloce non è perché taglia sui calcoli, ma perché sposta meno byte e non aspetta mai;
ed è più preciso perché tiene i pesi nel formato in cui il modello è stato pubblicato e spende la compressione
dove costa meno.

## Come funziona

```mermaid
flowchart TB
    subgraph host [CPU]
      T[tokenizer<br/>BPE a byte] --> S[server / chat]
      S --> W[thread di lavoro<br/>un motore alla volta]
      D[(cache KV su disco)] <--> W
    end
    subgraph gpu [GPU, un solo stream CUDA]
      W -->|prompt| PF[prefill a blocchi<br/>da 512 token]
      W -->|ogni token| G[CUDA graph:<br/>l'intero forward<br/>~700 kernel]
      PF --> KV[(KV cache<br/>f16 / q8 / q4 / mista)]
      G --> KV
      G --> SMP[campionamento su GPU]
      SMP -->|il token resta sulla GPU| G
    end
    RAM[(RAM pinned:<br/>embedding, esperti fuori VRAM)] -. PCIe .-> G
```

Scelte di progetto, a confronto con un motore generico come llama.cpp (su cui si basa Ollama):

| | llama.cpp / Ollama | Inkwell |
|---|---|---|
| ambito | centinaia di architetture, backend CPU/GPU | una famiglia di modelli, una generazione di GPU |
| grafo | costruito a ogni batch da uno scheduler generico | l'intero token è un solo CUDA graph; token e posizione stanno in memoria del device, quindi la generazione non aspetta mai la CPU |
| kernel | compilati in anticipo con il CUDA Toolkit | compilati all'avvio con NVRTC: nessun toolkit |
| MoE in generazione | mat-vec quantizzato generico | prodotti interi dp4a con le righe degli esperti caricate in shared memory, router e top-k fusi |
| prefill | mat-mul a batch | GEMM a tile con dequantizzazione al volo, esperti raggruppati (ognuno letto una volta per blocco), attenzione stile FlashAttention sui tensor core |
| loop, attention residuals, bias relativo, convoluzioni | operazioni generiche | kernel fusi (miscela sulla profondità + RMS norm, convoluzione + clip + scrittura KV, SITU dentro la proiezione down, ...) |
| KV cache | f16 / q8 / q4 | f16, q8, q4 e mista 8/4 bit, solo dove cresce (le 8 visite globali) |
| prompt lunghi | riuso del prefisso in memoria | riuso del prefisso in memoria e su disco, con checkpoint ai confini dei messaggi |
| pesi più grandi della VRAM | layer sulla CPU | esperti in RAM pinned letti dalla GPU via PCIe |

Ogni token generato legge ~2,8 GB di pesi. La scheda legge la memoria a ~420 GB/s (misurati), quindi il limite è circa
150 token/s; gran parte della distanza viene dai mat-vec degli esperti (5 ms contro 3 ms ideali) e da una lunga catena
di kernel piccoli.

### Cose che non hanno funzionato

- **Decodifica speculativa.** Verificare k token proposti legge gli esperti di tutti e k, e su una GPU limitata dalla
  banda 4 token costano come 2,5 passi singoli; con proposte prese dal contesto (accettate al 58-71%) la generazione
  non è diventata più veloce. Il codice (accettazione esatta a qualunque temperatura, ripristino dello stato
  ricorrente) resta in `src/spec.rs`, disattivato.
- **Attivazioni int8 nelle proiezioni dense.** Stessa velocità delle attivazioni f32, più deriva numerica: disattivate
  di default (`INKWELL_Q8_DENSE`).

## Benchmark

I risultati completi, il metodo e il significato di ogni colonna sono in
**[docs/benchmark.it.md](docs/benchmark.it.md)**: ogni modalità, ogni formato della KV, contesti da 32K a 256K token,
qualità rispetto al modello a 8 bit e un confronto con llama.cpp sugli stessi file. L'essenziale, su una RTX 5060 Ti
16 GB con la KV mista predefinita e 32K token di contesto:

| modalità | pesi | VRAM | prompt | generazione | stesso token top-1 | ΔNLL |
|---|---|---|---|---|---|---|
| precisa | NVFP4 ufficiale | 15,2 GiB | 820 token/s | 46,0 token/s | 97,5% | +0,0011 |
| veloce | IQ3_XXS | 14,3 GiB | 1.864 token/s | 70,8 token/s | 96,6% | +0,0047 |
| ultra-veloce | IQ2_XXS | 11,1 GiB | 1.567 token/s | 72,9 token/s | 93,3% | +0,0207 |

"Stesso token top-1" è quanto spesso il modello sceglierebbe lo stesso token successivo del riferimento a 8 bit
(UD-Q8_K_XL); ΔNLL è la sua "sorpresa" in più in nat per token (più basso è meglio). Velocità e VRAM sono misurate
con la 0.6 (2026-12-05), le colonne di qualità con la 0.4 sul corpus precedente. Dalla 0.6 il blocco del prompt (fino
a 2.048 token) si sceglie all'avvio in base alla VRAM libera, quindi su una scheda da 16 GB ogni modalità occupa circa
1,3 GiB più del necessario: con blocchi da 512 token la modalità ultra-veloce resta sotto i 10 GiB, e su una scheda da
12 GB il motore sceglie da solo il blocco più piccolo. Rispetto a llama.cpp su IQ3_XXS con la memoria allo stesso numero di bit, Inkwell 0.6 legge i
prompt il 31-34% più in fretta a 32K token e il 24-36% più in fretta a 128K, e scrive il 19-22% più in fretta a 32K e
il 24-40% più in fretta a 128K (a 256K, rispetto ai numeri di llama.cpp del 2026-12-04, il 65% più in fretta); sul file preciso NVFP4 Inkwell è più veloce in entrambi.
Con la 0.6 la modalità veloce (memoria mista) legge 1.864 e scrive 70,8 token/s a 32K. Cosa vogliono dire
questi numeri in una giornata di lavoro su un codice grande è in
[Quando la velocità pura non è quello che conta](#quando-la-velocità-pura-non-è-quello-che-conta). Quali tecniche di
llama.cpp sono state provate, adottate o lasciate da parte è in
[Cosa abbiamo provato da llama.cpp](docs/benchmark.it.md#cosa-abbiamo-provato-da-llamacpp).

## Verifiche

- `src/model.rs` è un'implementazione CPU in f32 del modello, scritta per essere leggibile. Produce gli stessi 32 token
  greedy di llama.cpp su un prompt di prova.
- Ogni dequantizzatore è verificato bit per bit contro `gguf-py` (`tools/check_dequant.py`).
- `gpu-check` e `pcheck` confrontano la GPU con la reference CPU passo per passo (divergenza KL ~0,0015 per token in
  generazione, ~0,0001 nel prefill).
- Il tokenizer dà gli stessi id di llama.cpp sui prompt di prova.
- Richiamo su contesto lungo: needle-in-a-haystack in codice e documentazione (i sorgenti di llama.cpp), profondità
  10%, 50% e 90%: 9/9 con la memoria a 8 bit a 32K, 64K e 128K token, 12/12 con quella a 4 bit fino a 256K (e lo
  stesso per llama.cpp sugli stessi testi).

## Limiti

- I kernel puntano solo alla compute capability 12.0; altre GPU richiedono almeno un altro target NVRTC e nuove
  tarature.
- Una richiesta alla volta (le richieste fanno la coda).
- Solo testo: niente immagini.
- Provato su Windows 11 e su Linux in WSL 2 (Ubuntu 24.04); non ancora su un Linux installato direttamente.

## Ringraziamenti

- Inkling-2-Mini di [Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/).
- Quantizzazioni GGUF di [Unsloth](https://unsloth.ai/docs/models/inkling-2-mini).
- L'architettura è stata portata dall'implementazione di Unsloth in llama.cpp (`src/models/inkling2*.cpp`); le tabelle
  di quantizzazione in `src/tables.rs` vengono da ggml (licenza MIT, gli autori di ggml).

## Licenza

MIT, vedi [LICENSE](LICENSE). I pesi del modello non fanno parte di questo repository e mantengono le loro licenze.
