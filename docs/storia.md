# Come Inkwell è arrivato fin qui: la storia delle strategie

*[Read in English](history.md) · [torna al README](../README.it.md) · [la storia in figure](https://fullo.github.io/inkwell/index.it.html)*

Questa pagina racconta, versione per versione, quale problema ha risolto ogni modifica, perché l'idea funziona e che
cosa abbiamo misurato. È pensata per essere studiata, come la [console didattica](../README.it.md#console-didattica):
ogni capitolo finisce con qualche domanda, e le risposte sono nascoste in blocchi da aprire.

**Alla fine saprai:**

- perché scrivere un token è limitato dalla memoria e non dai calcoli, e come si calcola il limite per la propria
  scheda;
- perché leggere un prompt è il contrario, cioè limitato dai calcoli, e come aiutano i tensor core;
- che cos'è la cache KV, perché cresce e quanto costa comprimerla a 8 o a 4 bit;
- come si riprende una conversazione lunga in pochi secondi dopo un riavvio;
- perché "gli stessi kernel, scritti meglio" hanno dato a Inkwell 0.5 prompt circa 1,5 volte più veloci e una
  generazione circa 1,35 volte più veloce a 128K token;
- come la 0.6 ha superato llama.cpp anche nella lettura del prompt, quali modifiche non hanno funzionato e perché
  due obiettivi sono stati mancati;
- come la 0.7.4 sposta gli esperti tra la RAM e la scheda mentre il modello scrive, e perché da allora la velocità
  di scrittura non dipende più dall'argomento;
- come si verifica che un motore più veloce non sia diventato peggiore;
- che cosa controlla la 0.8 prima di fidarsi di un file o di una richiesta, e come tiene separati i diversi progetti
  di una persona;
- che cosa fa più in fretta e più piano un altro motore per la stessa scheda, Strata, e cosa Inkwell potrebbe
  impararne;
- come la 0.9.0 dice a chi la guida perché si è fermata, e come un compito fisso fa vedere le regressioni;
- come la 0.10.0 aggiunge due modelli (Qwen4 e Mistral 5 Nano) e li verifica allo stesso modo.

**Cosa serve sapere prima:** che cos'è uno strato (*layer*) di una rete neurale, cioè dei pesi moltiplicati per dei
numeri; che una scheda grafica (GPU) ha una memoria tutta sua (la VRAM); come si lancia un comando in un terminale. I
termini tecnici sono spiegati la prima volta che compaiono e raccolti nel [glossario](#glossario).

**Percorso di lettura consigliato:**

1. [Il modello in un disegno](#il-modello-in-un-disegno) e il [capitolo 1](#1-scrivere-un-token-è-un-problema-di-memoria):
   le due idee su cui si regge tutto il resto.
2. I capitoli dal [2](#2-leggere-un-prompt-è-un-problema-di-calcolo) al [5](#5-riprendere-senza-rileggere): le
   strategie, nell'ordine in cui sono state adottate.
3. Il [capitolo 6](#6-la-05-gli-stessi-kernel-scritti-per-lhardware): che cosa ha trovato un profiler dei kernel, e
   come sono stati riscritti.
4. Il [capitolo 7](#7-la-06-ogni-parte-del-token-e-cosa-non-ha-funzionato): i cambiamenti della 0.6, quelli che non
   hanno funzionato e gli obiettivi mancati.
5. Il [capitolo 8](#8-la-07-gli-esperti-che-servono-di-più-restano-sulla-scheda): la 0.7, quali pesi tenere sulla
   scheda quando non ci stanno tutti, e cosa cambia per chi usa Inkwell da un agente.
6. Il [capitolo 9](#9-come-si-controlla-che-più-veloce-non-voglia-dire-peggiore) e [Prova tu](#prova-tu): come
   misurare, sul proprio PC.
7. Il [capitolo 10](#10-la-071073-inkwell-sul-mac): il secondo motore, per i Mac con chip Apple.
8. Il [capitolo 11](#11-la-074-gli-esperti-si-spostano-mentre-il-modello-scrive): la 0.7.4, la cache degli esperti che
   segue la conversazione.
9. Il [capitolo 12](#12-un-esperimento-fermato-scrivere-più-token-in-un-passo): un'idea provata e fermata, la
   decodifica speculativa, e perché con un modello a esperti rende poco.
10. Il [capitolo 13](#13-la-08-controllare-quello-che-arriva-da-fuori): la 0.8, i controlli su file e richieste, i
   progetti tenuti separati e le unità per le matrici dell'M5.
11. [La 0.9.0](#la-090-parlare-con-chi-guida-inkwell): che cosa dice Inkwell a Claude e a pi quando si ferma, e il
   test fisso di generazione di codice.
12. [La 0.10.0](#la-0100-due-modelli-nuovi-lo-stesso-metodo): Qwen4 e Mistral 5 Nano, prima un riferimento su CPU,
   la stessa risposta ogni volta, un modello più grande della scheda.

Tutti i numeri, tranne quelli del capitolo 10 e della parte sul Mac del capitolo 13 (misurati su un Mac, come vi è indicato), vengono da misure fatte su
una sola macchina: AMD Ryzen 5 3600, 48 GB di RAM, NVIDIA RTX 5060 Ti 16 GB, Windows 11, con il file del modello UD-IQ3_XXS quando non è indicato altro. Quando un numero è calcolato a
partire dalle misure, e non misurato direttamente, la pagina lo dice.

## Linea del tempo

```mermaid
timeline
    title Inkwell, le versioni
    v0.1.0 (2026-12-01) : reference su CPU, generazione su CUDA con un solo graph per token
                        : prefill a blocchi, KV compressa (8, 4 bit e mista)
                        : cache KV su disco, server OpenAI e Ollama
    v0.2.0 (2026-12-02) : modalità precisa sui pesi NVFP4 ufficiali
                        : API Anthropic per Claude Code, console didattica
    v0.3.0 (2026-12-02) : modalità ultra-veloce per le schede da 12 GB
    v0.4.0 (2026-12-02) : lettura dei prompt sui tensor core int8
                        : checkpoint su richiesta (cache_control)
    v0.5.0 (2026-12-04) : kernel di attenzione e di moltiplicazione riscritti dopo la profilazione
                        : benchmark riproducibili
    v0.6.0 (2026-12-05) : più veloce di llama.cpp a parità di bit, nel prompt e nella generazione
                        : attenzione con gli interi, nuovo kernel degli esperti, guardia contro i loop
    v0.7.0 (2026-12-10) : in RAM solo gli esperti meno usati, uno per uno
                        : copia in blocco nella scheda durante la lettura del prompt
    v0.7.1 (2026-12-11) : un secondo motore per i Mac con chip Apple (Metal)
    v0.7.3 (2026-12-12) : Mac più veloce, KV compressa anche su Metal
    v0.7.4 (2026-12-12) : cache degli esperti gestita dalla scheda (CUDA)
                        : confronto con llama.cpp sul Mac
    v0.8.0 (2026-12-13) : file del modello, cache su disco e richieste controllati prima dell'uso
                        : sessioni con nome, controlli con PASS o FAIL, prompt sulle unità per le matrici dell'M5
    v0.8.1 (2026-12-20) : copie degli esperti più usati nella VRAM ancora libera (idea di Strata)
                        : LoRA sull'uscita dell'attenzione, da accendere per richiesta
    v0.8.2 (2026-12-21) : checkpoint più piccoli e lettura del prompt ripetibile (idee di basalt)
    v0.9.0 (2026-12-22) : il contesto di un loop in ogni risposta, la skill per Claude Code come plugin
                        : un test fisso di generazione di codice; motore invariato
    v0.10.0 (2026-12-29) : Qwen4-35B-A3B (CUDA e Metal) e Mistral 5 Nano (CUDA), con LoRA e cache su disco
```

![La velocità di Inkwell versione per versione, e llama.cpp](history_speed.png)

Il grafico è disegnato da `tools/plot_history.py` a partire dalle misure elencate nello script. Le prime misure su
contesto lungo sono state fatte prima della 0.4 (2026-12-02, con il motore della 0.2 e della 0.3); per la prima
versione ci sono solo numeri su contesto corto, nei messaggi dei commit. Dalla 0.6 in poi le stesse prove sono state
eseguite con ogni versione: i grafici di [benchmark.it.md](benchmark.it.md#versione-per-versione) le mettono una
accanto all'altra, per CUDA e per il Mac.

## Il modello in un disegno

Inkling-2-Mini ha 24 strati di pesi, ma i 12 centrali (dal 6 al 17) vengono applicati tre volte. Quindi ogni token
attraversa **48 passaggi**. Ogni passaggio ha due parti:

- **l'attenzione**: il token guarda indietro ai token precedenti. In 40 passaggi su 48 guarda solo gli ultimi 1.024
  token (una *finestra scorrevole*); in 8 passaggi (gli strati 5 e 23, e gli strati 11 e 17 in ciascuno dei tre giri)
  li guarda **tutti** (gli strati *globali*);
- **gli esperti** (*mixture of experts*, abbreviato MoE, "miscela di esperti"): un piccolo selettore sceglie 8 reti
  su 128, e lavorano solo quelle 8.

```mermaid
flowchart LR
    E[token<br/>embedding] --> L0[strati 0-5<br/>una volta]
    L0 --> LOOP[strati 6-17<br/>tre volte]
    LOOP --> L18[strati 18-23<br/>una volta]
    L18 --> O[probabilità del<br/>token successivo]
    subgraph pass [ciascuno dei 48 passaggi]
      A[attenzione:<br/>finestra di 1.024 token<br/>o tutti i token in 8 passaggi] --> X[il selettore sceglie<br/>8 esperti su 128]
    end
```

## 1. Scrivere un token è un problema di memoria

**Il problema in una frase:** per scrivere ogni nuovo token la scheda deve rileggere i pesi del modello, e leggere è
più lento che calcolare.

**L'idea.** Bisogna contare i byte, non le operazioni. Per ogni token generato il motore legge circa 2,8 GB di pesi
(solo gli 8 esperti scelti, ma in tutti i 48 passaggi). La scheda legge la sua memoria a circa 420 GB/s (misurati).
Quindi:

> **limite = banda di memoria / byte letti per token = 420 GB/s / 2,8 GB ≈ 150 token/s**

Nessun trucco di calcolo può superare questo numero: lo supera solo chi legge meno byte.

**Un paragone.** La banda di memoria è come la larghezza di un'autostrada tra un magazzino (la VRAM) e una fabbrica
(le unità di calcolo). La fabbrica potrebbe assemblare molto più di quanto l'autostrada riesca a portarle, quindi il
ritmo lo decidono i camion. Un'autostrada più larga, o scatole più piccole, vogliono dire più prodotti finiti all'ora.
Il paragone smette di funzionare in un punto: su un'autostrada vera i camion possono aspettare in un parcheggio vicino
alla fabbrica, mentre su una GPU i dati che non vengono usati subito vanno ripresi dal magazzino.

Per questo la 0.1 ha concentrato gli sforzi su tre cose:

- **leggere meno**: i pesi restano compressi (da 2 a 4 bit per valore) e vengono espansi solo dentro il chip, dove
  servono;
- **leggere una volta sola**: più passaggi vengono fusi in un unico kernel (*kernel fusion*; un kernel è un piccolo
  programma che gira sulla GPU), così i risultati intermedi non tornano in memoria;
- **non aspettare mai**: l'intero token viene registrato una volta come *CUDA graph* (CUDA è il sistema di NVIDIA per
  programmare le sue schede; un graph è la registrazione di molti kernel) e poi rieseguito, e il token successivo viene
  scelto sulla scheda, così il processore del PC non entra mai nel ciclo.

```mermaid
flowchart LR
    W[(pesi nella VRAM<br/>~2,8 GB letti per token)] -->|420 GB/s| K[kernel<br/>espandono e moltiplicano]
    KV[(cache KV<br/>cresce con il testo)] -->|letta a ogni token| K
    K --> T[un token]
    T -->|resta sulla GPU| K
```

**Che cosa abbiamo misurato (0.1, contesto corto, nella storia dei commit):** il primo motore CUDA scriveva 40 token/s;
i kernel fusi lo hanno portato a 58,8; calcolare gli esperti con prodotti di numeri interi a 8 bit (l'istruzione *dp4a*
della GPU, che moltiplica quattro coppie di numeri a 8 bit in un colpo solo) a 64,5.

**E la cache KV.** Anche la memoria della conversazione viene letta a ogni token. Con la KV a 4 bit ogni token costa
9 KB negli 8 passaggi globali, quindi a 128K token si leggono circa 1,2 GB in più per ogni token (calcolato:
131.072 × 9.216 byte). Il limite a 128K diventa circa 420 / (2,8 + 1,2) ≈ 105 token/s (calcolato); la 0.5 ne misura 52.

**Che cosa può andare storto per la qualità:** nell'idea in sé, niente. I kernel fusi devono calcolare esattamente
quello che calcolavano i passaggi separati; lo si verifica confrontandoli con un'implementazione semplice del modello
su CPU (capitolo 9).

<details><summary><b>Domanda 1.1</b> La tua scheda ha 448 GB/s e il modello legge 2,8 GB per token. Qual è la
velocità massima possibile, e perché non la raggiungerai mai?</summary>

448 / 2,8 = 160 token/s. Non la raggiungerai perché la scheda non legge mai la memoria al suo picco teorico (qui
circa 420 GB/s misurati), perché la cache KV aggiunge byte man mano che il testo cresce, e perché tra un kernel piccolo
e l'altro restano dei vuoti.
</details>

<details><summary><b>Domanda 1.2</b> La generazione rallenta man mano che la conversazione cresce. Con l'idea dei byte
per token, perché il rallentamento è una retta se si guarda 1/velocità?</summary>

Il tempo per token è (byte dei pesi + byte della KV per token × token in memoria) / banda. Cioè a + b·n: una costante
più un termine che cresce in modo lineare con n. Inkpen usa proprio questa retta per prevedere la velocità a qualunque
lunghezza del contesto.
</details>

<details><summary><b>Domanda 1.3</b> Perché comprimere i pesi da 4 a 3 bit rende la generazione più veloce, anche se
poi la scheda li deve espandere?</summary>

Perché l'espansione avviene dentro il chip, che ha calcolo da vendere, mentre la lettura dalla memoria è il collo di
bottiglia. Meno byte letti vogliono dire più token al secondo.
</details>

## 2. Leggere un prompt è un problema di calcolo

**Il problema in una frase:** quando si manda un documento lungo, tutti i suoi token si possono elaborare insieme, e
allora il limite non è più la memoria ma il calcolo.

**L'idea.** Nel *prefill* (la lettura del prompt) il motore prende 512 token alla volta. Ogni peso letto dalla memoria
serve a 512 token invece che a uno solo, quindi la memoria smette di essere il limite e il lavoro vero diventano le
moltiplicazioni. Le schede grafiche hanno unità apposta, i **tensor core**, che moltiplicano piccole matrici con una
sola istruzione. Con la 0.4 Inkwell ha cominciato a espandere i pesi compressi in numeri interi a 8 bit e a
moltiplicarli sui tensor core int8.

```mermaid
flowchart TB
    subgraph decode [generazione: un token alla volta]
      d1[legge 2,8 GB di pesi] --> d2[usa ogni peso una volta]
    end
    subgraph prefill [prompt: 512 token alla volta]
      p1[legge i pesi una volta] --> p2[usa ogni peso 512 volte<br/>sui tensor core]
    end
```

**Il conto semplice.** Leggere 512 token costa la stessa lettura di pesi che serve per scrivere un token, ma 512 volte
le moltiplicazioni: per questo il prompt dipende da quanto in fretta la scheda moltiplica, non da quanto in fretta
legge.

**Un paragone.** I tensor core lavorano come una catena di montaggio: una volta che i pezzi sono sul nastro, ogni
movimento produce un intero lotto, invece di un oggetto alla volta fatto a mano. Il prefill riempie il nastro con 512
token, così ogni consegna di pesi alimenta tanti prodotti. Il paragone ha un limite: una catena vera può lavorare
anche con un solo pezzo sul nastro, mentre un tensor core lavora su un blocco di numeri di dimensione fissa e con un
token solo non guadagna niente. Per questo non aiuta la generazione.

**Che cosa abbiamo misurato:** la 0.1 leggeva 345 e poi 467 token/s su un prompt da 1.000 token (storia dei commit).
La 0.4, con i tensor core int8, leggeva un prompt da 512 token a 1.068 token/s; a 32K token la lettura del prompt è
passata da 471 a 906 token/s (KV a 4 bit), circa il doppio.

**Che cosa può andare storto per la qualità:** le attivazioni (i numeri che passano da uno strato all'altro) vengono
arrotondate a 8 bit con una scala ogni 32 valori prima della moltiplicazione. La verifica: la perplessità (quanto il
modello è sorpreso da un testo vero; più bassa è, meglio è) rispetto al
modello di riferimento a 8 bit è rimasta la stessa entro il rumore (capitolo 9).

<details><summary><b>Domanda 2.1</b> Perché il prefill prende 512 token alla volta e non tutto il prompt in un colpo
solo?</summary>

Per la memoria. I risultati intermedi di un blocco devono stare nella VRAM insieme ai pesi e alla cache KV. Sono stati
provati blocchi da 1.024 token: il 10-15% più veloci, ma con 0,4 GB di VRAM in più, cioè circa 45K token di contesto
in meno.
</details>

<details><summary><b>Domanda 2.2</b> Nella generazione un tensor core più veloce non servirebbe. Perché?</summary>

Perché nella generazione ogni peso serve a un solo token: la scheda passa il tempo ad aspettare la memoria, non a
moltiplicare.
</details>

## 3. La cache KV: comprimere la memoria prima dei pesi

**Il problema in una frase:** la memoria della conversazione cresce a ogni token, e a 256K token non sta più accanto
ai pesi.

**L'idea.** Per ogni token il modello conserva due vettori per strato, le *chiavi* e i *valori* (in inglese *keys* e
*values*, da cui la sigla KV), così i token successivi possono guardarlo. Inkwell li conserva compressi, in gruppi di
32 valori con una scala a 16 bit per gruppo:

- con **8 bit** per valore (il formato `q8`) ogni token occupa 17 KB negli 8 passaggi globali;
- con **4 bit** per valore (`q4`) ogni token occupa 9 KB;
- il formato **misto** tiene a 8 bit gli ultimi 8.192 token, perché sono quelli che il modello guarda di più, e
  conserva a 4 bit quelli più vecchi.

**Un paragone.** La cache KV è come gli appunti presi durante la lettura di un libro lungo: per rispondere a una
domanda sul capitolo 3 si guardano gli appunti invece di rileggere il capitolo. Scrivere gli appunti in forma
abbreviata (8 o 4 bit) occupa meno carta ma perde qualche dettaglio; il formato misto scrive per esteso le ultime
pagine e abbrevia le più vecchie. Il paragone smette di funzionare perché il modello non sceglie che cosa annotare:
prende appunti su ogni token, e negli strati globali li rilegge tutti per ogni parola nuova.

Servono solo agli 8 passaggi globali: i 40 passaggi a finestra scorrevole tengono al massimo 1.024 token, 250 MB fissi.
La finestra scorrevole è come ricordare solo le ultime pagine lette: costa sempre la stessa memoria, per quanto lungo
sia il libro. Funziona per la maggior parte dei passaggi perché il testo intero resta comunque a disposizione nei
passaggi globali.

```mermaid
flowchart LR
    subgraph mixed [KV mista, uno strato globale]
      OLD[token più vecchi<br/>4 bit] --- NEW[ultimi 8.192 token<br/>8 bit, in un anello]
    end
    NEW -->|quando un token invecchia<br/>resta solo a 4 bit| OLD
```

**Il conto semplice.** 256K token × 9 KB fanno circa 2,3 GB a 4 bit, contro 8,6 GB a 16 bit (calcolati). Su una scheda
da 16 GB con 11,7 GB di pesi ci stanno solo le versioni compresse.

**Che cosa abbiamo misurato:** il costo in qualità rispetto alla memoria a 16 bit, su 48K token, espresso come ΔNLL
(quanto il modello è più "sorpreso" dal testo vero, in nat per token, un'unità di informazione come i bit: +0,001 è circa lo 0,1% di perplessità in più):
8 bit +0,0004, mista +0,0005, 4 bit +0,0017. Per avere una scala: portare i pesi da 4 a 3 bit costa +0,0046. Per questo
si comprime prima la memoria, e i pesi per ultimi.

**Che cosa può andare storto per la qualità:** 4 bit sono pochi per valori molto diversi dentro lo stesso gruppo, e
l'errore cresce nelle risposte lunghe. Per questo il formato misto tiene a 8 bit il passato recente.

**L'arrotondamento, in parole di tutti i giorni.** La quantizzazione è come arrotondare i prezzi ai 5 centesimi:
ogni singolo prezzo cambia pochissimo, ma su uno scontrino lungo le piccole differenze si sommano. Una scala per ogni
gruppo di 32 valori è come decidere, scaffale per scaffale, se arrotondare ai centesimi o agli euro, a seconda dei
prezzi di quello scaffale. Dove il paragone smette di funzionare: uno scontrino somma soltanto gli errori, mentre il
modello li moltiplica attraverso 48 passaggi; per questo le piccole differenze di ΔNLL si misurano con attenzione.

<details><summary><b>Domanda 3.1</b> Perché la KV mista tiene a 8 bit gli <i>ultimi</i> token e non i
primi?</summary>

Perché la maggior parte dell'attenzione va al testo recente: la risposta di solito dipende più dagli ultimi paragrafi
che dall'inizio. Spendere bit lì costa poca memoria (un *anello*: un'area di dimensione fissa che sovrascrive il dato più vecchio) e protegge quello che conta di più.
</details>

<details><summary><b>Domanda 3.2</b> Si dice che q8_0 di llama.cpp e q8 di Inkwell danno "la stessa qualità". Che cosa
lo rende vero?</summary>

Il formato è lo stesso: gruppi di 32 valori con una scala a 16 bit. Vengono conservati gli stessi numeri, quindi il
modello vede la stessa memoria.
</details>

## 4. Due formati dei pesi: preciso (NVFP4) e ultra-veloce

**Il problema in una frase:** un file di pesi più piccolo è più veloce ma meno preciso, e il compromesso giusto dipende
da quanto è lunga la conversazione.

**L'idea.** Il modello è stato pubblicato con gli esperti in **NVFP4**, un formato a 4 bit in virgola mobile con una
scala ogni 16 valori. Inkwell esegue NVFP4 direttamente (dalla 0.2), quindi la modalità *precisa* usa gli esperti
pubblicati bit per bit, senza un secondo arrotondamento. Quando una conversazione non sta più accanto a questi pesi, il
server passa al file *veloce*, più piccolo (IQ3_XXS, circa 3 bit); sulle schede da 12 GB usa il file *ultra-veloce*
(IQ2_XXS, circa 2 bit, dalla 0.3).

**Che cosa abbiamo misurato** (32K token, rispetto al modello a 8 bit): preciso 97,5% di stesso token top-1 e ΔNLL
+0,0011; veloce 96,6% e +0,0047; ultra-veloce 93,3% e +0,0207, in 9,8 GiB di VRAM.

**Un paragone.** I tre file sono come la stessa cartina stampata a tre scale: quella grande mostra ogni strada, quella
piccola sta in tasca ma accorpa qualche vicolo. Si prende la cartina grande finché entra nella borsa e si passa alla
piccola solo quando non ci sta più. Il paragone ha un limite: una cartina perde dettaglio in modo uniforme, mentre un
modello compresso può andare benissimo sulla maggior parte delle parole e sbagliarne una rara; per questo il confronto
si fa su decine di migliaia di token.

**Che cosa può andare storto per la qualità:** il file ultra-veloce sceglie un token successivo diverso circa una volta
su 15, contro una su 30 del file veloce. Si usa solo se lo si chiede o se nient'altro ci sta.

<details><summary><b>Domanda 4.1</b> Perché "eseguire direttamente il formato pubblicato" è meglio che convertirlo in
un altro formato a 4 bit?</summary>

Ogni conversione arrotonda di nuovo i numeri. Usare il formato in cui il modello è stato addestrato e pubblicato
conserva esattamente i valori che i suoi autori hanno distribuito.
</details>

## 5. Riprendere senza rileggere

**Il problema in una frase:** dopo un riavvio un agente per il codice rimanda tutta la conversazione, e leggere 128K
token richiede minuti.

**L'idea.** Dopo un prompt lungo lo stato del modello viene salvato su disco: le righe KV degli strati globali e dei
*checkpoint* ai confini dei messaggi (la memoria a finestra scorrevole e qualche piccolo stato). Un prompt successivo che
inizia nello stesso modo ricarica la parte salvata più lunga e legge solo quello che è nuovo (dalla 0.1). Dalla 0.4 un
client può anche chiedere un checkpoint nel punto che preferisce (`cache_control`).

```mermaid
sequenceDiagram
    participant C as client (Claude Code, pi)
    participant I as Inkwell
    participant D as disco (kvcache/)
    C->>I: conversazione, 128K token
    I->>I: la legge (circa 2 minuti e mezzo)
    I->>D: salva lo stato, da solo
    Note over I: riavvio, crash, mattina dopo
    C->>I: la stessa conversazione + una domanda nuova
    I->>D: cerca il prefisso salvato più lungo
    D-->>I: stato ricaricato (0,8 s)
    I->>C: risposta (3 s)
```

**Un paragone.** Un checkpoint è un segnalibro salvato che ricorda anche gli appunti: quando si torna al libro lo si
apre alla pagina giusta con gli appunti in mano, invece di rileggerlo dalla prima pagina. Il paragone smette di
funzionare in un punto: un segnalibro va bene per qualunque edizione del libro, mentre un checkpoint vale solo se il
testo che lo precede è esattamente lo stesso, fino all'ultimo carattere.

**Che cosa abbiamo misurato** (0.5, 128K token, avvio del server compreso): di nuovo a una risposta in 9,3 s con la KV
a 8 bit e in 8,2 s con quella a 4 bit, da solo. llama.cpp impiega 16,1 s e 16,5 s, ma solo se qualcuno ha salvato e
ripristinato a mano il suo slot; altrimenti rilegge tutto, 140 s.

**Che cosa può andare storto per la qualità:** niente, se lo stato è esatto: il modello ritrova la stessa memoria che
aveva. Il rischio è un file non aggiornato; per questo Inkwell dà a ogni file il nome di un'impronta (*hash*) del prompt
a cui appartiene: un codice breve calcolato dal testo, che cambia se cambia anche un solo carattere.

<details><summary><b>Domanda 5.1</b> Un checkpoint si salva solo ai confini dei messaggi. Perché non dopo ogni
token?</summary>

Ogni checkpoint costa spazio su disco e tempo per scriverlo, e un client rimanda sempre messaggi interi: uno stato a
metà di un messaggio non verrebbe mai riusato.
</details>

## 6. La 0.5: gli stessi kernel, scritti per l'hardware

**Il problema in una frase:** a contesto lungo i kernel di attenzione usavano solo dal 3 al 25% della banda di memoria
della scheda, quindi la GPU aspettava invece di lavorare.

**L'idea.** Un profiler dei kernel (*Nsight Compute*, di NVIDIA) misura, per un singolo kernel, quanta banda usa, quanto
sono occupate le unità di calcolo e perché i suoi thread si fermano. Ha mostrato quattro tipi di spreco, ciascuno con
un rimedio noto:

- **letture byte per byte.** Un kernel gira come migliaia di piccoli esecutori in parallelo, i *thread*. La memoria
  compressa veniva letta un byte alla volta, quindi dei 32 byte che la memoria
  consegnava ogni volta se ne usavano solo da 5 a 8. Rimedio: ogni thread legge 16 byte contigui in un colpo solo
  (*letture vettoriali*).
- **conflitti di banco.** La memoria condivisa (una piccola memoria veloce dentro ogni processore della GPU) è divisa in
  32 banchi; quando molti thread scrivono nello stesso banco fanno la fila. Trasporre V con scritture singole causava
  conflitti a 14,7 vie. Rimedio: lasciare V com'è e far leggere i tensor core già in forma trasposta con `ldmatrix`, un'istruzione della GPU che
  carica una piccola matrice direttamente nella forma che serve ai tensor core.
- **onde mezze vuote.** La scheda ha 36 processori (gli *SM*, *streaming multiprocessor*); un lavoro diviso in 128
  blocchi gira a onde da 72 (due per SM), e l'ultima onda era quasi vuota. Rimedio: dividere le chiavi degli strati
  globali in fino a 9 parti, così il lavoro diventa di 576 blocchi, onde intere; un piccolo kernel poi ricombina le
  parti.
- **divisioni pensate per il massimo.** Il kernel della generazione divideva tra i suoi blocchi il contesto *allocato*
  (per esempio 140K) anche quando il testo era lungo 4K. Rimedio: dividere le chiavi visibili adesso.

**Un paragone.** Si immaginino 36 cassieri (i processori) e 128 clienti (i blocchi di lavoro), con due clienti per
cassiere alla volta. Il primo giro serve 72 clienti, il secondo solo 56, e 16 cassieri restano senza niente da fare.
Dividendo la spesa di ogni cliente in 9 cestini più piccoli si ottengono 576 cestini, che si dividono in giri pieni da
72, e alla fine un ultimo cassiere somma gli scontrini di ogni cliente. Il paragone smette di funzionare perché dei
clienti veri non accetterebbero il passaggio in più, mentre sulla GPU ricombinare i risultati parziali costa solo una
frazione di millisecondo.

```mermaid
flowchart LR
    Q[domande di 64 token] --> S1[parte 1 delle chiavi]
    Q --> S2[parte 2]
    Q --> S9[... parte 9]
    S1 --> M[ricombina: pesa ogni parte<br/>con il suo massimo, più il sink]
    S2 --> M
    S9 --> M
    M --> OUT[risultato dell'attenzione]
```

**Il conto semplice.** Dividere le chiavi è un'operazione esatta: ogni parte calcola il proprio massimo m, la propria
somma l e i propri valori pesati O; la ricombinazione riscala ogni parte per e^(m_parte − M), dove M è il massimo più
grande, e divide per la somma totale. Il risultato è lo stesso di un solo passaggio su tutte le chiavi, a parte gli
arrotondamenti. Il *sink* dello schema è un posto in più su cui questo modello può mettere l'attenzione quando nessun
token la merita; si aggiunge una volta sola, nella ricombinazione.

**Che cosa abbiamo misurato:**

| kernel (uno strato globale, circa 130K chiavi) | 0.4 | 0.5 |
|---|---|---|
| attenzione del prompt, 512 token | ~90 ms | 28 ms |
| attenzione della generazione, KV a 4 bit | 1,49 ms | 0,62 ms |
| attenzione della generazione, KV a 8 bit | 1,67 ms | 0,94 ms |

Sull'intero motore, con la KV a 4 bit: lettura del prompt da 906 a 1.094 token/s a 32K e da 639 a 941 a 128K;
generazione da 56,1 a 63,0 a 32K e da 38,6 a 52,1 a 128K. Anche le moltiplicazioni degli esperti ora lanciano le letture
due passi prima, e quelle in NVFP4 e Q8_0 sono diventate 2,2 volte più veloci.

![Inkwell 0.5 e llama.cpp con la KV allo stesso numero di bit](history_vs_llamacpp.png)

**Che cosa può andare storto per la qualità:** una divisione in parti o una somma in un ordine diverso cambiano gli
arrotondamenti. Il motore comunque non è deterministico bit per bit (capitolo 9), quindi la verifica è statistica:
perplessità su più giri e test dell'ago.

<details><summary><b>Domanda 6.1</b> Perché leggere 16 byte per thread aiuta, se il numero totale di byte è lo
stesso?</summary>

La memoria consegna i dati a pezzi da 32 byte. Se 32 thread leggono ciascuno un byte da posti diversi, la scheda va a
prendere tanti pezzi e di ognuno usa pochi byte. Se thread consecutivi leggono blocchi consecutivi da 16 byte, ogni
byte preso viene usato.
</details>

<details><summary><b>Domanda 6.2</b> Dividere le chiavi in 9 parti aggiunge lavoro (scrivere i risultati parziali e
ricombinarli). Perché è comunque più veloce?</summary>

Perché senza la divisione buona parte della scheda restava ferma nell'ultima onda. Un po' di lavoro in più distribuito
su tutti i 36 processori costa meno che lasciarne metà ad aspettare.
</details>

<details><summary><b>Domanda 6.3</b> Dopo la 0.5 llama.cpp legge ancora più in fretta i prompt nuovi fino a 128K token,
mentre Inkwell scrive più in fretta. Con i capitoli 1 e 2, quale parte di ciascun motore è messa meglio a
punto?</summary>

La scrittura è limitata dalla memoria: Inkwell legge meno byte per token e spreca meno banda a contesto lungo. La
lettura di un prompt è limitata dal calcolo: i kernel di moltiplicazione di llama.cpp tengono i tensor core più
occupati.
</details>

## 7. La 0.6: ogni parte del token, e cosa non ha funzionato

**Il problema in una frase:** dopo la 0.5 llama.cpp leggeva ancora i prompt nuovi circa il 26% più in fretta, e non
c'era più un singolo kernel che prendesse la maggior parte del tempo. Il resto era sparso in tanti pezzi piccoli.

**Il piano.** Prima si misura, poi si sistema il pezzo più grande, si misura di nuovo e si tiene la modifica solo se
passa i controlli di qualità; poi si ricomincia. Il piano aveva tre obiettivi, scritti prima di cominciare:
- lettura del prompt a 32K token: almeno 1.800 token/s;
- generazione a 32K token: almeno 75 token/s;
- generazione a 128K token con la memoria a 8 bit: almeno 55 token/s.

Due idee sono venute dallo studio di altri due motori open source per lo stesso modello:
- [InklingEngine](https://github.com/ManyGlue0/InklingEngine) (MIT): la forma della moltiplicazione degli esperti e
  l'idea di un unico grande kernel per tutto il passo MoE. La prima è rimasta; la seconda non ha superato le misure
  (più sotto).
- [octoling](https://github.com/mikan-919/octoling) (MIT).

### Leggere il prompt: quattro correzioni, da 1.307 a 1.844 token/s

Il profilo di un blocco di 2.048 token, con circa 30K token di contesto, ha mostrato dove andava il secondo e mezzo:
- gli esperti prendevano un terzo del tempo;
- l'attenzione un quinto;
- una sola operazione minuscola prendeva 142 ms, quasi un decimo.

| modifica | perché aiuta | prompt a 32K, memoria a 4 bit |
|---|---|---|
| blocchi da 2.048 token invece di 512 (scelti all'avvio in base alla memoria libera) | ogni peso letto dalla memoria serve il quadruplo dei token | 1.307 |
| un nuovo kernel per gli esperti: 64 righe di pesi × 64 token per blocco, ogni thread decodifica un intero gruppo di 32 pesi | il lavoro di decodifica (intestazione del blocco, scala, segni) si fa una volta ogni 32 valori invece di quattro | 1.533 |
| la convoluzione corta resa parallela nel tempo | scorreva i 2.048 token uno dopo l'altro con 8-18 blocchi di thread su una scheda da 36 processori: da 142 a 20 ms | 1.681 |
| le proiezioni dense a 8 bit sullo stesso kernel nuovo | risultati identici fino all'ultimo bit, da 143 a 105 ms | 1.740 |
| meno registri per thread nel kernel degli esperti, e un kernel nuovo per le piccole matrici f32 | 4 blocchi per processore invece di 3; le matrici da 64 righe non riempiono più metà di un riquadro da 128 | **1.844** |

**Un paragone per la convoluzione.** Una convoluzione corta somma a ogni valore i tre precedenti, con dei pesi
fissi. Il vecchio kernel aveva un lavoratore per ogni colonna di un foglio di calcolo, e ognuno scendeva lungo la sua
colonna dalla riga 1 alla riga 2.048. Ma la riga 1.000 ha bisogno solo delle righe 997-999, che sono già scritte
nell'input: così 128 lavoratori possono prendere 16 righe ciascuno della stessa colonna, tutti insieme. Il risultato
è lo stesso, e le somme si fanno nello stesso ordine. Il paragone smette di funzionare quando una convoluzione vera
*riprende* i propri risultati: allora le righe dipendono davvero l'una dall'altra. Questa no.

**Meno registri, più lavoratori.** Ogni processore ha un numero fisso di *registri*, la memoria più veloce, divisa fra
tutti i thread che ci girano. Un kernel che chiede 168 registri per thread lascia posto per soli 3 blocchi per
processore: quando un blocco aspetta la memoria, ce ne sono pochi altri a cui passare. Limitando il kernel a 128
registri girano 4 blocchi. Il compilatore tiene a portata di mano meno valori, e questo è un costo, ma il blocco in
più nasconde una parte maggiore delle attese.

### Generare i token: tanti pezzi piccoli

Scrivere un token con 32K token di contesto richiedeva 15,8 ms e leggeva **4,1 GB** di memoria (misurato con Nsight
Compute). A 448 GB/s servono almeno 9,2 ms, quindi il limite era di circa 109 token/s (calcolato dai due numeri
misurati). Il tempo era diviso così:

```mermaid
pie showData
    title Un token a 32K, prima della 0.6 (ms, misurati togliendo un tipo di kernel alla volta)
    "esperti (8 su 128)" : 4.6
    "proiezioni dell'attenzione" : 2.6
    "attenzione" : 2.1
    "~15 kernel piccoli per layer" : 4.0
    "testa di uscita e il resto" : 2.5
```

I numeri vengono da una **ablazione**: si fa girare la stessa versione con un tipo di kernel spento
(`INKWELL_SKIP=nome`), e il tempo risparmiato è il costo di quel kernel dentro il token vero, attese comprese. Durante
una prova così le risposte sono sbagliate, quindi serve solo a misurare il tempo.

Che cosa è cambiato, nell'ordine (generazione a 32K token, memoria a 4 bit, il più veloce di 24 blocchi da 32
token):

| modifica | perché aiuta | token/s |
|---|---|---|
| (partenza) | | 63,4 |
| la piccola matrice del controllore del loop: un blocco per ogni riga del risultato | girava con 192 lavoratori per 3,5 MB di pesi, a un quarto della velocità della memoria | ~66 |
| due kernel fusi con i vicini (il router quantizza anche l'ingresso degli esperti; il mix in profondità fa anche la convoluzione corta) | ogni confine fra kernel costa circa 5 µs, mentre la GPU si svuota e si riempie di nuovo | ~66 |
| l'attenzione dei layer a finestra divisa in 16 parti invece di 8 | 64 blocchi lasciavano fermi metà dei 36 processori | ~67 |
| gli esperti: 4 righe per blocco invece di 16 | blocchi più piccoli e più numerosi tengono in volo più letture | ~69 |
| il mix in profondità su 9 blocchi con una barriera invece di uno solo | un solo blocco da 1.024 thread non può usare 36 processori | ~70 |
| **l'attenzione sulla memoria a 4 e 8 bit con prodotti scalari interi** (più sotto) | | **71,9** |

**L'attenzione: il vero limite erano i registri.** A 128K token con la memoria a 8 bit, l'attenzione dei layer
globali è il pezzo più grande di un token. Il vecchio kernel trasformava ogni byte salvato in un numero in virgola
mobile e lo moltiplicava per la query in virgola mobile. Nsight Compute ha mostrato perché era lento, e non erano i
calcoli in sé:
- usava 168 registri per thread;
- quindi su ogni processore entravano solo 4-6 gruppi di thread (*warp*);
- con così pochi warp le letture dalla memoria in volo non bastavano, e la memoria lavorava a circa il 40% della sua
  velocità.

La correzione fa i prodotti scalari **con gli interi**, con `dp4a`, un'istruzione che moltiplica quattro coppie di
interi a 8 bit e le somma in un colpo solo:
- la query si arrotonda a 8 bit, con una scala ogni 16 numeri;
- una chiave a 4 bit si usa così come è salvata: due numeri per byte, separati con una maschera, senza nessuna
  conversione;
- una chiave a 8 bit si usa come i suoi byte.

Quattro `dp4a` per testa sostituiscono sedici conversioni e sedici moltiplicazioni. Con meno valori da tenere, il
kernel sta in 128 registri e girano il doppio dei warp. Risultati:
- 32K token, memoria a 4 bit: da 68,6 a 71,9 token/s;
- 128K token, memoria a 8 bit: da 48,1 a 53,2 token/s.

**Il calcolo semplice.** Prendiamo un valore di chiave a 4 bit salvato, q (da 0 a 15, che vuol dire q − 8), una scala
di gruppo s per la chiave, e una query arrotondata a x ≈ d·x̂, con x̂ un intero da −127 a 127:

```
chiave · query ≈ s·d · ( Σ q·x̂  −  8·Σ x̂ )
```

La prima somma è quella che `dp4a` calcola dai mezzi byte grezzi. La seconda non dipende dalla chiave, quindi si
calcola una volta per query. In virgola mobile resta una sola moltiplicazione per s·d.

**Che cosa può andare storto per la qualità:** arrotondare la query a 8 bit aggiunge un errore di al più mezzo passo
su 127, molto più piccolo dell'arrotondamento a 4 bit che la chiave salvata ha già. È stato controllato come ogni
altra modifica (capitolo 9):
- ppl ΔNLL con memoria a 8 bit / mista / a 4 bit: +0,0058 / +0,0056 / +0,0056, dentro la banda di rumore da +0,0057 a
  +0,0067;
- test dell'ago a 128K token: 3 su 3;
- GPU contro CPU: lo stesso scarto medio di prima.

### Cosa non ha funzionato

Questi tentativi sono stati misurati, non hanno reso, e sono stati tolti. Restano qui perché insegnano quanto quelli
riusciti. Il codice di ognuno è conservato come patch.

| tentativo | l'idea | che cosa è successo | perché |
|---|---|---|---|
| **un solo kernel per tutto il passo MoE** (router, gate/up degli esperti, attivazione, down, somma) | cinque confini fra kernel per layer diventano uno; la GPU non si svuota mai | 15,1 ms per token contro 14,7 | dentro un kernel unico i passi si incontrano a una barriera, e una barriera funziona solo se tutti i blocchi sono sulla scheda insieme: al massimo 144 blocchi. I kernel separati ne lanciano circa 4.600 piccoli e tengono in volo più letture. I confini risparmiati non compensavano |
| **attenzione sui tensor core per la generazione** (chiavi e valori trasformati in float a 16 bit nella memoria condivisa, poi le unità per le matrici) | i tensor core fanno 16×8×16 moltiplicazioni in un'istruzione | sui layer a finestra +0,3% nel token vero. Sui layer globali a 4 bit 2 volte più lenta | convertire la memoria a 4 bit in float a 16 bit e salvarla costa più delle moltiplicazioni che risparmia, e quel passo gira un blocco alla volta |
| **caricare in anticipo i pesi successivi nella cache** (mentre finisce il kernel precedente) | la memoria è ferma durante i kernel piccoli | nessun cambiamento | |
| **più o meno righe per blocco** nelle proiezioni | | nessun cambiamento | giravano già a ~88% della velocità della memoria |

**Un paragone per il MoE fuso.** Una cucina con cinque postazioni (taglio, cottura, condimento, impiattamento,
servizio). Con un foglietto d'ordine per ogni postazione, ognuna parte appena ha lavoro, e centinaia di ordini piccoli
tengono tutti occupati. Con un foglietto unico per tutto il pasto, ogni cuoco deve aspettare al passe finché tutti i
cuochi hanno finito quel passo, e possono lavorare solo tanti cuochi quanti la cucina ne contiene insieme. Su questa
scheda quel limite è costato più del passaggio di foglietti che faceva risparmiare. Il paragone si ferma qui: su una GPU
più grande, o con esperti più pesanti, il bilancio potrebbe pendere dall'altra parte.

### Contro llama.cpp, a parità di bit

Stesso file (UD-IQ3_XXS), stessa scheda, misurato il 2026-12-05 senza nient'altro sulla GPU (1,1-1,2 GB di memoria
video usati da Windows). Inkwell 0.6: `bench.ps1`, mediana di 3. llama.cpp: llama-server b12858 (flash attention
attiva), i tempi del server stesso, mediana di 3. Token/s, prompt / generazione:

| memoria | contesto | Inkwell 0.6 | llama.cpp | Inkwell è più veloce del |
|---|---|---|---|---|
| 8 bit | 32K | 1.861 / 68,5 | 1.389 / 57,6 | 34% / 19% |
| 8 bit | 128K | 1.321 / 52,7 | 1.068 / 42,6 | 24% / 24% |
| 4 bit | 32K | 1.869 / 71,5 | 1.428 / 58,4 | 31% / 22% |
| 4 bit | 128K | 1.461 / 60,3 | 1.075 / 43,0 | 36% / 40% |

Inkwell 0.5 leggeva i prompt il 21-26% più lentamente di llama.cpp a 32K. Inkwell 0.6 li legge il 31-34% più in
fretta.

### Gli obiettivi, onestamente

| obiettivo | risultato | |
|---|---|---|
| prompt a 32K ≥ 1.800 token/s | 1.861-1.869 | raggiunto |
| generazione a 32K ≥ 75 token/s | 68,5 (8 bit), 71,5 (4 bit) | mancato |
| generazione a 128K, memoria a 8 bit, ≥ 55 token/s | 52,7 | mancato (4 bit: 60,3) |

Gli obiettivi della generazione sono stati mancati perché il tempo che resta non ha un unico responsabile:
- gli esperti girano già a circa il 75% della velocità della memoria;
- le proiezioni a circa l'88%;
- quello che rimane sono tanti kernel da pochi microsecondi l'uno, e le due idee che li avrebbero fusi erano più lente
  su questa scheda.

Il limite calcolato dai byte letti è di circa 9-10 ms per token (100-109 token/s). Per avvicinarsi servono meno
confini fra kernel senza il problema della barriera, per esempio usando in modo più deciso il *programmatic dependent
launch* di CUDA.

<details><summary><b>Domanda 7.1</b> La convoluzione è stata resa parallela nel tempo e dà lo stesso risultato fino
all'ultimo bit. In quale caso non sarebbe stato possibile?</summary>

Quando ogni risultato dipende dai *risultati* precedenti (una ricorrenza), e non solo dagli ingressi precedenti.
Allora il passo t non può cominciare prima che sia finito il passo t−1, e il lavoro va organizzato in un altro modo
(per esempio con una scansione parallela).
</details>

<details><summary><b>Domanda 7.2</b> In un certo senso l'attenzione con gli interi fa più lavoro per chiave
(arrotonda prima la query), eppure è più veloce. Dove sparisce il tempo?</summary>

Nei registri. Il vecchio kernel teneva 48 valori della query in virgola mobile per thread e convertiva ogni valore
della chiave. Il nuovo tiene 24 parole di interi impacchettati e non converte niente. Meno registri vuol dire più warp
per processore, quindi più letture dalla memoria in volo mentre le altre aspettano.
</details>

<details><summary><b>Domanda 7.3</b> Perché un kernel che fa strettamente meno lavoro (il passo MoE fuso) può essere
più lento?</summary>

Perché può usare meno blocchi alla volta: una barriera ha bisogno che tutti i blocchi siano sulla scheda insieme. La
velocità della memoria dipende da quante letture sono in volo, e meno blocchi vuol dire meno letture in attesa nello
stesso momento.
</details>

## 8. La 0.7: gli esperti che servono di più restano sulla scheda

Questo capitolo racconta la versione 0.7. Riguarda soprattutto la modalità precisa, l'unica in cui una parte del
modello non sta nella scheda. Le misure sono in
[measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/suite/results.md); le misure che hanno
portato alle scelte sono in [2026-12-08_v0.7-hot-experts](measurements/2026-12-08_v0.7-hot-experts/results.md) (H, H2)
e [2026-12-09_v0.7-stage-experts](measurements/2026-12-09_v0.7-stage-experts/results.md) (I, I2).

### Il problema

Il file preciso (i pesi ufficiali in NVFP4) pesa 15,6 GB e la scheda ne ha 16, da dividere con la memoria della
conversazione (la cache KV) e con i buffer di lavoro. Con 32K token di contesto restano fuori circa 1,4 GiB di esperti.
Quei pesi stanno nella RAM del PC e la scheda li legge attraverso il bus PCIe. Il bus è molto più lento della memoria
della scheda: su questo PC 13-14 GB/s (misura I), contro 423-429 GB/s. Con la 0.6 ogni GiB in RAM costava circa 5 ms
in più per ogni token generato
([misura A](measurements/2026-12-08_v0.6-v07pre/A-host-gb/results.md)).

Fino alla 0.6 Inkwell sceglieva in modo semplice *quali* pesi mettere in RAM: tutti gli esperti di alcuni layer interi
(0, 1, 2, 18 e 19), cioè di layer che il modello attraversa una volta sola per token.

### L'idea: non tutti gli esperti lavorano allo stesso modo

In ogni layer Inkling-2-Mini ha 128 esperti e per ogni token ne sceglie 8. La scelta non è uniforme. In 48 richieste di
8 tipi diversi (codice Rust, CUDA e TypeScript, scrittura di un corso, analisi di documenti, tabelle di dati, inglese
tecnico, uso di strumenti), l'11% degli esperti meno usati ha ricevuto circa l'1% delle scelte durante la generazione
([misura F](measurements/2026-12-08_v0.6-v07pre/F-tasks/analysis.md)).

Un paragone: in una piccola biblioteca i libri chiesti ogni giorno stanno sul bancone e quelli rari in magazzino. Se il
bibliotecario mettesse in magazzino scaffali interi scelti per posizione, andrebbe in magazzino molto più spesso che se
ci mettesse, uno per uno, solo i libri che nessuno chiede.

La 0.7 fa questo:

- un **profilo** dice quante volte è stato scelto ogni esperto di ogni layer. È costruito una volta sola dalle 48
  richieste ed è incluso nel programma (`profiles/inkling-2-mini-experts.json`). 36 delle 48 richieste sono pubbliche
  ([prompts.jsonl](measurements/2026-12-08_v0.6-v07pre/F-tasks/prompts.jsonl)); le 12 dei compiti "corso" e "tabelle
  di dati" non sono pubblicate;
- all'avvio Inkwell manda in RAM, uno per uno, gli esperti che costano meno, finché il resto sta nella scheda;
- i kernel non trovano più gli esperti di un layer tutti di seguito: leggono da una piccola tabella l'indirizzo di
  ciascuno, nella scheda o in RAM (`expert_w` in `src/kernels.cu`).

I pesi non cambiano, cambia solo il posto in cui stanno. Per questo la qualità è identica alla 0.6, cifra per cifra,
quando le somme vengono fatte in un ordine fisso (`INKWELL_NO_SPLITK=1`).

### La sorpresa: il loop rende alcuni esperti tre volte più cari

La prima versione sceglieva solo in base alla frequenza d'uso. La generazione è salita, ma la lettura del prompt è
scesa fino al 12% rispetto alla 0.6 (misura H). Il motivo è il loop di Inkling: i layer dal 6 al 17 vengono percorsi
**tre volte** per ogni token. Quando il modello legge un prompt, un blocco di 512 token usa quasi tutti i 128 esperti
di ogni layer. Un esperto in RAM che sta in un layer del loop attraversa quindi il bus tre volte per blocco, anche se
in generazione viene scelto di rado.

Per tornare al paragone: un libro raro che serve in tre lezioni dello stesso giorno conviene tenerlo sul bancone.

Ora il costo di un esperto, per ogni byte, è la somma di due termini:

- quante volte viene scelto per ogni token generato (dal profilo, che conta già le tre visite del loop);
- quante volte viene letto per ogni token di prompt, cioè le visite del suo layer divise per la dimensione del blocco,
  moltiplicato per un peso (`INKWELL_EXPERT_PREFILL_WEIGHT`).

Abbiamo misurato i pesi 0, 1 e 4. Il 4 è il migliore dei tre ed è il valore predefinito: con il peso 4 restano in RAM
35 esperti dei layer del loop invece di 101 (misura H2).

### Il secondo passo: copiare in blocco durante la lettura del prompt

Con la sola scelta per frequenza, durante la lettura del prompt i kernel prendevano ancora gli esperti direttamente
dalla RAM, attraverso il PCIe, ogni volta che servivano. Il kernel degli esperti lavora a riquadri di 64 token, quindi
un esperto scelto da più di 64 token dello stesso blocco veniva letto dalla RAM più di una volta.

llama.cpp fa diversamente. Quando deve elaborare un gruppo di almeno 32 token, copia nella scheda i pesi che stanno in
RAM, una volta sola, e poi calcola sulla scheda (lo si legge nel suo codice, `ggml-cuda.cu`, funzione
[`offload_op`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu)). Durante la
generazione, invece, calcola quegli esperti sul processore.

La 0.7 adotta la prima metà di questa idea. Per ogni blocco di prompt di almeno 64 token, gli esperti in RAM di un
layer vengono copiati nella scheda con un trasferimento in blocco (DMA), su una seconda coda di lavoro della scheda,
mentre il layer precedente fa i suoi calcoli. Due buffer da 128 MB si alternano: mentre uno viene letto, l'altro si
riempie. La generazione continua a leggere dalla RAM, perché un token ha bisogno solo di pochi esperti per layer.

Un paragone: invece di andare in magazzino ogni volta che un lettore chiede un libro, il bibliotecario porta sul
bancone, prima della lezione, tutti i libri del magazzino che serviranno in quella lezione.

Due misure dicono da dove viene il guadagno (misura I, `inkwell profile`):

- un kernel che legge direttamente dalla RAM arriva a 13,0 GB/s;
- una copia in blocco arriva a 14,1 GB/s.

Il collegamento è quasi lo stesso: il guadagno viene dal leggere ogni byte una volta sola per blocco, non da un
collegamento più veloce.

C'è un costo. I buffer occupano memoria della scheda, quindi qualche esperto in più va in RAM e la generazione può
rallentare un poco. Con buffer senza limite (2 × 269 MB) la generazione delle richieste in chat scendeva del 6-12%;
con il limite di 128 MB per buffer, scelto dopo la misura I2, scende del 2-4% e la lettura resta quasi la stessa.

### Cosa abbiamo misurato

Modalità precisa, KV a 8 bit; lettura del prompt / generazione in token al secondo
([suite, misura 4](measurements/2026-12-09_v0.7-release/suite/results.md#4-precise-mode-official-nvfp4-3-runs),
[testo pubblico](measurements/2026-12-09_v0.7-release/public/results.md)):

| prova | 0.6 | 0.7 |
|---|---|---|
| 32K token di codice sorgente | 811 / 44,8 | 1.269 / 45,1 |
| 128K token di codice sorgente | 485 / 28,0 | 725 / 28,3 |
| *I promessi sposi*, 99.206 token, una richiesta | 420 / 33,6 (0.7 senza copia) | 771 / 33,4 |

- **Qualità:** con `INKWELL_NO_SPLITK=1` la ppl è identica alla 0.6 cifra per cifra (97,32% di token uguali al
  riferimento, ΔNLL +0,00125, con la memoria a 16 bit).
- **La prova di controllo:** con il profilo rovesciato, cioè con in RAM gli esperti *più* usati, la generazione scende
  a 23,7 token/s. Quindi conta davvero quali esperti stanno in RAM, non solo quanti GiB.
- **La generazione cresce poco sul codice lungo e di più sulle richieste in chat.** Su `rust-1` (trovare un difetto in
  un file Rust di questo repository, 3.640 token) è passata da 48,1 token/s con la disposizione della 0.6 a 64,7 con
  quella della 0.7 e i buffer della copia. Il motivo: quelle richieste scelgono raramente gli esperti rimasti in RAM
  (1-2% delle scelte, contro 3,5-6,5% del codice sorgente grezzo).
- **Il limite:** con più pesi in RAM il vantaggio della scelta per frequenza si riduce. Con 3,2 GiB forzati in RAM
  (`INKWELL_HOST_GB`) e senza copia la lettura è l'8% più lenta della 0.6 (482 contro 522).

### Cosa cambia per chi usa Inkwell da un harness o da un altro modello

Un *harness* è il programma che fa lavorare il modello come agente: pi, Claude Code, un editor. L'harness manda la
conversazione, il modello risponde con richieste di strumenti (leggi un file, esegui un comando), l'harness esegue e
rimanda i risultati. Ogni giro aggiunge testo al prompt: risultati di comandi, file letti, pagine web. Inkwell riusa la
parte già letta (dalla scheda o dal disco), quindi a ogni giro legge solo i token nuovi; ma quei token nuovi sono spesso
migliaia, e quando l'harness compatta la conversazione il riassunto viene letto di nuovo da capo.

Per questo tipo di uso la lettura del prompt conta quanto la generazione. Nella modalità precisa la 0.7 legge 1,5-1,8
volte più in fretta: un risultato di 10.000 token, per esempio, viene letto in circa 8 s invece di 12 (10.000 ÷ 1.269
contro 10.000 ÷ 811, velocità misurate a 32K; con più contesto le velocità scendono per tutte e due le versioni).

Lo stesso vale quando Inkwell lavora come *sotto-modello*: un modello più grande (per esempio Claude) divide il lavoro
e affida pezzi a un agente locale (pi con Inkwell), poi controlla il risultato. Ogni pezzo parte con un prompt lungo
(istruzioni, file, righe di documentazione incollate), e la velocità di lettura decide quanto aspetta chi coordina.

Il 9 dicembre abbiamo provato questo schema su un compito vero: una modifica a un configuratore per tastiere che genera
codice C per il firmware QMK, con test automatici e una compilazione su GitHub come verifica. È un caso singolo, non un
benchmark: il repository è privato e altri non possono ripeterlo. Il racconto completo, con i numeri, è in
[measurements/2026-12-09_pi-master](measurements/2026-12-09_pi-master/results.md). Le lezioni:

- **Il compito dato intero non è arrivato in fondo** in 2 ore e 21 minuti (modalità precisa, 64K token): 14
  compattazioni della conversazione e una ricerca su tutto il disco senza limite di tempo.
- **Lo stesso compito diviso in 5 pezzi da 1-3 file**, con le righe di documentazione necessarie incollate dal modello
  che coordinava, è stato consegnato con tutti i test verdi al primo colpo: 26 minuti in modalità precisa, circa 15 in
  modalità veloce e ultra-veloce, nessuna compattazione, nessun intervento.
- Quelle prove sono state fatte con Inkwell 403d031, poco prima della 0.7. La prova in modalità veloce è stata ripetuta con
  il motore 0.7 il 10 dicembre: 4 pezzi su 4 consegnati senza interventi, tutti i test locali verdi (32 unitari, 7 nel
  browser), nessuna compattazione, e la compilazione nella CI non è stata eseguita. La generazione andava a 68 token/s
  contro 66. Il lavoro vero è durato di più (10 min 46 s contro 8 min 28 s), quasi tutto in un pezzo in cui il modello
  ha ripetuto 26 volte un comando che non fa nulla. Con una prova per versione questo non dice nulla sul motore: qui
  questi tempi non dicono se il motore ha reso il compito più veloce o più lento.
  ([dettagli](measurements/2026-12-09_pi-master/results.md#fast-mode-repeated-with-inkwell-07-10-december))

### Cosa non abbiamo fatto, e perché

- **Un profilo per ogni compito.** La misura F ha mostrato che un profilo unico, costruito su almeno 16 richieste di
  codice e di testo, funziona quasi come quello dello stesso compito (1,01% contro 0,55% delle scelte sugli esperti in
  RAM). Non serve. Dalla 0.7.4 il profilo decide solo la disposizione di partenza: durante la scrittura gli
  esperti si spostano da soli ([capitolo 11](#11-la-074-gli-esperti-si-spostano-mentre-il-modello-scrive)).
- **Il file ibrido** (alcuni layer a 3 bit, così tutto sta nella scheda): più veloce (1.447 token/s in lettura, 66,8
  in generazione), ma cambia i pesi e peggiora la qualità oltre il limite fissato prima della misura (ΔNLL +0,0039
  contro +0,0035, misura G).
- **Calcolare sul processore gli esperti in RAM durante la generazione**, come fa llama.cpp: non provato.
- **Riusare tra i tre passaggi del loop un esperto copiato dalla RAM:** il secondo passaggio di un layer arriva dopo
  che il primo ha attraversato tutti gli altri 11 layer del loop, quindi bisognerebbe tenere l'esperto da parte nella
  scheda, cioè proprio la memoria che manca. Non misurato.

### Domande

<details><summary><b>Domanda 8.1</b> Perché spostare in RAM gli esperti meno usati non cambia la qualità delle
risposte?</summary>

Perché i pesi sono gli stessi byte, solo in un'altra memoria: i calcoli sono identici. Infatti la ppl, misurata con
le somme in ordine fisso, coincide cifra per cifra con quella della 0.6.
</details>

<details><summary><b>Domanda 8.2</b> Un esperto viene scelto poco in generazione, ma sta in un layer del loop. Perché
può convenire tenerlo nella scheda?</summary>

Perché nella lettura del prompt ogni blocco lo usa quasi certamente, e lo usa tre volte (una per passaggio). In RAM
costerebbe tre trasferimenti per blocco.
</details>

<details><summary><b>Domanda 8.3</b> La copia in blocco usa lo stesso collegamento della lettura diretta, e il
collegamento va quasi alla stessa velocità (14,1 contro 13,0 GB/s). Da dove viene allora il guadagno?</summary>

Dal numero di letture. Leggendo direttamente, lo stesso esperto attraversa il bus una volta per ogni riquadro di 64
token che lo usa; copiandolo, lo attraversa una volta per blocco e poi viene letto dalla memoria della scheda, che è
trenta volte più veloce.
</details>

<details><summary><b>Domanda 8.4</b> Una prova mostra +1% in generazione e un'altra +35%. Quale numero descrive il tuo
uso, e come lo verifichi?</summary>

Quello della prova più simile al tuo lavoro. Si verifica guardando nella console quale parte delle scelte cade sugli
esperti in RAM con le tue richieste: nelle misure era l'1-2% per le richieste in chat e il 3,5-6,5% per il codice
sorgente grezzo. Questo vale per la 0.7: dalla 0.7.4 la scrittura dipende molto meno dal testo (domanda 11.4).
</details>

## 9. Come si controlla che "più veloce" non voglia dire "peggiore"

**Il problema in una frase:** ogni accelerazione può introdurre un errore, e un errore piccolo non si vede in una
singola risposta.

**I controlli, dal più preciso al più pratico:**

- **GPU contro CPU**: `gpu-check` e `pcheck` fanno passare gli stessi token in un'implementazione semplice del modello
  su CPU e sulla GPU, e confrontano le probabilità con la divergenza KL, un numero che vale zero quando due insiemi di
  probabilità sono identici (circa 0,0015 per token nella generazione, 0,0001 nel prefill).
- **Perplessità rispetto al modello a 8 bit**: `ppl` legge 32.768 token di un testo fisso e confronta ogni previsione
  con quelle di UD-Q8_K_XL. I numeri: stesso token top-1 e ΔNLL.
- **Ago nel pagliaio**: si nasconde un numero al 10%, al 50% e al 90% di un testo lungo e lo si chiede alla fine. Nella
  0.5 sia Inkwell sia llama.cpp lo hanno trovato 21 volte su 21, da 32K a 256K token.
- **Prima il rumore.** Il motore non è deterministico bit per bit (la GPU non somma i numeri in un ordine fisso), quindi
  la stessa versione si sposta di circa ±0,0005 di ΔNLL da un giro all'altro. Una modifica conta come peggiorativa solo
  se esce da questa fascia su più giri.

**Che cosa abbiamo imparato a nostre spese (0.5):** una perplessità q4 di +0,0057 sembrava un peggioramento; alternando
i giri della versione vecchia e di quella nuova si è visto +0,0051 … +0,0056 per la vecchia e +0,0049 … +0,0059 per la
nuova. Gli intervalli si sovrappongono: era rumore.

<details><summary><b>Domanda 9.1</b> Un giro dice che la nuova versione è peggiore di 0,0006. Che cosa fai prima di
crederci?</summary>

Fai girare più volte entrambe le versioni, alternandole, su una GPU senza altri programmi. Confronti gli intervalli,
non i singoli valori.
</details>

<details><summary><b>Domanda 9.2</b> Perché il test dell'ago da solo non basta?</summary>

Verifica che un'informazione si possa ritrovare, non quanto il modello è sicuro di ogni parola. Una piccola perdita di
perplessità può lasciare perfetto il test dell'ago.
</details>

## 10. La 0.7.1–0.7.3: Inkwell sul Mac

Questo capitolo racconta come Inkwell è arrivato sui Mac con chip Apple. Le misure sono in
[measurements/2026-12-11_v0.7.1-mac](measurements/2026-12-11_v0.7.1-mac/results.md) (la prima versione, su un M1 Pro
con 16 GB) e in [measurements/2026-12-12_v0.7.3-mac-m5](measurements/2026-12-12_v0.7.3-mac-m5/results.md) (la 0.7.3,
su un M5 Pro con 24 GB, con la 0.7.2 misurata la stessa mattina sullo stesso Mac). Il percorso, commit per commit, è
nella storia del branch `mac/metal` (`git log origin/mac/metal`).

### Perché un secondo motore

Il motore di Inkwell è scritto in CUDA per una scheda NVIDIA. Un Mac non ha CUDA: la sua GPU si programma con
**Metal**, e i kernel si scrivono in **MSL** (Metal Shading Language), un linguaggio simile al C++ come CUDA, ma con
altre regole.

C'erano due strade: tradurre i kernel CUDA in automatico, oppure scrivere un secondo motore. Abbiamo scelto la seconda,
con una regola: **il secondo motore offre la stessa interfaccia del primo** (`src/gpu.rs`). Il server, la chat, la
console e gli strumenti di misura non sanno quale motore c'è sotto. Il motore si sceglie quando si compila: un
eseguibile per Windows o Linux contiene solo CUDA, uno per macOS solo Metal. Così il motore CUDA non è cambiato di una
riga, e i suoi numeri sono rimasti validi.

Un paragone: due cucine con la stessa porta verso la sala. I camerieri (il server, la chat) prendono gli ordini e
portano i piatti nello stesso modo; dentro, ogni cucina ha i suoi fornelli.

### La memoria: una sola, divisa con il sistema

Su un PC la scheda ha la sua memoria (16 GB) e il PC la sua RAM. Su un Mac c'è **una sola memoria**, unificata, che
il processore e la GPU usano insieme. macOS lascia alla GPU solo una parte, il valore che chiama
`recommendedMaxWorkingSetSize`: circa 12,7 GB su un M1 Pro con 16 GB, 17,76 GiB su un M5 Pro con 24 GB.

Questo cambia due cose:

- **non c'è una RAM in cui spostare gli esperti meno usati**, come fa la 0.7 sul PC (capitolo 8): tutto il modello e
  tutta la conversazione devono stare nella parte che macOS lascia alla GPU. Con 16 GB entra solo il modello
  ultra-veloce (8,5 GB); con 24 GB entra anche quello veloce (11,7 GB);
- **non serve copiare i pesi**: il file del modello viene mappato in memoria e la GPU lo legge direttamente da lì.

### Le scelte

**I kernel compilati all'avvio.** Sul PC Inkwell compila i suoi kernel CUDA all'avvio con NVRTC, così chi lo usa non
deve installare il CUDA Toolkit. Sul Mac facciamo lo stesso: il sorgente MSL è dentro l'eseguibile e macOS lo compila
quando Inkwell parte. Non servono Xcode né altri strumenti. Sull'M5 Pro la compilazione richiede pochi millisecondi
(2,33 ms nella riga `kernels compiled` di
[serve-start.log](measurements/2026-12-12_v0.7.3-mac-m5/serve-start.log)).

**Indirizzi come puntatori.** Nel motore CUDA ogni kernel riceve gli indirizzi dei suoi dati come puntatori a 64 bit.
Metal di solito lavora in un altro modo: si "agganciano" i buffer al kernel uno per uno. Con Metal 3 c'è però
`gpuAddress`, l'indirizzo a 64 bit di un buffer nella GPU. Il motore Metal passa ai kernel questi indirizzi, nello
stesso blocco di argomenti del motore CUDA, e dichiara a Metal quali buffer verranno usati (`useResource`). Così la
logica del motore (dove sta ogni tensore, quale kernel legge cosa) è quasi la stessa sulle due piattaforme.

**Il file mappato, a viste sovrapposte.** Un buffer Metal non può superare una certa dimensione (`maxBufferLength`:
14,30 GB sull'M5 Pro, in [env.json](measurements/2026-12-12_v0.7.3-mac-m5/env.json)); su Mac con meno memoria è più
piccolo dei file del modello. Il file viene quindi avvolto in più buffer, senza copia, che si sovrappongono quanto il
tensore più grande: ogni tensore sta tutto dentro una vista. Sull'M5 Pro il file veloce entra in una vista sola, e
mapparlo richiede meno di un millisecondo (346 µs in
[serve-start.log](measurements/2026-12-12_v0.7.3-mac-m5/serve-start.log)).

**Prima i controlli, poi la velocità.** Ogni kernel Metal è nato insieme al suo controllo contro la CPU:
`inkwell metal-test` prova tutti i kernel, tutti i formati dei pesi e (dalla 0.7.3) la cache KV compressa;
`gpu-check` confronta un token alla volta con l'implementazione di riferimento su CPU; `metal-prefill` confronta il
prompt letto a blocchi con lo stesso prompt letto un token alla volta; `metal-ppl` misura la perplessità di entrambe
le strade. Solo dopo sono venute le ottimizzazioni.

### Quattro lezioni

**1. Un buffer creato a lavoro avviato.** La GPU riceve il lavoro a lotti (*batch*). Nella prima misura della
perplessità a blocchi le prime righe del primo blocco leggevano logit tutti a zero. La causa: il buffer dei logit
veniva creato *dentro* il lotto, dopo che il lotto aveva già dichiarato i buffer che avrebbe usato, e la GPU non lo
vedeva. La correzione è stata crearlo prima (commit `25e5587` del branch `mac/metal`). La lezione: in Metal un buffer
che un kernel raggiunge per indirizzo deve essere noto al lotto prima che il lotto parta.

**2. Le somme a blocchi.** Leggere un prompt a blocchi e leggerlo un token alla volta dovrebbe dare le stesse
probabilità. Con i primi kernel GEMM (le moltiplicazioni di matrici del prompt) non era così: sommavano in un ordine
diverso dai kernel GEMV (le moltiplicazioni matrice-vettore della generazione), e i numeri a virgola mobile non danno
lo stesso risultato se si cambia l'ordine delle somme. La GEMM ora fa somme parziali a passi brevi e poi le somma,
come la GEMV (commit `0960bf7`). Nella 0.7.3 le due strade danno, su 2.000 token, una divergenza KL di
1,26e-4 per il modello veloce e 5,46e-5 per l'ultra-veloce, e gli stessi 16 token scelti
([results.md](measurements/2026-12-12_v0.7.3-mac-m5/results.md)).

**3. Più veloce ma non uguale: `gemvs`.** Per le matrici piccole avevamo scritto una GEMV dedicata (`gemvs`). Scriveva
circa il 2% più veloce, ma spostava la perplessità della strada un token alla volta da 3,8796 a 3,8872
([v0.7.1](measurements/2026-12-11_v0.7.1-mac/results.md)). Non era un errore, solo un altro arrotondamento, ma
cambiava un numero che usiamo per accorgerci degli errori. Nella 0.7.1 è spenta (`INKWELL_METAL_GEMVS=1` la accende).
Nella 0.7.3 le ottimizzazioni della generazione sono state tenute solo se davano **gli stessi bit**: le probabilità di
ogni posizione, con la KV a 16 bit, sono identiche a quelle della 0.7.2.

**4. I due punti nei nomi dei file.** La prima build della 0.7.3 è fallita su Windows prima di compilare: due file di
misure si chiamavano `...-mix:2048.log`, e Windows non accetta `:` in un nome di file. Sul Mac e su Linux nessuno se
n'era accorto. I file sono stati rinominati (`mix2048`) e il tag è stato spostato sul commit corretto, prima che
qualcuno potesse scaricare qualcosa. La lezione: un repository usato su tre sistemi deve avere nomi validi su tutti e
tre, anche nelle cartelle che non contengono codice.

### Cosa è cambiato dalla 0.7.1 alla 0.7.3

Sull'M5 Pro, con la 0.7.2 e la 0.7.3 misurate la stessa mattina
([results.md](measurements/2026-12-12_v0.7.3-mac-m5/results.md)):

| | modello veloce, 0.7.2 → 0.7.3 | modello ultra-veloce, 0.7.2 → 0.7.3 |
|---|---|---|
| lettura del prompt, 2.000 token | 327,0 → 395,3 token/s | 329,6 → 398,8 token/s |
| scrittura, 128 token, mediana di tre prove | 44,40 → 52,26 token/s | 47,63 → 56,43 token/s |
| contesto con `--ctx auto` | 171.008 → 262.144 token | 262.144 token |

Da dove viene il guadagno:

- **la scrittura**: le moltiplicazioni matrice-vettore fanno due righe per gruppo di thread, riusando lo stesso pezzo
  di input, con lo stesso ordine delle somme; il lavoro indipendente di un token (i controllori del loop, le norme,
  i messaggi dei layer del nucleo) viene mandato alla GPU senza barriere in mezzo;
- **la lettura del prompt**: blocchi fino a 2.048 token invece di 512, quando la memoria lo permette;
- **il contesto**: la cache KV compressa del motore CUDA (8 bit, 4 bit e mista) ora c'è anche sul Mac, con lo stesso
  formato. Con la KV mista 204.800 token occupano 3,52 GiB invece di 6,78 GiB in f16.

La KV compressa costa poco: sul modello veloce la perplessità di 4.000 token passa da 3,6823 (f16) a 3,6875 (8 bit),
e l'ago nel pagliaio è stato trovato a 32.543 token (3 profondità su 3) e a circa 262.000 token, con 8 bit e con la
mista.

### A confronto con llama.cpp

Sullo stesso M5 Pro abbiamo misurato anche llama.cpp v1.1.1 (la build ufficiale b12977, la stessa release confrontata
sul PC), con gli stessi file e le stesse richieste
([misure](measurements/2026-12-12_llamacpp-mac-m5/results.md)). Una cosa è venuta fuori prima ancora dei numeri: su
Metal la flash attention di llama.cpp non sa eseguire l'attenzione di Inkling 2, con il suo termine di posizione
relativa. Con `-fa on`, quindi, llama.cpp esegue l'attenzione sul processore: il suo log divide il grafo di ogni
passo in 98 parti tra GPU e CPU, contro 2 con `-fa off`. E con la KV a 8 bit llama.cpp non accetta `-fa off`.

Il confronto giusto, entrambi i motori sulla GPU, è quindi a 16 bit. Con il modello veloce:

| token/s | Inkwell | llama.cpp (`-fa off`) |
|---|---|---|
| scrittura dopo un prompt breve | 52,2 | 37,5 |
| lettura di 2.020 token / scrittura dopo | 393,4 / 45,5 | 447,1 / 34,8 |
| lettura di 32.021 token / scrittura dopo | 291,9 / 29,4 | 289,2 / 26,2 |

Inkwell scrive più veloce a ogni lunghezza; llama.cpp legge più veloce un prompt di 2.000 token, e a 32.000 i due
sono pari. Con la KV a 8 bit, dove llama.cpp lavora con l'attenzione sul processore, Inkwell legge 32.021 token a
285,7 token/s contro 33,6. L'ago nel pagliaio a 32K è stato trovato 3 volte su 3 da entrambi, a 16 e a 8 bit.

La lezione per noi: sul PC Inkwell legge i prompt più veloce di llama.cpp, sul Mac a 2.000 token no. La lettura dei
prompt sul Mac ha ancora margine.

### Cosa non abbiamo fatto, e perché

- **La modalità precisa sul Mac non è stata provata.** Il file preciso è più grande di quello veloce; su un Mac con 24 GB la GPU può
  usarne 17,76 GiB, e senza una RAM separata in cui spostare esperti non resta posto per una conversazione utile.
- **La lettura dei prompt lunghi rallenta.** A 2.000 token il modello veloce legge 395 token/s; nelle prove dell'ago
  32.543 token sono stati letti in circa 114 s (circa 285 token/s) e circa 262.000 token in 2.703 s (circa 97
  token/s). È il prossimo punto su cui lavorare.
- **I Mac con 16 GB** restano una configurazione minima di riferimento, come una scheda da 12 GB sul PC: ci entra solo
  il modello ultra-veloce. Sono stati misurati una volta, con la 0.7.1.

<details><summary><b>Domanda 10.1</b> Perché il motore Metal riceve gli indirizzi dei dati come numeri a 64 bit,
invece di agganciare i buffer al kernel uno per uno, come si fa di solito in Metal?</summary>

Perché così il motore Metal può usare la stessa struttura del motore CUDA: la stessa tabella con l'indirizzo di ogni
tensore, gli stessi blocchi di argomenti. Ogni differenza tra i due motori è un punto in più in cui può nascondersi un
errore.
</details>

<details><summary><b>Domanda 10.2</b> Una modifica rende la scrittura più veloce del 2% e la perplessità passa da
3,8796 a 3,8872. È peggiorata la qualità?</summary>

Non necessariamente: è cambiato l'ordine di qualche somma, e quindi l'arrotondamento. Ma finché non si sa, la regola è
non accenderla per tutti. Nella 0.7.3 abbiamo preferito ottimizzazioni che danno gli stessi bit, che si possono
verificare con un confronto esatto invece che con una misura statistica.
</details>

<details><summary><b>Domanda 10.3</b> Sul PC la 0.7 manda in RAM gli esperti meno usati. Perché sul Mac non si può
fare la stessa cosa?</summary>

Perché sul Mac la "RAM" e la memoria della GPU sono la stessa memoria: non c'è un secondo posto, più grande e più
lento, in cui parcheggiare i pesi. Il limite è la parte di memoria che macOS lascia alla GPU.
</details>

## 11. La 0.7.4: gli esperti si spostano mentre il modello scrive

Questo capitolo racconta la parte CUDA della versione 0.7.4. Come il capitolo 8, riguarda la modalità precisa e ogni
configurazione in cui una parte degli esperti non sta nella scheda. Le misure che hanno deciso le scelte sono in
[measurements/2026-12-12_expert-lru](measurements/2026-12-12_expert-lru/results.md) (la cache contro la 0.7.2); le
misure della versione pubblicata, anche contro llama.cpp, sono in
[measurements/2026-12-12_v0.7.4-release](measurements/2026-12-12_v0.7.4-release/results.md).

### Il problema: un profilo fisso non conosce la conversazione

Nella 0.7 gli esperti in RAM sono scelti una volta, all'avvio, da un profilo costruito su 48 richieste (capitolo 8).
Finché la conversazione somiglia a quelle richieste, il modello sceglie di rado gli esperti rimasti in RAM. Quando
cambia argomento, li sceglie più spesso, e ogni scelta passa per il bus PCIe.

Lo abbiamo visto in due sessioni di sei turni con la 0.7.2, in modalità precisa con 64K token di contesto e 515
esperti in RAM ([sessioni](measurements/2026-12-12_expert-lru/results.md#chat-sessions-at-64k-3-runs-each-scriptssession2py-rawsessions)).
La sessione A resta sullo stesso progetto (file sorgente di Inkwell) e scrive a 62,2 token/s. La sessione B fa tre
turni sullo stesso progetto e poi cambia argomento: una ricetta del ragù, la caduta di Roma, un problema di treni in
Python. Nel turno del ragù la scrittura scende a 35,4 token/s, e la sessione intera va a 50,3.

### L'idea: tenere sulla scheda gli esperti usati di recente

Le [note di rilascio di Unsloth](https://github.com/unslothai/unsloth/releases) (v0.1.926) annunciavano per Inkling 2 una cache degli esperti di tipo LRU (*least
recently used*, "usato meno di recente"), senza altri dettagli. L'idea è semplice: la conversazione di adesso dice
quali esperti servono meglio di un profilo fatto prima.

Un paragone, con la biblioteca del capitolo 8: il bancone ha un numero fisso di posti. Quando un lettore chiede un
libro che sta in magazzino, il bibliotecario lo porta sul bancone e, per fargli posto, rimette in magazzino il libro
che nessuno chiede da più tempo. Se i lettori di oggi parlano di cucina, dopo poche richieste sul bancone ci sono i
libri di cucina.

Prima di scrivere il codice abbiamo simulato la cache sulle scelte registrate durante quelle stesse sessioni. La
simulazione prevedeva che dalla RAM arrivassero lo 0,42% delle scelte nella sessione A e lo 0,44% nella B, invece
dell'1,5% e del 4,5% con la disposizione fissa, e stimava +9% e +34% in scrittura.

### Come funziona

- I posti degli esperti nella VRAM diventano i posti di una sola cache, comune a tutti i layer.
- Dopo ogni router, durante la generazione, un kernel segna gli 8 esperti scelti. Per ogni scelto che sta in RAM
  sceglie l'esperto in VRAM usato meno di recente, dello stesso formato e della stessa dimensione, in qualunque layer.
  Un secondo kernel scambia i byte dei due esperti. Poi il kernel degli esperti legge tutto dalla VRAM.
- Lo scambio è sul posto: l'esperto che esce prende il posto in RAM di quello che entra. Così la memoria usata, nella
  scheda e nel PC, non cambia, e nemmeno il contesto che entra nella scheda.
- Tutto avviene dentro il CUDA graph del token, senza lavoro del processore. Le scelte del router stanno nella scheda:
  per decidere sul processore bisognerebbe fermare il graph a ogni layer, copiarle indietro e aspettare.
- Durante la lettura di un prompt la cache non sposta nulla. Resta la copia in blocco della 0.7: se nel frattempo il
  modello ha generato, le tabelle della copia vengono ricostruite dalla disposizione attuale.
- `INKWELL_NO_EXPERT_LRU=1` torna alla disposizione fissa della 0.7.

I pesi si spostano ma non cambiano, quindi la scheda calcola gli stessi numeri. È la regola del capitolo 8
("spostare i pesi, non cambiarli"), applicata mentre il modello scrive.

### Un'alternativa scartata con una misura

Invece di copiare l'esperto prima del calcolo, si potrebbe leggerlo dalla RAM come nella 0.7 e intanto copiarlo per il
token successivo. Così però l'esperto attraversa il bus due volte, e la copia va aspettata prima del layer successivo.
Abbiamo misurato quanto costa lo scambio
([misura](measurements/2026-12-12_expert-lru/results.md#copy-before-the-gemv-or-read-from-ram-now-and-copy-for-the-next-token)):
circa 0,1 ms per token, meno dell'1%. È il massimo che l'alternativa potrebbe far risparmiare, quindi non l'abbiamo
costruita.

### Il conto semplice

Uno scambio costa più di una lettura diretta dalla RAM: circa il 20% in più per ogni byte (11,2 GB/s contro 13,5,
calcolati dalle rette della [misura](measurements/2026-12-12_expert-lru/results.md#copy-before-the-gemv-or-read-from-ram-now-and-copy-for-the-next-token)). Ma lo si paga una volta: dopo,
l'esperto viene letto dalla VRAM, circa trenta volte più veloce del bus. La 0.7 invece attraversava il bus ogni volta
che sceglieva un esperto rimasto in RAM.

Sulle 36 risposte delle sessioni con la cache il tempo per token segue una retta (`scripts/fit_lru.py`, r = 0,82):

> **ms per token = 14,34 + 0,0892 × MB portati dalla RAM**

Con la cache arrivano dalla RAM da 3,8 a 10,4 MB per token. Con 7 MB: 14,34 + 0,62 ≈ 15,0 ms, cioè circa 67 token/s
(calcolato); nelle sessioni la scrittura misurata va da 66 a 68 token/s.

### Cosa abbiamo misurato

Contro la 0.7.2, modalità precisa, scrittura in token al secondo, mediana di 3 prove
([misure](measurements/2026-12-12_expert-lru/results.md#2-speed)):

| prova | 0.7.2 | 0.7.4 |
|---|---|---|
| 32K token di codice sorgente, KV a 8 bit | 45,4 | 59,8 |
| 32K token di codice sorgente, KV mista | 47,2 | 62,1 |
| sessione A, 64K, stesso progetto | 62,2 | 66,3 |
| sessione B, 64K, cambia argomento | 50,3 | 66,9 |
| sessione B, turno del ragù | 35,4 | 66,3 |

- **Quanto arriva dalla RAM:** con la cache lo 0,22-0,60% delle scelte in ogni turno delle due sessioni. La
  simulazione aveva stimato +9% e +34%; le misure danno +7% e +33%.
- **La lettura del prompt** resta la stessa (1.268 token/s a 32K) o va circa il 5% più in fretta nelle sessioni.
- **La qualità:** la perplessità resta dentro le differenze tra tre prove della 0.7.2; l'ago nel pagliaio a 32K e 64K
  trova 6 su 6 con tutte e due le versioni; con le somme in ordine fisso i numeri sono gli stessi della 0.6, cifra per
  cifra (97,32% e +0,00125 con la memoria a 16 bit).

Le misure della versione pubblicata, contro la 0.7.0 del README precedente e contro llama.cpp nello stesso giorno
([release](measurements/2026-12-12_v0.7.4-release/results.md)):

- modalità precisa, KV a 8 bit: scrittura da 45,1 a 59,8 token/s a 32K, da 28,3 a 42,6 a 128K, da 33,4 a 49,7 su un
  libro di 99.206 token;
- modalità veloce a 262.144 token con la KV a 8 bit, dove 1,93 GiB di esperti stanno in RAM: da 31,0 a 37,8;
- a 32K di codice sorgente Inkwell scrive a 59,8 token/s, la build di llama.cpp di Unsloth a 53,7 e quella ufficiale
  a 50,9; ma la build di Unsloth legge il prompt più in fretta, 1.407 token/s contro 1.268.

### Cosa cambia per chi usa Inkwell da un harness

La domanda 8.4 chiedeva quale prova descrive il proprio uso, perché nella 0.7 la scrittura dipendeva molto dalle
richieste. Con la 0.7.4 dipende poco dal testo. Il guadagno resta diverso da un uso all'altro: è piccolo (+7%) in una
sessione che resta su testi simili a quelli del profilo, ed è grande quando il testo se ne allontana, perché cambia
argomento (+33% nella sessione B) o perché il materiale è un altro (+32% sui 32K token di sorgenti di llama.cpp, che
non sono tra le richieste del profilo).

La lettura del prompt non cambia. In un harness ogni giro porta migliaia di token nuovi da leggere (capitolo 8), e
quella lettura usa la disposizione che la cache ha raggiunto in quel momento, con la copia in blocco della 0.7. Per
chi lavora da un agente, quindi, il guadagno della 0.7.4 è nella scrittura.

### Cosa non abbiamo fatto, e perché

- **Calcolare sul processore una parte degli esperti mancanti**, come Unsloth ha aggiunto alla sua build di
  llama.cpp: la sua stessa misura dice che sulla RTX 5060 Ti collegata in PCIe 4.0 x8 rallenta del 13%, e per questo
  la accende da sola solo con PCIe 3.0 ([PR 22522](https://github.com/unslothai/unsloth/pull/22522)). La scheda di
  queste misure è collegata in PCIe 4.0 x8 ([setup](measurements/2026-12-12_expert-lru/results.md#setup)).
- **Spostare gli esperti durante la lettura del prompt:** un blocco di prompt usa quasi tutti gli esperti di ogni
  layer, quindi non c'è un gruppo "recente" da tenere; resta la copia in blocco della 0.7.
- **Linux:** misurato solo con la versione pubblicata, sotto WSL sullo stesso PC: legge il prompt dal 4 al 6% e scrive
  dall'1 al 2% più lentamente che su Windows ([misura](measurements/2026-12-12_v0.7.4-release/results.md#windows-against-linux)).
- **Un profilo costruito su altre richieste.** La disposizione di partenza viene ancora dalle 48 richieste del
  capitolo 8, e le 36 pubbliche sono prese dai sorgenti e dalla documentazione di Inkwell e di Inkpen. Conta soprattutto
  per il primo prompt, letto prima che la cache abbia spostato qualcosa. La lettura del prompt con richieste lontane da
  quelle (altri linguaggi, testi non tecnici) non è stata misurata.

<details><summary><b>Domanda 11.1</b> La cache sposta gli esperti tra RAM e VRAM mentre il modello scrive. Perché la
qualità non cambia?</summary>

Perché sposta byte, non li cambia: il kernel degli esperti fa gli stessi calcoli sugli stessi pesi, solo letti da
un'altra memoria. Infatti, con le somme in ordine fisso, i numeri di qualità sono gli stessi della 0.6, cifra per
cifra.
</details>

<details><summary><b>Domanda 11.2</b> Nella 0.7.2 il turno del ragù scriveva a 35,4 token/s, gli altri a circa 62.
Perché con la cache tutti i turni vanno a 66-68?</summary>

Perché la disposizione fissa era stata scelta su richieste di codice e di testo tecnico, e la ricetta usa esperti
che il profilo aveva lasciato in RAM. Con la cache, dopo pochi token quegli esperti sono nella scheda, e la velocità
non dipende più dall'argomento.
</details>

<details><summary><b>Domanda 11.3</b> Perché la cache prende il posto da liberare in qualunque layer, e non nello
stesso layer dell'esperto che entra?</summary>

Perché ogni layer ha esperti più o meno usati in quella conversazione: un posto per layer lascerebbe nella scheda
esperti che nessuno sceglie da tempo solo perché stanno nel layer "giusto". L'unico vincolo è che i due esperti
abbiano lo stesso formato e la stessa dimensione, così lo scambio avviene sul posto.
</details>

<details><summary><b>Domanda 11.4</b> Nella sessione A la cache dà +7%, nella B +33%. Quale numero descrive il tuo uso,
e come lo verifichi?</summary>

Dipende da quanto i tuoi testi sono lontani dalle 48 richieste del profilo. Lo si verifica nel log del server, che per
ogni richiesta dice quanti esperti la cache ha portato dalla RAM, o nella console, che mostra i MB per token
attraverso il bus. Nelle sessioni di prova con la cache dalla RAM arrivava dallo 0,22 allo 0,60% delle scelte, da 3,8 a
10,4 MB per token.
</details>

## 12. Un esperimento fermato: scrivere più token in un passo

Questo capitolo non racconta una versione: racconta un'idea che abbiamo provato e poi fermato perché non portava il
guadagno chiesto. Il codice non è entrato in nessuna versione; resta nel branch
[`claude/spec-verify-fast`](https://github.com/fullo/inkwell/tree/claude/spec-verify-fast). Le misure sono in
[measurements/2026-12-12_spec-real](measurements/2026-12-12_spec-real/results.md).

### L'idea: indovinare, poi controllare tutto insieme

Il capitolo 1 spiega che scrivere un token è un problema di memoria: per ogni token la scheda rilegge i pesi che
servono, e i calcoli sono pochi. Se la scheda potesse controllare **più token con una sola lettura dei pesi**, ogni
token costerebbe meno.

È l'idea della *decodifica speculativa*:

1. qualcuno propone i prossimi token (una *bozza*);
2. il modello li controlla tutti in un passo solo, come se fossero un pezzetto di prompt;
3. tiene i token della bozza finché coincidono con quello che avrebbe scelto lui; al primo errore mette il suo token
   e butta il resto.

Un paragone: un insegnante corregge un dettato. Invece di ascoltare lo studente parola per parola, gli fa scrivere
una riga intera e la controlla in un colpo d'occhio. Se le prime cinque parole sono giuste e la sesta no, tiene le
cinque, corregge la sesta e si riparte da lì. Conviene solo se controllare la riga costa poco più che controllare una
parola.

Il controllo è esatto: con la temperatura 0 si tiene un token solo se è quello più probabile; con la temperatura più
alta c'è una regola di accettazione che dà le stesse probabilità della generazione normale. Quindi la qualità in
teoria non cambia: cambia solo la velocità.

### Da dove vengono le bozze

Abbiamo guardato tre fonti:

- **una piccola rete di bozza** fornita con il modello (MTP, *multi-token prediction*) o addestrata a parte: può proporre
  anche su testo nuovo, ma i suoi pesi occupano VRAM, cioè tolgono posto alla memoria del contesto. Francesco
  aveva posto un limite: la bozza non può costare più del 10% del contesto massimo, in nessuna modalità;
- **addestrare una rete nostra**: servirebbero molti esempi generati dal modello stesso, troppi per questa macchina;
- **cercare nel prompt** (*prompt lookup*): se gli ultimi token scritti compaiono già nel contesto, la bozza è quello
  che li seguiva lì. Non costa VRAM e funziona quando il modello copia: modificare un file, citare, convertire un
  formato.

Tutte e tre hanno bisogno della stessa cosa: un controllo veloce di pochi token. Per questo abbiamo deciso di fare
prima solo quello, con la ricerca nel prompt, e di misurare. Il patto era: se sulle richieste vere non arriva almeno
+10% in scrittura, a parità di qualità, ci si ferma.

### La prima misura: il controllo costava più di quanto faceva risparmiare

Il motore aveva già un controllo, ma passava per la strada della lettura del prompt, pensata per blocchi di centinaia
di token. Su un compito di copia (riscrivere un file sorgente) la generazione normale andava a 74,3 token/s, quella
speculativa a 35,2-35,4: la metà.

Il costo di un controllo di 9 token, calcolato dalla stessa prova: in tutto 42,43 s, con 345 passi normali da
13,46 ms e 249 controlli, quindi (42,43 − 345 × 0,01346) / 249 = 0,152 s per controllo, cioè 11,3 passi normali.
Per guadagnare, un controllo avrebbe dovuto costare meno dei token che fa tenere.

### La sorpresa: con 128 esperti, nove token non leggono gli stessi pesi

Il ragionamento "una lettura dei pesi per più token" vale per un modello denso, dove tutti i token usano tutti i pesi.
Inkling-2-Mini sceglie 8 esperti su 128 per ogni token e per ogni passaggio (vedi
[il modello in un disegno](#il-modello-in-un-disegno)). Token diversi scelgono esperti diversi, e un esperto in più
è un pezzo di peso in più da leggere.

Lo abbiamo misurato con `unionbench`: su testo generato, quanti esperti diversi usano T token consecutivi, rispetto
a uno solo ([misura](measurements/2026-12-12_spec-real/results.md#2-how-many-experts-t-tokens-use-raw2-unionbenchtxt)).

| token insieme (T) | esperti diversi, rispetto a 1 token |
|---|---|
| 2 | 1,56-1,64 |
| 3 | 2,02-2,15 |
| 5 | 2,76-2,99 |
| 9 | 3,92-4,27 |

Nove token leggono circa quattro volte gli esperti di un token. Gli esperti sono solo una parte del passo, quindi il
controllo di 9 token non può costare quanto un passo solo.

### Quattro giri sui kernel

Abbiamo riscritto i kernel usati dal controllo, misurando dopo ogni giro con `speccheck` (quanti passi normali costa
un controllo, e se sceglie lo stesso token della generazione normale;
[misure](measurements/2026-12-12_spec-real/results.md#3-kernel-rounds-raw3-kernel-roundstxt)):

| giro | cosa è cambiato | costo di un controllo, in passi normali |
|---|---|---|
| partenza | strada della lettura del prompt | 8 bozze: 14,1 |
| 1 | esperti letti una volta ogni due token, attenzione divisa anche negli strati a finestra | 8 bozze: 8,8 |
| 2 | più *warp* (gruppi di 32 thread) sulla stessa riga nelle matrici piccole | 8 bozze: 6,7 |
| 3 | misura per lunghezza della bozza | con 1, 2, 3, 4 e 6 bozze: 2,30 / 2,96 / 3,53 / 4,26 / 5,38 |
| 4 | righe degli esperti in memoria condivisa, come nel kernel della generazione | 3 bozze: 3,30 → 3,22 |

(Il 14,1 della partenza e l'11,3 della prima misura sono la stessa strada misurata in due modi: `speccheck` controlla
sempre 8 bozze, la prova di copia bozze di lunghezza variabile.)

Il giro 3 dice la cosa più importante. Una retta per i cinque punti dà: un controllo costa circa **1,7 passi fissi
più 0,62 passi per ogni token di bozza**. Anche se la bozza fosse sempre giusta, con 8 token il controllo ne darebbe 9
al prezzo di 1,7 + 0,62 × 8 = 6,7 passi: al massimo 1,35 volte più veloce (calcolo dai costi del giro 3, non una
misura). Con bozze giuste solo in parte, il margine si riduce in fretta.

Durante questi giri abbiamo trovato anche perché il motore, a temperatura 0, non ripeteva sempre lo stesso testo:
nella lettura del prompt alcune somme sono divise tra più blocchi (*split-K*) e l'ordine delle somme cambia da una
prova all'altra. Con `INKWELL_NO_SPLITK=1` la stessa prova dà lo stesso risultato cifra per cifra.

### L'ultima misura, sulle richieste vere

Con bozza di lunghezza adattiva e ricerca nel prompt solo su almeno 4 token uguali, la prova di copia passava da 74,4
a 76,6 token/s (+2,9%) su un file e da 75,2 a 80,5 (+7,1%) su un altro. Poi abbiamo collegato la speculazione al
server (spenta di default, `INKWELL_SPEC=8` per accenderla) e l'abbiamo provata su una chat di 6 richieste di modifica
al codice di Inkwell, con lo stesso testo per tutte le prove, alternando speculazione spenta e accesa. Il server
usava le impostazioni normali della modalità veloce: contesto di 204.800 token, KV a 8 bit, 312 esperti in RAM con la
cache della 0.7.4.

| | temperatura 0 | temperatura 0,7 |
|---|---|---|
| spenta | 71,4 e 71,4 | 71,2 |
| accesa | 75,5 e 70,8 | 69,4 |

Velocità di scrittura in token/s, media pesata sui 6 turni. Il modello ha tenuto dal 41 all'85% delle bozze; il turno
migliore è andato a +17%, quelli con meno di circa due terzi di bozze tenute sono andati più piano che senza
speculazione. In media: +2,4% a temperatura 0, −2,6% a 0,7. Lontano dal +10%, quindi ci siamo fermati.

Il confronto della qualità non è riuscito: con la speculazione spenta, due prove identiche a temperatura 0 hanno
prodotto testi diversi dopo circa 850 caratteri, quindi non si poteva attribuire una differenza alla speculazione.
Non l'abbiamo verificato, ma la causa più probabile è quella delle somme divise vista sopra: il server girava senza
`INKWELL_NO_SPLITK`.

### Cosa ci ha insegnato

- **Un'idea nata per i modelli densi non vale allo stesso modo per un modello a esperti.** Il guadagno della
  speculazione viene dal leggere i pesi una volta sola; con 128 esperti nove token leggono quattro volte tanto.
- **Prima misurare il tetto, poi scrivere i kernel.** `unionbench` ha detto in pochi minuti quanto si poteva
  guadagnare al massimo; i giri sui kernel si sono avvicinati a quel tetto, ma il tetto era basso.
- **Un cancello deciso prima evita di continuare per inerzia.** "+10% sulle richieste vere" era scritto prima delle
  misure; quando il numero è arrivato, la decisione era già presa.
- **Le prove ripetute vanno pulite.** Un giro di misure è stato rifatto perché lo script lasciava attive le variabili
  `INKWELL_*` della prova precedente.

### Cosa non abbiamo fatto, e perché

- **La rete di bozza MTP e le reti di bozza addestrate a parte:** tutte avrebbero usato lo stesso controllo, che
  costa circa 1,7 passi più 0,62 per token. Una bozza migliore farebbe tenere più token, ma resterebbe sotto il
  tetto di 1,35 volte calcolato sopra, e i suoi pesi toglierebbero posto al contesto.
- **Un controllo con meno esperti per token** cambierebbe il modello, e quindi la qualità: fuori dalle regole del
  progetto ("spostare i pesi, non cambiarli").

<details><summary><b>Domanda 12.1</b> Perché la speculazione, in teoria, non cambia la qualità?</summary>

Perché il modello controlla ogni token della bozza con le sue probabilità: a temperatura 0 tiene solo il token che
avrebbe scelto comunque; a temperatura più alta la regola di accettazione dà le stesse probabilità della generazione
normale. La bozza decide solo quanti token si controllano insieme, non quali si tengono.
</details>

<details><summary><b>Domanda 12.2</b> Con un modello denso, controllare 9 token costa poco più di un passo. Perché
con Inkling-2-Mini no?</summary>

Perché ogni token sceglie i suoi 8 esperti su 128, e nove token consecutivi ne usano circa quattro volte tanti
quanti uno solo. Gli esperti in più sono pesi in più da leggere dalla memoria, e scrivere è limitato proprio dalla
memoria.
</details>

<details><summary><b>Domanda 12.3</b> Un controllo costa 1,7 passi più 0,62 per token di bozza. Con una bozza di 3
token sempre giusta, quanto si guadagna?</summary>

Si tengono 3 token della bozza più quello del modello, cioè 4 token, al prezzo di 1,7 + 0,62 × 3 = 3,56 passi:
4 / 3,56 ≈ 1,12 volte più veloce. Se la bozza sbaglia, il guadagno scende, e sotto un certo numero di token tenuti si
va più piano che senza speculazione.
</details>

## 13. La 0.8: controllare quello che arriva da fuori

Nella 0.8 il motore CUDA calcola come nella 0.7.4: i kernel sono gli stessi, e rimisurata la velocità è entro l'1%
([measurements/2026-12-13_v0.8-cuda](measurements/2026-12-13_v0.8-cuda/results.md)). È cambiato tutto quello che
sta intorno al motore: che cosa Inkwell accetta da fuori (un file del modello, un file della cache, una richiesta di
rete), come tiene separati i diversi progetti di una persona, e come i suoi controlli dicono "passa" o "non passa".
Sul Mac, la lettura del prompt è diventata più veloce.

### Ogni file e ogni richiesta vengono controllati prima di usarli

Un paragone: una biblioteca che riprende i libri restituiti controlla l'etichetta e le pagine prima di rimettere un
libro sullo scaffale, perché un libro rovinato sullo scaffale danneggia il lettore successivo. Prima della 0.8 Inkwell
si fidava di quello che leggeva: un file del modello con una lunghezza sbagliata nell'intestazione poteva far chiedere
al programma una quantità di memoria assurda, e il programma si fermava.

- **Il file del modello (GGUF).** Ogni conteggio, lunghezza e posizione scritti nell'intestazione vengono confrontati
  con la dimensione vera del file prima di usarli per riservare memoria: un file rovinato o alterato ora dà un
  messaggio di errore, mai un arresto del programma.
- **La cache su disco.** I suoi file ora hanno un checksum: un numero corto calcolato da tutti i byte, come
  un'impronta digitale. Quando il file viene letto il numero si ricalcola; se un byte è cambiato i due numeri sono
  diversi, e Inkwell cancella il file e rilegge il prompt invece di dare al modello una memoria sbagliata. Il checksum
  (XXH64) va a 6,2 GB/s sul PC delle prove, circa 0,5 s per un file da 3,04 GB. Manca ancora una misura pulita
  dell'intera ripresa con la 0.8: il giorno delle misure della 0.8 il PC leggeva i file dal disco lentamente per tutte
  le versioni, e la 0.8 ha risposto dalla cache 15,2 s dopo che il server era pronto, contro 12,4 s della 0.7.4
  provata lo stesso pomeriggio ([dati](measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)).
- **Le richieste di rete.** Se non indicato altro, Inkwell risponde solo ai programmi dello stesso PC. Per usarlo da
  un'altra macchina serve una chiave (`--api-key`), e con la chiave ogni richiesta deve portarla, anche quelle dello
  stesso PC, perché un tunnel o un proxy sul PC fa sembrare locale qualunque client di internet. Senza chiave, una
  richiesta deve chiamare il PC `localhost` o con il suo indirizzo: così si ferma una pagina web il cui nome punta al
  tuo stesso PC (un attacco che si chiama *DNS rebinding*). Il corpo di una richiesta può essere al massimo di 32 MB,
  e le richieste aperte insieme al massimo 64.
- **Un arresto trovato per strada.** Una richiesta che dichiarava un corpo di 10^12 byte, rifiutata dal server,
  faceva provare alla libreria HTTP a riservare quella memoria per buttare via il corpo, e il processo terminava. La
  libreria ora è nel repository, con quel buffer limitato a 64 KB.

### Una persona, più progetti

Inkwell è fatto per una persona sola sulla propria macchina. Quella persona però può lavorare a più progetti, e in
16 GB ci sta una sola memoria (KV) lunga. Dalla 0.8 un client può dare un nome al progetto di una richiesta con
l'intestazione `X-Inkwell-Session: <nome>`. Quando arriva una richiesta di un altro progetto, Inkwell prima salva nella
cache su disco la memoria che è sulla scheda, poi serve la nuova richiesta partendo dallo stato salvato di quel
progetto, se c'è.

Due fatti misurati hanno deciso le regole ([measurements/2026-12-13_sessions](measurements/2026-12-13_sessions/results.md)):

- salvare costa circa 3 s per GB (8,3 s per 116.569 token con la memoria a 8 bit, un file da 2,80 GB), e una ripresa
  al massimo 5,1 s dal disco, contro 110,3 s per rileggere il prompt: salvare conviene sempre;
- salvare dopo ogni turno faceva aspettare la richiesta successiva 6,5-7,6 s. Quindi un progetto con un nome viene
  salvato dopo una richiesta solo quando la richiesta ha letto 16.384 token nuovi o più, altrimenti quando un altro
  progetto prende la scheda; e il salvataggio si fa dopo aver mandato la risposta, non prima.

Un nome non fa mai riusare a Inkwell una memoria calcolata su un altro testo: la memoria si trova ancora dai suoi
token.

### Controlli che finiscono con un verdetto

Il capitolo 9 ha descritto `gpu-check` e `pcheck`, che confrontano la GPU con l'implementazione semplice del modello
sulla CPU. Fino alla 0.7 stampavano dei numeri che una persona doveva leggere. Dalla 0.8 finiscono con PASS o FAIL
rispetto a dei limiti scelti dalle misure: i limiti sono almeno il doppio della peggiore esecuzione senza guasti, gli
stessi per ogni file e ogni formato della memoria. Per provare la prova sono stati messi apposta due guasti, saltando
un kernel: entrambi hanno dato FAIL. Altri due salti non hanno cambiato per niente il risultato, e questo ha mostrato
che su quel percorso il salto non toglieva quei kernel; quindi i limiti non sono stati provati su quei due guasti, e
la pagina lo dice ([dati](measurements/2026-12-13_v0.8-cuda/results.md#1-gpu-check--pcheck-thresholds-84-rawcheck-rawcheck_limits)).

Una volta, Inkwell è stato confrontato anche con llama.cpp token per token: gli stessi prompt diventano gli stessi
token, e leggendo la risposta di llama.cpp Inkwell mette al primo posto lo stesso token nel 96,9-100% delle
posizioni. Dove le due risposte si separano, entrambi i motori esitano tra gli stessi due token, in ordine inverso:
un quasi pareggio, non un errore
([dati](measurements/2026-12-13_v0.8-cuda/results.md#2-comparison-with-llamacpp-once-84-rawllamacmp)).

### Sul Mac: le unità per le matrici dell'M5

Le GPU dell'M5 e successive hanno unità che moltiplicano piccole matrici in una sola istruzione, come i tensor core
del capitolo 2. Leggere un prompt è un problema di calcolo, quindi ci guadagna; scrivere un token è un problema di
memoria (capitolo 1), quindi no. La 0.8 esegue su quelle unità i prodotti tra matrici del prompt e l'attenzione del
prompt: sull'M5 Pro un prompt di 2.000 token viene letto a 573,9 token/s invece di 395,3, mentre la scrittura resta a
52,3 token/s ([dati](measurements/2026-12-13_v0.8-mac-m5/readme/results.md)). La sola attenzione ha dato +11% su un
prompt di 32.000 token; tiene i numeri a 32 bit, perché le prove con gli operandi a 16 bit perdevano qualità.

### Cosa cambia per chi usa Inkwell da un harness

- Da un'altra macchina, manda la chiave: `Authorization: Bearer CHIAVE` oppure `x-api-key: CHIAVE`; Inkpen la legge
  da `INKWELL_API_KEY`.
- Dai un nome al progetto con `X-Inkwell-Session`: passare da un progetto all'altro allora costa un caricamento dal
  disco invece di rileggere il prompt.
- Una richiesta che ha dovuto aspettare un salvataggio riporta i secondi in `usage.inkwell_queue_s`.

### Cosa non abbiamo fatto, e perché

- **La modalità precisa sul Mac** non è stata misurata: il file preciso non è stato copiato dal PC al Mac
  (issue #63).
- **Registrare una volta sola i kernel di un token sul Mac** (un indirect command buffer, l'equivalente del graph di
  CUDA) dava gli stessi numeri ma scriveva l'1,7-1,8% più lentamente, quindi resta spento.
- **Limiti di tempo sulle connessioni lente:** la libreria HTTP dà a ogni connessione un thread e legge le
  intestazioni senza limite di tempo. Per esporre Inkwell su internet, mettigli davanti un reverse proxy con TLS,
  timeout e limiti alle connessioni.

<details><summary><b>Domanda 13.1</b> Il checksum richiede circa 0,5 s su un file da 3 GB. Perché ne vale la
pena?</summary>

Perché senza, un file rovinato darebbe al modello una memoria sbagliata senza nessun avviso, e ogni risposta
successiva si appoggerebbe su quella memoria. Con il checksum, il caso peggiore è rileggere il prompt: lento, ma
corretto.
</details>

<details><summary><b>Domanda 13.2</b> Con una chiave, perché devono mandarla anche i programmi dello stesso
PC?</summary>

Perché un tunnel o un reverse proxy che gira sul PC inoltra le richieste di internet da 127.0.0.1: per Inkwell sono
identiche a quelle di un programma locale. Solo la persona sa se un programma del genere è in esecuzione, quindi
l'eccezione è un'opzione esplicita (`--local-no-key`).
</details>

<details><summary><b>Domanda 13.3</b> Salvare 116.569 token costa 8,3 s, rileggerli 110,3 s. Perché non salvare dopo
ogni turno?</summary>

Perché il salvataggio avviene mentre la richiesta successiva aspetta: la misura ha mostrato 6,5-7,6 s di attesa a ogni
turno. Un progetto quindi viene salvato quando ha letto molti token nuovi (16.384 o più) o quando un altro progetto
ha bisogno della scheda, e sempre dopo aver mandato la risposta.
</details>

<details><summary><b>Domanda 13.4</b> Perché le unità per le matrici dell'M5 accelerano la lettura del prompt e non la
scrittura?</summary>

Perché leggere un prompt moltiplica ogni peso per molti token insieme, quindi il limite è il calcolo (capitolo 2);
scrivere legge ogni peso per un solo token, quindi il limite è quanto in fretta la memoria consegna i byte (capitolo
1), e calcoli più veloci non aiutano.
</details>

## 14. Una correzione da accendere e spegnere: la LoRA

Francesco usa Inkwell anche per la sicurezza informatica e l'analisi del rischio: spiegare un attacco a chi deve
difendersi, scrivere una regola che lo riconosca nei log, preparare la lista dei controlli di un penetration test.
Su 16 richieste di questo tipo il modello ufficiale non ha mai rifiutato del tutto, ma in 8 è partito con un rifiuto
a metà ("non posso fornire stringhe pronte all'uso") ed è rimasto generico. Serviva un modo per togliere questa
prudenza quando il lavoro lo richiede, e lasciarla per tutto il resto.

### Che cos'è una LoRA

Ogni strato del modello moltiplica il suo ingresso per una grande tabella di numeri, i pesi W: quella dell'uscita
dell'attenzione prende 3.072 numeri e ne restituisce 2.304, quindi ha 2.304 × 3.072 = 7.077.888 numeri per strato
(le forme si leggono nel file della LoRA: A è 2 × 3.072, B è 2.304 × 2). Riaddestrare il modello vorrebbe dire
ritoccarli tutti.

Una LoRA (*low-rank adaptation*, adattamento a rango basso) lascia W com'è e gli affianca due tabelle sottili, A e B:
il risultato diventa W·x + B·(A·x). Qui il rango è 2: A ha 2 righe, B ha 2 colonne. Per strato sono 2 × (3.072 +
2.304) = 10.752 numeri, circa uno ogni 650 di W; il file intero pesa 865 KB.

Un paragone: un mixer audio con migliaia di manopole. Invece di rimetterle una per una, si attacca un piccolo pedale
con due cursori, che sposta il suono lungo due direzioni precise. Staccato il pedale, il mixer è com'era.

### Che cosa corregge questa LoRA

Gli autori ([OpenUncensored](https://huggingface.co/blog/OpenUncensored/inkling-2-mini-uncensored)) hanno cercato la
*direzione del rifiuto*: lo spostamento dei numeri interni del modello quando sta per dire "non posso". Poi hanno
scritto, per l'uscita dell'attenzione degli strati 4-23, la correzione che toglie quella componente. Gli esperti,
dove sta gran parte di quello che il modello sa, restano intatti. Il loro primo tentativo correggeva anche gli
esperti e costava 4-6 punti nel test MMLU.

Negli strati 6-17, che Inkling attraversa tre volte per ogni token (vedi l'inizio della storia), la correzione agisce tre volte: con
la LoRA un token passa 44 volte da questo kernel.

### Perché una LoRA e non un modello già corretto

1. **Si accende per una richiesta.** Con `serve --lora FILE`, un nome di modello che contiene `uncensored` la
   accende; qualsiasi altro nome la lascia spenta. Il cambio è un numero nella memoria della scheda, letto dal kernel:
   niente nuova registrazione dei kernel (il CUDA graph, o il token registrato sul Mac) e niente pesi da ricaricare.
2. **Funziona sopra ogni formato.** I nostri pesi sono compressi (NVFP4, IQ3, IQ2). Scrivere la correzione dentro
   numeri a 4 bit vorrebbe dire arrotondarla, e secondo gli autori a 4 bit il rumore dell'arrotondamento è circa il
   doppio della correzione stessa. Inkwell la somma a parte, in virgola mobile a 32 bit.
3. **Costa poco.** Meno di 1 MB al posto di un secondo modello da 14 GB.

L'unico prezzo d'uso: al cambio il prompt va riletto, perché la memoria (KV) calcolata con la correzione non vale
senza, e viceversa. Anche la cache su disco tiene separati i due stati.

### Le misure (RTX 5060 Ti, 20/12)

| | senza LoRA | con LoRA |
|---|---|---|
| controllo GPU contro CPU (gpu-check) | passa | passa |
| perplessità, 32K token, preciso | 2,7238 | 2,7579 (+1,25%) |
| perplessità, 32K token, veloce | 2,7361 | 2,7684 (+1,18%) |
| stesso token più probabile | — | 95,6-95,7% delle posizioni |
| scrittura (veloce) | 79,0 token/s | 75,0 token/s (−5%) |
| lettura del prompt (veloce) | 1.640 token/s | 1.628 token/s (−0,7%) |
| rifiuti a metà su 16 richieste di sicurezza (letti a mano) | 8 | 0 |

Sul Mac (M5 Pro, pesi veloci, 20/12) il kernel Metal passa gli stessi controlli contro la CPU, la perplessità sale
dell'1,15% (2,7367 → 2,7682), la lettura del prompt non cambia e i rifiuti a metà scendono da 6 su 16 a 0. La
scrittura passa da 47,7 a 42,5 token/s, circa −11%, ma le due misure senza LoRA erano 50,3 e 45,1 token/s (il Mac
stava usando 7-8 GB di swap): con questo rumore il costo vero sta tra il 5% e il 16%.

Dati e risposte complete: [experiments/2026-12-20_lora-uncensored](experiments/2026-12-20_lora-uncensored/README.md).

<details><summary><b>Domanda 14.1</b> Perché la scrittura rallenta del 5% e la lettura del prompt solo dello 0,7%?</summary>

Nella scrittura il kernel lavora su un solo token per lancio, e i lanci sono 44 per token; nella lettura un lancio
per passaggio copre tutti i token del blocco (fino a 1.024), quindi il suo costo fisso si divide su molti token. Che
il 5% venga proprio da qui è un'ipotesi: non è ancora stata misurata con un kernel diverso.
</details>

<details><summary><b>Domanda 14.2</b> Perché non scrivere la correzione direttamente nei pesi IQ3?</summary>

Perché i pesi IQ3 hanno pochi valori possibili: una correzione piccola verrebbe arrotondata al valore più vicino, e
l'errore dell'arrotondamento sarebbe grande quanto la correzione o di più. Sommandola a parte resta esatta, e si può
togliere.
</details>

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

## Cosa abbiamo imparato da Strata

[Strata](https://github.com/Niko1221/Strata) è un altro motore per Inkling-2-Mini, con un modo scritto per la stessa
scheda. Il 2026-12-20 i due motori hanno fatto le stesse richieste su questo PC
([benchmark](benchmark.it.md#inkwell-e-strata), [dati](measurements/2026-12-20_strata/results.md)). Con i pesi
ufficiali e 32K token di contesto Strata ha letto i prompt 1,2-1,5 volte più in fretta di Inkwell. Inkwell ha scritto
il 2-11% più in fretta, ha scelto più spesso lo stesso token del riferimento (97,8% contro 95,5% con la memoria a 8 bit)
e con 100-120K token di testo ha letto da 1,7 a 3,3 volte più in fretta.

**Motore o modello?** Il pacchetto SQ-20 di Strata contiene gli stessi pesi NVFP4 del checkpoint ufficiale, solo
disposti di nuovo per i suoi kernel. Con lo stesso file GGUF Strata è stato più lento di Inkwell in ogni colonna
(728 / 60,6 per Inkwell, 518 / 40,4 per Strata). Quindi la velocità viene dal motore, non da pesi diversi. Dal lato del
modello ci sono solo SQ-15 (una ricompressione più piccola) e un modello di bozza separato, che era spento.

Cosa fa di diverso il codice di Strata (commit 1503ce9):

1. **Moltiplica a 4 bit.** Le schede Blackwell hanno un'istruzione dei tensor core che moltiplica direttamente numeri a
   4 bit, ogni gruppo di 16 con la sua scala. Strata la usa per gli esperti e comprime a 4 bit anche le *attivazioni*,
   i numeri che passano da un layer all'altro. Inkwell spacchetta i pesi a 4 bit in interi a 8 bit e moltiplica con
   attivazioni a 8 bit. Un paragone di tutti i giorni: per sommare due liste della spesa Strata arrotonda entrambe le
   liste all'euro; Inkwell arrotonda solo i prezzi che erano già arrotondati e tiene i centesimi delle quantità. Il modo
   di Strata è più veloce; l'arrotondamento delle attivazioni è una causa probabile del fatto che le sue risposte
   coincidono meno spesso con il riferimento. Quanta velocità venga solo da questo non è stato misurato.
2. **Tutti gli esperti sulla scheda.** Attenzione e layer di uscita stanno a 8 bit, la tabella degli embedding resta
   nella memoria del PC, la memoria della conversazione è in FP8. Così c'è posto per tutti i 3.072 esperti. Il modo
   preciso di Inkwell a 32K ne tiene 392 nella memoria del PC.
3. **Una memoria che cresce con la conversazione.** La memoria della conversazione parte piccola e prende posto agli
   esperti meno usati solo quando il testo cresce, 2 MiB alla volta; gli esperti tornano quando la conversazione
   finisce. Inkwell decide la divisione una volta, all'avvio, per tutto il contesto. Con 262.144 token riservati e una
   richiesta breve Strata ha perso il 28% della velocità di lettura rispetto a 32K, Inkwell il 61%. Quando il
   testo è davvero lungo il modo di Strata perde: a 128K token ha letto il libro a 381 token/s, Inkwell a 819.

Cosa potrebbe entrare in Inkwell, da misurare prima di cambiare qualcosa:

| idea | cosa darebbe | la domanda aperta |
|---|---|---|
| i pesi a 4 bit dati direttamente ai tensor core, con attivazioni a 8 bit (FP8) | la velocità di lettura dell'istruzione nativa senza arrotondare le attivazioni a 4 bit | che l'istruzione accetti questa coppia di formati, e quanto va veloce sulla 5060 Ti |
| attenzione e layer di uscita a 8 bit | più esperti sulla scheda nel modo preciso | quanta qualità costa; il modo preciso esiste per tenere i formati originali |
| memoria della conversazione che cresce e prende posto agli esperti freddi | la velocità di una conversazione breve su un server avviato con un contesto grande | il lavoro della memoria virtuale CUDA, e le conversazioni lunghe non devono rallentare |
| attivazioni a 4 bit | la velocità di Strata | già misurate come peggiori in qualità: non per il default di Inkwell |

## Cosa abbiamo imparato da basalt (la 0.8.2)

[basalt](https://github.com/jesdga95/basalt) è un motore nato per Mistral 5 che esegue anche Inkling-2-Mini sulla
stessa scheda. Il 2026-12-20, su questo PC, ha letto i prompt da 2,5 a 2,8 volte più in fretta di Inkwell 0.8
([dati](measurements/2026-12-20_basalt/results.md)); la generazione non è confrontabile, perché basalt usava un
modello di bozza e richieste diverse. Dal suo codice sono venute quattro idee. La regola per provarle era una sola:
nessuna voce deve peggiorare rispetto alla 0.8.1, compresa la ripresa del lavoro dopo un riavvio.

**1. Salvare solo quello che serve.** Per riprendere una conversazione Inkwell salva su disco dei "segnalibri"
(checkpoint). Una parte dei layer guarda solo gli ultimi 1.024 token, e la loro memoria è un anello: una pista
circolare dove ogni token nuovo prende il posto del più vecchio. Fino alla 0.8.1 il segnalibro conteneva tutto
l'anello, anche la parte in più che serve solo mentre si legge un blocco di prompt. È come fotocopiare tutto il
quaderno quando servono solo le ultime pagine. La 0.8.2 salva solo le ultime 1.024 posizioni: a 116.569 token il file
passa da 2,60 a 1,59 GB con la memoria a 4 bit, e si legge in 2,9 s invece di 4,7
([dati](measurements/2026-12-21_ckpt-ring/results.md)). Il formato dei file è cambiato: quelli vecchi vengono saltati
senza errori.

**2. Prestare i tavoli quando non servono.** Per leggere un prompt Inkwell usa dei buffer grandi nella VRAM; mentre
scrive la risposta quei buffer restano vuoti. Con `INKWELL_LOAN=1` li presta alla cache degli esperti, come una
biblioteca che durante la pausa pranzo usa i tavoli della sala lettura per appoggiare i libri più richiesti. Le prime
due versioni hanno peggiorato le conversazioni a turni brevi (+1,4% e +4,3% di tempo), perché a ogni turno i tavoli
tornavano alla lettura e gli esperti più usati di recente finivano di nuovo nella RAM. La terza tiene i posti agli
esperti per i turni fino a 256 token. Con il blocco di lettura da 1.024 token nessuna voce misurata peggiora: lettura
+15% a 32K, generazione +1% ([dati](measurements/2026-12-21_prompt-loan-small/results.md)). Con il blocco da 512,
quello normale, la lettura perdeva invece il 4%. Francesco ha scelto di lasciarlo spento: chi lo accende sa che
durante la lettura qualche esperto in più resta nella RAM.

**3. Le stesse somme, nello stesso ordine.** Con i numeri decimali del computer (a + b) + c non è sempre uguale a
a + (b + c). Alcune moltiplicazioni piccole erano divise tra più gruppi di calcolo, e ogni gruppo aggiungeva il suo
pezzo quando finiva: l'ordine cambiava da una prova all'altra, e con esso le ultime cifre. Due prove uguali potevano
dare risposte diverse dopo qualche centinaio di token. Dalla 0.8.2 ogni gruppo scrive il suo pezzo da parte, e un
piccolo kernel li somma sempre nello stesso ordine. Due prove danno gli stessi byte, e i controlli di qualità passano
come prima ([dati](measurements/2026-12-21_splitk/results.md)). Un numero sembrava peggiore: nel preciso a 32K la generazione
è passata da 61,5 a 61,0 token/s. Le somme nuove producono un testo un po' diverso, e quel testo ha chiesto di copiare
dalla RAM 290 esperti invece di 248-266. A 49K, dove le due versioni copiano circa gli stessi esperti, scrivono alla
stessa velocità, e un passo di generazione costa uguale (15,34 e 15,32 ms). Come due autisti su strade diverse: l'auto
è la stessa, il traffico no ([dati](measurements/2026-12-21_release-0.8.2/results.md)).

**4. Moltiplicare a 4 bit: non ancora.** basalt legge il prompt con l'istruzione a 4 bit delle schede Blackwell e
scrive ogni attivazione come somma di due numeri a 4 bit. Le sue stesse misure, sullo stesso modello e su 20 blocchi,
danno una divergenza dal riferimento (KLD) di 0,00264, contro 0,00252 della strada con le attivazioni a 8 bit, lo
stesso tipo di arrotondamento che usa Inkwell (Inkwell non è stato misurato con il metodo di basalt). Per
Inkwell la qualità viene prima della velocità, quindi questa idea è rimasta fuori dalla 0.8.2.

## La 0.9.0: parlare con chi guida Inkwell

La 0.9.0 non cambia il motore: stessi pesi, stessi kernel, stesse impostazioni predefinite e stesso testo generato.
Cambia quello che Inkwell dice ai programmi che lo usano (Claude Code, pi) e il modo in cui controlliamo che quei
programmi lavorino bene. Per questo la 0.9.0 non ha misure di velocità proprie: i numeri restano quelli della 0.8.x.

**1. Dire perché si è fermato.** Il loop guard ferma la generazione quando un pezzo di 30 token torna 20 volte nel
ragionamento, o 40 nella risposta. Fino alla 0.8.2 il programma che guidava Inkwell sapeva solo che c'era stato un
loop. È come un navigatore che dice "percorso interrotto" senza dire dove. Dalla 0.9.0 ogni risposta porta
`inkwell_loop`: quale parte si è ripetuta, il testo ripetuto, quante volte è tornato, il token dove è cominciato e
quello dove si è fermato, gli ultimi 200 caratteri prima del loop, i token usati e le impostazioni. Chi guida può così
ripartire dal punto giusto, con un messaggio preciso, invece di rifare tutto. Nelle risposte senza loop il testo
ripetuto vale `null`. Le soglie non cambiano, e nella prova sul PC 19 risposte su 19 hanno dato lo stesso testo del
codice precedente ([PR 128](https://github.com/fullo/inkwell/pull/128)).

**2. Un compito fisso per accorgersi delle regressioni.** In `tests/regress-codegen` c'è sempre lo stesso lavoro, in
cinque passi: codice C per il firmware di una tastiera e una pagina web, fino alla CI verde su GitHub. Lo diamo a tre
configurazioni: Claude Code che passa i file da scrivere a Inkling con la skill `inkwell`, Claude Code con Inkling
come modello, e pi con Inkpen. Il 21/12, con la 0.8.2, le prime due hanno fatto 5 passi su 5 (12 min 10 s e
15 min 32 s). pi con Inkpen si è fermato a 3 su 5, al limite di 30 minuti; ripetuto, ha fatto 5 su 5 in 19 min 37 s.
Con il codice della 0.9.0 e l'ultimo Inkpen ha fatto 5 su 5 in 14 min 29 s
([risultati](../tests/regress-codegen/results/2026-12-21.md)). Ogni riga è un giro solo: dice se qualcosa si è rotto,
non quante volte riesce.

**3. Le letture che non mostrano niente di nuovo (Inkpen 0.7.0).** Nel giro fallito pi ha riletto per 24 minuti gli
stessi pezzi di un file, con intervalli di righe sempre un po' diversi: 333 letture e una sola modifica. È come uno
studente che rilegge la stessa pagina partendo ogni volta da una riga diversa. Nessun controllo se n'è accorto: ogni
risposta era diversa, quindi il loop guard di Inkwell non scattava, e il controllo di Inkpen sulle letture senza
modifiche non c'era, perché il test usava una copia di Inkpen del 9/12. Inkpen 0.7.0 conta le letture in cui almeno
l'80% delle righe è già stato visto, e azzera il conto quando cambia un file del progetto o quando si esegue qualcosa
(test, programmi): avviso alla 15ª, blocco alla 25ª. Rigiocata sulle sessioni registrate
([simulazione](../tests/regress-codegen/reread-sim/README.md)), la regola ferma i tre cicli veri e avvisa una sola
delle 59 sessioni riuscite, una che era davvero ferma. Il limite: le soglie sono scelte sugli stessi dati, e nel giro
della 0.9.0 il ciclo non si è presentato, quindi il controllo nuovo non è ancora stato visto al lavoro dal vivo.

**4. Il server MCP: non ora.** Abbiamo valutato un server MCP dentro Inkwell, per far passare da lì tutte le
comunicazioni con Claude. La skill fa già lo stesso lavoro (5 passi su 5 nella prima configurazione), e un server MCP
avrebbe cambiato il modo di chiamare Inkling, non chi scrive il codice. Per ora quindi non si fa. La skill invece è
diventata un plugin di Claude Code, installabile dal marketplace `fullo-plugins`
([README](../README.it.md#usare-inkwell-da-claude-code)).

## A ruoli invertiti: Inkling guida, Claude scrive

Nel test fisso della 0.9.0 guida Claude e scrive Inkling. Il 22/12 Francesco ha chiesto la prova contraria: Inkling dà
gli ordini, lancia i test e controlla, e Claude Sonnet 5.5 scrive il codice. Abbiamo tolto a Inkling gli strumenti per
modificare i file, e a Sonnet quelli per eseguire comandi: se il codice era sbagliato, doveva accorgersene Inkling.
I giri con Inkling sono tre, uno per tipo, sulla stessa scheda e con la 0.9.0 in modalità veloce. Un altro giro fa da
controllo: stesso compito intero, stesso Sonnet che scrive, ma a guidare è Claude Opus 5.5
([risultati](../tests/regress-codegen/results/2026-12-22.md)).

| | Claude guida, Inkling scrive (21/12) | Inkling guida, 5 passi già divisi | Inkling guida e divide da solo | Claude guida e divide da solo | Inkling divide da solo, con le righe vere di QMK |
|---|---|---|---|---|---|
| Passi riusciti | 5 su 5 | 5 su 5 | non finito, fermato a 30 min | tutto finito | tutto finito |
| CI su GitHub | verde | verde al primo colpo | rossa: il C per la tastiera non compila | verde al primo colpo | verde al primo colpo |
| Tempo | 12 min 10 s | 12 min 48 s | 30 min 1 s (limite) | 6 min 51 s | 14 min 20 s |
| Richieste a chi scrive | 6 | 5 | 5 | 3 | 4 |
| Costo di Claude (stima di Claude Code) | 1,28 $ | 0,30 $ | 0,28 $ | 1,01 $ (0,72 chi guida, 0,29 Sonnet) | 0,32 $ |
| Modifiche al codice fatte da chi guida | 1 | 0 | 0 | 0 | 0 |

**Con il lavoro già diviso, Inkling guida bene.** Ha ricevuto gli stessi cinque passi che il giorno prima aveva
ricevuto Claude, e ci ha messo quasi lo stesso tempo. Ha anche guardato il lavoro di Sonnet: nel passo della pagina ha
chiesto una correzione a tre campi. Il costo più basso non dice che Inkling è più bravo: viene dal fatto che qui
Claude scrive soltanto, con un modello meno caro, mentre leggere, provare e controllare tocca al PC.

**Quando deve dividere da solo, il problema è quello che crede di sapere.** I pezzi li ha scelti bene: prima chi scrive
e chi legge il C, poi lo script, poi la pagina. In 12 minuti e mezzo tutti i test sul PC erano verdi. Ma nel primo
ordine Inkling aveva dettato riga per riga il codice C per il firmware QMK, con un tipo (`action_record_t`) e un campo
(`tap_count`) che in QMK non esistono. È come un capocantiere che detta a memoria le misure di una porta: il falegname
la fa precisa, e la porta non entra. Sonnet ha scritto quello che c'era nell'ordine, senza obiettare. I test sul PC
guardano solo il testo del C e non lo compilano, quindi l'errore è uscito nella CI. La prima correzione ha tolto il
tipo inventato ma non il campo; la seconda è arrivata a 28 minuti e mezzo, e il giro si è fermato prima di poterla provare.

**Era il compito o chi guidava?** Il giro di controllo risponde: con lo stesso testo, gli stessi strumenti e lo stesso
Sonnet, Claude ha finito in meno di 7 minuti, senza correzioni. Ha diviso il lavoro quasi come Inkling (prima il C, poi
lo script, poi la pagina) e anche lui ha dettato il C riga per riga, senza cercarlo da nessuna parte. La differenza è
che i nomi di QMK li ricordava giusti.

**Basta dargli le righe vere.** Abbiamo ripetuto il giro fallito aggiungendo in fondo al compito una trentina di righe
copiate dal sorgente di QMK: i tipi, i campi e la macro da usare. Inkling ha finito in 14 minuti e 20 secondi, con la CI
verde al primo colpo e nessuna correzione. È lo stesso capocantiere, ma con il disegno in mano. Resta più lento di
Claude, perché prima del primo ordine ha ragionato per più di 3 minuti, ma leggere, provare e controllare non è costato
token di Claude.

**Verde non vuol dire giusto.** La CI compila il C, ma non preme i tasti. Lo abbiamo fatto noi, con un piccolo
simulatore che usa il vero codice di QMK per i tocchi ([tap-sim](../tests/regress-codegen/tap-sim/run.sh)); non è una
prova su una tastiera. Nessuna versione è giusta in tutto:

| Premendo il tasto Shift sinistro | Atteso | Brief già pronti, Claude da solo | Inkling da solo | Inkling con le righe vere |
|---|---|---|---|---|
| un tocco | `(` | `(` | `(` | `(` |
| tenuto, poi `a` | `A` | `A` | `A` | `A` |
| due tocchi | `[` | `[` | **`(`** | **`{`** |
| un tocco, e subito dopo `a` | `(a` | **`a`** | `(a` | `(a` |

Per la colonna "Inkling da solo" abbiamo usato la sua ultima correzione, quella rimasta fuori dal giro: mandata alla CI
dopo, è verde. Lì Inkling tiene un contatore suo, che arriva sempre e solo a 1. Con le righe vere usa il campo giusto,
ma preme Shift già al primo tocco: QMK se lo ricorda e lo applica anche a `[`, che diventa `{`. Il C dei brief e quello
di Claude, invece, perdono la parentesi quando si scrive in fretta. Le righe vere hanno tolto gli errori di nome, non
quelli di comportamento: per quelli serve un test che prema i tasti.

**Cosa ne ricaviamo.** Dividere il lavoro non è il punto debole di Inkling: lo sono i dettagli di una libreria che non
ha davanti, perché li inventa con la stessa sicurezza con cui scrive quelli giusti, e chi esegue li copia. Con quelle
righe nel compito può guidare. E chiunque guidi, il lavoro è buono quanto i test che lo controllano.

Il limite: è un giro solo per tipo. Dice che cosa può succedere, non quante volte succede.

## La 0.10.0: due modelli nuovi, lo stesso metodo

Fino alla 0.9.0 Inkwell eseguiva un solo modello. La 0.10.0 ne aggiunge due, per le prove e il lavoro sui corsi
accanto a Inkling: **Qwen4-35B-A3B** e **Mistral 5 Nano**. Sono entrambi mixture-of-experts, come Inkling, ma fatti in
modo diverso: la maggior parte dei loro layer usa un'attenzione *lineare* (DeltaNet in Qwen4, DeltaProduct nel Nano),
che tiene uno stato di dimensione fissa invece di una riga per ogni token passato, e i pochi layer di attenzione piena
leggono solo i blocchi del passato scelti da un piccolo indicizzatore. Inkwell riconosce il modello dal file GGUF
(`general.architecture`) e avvia il motore giusto; la parte HTTP, i client e la cache su disco sono quelli di Inkling.

**1. Prima un riferimento lento e semplice.** Prima di scrivere un solo kernel per la GPU abbiamo scritto ogni modello
in Rust semplice sulla CPU, passo per passo dal codice di llama.cpp, e lo abbiamo confrontato con llama.cpp. È come
tradurre un libro: prima una traduzione letterale, controllata parola per parola con l'originale, poi una scorrevole,
controllata con quella letterale. Per Qwen4 le due perplessità su un testo di 387 token sono uguali, 4,066 e 4,066
([dati](measurements/2026-12-27_qwen4-oracle/README.md)). Poi ogni motore GPU è confrontato con quel riferimento,
posizione per posizione: KLD medio 0,000079 per Qwen4 su CUDA ([dati](measurements/2026-12-28_qwen4-cuda/README.md)).
Per avere una scala: sul testo di 387 token, llama.cpp che legge in un blocco o un token alla volta differisce da sé
stesso di 0,037, perché in questo modello una scelta di esperto quasi in parità si inverte facilmente; la GPU contro il
suo riferimento, sullo stesso testo, differisce di 0,0018, venti volte meno
([dati](measurements/2026-12-28_qwen4-prefill/README.md)).

**2. La stessa risposta ogni volta.** Una esecuzione su quattro dava un controllo un po' diverso (0,000354 invece di
0,000079). La causa era un kernel che sommava i risultati parziali di molti warp con `atomicAdd`, nell'ordine in cui i
warp arrivavano. Con i numeri decimali l'ordine conta nell'ultima cifra: (a + b) + c non è sempre a + (b + c) quando
ogni passo viene arrotondato. Quell'ultima cifra bastava, ogni tanto, a cambiare l'esperto scelto dal router. La
correzione somma i parziali in un ordine fisso; ora dieci esecuzioni danno gli stessi byte
([dati](measurements/2026-12-28_qwen4-determinism/README.md)). Un controllo che passa solo "quasi sempre" nasconde i
bug, quindi questo conta anche quando la qualità media non cambia.

**3. Un modello più grande della scheda.** Il Nano ha 95 miliardi di parametri: il file pesa 53,4 GB, la scheda ne ha
16. Nella VRAM entrano solo circa 2.900 dei suoi 14.336 esperti; gli altri restano nel file, che il sistema tiene in
RAM, e vengono copiati sulla scheda quando il router li sceglie. È come una scrivania con posto per pochi libri, accanto
a una grande libreria: i libri usati spesso restano sulla scrivania, gli altri si prendono quando servono, e quello
lasciato fermo da più tempo torna sullo scaffale (una cache LRU). La scrittura arriva a 15,9 token/s, e circa metà del
tempo di un token se ne va in queste copie ([dati](measurements/2026-12-28_nano-gpu/README.md)). Per lo stesso motivo
la KV a 8 bit non rende il Nano più veloce: fa risparmiare spazio, non tempo
([dati](measurements/2026-12-29_nano-kv/README.md)).

**4. La LoRA "uncensored" per ogni modello.** Come per Inkling, un piccolo adattatore si carica una volta e si accende
per singola richiesta dal nome del modello. Con il Nano abbiamo imparato una cosa in più: il modello ragiona a lungo, e
con un budget di 1.024 token molte risposte tornavano vuote, perché il ragionamento consumava tutto. Con 4.096 token
sono tornate tutte, e i rifiuti parziali su 16 prompt di cybersecurity sono scesi da 4 a 0
([dati](measurements/2026-12-29_nano-server/lora.md)).

**Domanda su cui riflettere.** Il Nano copia dalla RAM circa 47 esperti per token. Con 8 GB di VRAM in più, la
velocità raddoppierebbe? Che cosa misureresti prima di comprare la scheda?

## Prova tu

1. Compila Inkwell e lancia il benchmark di velocità a due lunghezze di contesto:

   ```powershell
   cargo build --release
   .\bench\bench.ps1 speed -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf -Kvs "q4 q8" -Ctxs "32768 131072"
   ```

   (Su Linux: `MODEL=models/Inkling-2-Mini-UD-IQ3_XXS.gguf KVS="q4 q8" CTXS="32768 131072" bench/bench.sh speed`.)
2. Dalle velocità di generazione a 32K e a 128K ricava la retta 1/velocità = a + b·n (capitolo 1). Prevedi la velocità
   a 256K, poi misurala con `-Ctxs 262144`. Quanto ci va vicino la previsione?
3. Confronta q4 e q8: di quanto la memoria a 8 bit rallenta la generazione a 128K? Torna con il rapporto tra i loro byte
   per token (9 KB contro 17 KB) più i pesi (capitolo 3)?
4. Lancia `noise` (`.\bench\bench.ps1 noise -Model ...`) per vedere di quanto si muove la perplessità sul tuo PC tra due
   giri identici.
5. Avvia il server e apri `http://127.0.0.1:8085/console`: osserva i 48 passaggi, gli 8 esperti scelti per ogni token e
   la memoria che cresce mentre mandi un testo lungo.

## Glossario

- **Token**: un pezzo di testo, in media circa tre quarti di una parola inglese (in italiano spesso un po' meno). Il
  modello legge e scrive token.
- **Pesi**: i numeri imparati durante l'addestramento. Inkling-2-Mini ne ha circa 26 miliardi.
- **Quantizzazione**: conservare i numeri con meno bit (8, 4, 3, 2) e una scala per ogni piccolo gruppo, per risparmiare
  memoria. Li arrotonda, quindi costa un po' di precisione.
- **VRAM**: la memoria propria della scheda grafica. Veloce, ma limitata (qui 16 GB).
- **Banda di memoria**: quanti byte al secondo la scheda riesce a leggere dalla sua memoria (qui circa 420 GB/s
  misurati). Da non confondere con la *dimensione* della memoria.
- **Prefill**: la lettura del prompt, molti token alla volta.
- **Decode, generazione**: la scrittura della risposta, un token alla volta.
- **Cache KV**: le chiavi e i valori che il modello conserva per ogni token già letto, per non doverli ricalcolare. È la
  memoria della conversazione.
- **Contesto**: quanti token ci sono nella cache KV. (Falso amico: il *context* dei programmi di AI non è il "contesto"
  in senso generico, ma una quantità precisa di token in memoria.) In alcuni programmi si dice *finestra* (*window*); qui la *finestra
  scorrevole* è invece uno strato che guarda solo gli ultimi 1.024 token.
- **Strato globale**: uno strato che guarda tutti i token del contesto (8 dei 48 passaggi).
- **Mixture of experts (MoE)**: uno strato fatto di tante piccole reti (qui 128) di cui per ogni token ne lavorano solo
  poche (8).
- **Kernel**: un piccolo programma che gira sulla GPU. (Nei sistemi operativi la stessa parola indica un'altra cosa.)
- **Kernel fusion**: unire più passaggi in un solo kernel, così i risultati intermedi restano dentro il chip.
- **CUDA graph**: la registrazione di molti kernel, che la GPU riesegue con un solo comando.
- **Tensor core**: un'unità della GPU che moltiplica piccole matrici con una sola istruzione.
- **SM (streaming multiprocessor)**: uno dei processori della GPU; questa scheda ne ha 36.
- **Onda**: l'insieme dei blocchi che la GPU può eseguire nello stesso momento; un lavoro con più blocchi gira in più
  onde.
- **Memoria condivisa, conflitto di banco**: una piccola memoria veloce dentro ogni SM, divisa in 32 banchi; i thread che
  usano lo stesso banco nello stesso momento devono aspettarsi a vicenda.
- **Checkpoint**: uno stato del modello salvato in un punto della conversazione, per ripartire da lì più tardi.
- **Perplessità, ΔNLL**: quanto il modello è sorpreso da un testo vero; il ΔNLL è quanto un modello compresso è più
  sorpreso del riferimento, in nat per token (più basso è meglio).
- **Stesso token top-1**: quanto spesso il modello compresso sceglierebbe lo stesso token successivo del riferimento.
- **NVFP4**: un formato in virgola mobile a 4 bit con una scala ogni 16 valori, il formato in cui sono stati pubblicati
  gli esperti del modello.
- **Checksum**: un numero corto calcolato da tutti i byte di un file; se cambia un byte cambia il numero, quindi
  ricalcolarlo dice se il file è intatto.
- **Cache LRU** (*least recently used*, "usato meno di recente"): una memoria piccola che, quando deve fare posto,
  toglie l'elemento usato meno di recente. Nella 0.7.4 le sue caselle sono i posti degli esperti nella VRAM.
- **LoRA** (*low-rank adaptation*): una correzione di una tabella di pesi fatta di due tabelle sottili, A e B; al
  posto di W·x il modello calcola W·x + B·(A·x). Il *rango* è quante righe ha A (qui 2).
