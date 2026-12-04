# Come Inkwell è arrivato fin qui: la storia delle strategie

*[Read in English](history.md) · [torna al README](../README.it.md)*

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
- come si verifica che un motore più veloce non sia diventato peggiore.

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
4. Il [capitolo 7](#7-come-si-controlla-che-più-veloce-non-voglia-dire-peggiore) e [Prova tu](#prova-tu): come
   misurare, sul proprio PC.

Tutti i numeri vengono da misure fatte su una sola macchina: AMD Ryzen 5 3600, 48 GB di RAM, NVIDIA RTX 5060 Ti
16 GB, Windows 11, con il file del modello UD-IQ3_XXS quando non è indicato altro. Quando un numero è calcolato a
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
```

![La velocità di Inkwell versione per versione, e llama.cpp](history_speed.png)

Il grafico è disegnato da `tools/plot_history.py` a partire dalle misure elencate nello script. Le prime misure su
contesto lungo sono state fatte prima della 0.4 (2026-12-02, con il motore della 0.2 e della 0.3); per la prima
versione ci sono solo numeri su contesto corto, nei messaggi dei commit.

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
su CPU (capitolo 7).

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
modello di riferimento a 8 bit è rimasta la stessa entro il rumore (capitolo 7).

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
arrotondamenti. Il motore comunque non è deterministico bit per bit (capitolo 7), quindi la verifica è statistica:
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

## 7. Come si controlla che "più veloce" non voglia dire "peggiore"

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

<details><summary><b>Domanda 7.1</b> Un giro dice che la nuova versione è peggiore di 0,0006. Che cosa fai prima di
crederci?</summary>

Fai girare più volte entrambe le versioni, alternandole, su una GPU senza altri programmi. Confronti gli intervalli,
non i singoli valori.
</details>

<details><summary><b>Domanda 7.2</b> Perché il test dell'ago da solo non basta?</summary>

Verifica che un'informazione si possa ritrovare, non quanto il modello è sicuro di ogni parola. Una piccola perdita di
perplessità può lasciare perfetto il test dell'ago.
</details>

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
