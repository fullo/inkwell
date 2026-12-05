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
- come la 0.6 ha superato llama.cpp anche nella lettura del prompt, quali modifiche non hanno funzionato e perché
  due obiettivi sono stati mancati;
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
4. Il [capitolo 7](#7-la-06-ogni-parte-del-token-e-cosa-non-ha-funzionato): i cambiamenti della 0.6, quelli che non
   hanno funzionato e gli obiettivi mancati.
5. Il [capitolo 8](#8-come-si-controlla-che-più-veloce-non-voglia-dire-peggiore) e [Prova tu](#prova-tu): come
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
    v0.6.0 (2026-12-05) : più veloce di llama.cpp a parità di bit, nel prompt e nella generazione
                        : attenzione con gli interi, nuovo kernel degli esperti, guardia contro i loop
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
su CPU (capitolo 8).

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
modello di riferimento a 8 bit è rimasta la stessa entro il rumore (capitolo 8).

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
arrotondamenti. Il motore comunque non è deterministico bit per bit (capitolo 8), quindi la verifica è statistica:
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
altra modifica (capitolo 8):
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

## 8. Come si controlla che "più veloce" non voglia dire "peggiore"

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

<details><summary><b>Domanda 8.1</b> Un giro dice che la nuova versione è peggiore di 0,0006. Che cosa fai prima di
crederci?</summary>

Fai girare più volte entrambe le versioni, alternandole, su una GPU senza altri programmi. Confronti gli intervalli,
non i singoli valori.
</details>

<details><summary><b>Domanda 8.2</b> Perché il test dell'ago da solo non basta?</summary>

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
