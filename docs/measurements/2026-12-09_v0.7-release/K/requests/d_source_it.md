# Progettare una coda di lavori affidabile sopra un database relazionale

Molte applicazioni hanno bisogno di eseguire lavori in secondo piano: inviare un messaggio di posta, generare un documento, ricalcolare un indice, chiamare un servizio esterno lento. La soluzione più immediata è un servizio di messaggistica dedicato, ma aggiungere un componente all'infrastruttura ha un costo: va installato, aggiornato, sorvegliato e incluso nelle copie di sicurezza. Quando il volume è di qualche centinaio di lavori al secondo, una tabella nel database che l'applicazione usa già è spesso sufficiente, e offre un vantaggio che un servizio separato non può dare: l'inserimento del lavoro e la modifica dei dati avvengono nella stessa transazione.

## Il problema della doppia scrittura

Supponiamo che un cliente completi un ordine. L'applicazione deve salvare l'ordine e mettere in coda l'invio della conferma. Se la coda vive in un sistema diverso dal database, esistono due scritture indipendenti. Se il processo si interrompe dopo la prima e prima della seconda, l'ordine esiste ma la conferma non partirà mai. Invertire l'ordine delle operazioni sposta soltanto il problema: il cliente potrebbe ricevere la conferma di un ordine che il database ha rifiutato.

Con la coda nello stesso database il problema scompare. Le due righe vengono scritte insieme oppure non vengono scritte affatto. Anche chi sceglie un servizio di messaggistica esterno finisce spesso per introdurre una tabella intermedia, chiamata di solito *outbox*, dalla quale un processo separato legge i messaggi e li inoltra.

## La struttura della tabella

Una tabella minima contiene l'identificativo del lavoro, il tipo, i parametri in formato strutturato, lo stato, il numero di tentativi già fatti, l'istante a partire dal quale il lavoro può essere eseguito e l'istante in cui scade la prenotazione del lavoratore che lo ha preso in carico. Conviene aggiungere anche il testo dell'ultimo errore, perché è la prima informazione che si cerca quando qualcosa non funziona.

L'indice va progettato con attenzione. Le interrogazioni dei lavoratori cercano sempre i lavori in attesa il cui istante di esecuzione è già passato, ordinati per priorità e per anzianità. Un indice parziale, limitato alle righe in attesa, resta piccolo anche quando la tabella contiene milioni di lavori conclusi. Un indice completo sullo stato, al contrario, cresce senza limite e contiene quasi soltanto righe che nessuno cercherà più.

## Prendere in carico un lavoro

Il punto delicato è fare in modo che due lavoratori non prendano lo stesso lavoro. Un primo tentativo ingenuo consiste nel leggere la prima riga disponibile e poi aggiornarne lo stato. Fra la lettura e l'aggiornamento, però, un altro lavoratore può leggere la stessa riga. Bloccare la riga durante la lettura risolve il conflitto, ma introduce una coda di attesa: tutti i lavoratori si fermano sulla stessa riga e il sistema procede come se ce ne fosse uno solo.

I database più diffusi offrono una clausola che salta le righe già bloccate da altre transazioni. Ogni lavoratore riceve quindi la prima riga libera, senza aspettare. L'operazione di presa in carico diventa un singolo aggiornamento che seleziona la riga, ne cambia lo stato, incrementa il contatore dei tentativi, imposta la scadenza della prenotazione e restituisce i parametri del lavoro.

La transazione di presa in carico deve essere breve. Tenere aperta la transazione per tutta la durata del lavoro sembra comodo, perché in caso di interruzione il blocco si libera da solo, ma ha due conseguenze spiacevoli. La prima è che ogni lavoratore occupa una connessione per tutto il tempo. La seconda è che una transazione lunga impedisce al database di ripulire le versioni vecchie delle righe, e le prestazioni peggiorano lentamente per tutte le tabelle, non soltanto per quella della coda.

## Prenotazioni e interruzioni

Se la transazione è breve, serve un altro modo per accorgersi che un lavoratore si è interrotto. La prenotazione a scadenza risponde a questa esigenza: il lavoratore dichiara che terminerà entro un certo istante e, se il lavoro dura più del previsto, rinnova la prenotazione a intervalli regolari. Un processo di controllo rimette in attesa i lavori la cui prenotazione è scaduta.

La durata della prenotazione è un compromesso. Se è troppo breve, una pausa momentanea del lavoratore basta a far ripartire un lavoro che in realtà era ancora in corso. Se è troppo lunga, un'interruzione vera viene scoperta tardi. Una regola pratica è scegliere una durata pari ad almeno tre volte l'intervallo di rinnovo, in modo che un singolo rinnovo mancato non abbia conseguenze.

Resta un caso che nessuna durata elimina: il lavoratore che si blocca, perde la prenotazione e poi riprende convinto di averla ancora. Per questo motivo l'aggiornamento finale deve verificare che la prenotazione appartenga ancora a chi scrive. Il contatore dei tentativi è adatto allo scopo: se nel frattempo è cambiato, il risultato va scartato.

## Almeno una volta, non esattamente una volta

Da quanto detto segue che un lavoro può essere eseguito più di una volta. Non è un difetto di questa architettura: è una proprietà di qualunque sistema in cui il lavoratore può interrompersi dopo avere prodotto l'effetto e prima di averlo registrato. I lavori devono quindi essere idempotenti, cioè produrre lo stesso risultato se vengono ripetuti.

Alcuni lo sono per natura: ricalcolare un totale e salvarlo dà sempre lo stesso valore. Altri vanno resi tali. Per un pagamento si invia al servizio esterno una chiave generata al momento dell'inserimento del lavoro, così che una seconda richiesta con la stessa chiave venga riconosciuta e ignorata. Per un messaggio di posta, dove il servizio di invio non sempre offre questa garanzia, si accetta di solito il rischio di un doppione, preferibile a un messaggio mai partito.

## Tentativi e attese crescenti

Quando un lavoro fallisce, ripeterlo subito è raramente utile. Se il servizio esterno è sovraccarico, centinaia di tentativi immediati peggiorano la situazione. L'attesa dovrebbe raddoppiare a ogni tentativo, fino a un massimo, e contenere una componente casuale. Senza la componente casuale, tutti i lavori falliti nello stesso momento verrebbero ripetuti nello stesso momento, e il picco si ripresenterebbe identico.

Dopo un numero stabilito di tentativi il lavoro va messo da parte, in uno stato che richiede l'intervento di una persona. È importante distinguere gli errori temporanei da quelli permanenti: un indirizzo non valido non diventerà valido al decimo tentativo, e ripetere quel lavoro consuma soltanto risorse.

## Cosa sorvegliare

La misura più utile non è il numero di lavori in attesa, ma l'età del più vecchio. Una coda con diecimila lavori che vengono smaltiti in pochi secondi è in salute; una coda con tre lavori fermi da un'ora non lo è. Accanto all'età conviene registrare la durata dei lavori per tipo, la percentuale di fallimenti e il numero di prenotazioni scadute. Un aumento di quest'ultimo valore indica quasi sempre lavoratori che esauriscono la memoria o vengono terminati durante un aggiornamento.

Anche la pulizia va pianificata. I lavori conclusi si accumulano e, se la tabella non viene suddivisa in partizioni, cancellarli a milioni genera un carico notevole. Con le partizioni giornaliere la pulizia si riduce all'eliminazione di una partizione intera, un'operazione quasi istantanea.

## Quando cambiare strada

Una coda nel database ha limiti precisi. Se i lavori superano qualche migliaio al secondo, se molti consumatori indipendenti devono leggere gli stessi messaggi o se serve conservare la sequenza completa degli eventi per rileggerla in seguito, un sistema progettato per questo scopo è la scelta giusta. Fino a quel momento, però, la semplicità di un solo componente da gestire vale più delle prestazioni che non si stanno usando.
