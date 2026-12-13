# Come si prova Inkwell

Inkwell si prova su più livelli. I primi girano nella CI a ogni pull request (`.github/workflows/check.yml`, Linux,
Windows e macOS, senza GPU); i controlli numerici hanno bisogno di una GPU e di un modello e si lanciano a mano su
TELETRAN-1 (CUDA) o su un Mac (Metal).

| livello | cosa | dove | come |
|---|---|---|---|
| unitario | parser GGUF, file KV su disco, dequantizzazione di ogni tipo di blocco, regole di accesso del server, posizione degli esperti in RAM, piano della VRAM, guardia dei loop, resa del prompt | CI | `cargo test --release` |
| riferimento | dequantizzazione su CPU confrontata con `gguf-py` di llama.cpp (14 tipi di blocco, blocchi casuali) | CI | `quant::tests`; dati da `tools/gen_dequant_golden.py` |
| input danneggiato | ogni troncamento e migliaia di modifiche casuali di un'intestazione GGUF e di un file KV; file rotti fatti a mano | CI | `gguf::tests`, `kvfile::tests` |
| fuzzing | fuzzing guidato dalla copertura del parser GGUF | CI (60 s) | `cd fuzz && cargo +nightly fuzz run gguf` |
| server | Host, Origin, chiave, limiti del corpo, connessioni ferme o lente, su un socket vero con il vero ciclo di accept e `handle()` | CI | `access::tests`, `server::access_flow` |
| numerico | la GPU confrontata con il riferimento su CPU di `model.rs`, token per token (KL delle due distribuzioni, token più probabile) | a mano, GPU | `inkwell gpu-check MODELLO TOKEN N`, `inkwell pcheck MODELLO TOKEN N`; macOS: `inkwell metal-test --model F` |
| qualità | perplessità, ago nel pagliaio, confrontati con un riferimento salvato | a mano, GPU | `inkwell ppl`, `inkwell niah` (`bench/`) |
| velocità | lettura del prompt e generazione a ogni release | a mano, GPU | `bench/bench.sh`, `bench/bench.ps1`; risultati in `docs/measurements/` |

## Regola per le modifiche ai kernel
Ogni modifica a un kernel della GPU, o al codice che ne prepara gli ingressi, porta con sé una prova di correttezza
numerica, non solo un benchmark: l'uscita di `gpu-check` / `pcheck` (CUDA) o di `metal-test` (Metal) va nella pull
request (vedi il modello). Un guadagno di velocità con un risultato sbagliato è una regressione.

`gpu-check` e `pcheck` stampano a ogni passo la divergenza KL(CPU || GPU) delle due distribuzioni, la probabilità
che la CPU dà al suo token più probabile e il token più probabile di ciascuna. `gpu-check` legge il prompt un token
alla volta (il percorso della generazione), `pcheck` lo legge in un blocco (il percorso del prompt) e poi genera;
tutti e due seguono poi per N passi il token più probabile della CPU. Con i limiti finiscono con un riassunto, `PASS`
o `FAIL`, ed escono con 1 se la prova non passa:

```
inkwell gpu-check MODELLO TOKEN 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6
inkwell pcheck    MODELLO TOKEN 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6
```

| opzione | la prova fallisce se | valore | il più alto visto senza guasti |
|---|---|---|---|
| `--max-kl` | la KL di un passo lo supera | 0.35 | 0,173 (`pcheck`, file veloce, KV a 8 bit, passo 0) |
| `--max-mean-kl` | la KL media dei passi lo supera | 0.03 | 0,0116 (stessa prova) |
| `--min-agree` | la quota di passi con lo stesso token più probabile è sotto | 0.85 | la più bassa 0,909 (`pcheck`, veloce, KV misto: 30 su 33) |
| `--confident` | i due token più probabili sono diversi in un passo dove la CPU dà al suo almeno questa probabilità | 0.6 | dove è stampata (ogni `gpu-check`, la seconda serie di `pcheck`), ogni differenza è caduta dove il token della CPU aveva 0,44 o meno |

Da dove vengono i valori: 31 prove senza guasti del 13/12/2026 (`docs/measurements/2026-12-13_v0.8-cuda`, `raw/check`
e `raw/check_limits`): i file veloce, ultra-veloce e preciso, KV f16, q8 e misto, i due comandi, il prompt di 82 token
di `scripts/check_prompt.txt`, 32 passi. I limiti sulla KL sono almeno il doppio della prova peggiore; quello
sull'accordo ammette il 15% di passi diversi, contro il 9,1% del caso peggiore. Gli stessi valori valgono per tutti i
file e i tipi di KV: il file preciso è più vicino alla CPU di quello veloce in `gpu-check` (KL massima 0,042 contro
0,118), ma il suo passo 0 di `pcheck` è passato da 0,013 a 0,099 fra due prove dello stesso comando (il percorso del
prompt non dà le stesse cifre a ogni prova; `gpu-check` le ha date ogni volta), quindi un limite più stretto
fallirebbe sul rumore. Con un kernel tolto apposta (`INKWELL_SKIP=pos_add` in `pcheck`, `INKWELL_SKIP=rmsnorm` in
`gpu-check`) tutti i limiti sono falliti. I valori vengono da un solo prompt e vanno rivisti se un altro prompt o una
prova più lunga danno valori più alti senza guasti. Il riferimento della CPU tiene la cache KV in f32, quindi il tipo
di KV della GPU fa parte di ciò che si misura.

## Confronto di riferimento con llama.cpp (una volta)
Deciso da Francesco (13/12): token e logit di Inkwell si confrontano una volta con llama.cpp, sullo stesso file del
modello e sullo stesso prompt, per avere i dati di riferimento; il confronto poi non si ripete. Fatto il 13/12/2026
con llama.cpp b13171, il file veloce e quello preciso, KV f16 in tutti e due, temperatura 0, tre prompt di circa 500
token (codice, prosa italiana, prosa inglese): `docs/measurements/2026-12-13_v0.8-cuda/results.md`, sezione
"Comparison with llama.cpp". `inkwell logprobs --model F --tokens a,b,c [--top 10] [--gen N]` stampa per ogni posizione
le log-probabilità dei token più probabili che il confronto usa.

## File del modello
`inkwell verify [FILE...]` calcola lo SHA-256 dei file del modello e lo confronta con quello dei file con cui Inkwell
è stato misurato (`docs/measurements/2026-12-09_v0.7-release/models.md`), poi controlla l'intestazione GGUF. Legge
tutto il file.
