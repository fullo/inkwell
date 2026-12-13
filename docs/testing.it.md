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

`gpu-check` e `pcheck` stampano a ogni passo la divergenza KL e il token più probabile della GPU e della CPU; per ora
non si fermano a una soglia. Le soglie verranno scritte qui dai primi giri delle misure della 0.8, così che i controlli
possano dire da soli se la prova è passata.

## Confronto di riferimento con llama.cpp (una volta)
Deciso da Francesco (13/12): token e logit di Inkwell si confrontano una volta con llama.cpp, sullo stesso file del
modello e sullo stesso prompt, per avere i dati di riferimento; il confronto poi non si ripete. Serve la GPU e si fa
con le misure della 0.8; i dati andranno in `docs/measurements/`.

## File del modello
`inkwell verify [FILE...]` calcola lo SHA-256 dei file del modello e lo confronta con quello dei file con cui Inkwell
è stato misurato (`docs/measurements/2026-12-09_v0.7-release/models.md`), poi controlla l'intestazione GGUF. Legge
tutto il file.
