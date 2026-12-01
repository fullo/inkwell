# Inkwell

**Un motore di inferenza in Rust + CUDA, scritto da zero, per i modelli GGUF di [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) su una singola GPU consumer.**

*[Read in English](README.md)*

> Inkwell è un progetto indipendente: non è affiliato né approvato da Thinking Machines (autori di Inkling) né da
> Unsloth (autori delle quantizzazioni GGUF che esegue). È stato scritto e misurato su una macchina precisa:
> AMD Ryzen 5 3600, 48 GB di RAM, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, sm_120), Windows 11.

Inkling-2-Mini è un modello mixture-of-experts da 26,4 miliardi di parametri (3,4 attivi, 128 esperti, 8 per token)
con un'architettura insolita: 24 layer, di cui i layer 6-17 vengono eseguiti tre volte per token (48 visite), niente
RoPE (al suo posto un bias di posizione relativa appreso), convoluzioni causali corte su K, V e sulle uscite dei
blocchi, attention sink, "attention residuals" (ogni layer legge una miscela appresa dei blocchi precedenti) e un
controller a basso rango che passa al giro successivo del loop un messaggio dal giro precedente. Inkwell implementa
esattamente questo modello e nient'altro, quindi ogni kernel è specializzato per lui.

![Inkwell e llama.cpp sullo stesso file IQ3_XXS](docs/speed_vs_llamacpp.png)

Con lo stesso file quantizzato e la stessa scheda, Inkwell genera veloce quanto llama.cpp e legge i prompt circa 6
volte più in fretta, tiene 256K token di contesto in 16 GB, e la modalità precisa resta entro 0,001 nat per token
dal riferimento a 8 bit. I numeri completi sono in [Benchmark](#benchmark).

## Indice

- [Avvio rapido](#avvio-rapido)
- [Modelli](#modelli)
- [Comandi e opzioni](#comandi-e-opzioni)
- [Server: API OpenAI e Ollama](#server-api-openai-e-ollama)
- [Console didattica](#console-didattica)
- [Modalità veloce e precisa](#modalità-veloce-e-precisa)
- [Contesto lungo: compressione della KV e cache su disco](#contesto-lungo-compressione-della-kv-e-cache-su-disco)
- [Per chi scrive harness](#per-chi-scrive-harness)
- [Variabili d'ambiente](#variabili-dambiente)
- [Come funziona](#come-funziona)
- [Benchmark](#benchmark)
- [Verifiche](#verifiche)
- [Limiti](#limiti)
- [Ringraziamenti](#ringraziamenti)
- [Licenza](#licenza)

## Avvio rapido

Requisiti:

- Una GPU NVIDIA con compute capability 12.0 (serie RTX 50, Blackwell) e un driver con supporto CUDA 13.
- Una CPU x86 a 64 bit con AVX2 (per i binari pubblicati; la compilazione locale usa `target-cpu=znver2`, vedi
  `.cargo/config.toml`).
- Il compilatore runtime NVRTC 13. Il CUDA Toolkit **non** serve: Inkwell compila i kernel all'avvio con NVRTC, che è
  incluso anche in PyTorch e nel pacchetto Python `nvidia-cuda-nvrtc`.

### Binari pronti

Scaricate l'archivio per il vostro sistema da [Releases](https://github.com/fullo/inkwell/releases) e scompattatelo.

**Windows** (`inkwell-<versione>-x86_64-pc-windows-msvc.zip`): Inkwell trova `nvrtc64_130_0.dll` nel `PATH`, nel
PyTorch di Unsloth Studio o nella cartella indicata da `INKWELL_CUDA_LIB_DIR`. Se non c'è da nessuna parte:

```powershell
pip install --target $HOME\nvrtc "nvidia-cuda-nvrtc>=13,<14"
$env:INKWELL_CUDA_LIB_DIR = "$HOME\nvrtc\nvidia\cu13\bin\x86_64"   # la cartella che contiene nvrtc64_130_0.dll
.\inkwell.exe serve --model C:\percorso\Inkling-2-Mini-UD-IQ3_XXS.gguf
```

**Linux** (`inkwell-<versione>-x86_64-unknown-linux-gnu.tar.gz`, glibc 2.35 o successiva, funziona anche in WSL 2):
Inkwell carica `libnvrtc.so.13` dal percorso delle librerie (un'installazione di CUDA 13 in `/usr/local/cuda` viene
trovata) o da `INKWELL_CUDA_LIB_DIR`:

```bash
python3 -m venv ~/nvrtc && ~/nvrtc/bin/pip install "nvidia-cuda-nvrtc>=13,<14"
export INKWELL_CUDA_LIB_DIR=$(echo ~/nvrtc/lib/python3*/site-packages/nvidia/cu13/lib)
./inkwell serve --model /percorso/Inkling-2-Mini-UD-IQ3_XXS.gguf
```

In WSL tenete il modello nel file system Linux: leggerlo da `/mnt/c` o `/mnt/f` richiede minuti.

### Dai sorgenti

Rust 1.85 o successivo; nemmeno per compilare serve il CUDA toolkit.

```powershell
cargo build --release
# chat interattiva nel terminale
.\target\release\inkwell.exe chat --effort low
# server con web GUI e API OpenAI e Ollama su http://127.0.0.1:8085
.\target\release\inkwell.exe serve
```

## Modelli

Inkwell esegue i GGUF di Inkling-2-Mini pubblicati da Unsloth in
[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), in entrambi i formati di Unsloth
(`inkling2` e `inkling2_loop`):

| file | dimensione | ruolo | sta in 16 GB |
|---|---|---|---|
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11,7 GB | modalità **veloce** | sì, restano ~2 GB per la KV |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,6 GB | modalità **precisa**: gli esperti sono i pesi NVFP4 originali | no: 3-5 GB di esperti restano in RAM |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22,9 GB | riferimento di qualità | no |

Tipi supportati: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, NVFP4. Le
quantizzazioni più piccole di Unsloth (IQ1_S, IQ4_XS, MXFP4, ...) non sono supportate. Funzionano i fine-tune esportati
da Unsloth come GGUF fuso con questi tipi. Il proiettore per le immagini (`mmproj`) e il drafter DSpark non sono usati.

Dove Inkwell cerca i pesi, in quest'ordine: le opzioni `--model` / `--model-precise`, le variabili `INKWELL_MODEL` /
`INKWELL_MODEL_PRECISE`, un file `inkwell.json` nella cartella di lavoro
(`{"model": "...", "model_precise": "...", "corpus": "..."}`), la cartella `models/`, poi le cache di Hugging Face
(`HF_HUB_CACHE`, `HF_HOME/hub`, `~/.cache/huggingface/hub`).

## Comandi e opzioni

| comando | cosa fa |
|---|---|
| `inkwell serve` | server HTTP: web GUI, API OpenAI e Ollama, modalità automatiche, cache della KV su disco |
| `inkwell chat` | chat interattiva nel terminale |
| `inkwell gen --prompt TESTO` | una risposta, con i tempi |
| `inkwell tokenize TESTO` | id dei token |

Opzioni di `serve`:

| opzione | default | significato |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8085` | indirizzo di ascolto |
| `--model` | IQ3_XXS trovata da sola | pesi della modalità veloce |
| `--model-precise` | Q4_K_XL trovata da sola | pesi della modalità precisa (se manca: solo veloce) |
| `--mode` | `auto` | `auto`, `fast` o `precise` |
| `--ctx` | `204800` | contesto della modalità veloce, in token |
| `--ctx-precise` | `65536` | contesto della modalità precisa |
| `--kv` | `mix` | formato della KV: `f16`, `q8`, `q4`, `mix[:N]` |
| `--effort` | `medium` | livello di ragionamento predefinito: `none`, `minimal`, `low`, `medium`, `high`, `max` o 0-0,99 |
| `--kv-cache-dir` | `kvcache` | cartella della cache della KV su disco |
| `--kv-cache-gb` | `40` | spazio massimo della cache (si cancellano prima i file usati meno di recente); `0` la disattiva |
| `--kv-cache-min` | `8192` | i prompt più corti non vengono salvati |
| `--profile` | `inkwell-profile.json` | profilo misurato servito agli harness (vedi sotto) |

Opzioni di `chat` e `gen`: `--model`, `--ctx` (default 32768), `--kv` (default `mix`), `--temp` (default 1,0;
0 = greedy), `--top-p` (1,0), `--seed`, `--effort` (0,9), `--think` (mostra il ragionamento), `--system TESTO`
(chat), `--prompt TESTO` e `--n` (massimo di token generati, gen).

Comandi di sviluppo (argomenti posizionali, vedi `src/main.rs`): `ppl` (perplexity teacher-forced su un corpus, con
accordo top-1 rispetto a un riferimento salvato), `niah` (needle-in-a-haystack), `matrix` (velocità e memoria di una
configurazione), `bench`, `profile`, `vbench`, `specbench`, `gpu-check` e `pcheck` (GPU contro la reference CPU), `ref`
(reference CPU), `inspect`, `dequant`.

## Server: API OpenAI e Ollama

`inkwell serve` gira accanto a Ollama, che resta sulla porta 11434.

| endpoint | note |
|---|---|
| `GET /` | web GUI: chat in streaming, ragionamento in un riquadro a scomparsa, statistiche di velocità |
| `POST /v1/chat/completions` | OpenAI Chat Completions: streaming (SSE), tool, `reasoning_effort`, `reasoning_content`, `stop`, `seed`, `stream_options.include_usage` |
| `GET /v1/models` | `inkling-2-mini` (automatico), `inkling-2-mini-fast`, `inkling-2-mini-precise` |
| `POST /api/chat`, `POST /api/generate` | Ollama: streaming NDJSON, `think`, `tools`, `options.temperature / top_p / seed / num_predict / stop` |
| `GET /api/tags`, `/api/show`, `/api/ps`, `/api/version` | metadati Ollama |
| `GET /v1/inkwell/profile` | profilo misurato e stato attuale, per gli harness |
| `GET /console` | [console didattica](#console-didattica): routing degli esperti, memoria, scheda video |

Le chiamate ai tool seguono il chat template del modello (`<|content_invoke_tool_json|>`) e diventano tool call OpenAI
o Ollama; i risultati tornano come messaggi `tool`.

Client: qualunque client compatibile con OpenAI con base URL `http://127.0.0.1:8085/v1` (Open WebUI, Continue, l'SDK
`openai`, ...) o compatibile con Ollama con host `http://127.0.0.1:8085`. Per [pi](https://github.com/badlogic/pi-mono),
in `~/.pi/agent/models.json`:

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

poi `pi --model inkwell/inkling-2-mini --thinking low`.

## Console didattica

Aprite `http://127.0.0.1:8085/console` (o il link **Console** in alto nella chat) per vedere come lavora l'engine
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
richiesta successiva all'apertura della pagina. Con la console chiusa non cambia nulla. Misurato con la console
aperta: generazione da 56,1 a 55,7 token/s (-0,7 %, dentro il rumore), lettura del prompt invariata.

| endpoint | note |
|---|---|
| `GET /console` | la pagina della console |
| `GET /v1/inkwell/telemetry?since=N` | tutto ciò che la pagina disegna, in JSON; solo i token successivi a `N` |
| `POST /v1/inkwell/console` | `{"mode": "cumulative" \| "token", "delay_ms": 400, "reset": true}` |

## Modalità veloce e precisa

In VRAM sta un solo insieme di pesi alla volta. Con il nome di modello `inkling-2-mini` sceglie il server:

```mermaid
flowchart LR
    R[richiesta] --> F{prompt + max_tokens<br/>entra in ctx-precise?}
    F -- sì --> P[precisa: UD-Q4_K_XL<br/>esperti NVFP4, in parte in RAM<br/>prima si comprime la KV]
    F -- no --> Q[veloce: UD-IQ3_XXS<br/>tutta in VRAM<br/>fino a ~300K token]
    C[conversazione già<br/>sui pesi veloci] -.resta.-> Q
```

Si comprime la KV prima di ridurre la precisione dei pesi: la modalità precisa usa sempre la KV compressa (`--kv`), e
solo una conversazione che non entra nel suo contesto passa ai pesi veloci. Una conversazione che prosegue sui pesi
veloci resta lì. Il cambio di pesi libera la VRAM e carica l'altro file in 15-30 s. `inkling-2-mini-fast` e
`inkling-2-mini-precise` forzano una modalità.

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

## Per chi scrive harness

`GET /v1/inkwell/profile` restituisce la modalità attuale, i contesti delle due modalità, il formato della KV, i file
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

## Variabili d'ambiente

| variabile | significato |
|---|---|
| `INKWELL_MODEL`, `INKWELL_MODEL_PRECISE`, `INKWELL_CORPUS` | percorsi predefiniti (vedi [Modelli](#modelli)) |
| `INKWELL_KV` | formato della KV quando non c'è `--kv`: `f16`, `q8`, `q4`, `mix[:N]` |
| `INKWELL_HOST_GB` | forza questi GB di esperti nella RAM della CPU |
| `INKWELL_EMBED_GPU` | tiene la tabella degli embedding in VRAM |
| `INKWELL_CUDA_LIB_DIR` | cartella di `nvrtc64_130_0.dll` (Windows) o `libnvrtc.so.13` (Linux) |
| `INKWELL_CTX` | contesto del comando `bench` |
| `INKWELL_SKIP=k1,k2` | salta questi kernel (misure per ablazione: i risultati diventano spazzatura) |
| `INKWELL_NO_GRAPH`, `INKWELL_NO_PGRAPH`, `INKWELL_NO_PDL` | disattivano il graph della generazione, i graph dei blocchi piccoli, il programmatic dependent launch |
| `INKWELL_NO_GEMVT`, `INKWELL_NO_STAGE`, `INKWELL_RPC` | GEMV per blocchi piccoli disattivata, staging delle righe degli esperti disattivato, righe per CTA |
| `INKWELL_Q8_DENSE`, `INKWELL_ATTN_V1`, `INKWELL_ATTN_NO_TC`, `INKWELL_ATTN_B_OLD`, `INKWELL_SAMPLE_V1`, `INKWELL_V1`, `INKWELL_SEQ_PREFILL` | percorsi di codice precedenti, tenuti per i confronti |
| `INKWELL_KBENCH`, `INKWELL_PPROF` | micro-benchmark dei kernel in `profile` / `vbench` |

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

Tutti i numeri vengono da una RTX 5060 Ti 16 GB (Ryzen 5 3600, 48 GB DDR4). Velocità: `inkwell matrix`
riempie il contesto con un corpus di codice (i sorgenti di llama.cpp), poi genera 128 token in modo greedy.
Qualità: `inkwell ppl`, teacher-forced sui primi 32K token dello stesso corpus, confrontati token per token con
UD-Q8_K_XL e KV f16. Gli stessi dati, nel formato servito da `/v1/inkwell/profile`, sono in
[docs/inkwell-profile.example.json](docs/inkwell-profile.example.json): copiatelo in `inkwell-profile.json` accanto
all'eseguibile (o passate `--profile`) dopo aver misurato la vostra macchina.

**Velocità e memoria con il contesto pieno** (token/s; memoria in GiB):

| pesi | KV | contesto | prompt | generazione | VRAM | esperti in RAM |
|---|---|---|---|---|---|---|
| IQ3_XXS | f16 | 32K | 466 | 49,7 | 14,6 | 0,2 |
| IQ3_XXS | q8 | 32K | 462 | 54,5 | 14,6 | 0,2 |
| IQ3_XXS | mix | 32K | 465 | 55,3 | 13,9 | 0,2 |
| IQ3_XXS | q4 | 32K | 471 | 56,2 | 13,4 | 0,2 |
| IQ3_XXS | q8 | 128K | 381 | 36,5 | 15,1 | 0,2 |
| IQ3_XXS | mix | 128K | 387 | 37,8 | 14,2 | 0,2 |
| IQ3_XXS | q4 | 128K | 388 | 38,5 | 14,1 | 0,2 |
| IQ3_XXS | mix | 256K | 314 | 26,7 | 15,3 | 0,2 |
| IQ3_XXS | q4 | 256K | 310 | 26,9 | 15,2 | 0,2 |
| Q4_K_XL | f16 | 32K | 180 | 17,8 | 15,2 | 4,6 |
| Q4_K_XL | q8 | 32K | 214 | 19,4 | 15,4 | 3,9 |
| Q4_K_XL | mix | 32K | 216 | 19,6 | 15,5 | 3,9 |
| Q4_K_XL | q4 | 32K | 242 | 20,4 | 15,5 | 3,5 |
| Q4_K_XL | mix | 128K | 170 | 15,9 | 15,5 | 4,6 |
| Q4_K_XL | q4 | 128K | 170 | 16,1 | 15,3 | 4,6 |

![Velocità rispetto alla lunghezza del contesto](docs/context_scaling.png)

La generazione rallenta col contesto perché ogni token legge la KV delle 8 visite ad attenzione globale: a 256K
sono quasi tanti dati (2,3 GB) quanti i pesi letti per token (2,8 GB). Comprimere la KV rende i contesti lunghi un po' più veloci, non più lenti.

![Modalità veloce e precisa a 32K](docs/modes_32k.png)

I pesi precisi non stanno in 16 GB: 3,5-4,6 GB di esperti restano in RAM e si leggono via PCIe, e questo costa circa
due terzi della velocità di generazione. Comprimere la KV lascia più VRAM agli esperti, quindi in modalità precisa
la KV q8 o mista è più veloce e (vedi sotto) precisa quanto f16.

**Qualità rispetto a UD-Q8_K_XL** (32K token, ΔNLL più basso è meglio):

| pesi | KV | stesso token top-1 | ΔNLL medio |
|---|---|---|---|
| IQ3_XXS | f16 | 96,6% | +0,0046 |
| IQ3_XXS | q8 | 96,6% | +0,0047 |
| IQ3_XXS | mix | 96,6% | +0,0048 |
| IQ3_XXS | q4 | 96,5% | +0,0063 |
| Q4_K_XL | f16 | 98,7% | +0,0006 |
| Q4_K_XL | q8 | 98,6% | +0,0001 |
| Q4_K_XL | mix | 98,6% | +0,0009 |
| Q4_K_XL | q4 | 98,1% | +0,0015 |

![Qualità di ogni configurazione](docs/quality.png)

Q4_K_XL è in pratica il modello a 8 bit (i suoi esperti sono i pesi NVFP4 originali). IQ3_XXS costa circa 0,005 nat
per token e la KV a 4 bit aggiunge 0,0015; la KV a 8 bit e quella mista sono nel rumore di misura rispetto a f16.
Richiamo su contesto lungo (needle in a haystack, KV mista): 3/3 a 32K, 64K e 128K token, 1/1 a 256K.

## Verifiche

- `src/model.rs` è un'implementazione CPU in f32 del modello, scritta per essere leggibile. Produce gli stessi 32 token
  greedy di llama.cpp su un prompt di prova.
- Ogni dequantizzatore è verificato bit per bit contro `gguf-py` (`tools/check_dequant.py`).
- `gpu-check` e `pcheck` confrontano la GPU con la reference CPU passo per passo (divergenza KL ~0,0015 per token in
  generazione, ~0,0001 nel prefill).
- Il tokenizer dà gli stessi id di llama.cpp sui prompt di prova.
- Richiamo su contesto lungo: needle-in-a-haystack in codice e documentazione (i sorgenti di llama.cpp): 3/3 a 32K, 64K
  e 128K token e 1/1 a 256K con la KV mista.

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
