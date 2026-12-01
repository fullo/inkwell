# inkling — motore di inferenza per Inkling-2-Mini su RTX 5060 Ti

Motore di inferenza in Rust + CUDA scritto da zero per **Inkling-2-Mini** (GGUF `inkling2`, quantizzazione
Unsloth UD-IQ3_XXS) su questa macchina: Ryzen 5 3600, 48 GB RAM, **RTX 5060 Ti 16 GB** (Blackwell, sm_120).

Non serve il CUDA Toolkit: i kernel sono compilati all'avvio con **NVRTC** (la DLL `nvrtc64_130_0.dll`
di PyTorch in Unsloth Studio viene trovata da sola; altrimenti impostare `INKLING_CUDA_LIB_DIR`).
Il file del modello è aperto in sola lettura (mmap) e non viene mai modificato.

## Uso

```powershell
cargo build --release
# chat interattiva (thinking nascosto; --think per vederlo)
inkling chat --effort 0.2
# una richiesta singola con statistiche
inkling gen --prompt "Spiega cos'è un MoE" --effort 0.2 --n 600
# tokenizzazione
inkling tokenize "The capital of France is"
```

Opzioni: `--model FILE` (default: il blob Unsloth), `--ctx N` (default 8192), `--temp T` (default 1.0, 0 = greedy),
`--top-p P`, `--seed S`, `--effort E` (livello di ragionamento 0–0.99, default 0.9), `--system TESTO`.

## Server API (OpenAI e Ollama) e web GUI

```powershell
inkling serve --port 8085            # default: --ctx 131072 --kv mix --effort medium
```

Gira accanto a Ollama (che resta sulla 11434). Endpoint:

- `GET /` web GUI di chat (ragionamento in un riquadro a scomparsa, statistiche di velocità)
- OpenAI: `POST /v1/chat/completions` (streaming SSE, tool calling, `reasoning_effort`, `reasoning_content`), `GET /v1/models`
- Ollama: `POST /api/chat`, `POST /api/generate` (NDJSON, `think`, `options.temperature/top_p/seed/num_predict`), `GET /api/tags`, `/api/show`, `/api/ps`, `/api/version`

Tra una richiesta e l'altra il server riusa la KV cache e lo stato ricorrente quando il nuovo prompt
inizia come il precedente (i client di chat e gli agenti rimandano tutta la conversazione a ogni turno).

### Cache della KV su disco

Il server salva su disco lo stato dopo ogni prompt lungo (default: da 8192 token in su) in
`F:\GitHub\Inference\kvcache` (righe KV dei layer globali condivise + checkpoint ai confini dei messaggi).
Un prompt successivo che inizia allo stesso modo (stesso system prompt, stessi file di memoria, stesso libro)
ricarica il prefisso più lungo invece di rifare il prefill: 27.600 token in 0,27 s invece di 68 s.
Opzioni: `--kv-cache-dir`, `--kv-cache-gb 40` (spazio massimo, i file usati meno di recente vengono cancellati;
0 disattiva), `--kv-cache-min 8192`.

### pi

In `~/.pi/agent/models.json` (già aggiunto su TELETRAN-1):

```json
"inkling": {
  "api": "openai-completions",
  "apiKey": "inkling",
  "baseUrl": "http://127.0.0.1:8085/v1",
  "compat": { "supportsDeveloperRole": false, "maxTokensField": "max_tokens" },
  "models": [{ "id": "inkling-2-mini", "name": "Inkling 2 Mini (inkling locale)", "input": ["text"],
               "reasoning": true, "contextWindow": 131072, "maxTokens": 16384 }]
}
```

poi `pi --model inkling/inkling-2-mini --thinking low`.

### Altri client

Qualunque client compatibile con OpenAI (Open WebUI, Continue, LibreChat, SDK `openai`) con base URL
`http://127.0.0.1:8085/v1`, oppure compatibile con Ollama con host `http://127.0.0.1:8085`.

## Contesto lungo: KV cache quantizzata e pesi in RAM

La KV cache cresce solo nelle 8 visite ad attenzione globale (layer 5 e 23, e 11 e 17 ripetuti nei 3 passaggi
del loop); i 40 layer a finestra scorrevole occupano una quota fissa (~250 MB).
`INKLING_KV` (o `--kv` nei comandi di valutazione) sceglie come conservarla:

| modo | byte per token | note |
|---|---|---|
| `f16` | 32 KB | default storico |
| `q8` | 17 KB | int8 a gruppi di 32 con scala f16 |
| `q4` | 9 KB | int4 a gruppi di 32 |
| `mix[:N]` | 9 KB + anello fisso | gli ultimi N token (default 8192) in 8 bit, i più vecchi in 4 bit |

La tabella degli embedding sta sempre in RAM (memoria pinned mappata). Se pesi + KV + buffer non entrano
nella VRAM, gli esperti dei layer fuori dal loop vanno in RAM e la GPU li legge via PCIe
(`INKLING_HOST_GB` forza la quantità). Così girano anche UD-Q4_K_XL e UD-Q8_K_XL.

Misure: `inkling ppl --n 49152 --kv q8 --ref f16.bin` (perplexity teacher-forced su un corpus di codice,
con accordo top-1 rispetto a un riferimento salvato con `--save`) e `inkling niah --ctx 131072 --kv mix`
(needle-in-a-haystack a più profondità).

## Risultati (RTX 5060 Ti)

Velocità (stesso file IQ3_XXS, llama.cpp di Unsloth b12858 come confronto):

| | llama.cpp (CUDA) | inkling |
|---|---|---|
| Generazione, contesto corto | 66 token/s | 66-68 token/s |
| Prefill, 1000 token | ~78 token/s | 430-470 token/s |
| Prefill, 48K token | — | 440 token/s |
| Prefill, 128K / 256K token | — | 385 / 313 token/s |

Qualità (perplexity teacher-forced su codice; KL contro la reference CPU ~0,0015 per token):

| configurazione | rispetto a | top-1 uguali | ΔNLL |
|---|---|---|---|
| pesi UD-Q4_K_XL | UD-Q8_K_XL, 16K | 98,9% | −0,0007 (equivalente) |
| pesi IQ3_XXS (default) | UD-Q8_K_XL, 16K | 97,1% | +0,0046 |
| KV 8 bit | KV f16, 48K | 98,9% | +0,0004 |
| KV mista 8/4 (default) | KV f16, 48K | 98,7% | +0,0005 |
| KV 4 bit | KV f16, 48K | 98,2% | +0,0017 |

Needle-in-a-haystack (codice e documentazione di llama.cpp, KV mista): 3/3 a 32K, 64K e 128K; 1/1 a 256K.
Contesto massimo con IQ3 + KV mista: circa 300K token. UD-Q4_K_XL non entra nei 16 GB: con parte degli esperti
in RAM genera a 15-23 token/s.

Banda di memoria misurata: ~420 GB/s; ogni token legge ~2,8 GB di pesi, quindi il limite teorico è ~150 token/s.

## Correttezza

- `src/model.rs`: implementazione CPU di riferimento, f32, scritta per essere leggibile.
  Produce gli stessi 32 token greedy di llama.cpp su un prompt di prova.
- Dequantizzazione verificata bit a bit contro `gguf-py` (`tools/check_dequant.py`).
- `inkling gpu-check` e `inkling pcheck` confrontano la GPU con la reference CPU passo per passo
  (KL tra le distribuzioni: ~0,0015 per token in generazione, ~0,0001 nel prefill).
- Il tokenizer dà gli stessi id di llama.cpp sui prompt di prova.

## Architettura del modello (dal codice di llama.cpp, `src/models/inkling2*.cpp`)

24 layer fisici, i layer 6–17 eseguiti 3 volte (48 visite per token), ognuna con la propria cache KV e i propri
stati delle convoluzioni. Hidden 2304, 24 teste Q / 8 KV da 128, niente RoPE: bias di posizione relativa
(16 componenti, estensione 1024) e scala logaritmica delle posizioni nei 4 layer a attenzione globale; gli altri
20 usano finestra scorrevole 1024. Convoluzioni causali corte (4 tap) su K, V e sulle uscite di attenzione e FFN
(nei layer globali con tap dipendenti dall'input). Attention sink per testa, gate sigmoide sull'uscita.
"Attention residuals": a ogni layer l'input è una miscela appresa (softmax sulla profondità) dei blocchi precedenti.
Nei passaggi 2 e 3 del loop un controller a basso rango mescola un "messaggio" del passaggio precedente negli
input Q/K/V/FFN. MoE con 128 esperti, top-8 con gating sigmoide e bias di selezione, attivazione SITU,
scale per esperto. Logit con softcap 30.

## Come è fatto il motore

- `src/gguf.rs`, `src/quant.rs`: parser GGUF e dequantizzazione di riferimento (Q4_K, Q5_K, Q6_K, Q8_0,
  IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, NVFP4, BF16).
- `src/gpu.rs` + `src/kernels*.cu`: motore CUDA. Tutti i pesi stanno in VRAM nel formato GGUF originale.
  - Generazione: l'intero forward di un token (≈700 kernel) è registrato in un **CUDA graph**; token e posizione
    stanno in memoria del device, così anche il campionamento avviene sulla GPU.
  - Esperti MoE: GEMV con prodotti interi **dp4a** (input quantizzato int8 per blocchi di 32, pesi IQ/NVFP4
    espansi a int8), righe caricate in shared memory con letture coalescenti da 16 byte.
  - Proiezioni di attenzione raggruppate in un solo lancio; kernel fusi per la miscela sulla profondità + RMS norm,
    convoluzione + clip + scrittura in cache, SITU nella GEMV down, combinazione degli esperti nella convoluzione.
  - Attenzione in generazione split-K: un blocco per (testa KV, porzione di chiavi) che serve le 3 teste Q del
    gruppo, tile K/V in shared memory, poi una riduzione.
- `src/prefill.rs` + `src/kernels5.cu`: prefill a blocchi di 512 token con GEMM a tile che dequantizzano al volo,
  MoE raggruppato per esperto (ogni esperto letto una volta per blocco), attenzione causale per query.
- `src/tokenizer.rs`, `src/chat.rs`: tokenizer BPE byte-level (pre-tokenizer GPT-4o, `ignore_merges`), template di
  chat del modello, CLI.

## Strumenti di sviluppo

- `inkling profile <model>`: tempo per kernel di un passo eseguito senza graph; con `INKLING_KBENCH=1`
  micro-benchmark delle GEMV e della banda di memoria.
- `INKLING_SKIP=kernel1,kernel2 inkling bench ...`: salta dei kernel per misurare quanto pesano (risultati non validi).
- Variabili per confronti: `INKLING_V1` (layer non fusi), `INKLING_ATTN_V1`, `INKLING_Q8_DENSE`,
  `INKLING_NO_STAGE`, `INKLING_SEQ_PREFILL`, `INKLING_NO_GRAPH`.

## Prossimi passi possibili

- Tensor core (mma f16/bf16) nelle GEMM del prefill: oggi sono FMA fp32 al 10–20% del picco.
- Generazione: ridurre la catena di kernel piccoli (oggi ~5 ms su ~16 ms per token) e avvicinare le GEMV
  degli esperti alla banda piena (oggi ~5 ms contro ~3 ms teorici).
- Decodifica speculativa con il drafter DSpark presente nella cache di Unsloth.
