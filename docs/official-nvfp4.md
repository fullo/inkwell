# GGUF NVFP4 dai pesi ufficiali di Inkling-2-Mini

Obiettivo: costruire un GGUF "preciso" partendo dal checkpoint ufficiale (`models/Inkling-2-Mini-official`)
invece che da una riquantizzazione, e misurarne qualità, dimensione e velocità con Inkwell.

Risultato in breve:

- `models/Inkling-2-Mini-official-NVFP4.gguf`: 14,52 GiB su disco, 14,05 GiB di pesi caricati in VRAM/RAM
  (UD-Q4_K_XL: 16,42 GiB e 15,95 GiB).
- Gli esperti NVFP4 dei layer 0-19 ricavati dai pesi ufficiali sono **identici byte per byte** a quelli di
  UD-Q4_K_XL, scale per esperto comprese. Anche tutti i 656 tensori non-esperti di UD-Q4_K_XL coincidono
  esattamente con i pesi ufficiali (Q8_0 riquantizzato, oppure BF16/F32 identici). Quindi UD-Q4_K_XL è già
  "ufficiale" ovunque tranne che negli esperti dei layer 20-23, che sono Q8_0 ottenuti dall'MXFP8 ufficiale.
- L'unica differenza del nuovo file è proprio lì: esperti dei layer 20-23 in NVFP4 (riquantizzati
  dall'MXFP8) invece che in Q8_0. Costa qualità: a 32K il top-1 rispetto a UD-Q8_K_XL scende da 98,69% a
  97,60% e il ΔNLL sale da +0,00055 a +0,00114.
- In cambio il file è più piccolo di 1,9 GiB e a 32K su questa scheda la generazione è quasi due volte più
  veloce (33,2 contro 17,5 tok/s), perché in RAM finiscono 2,1 GiB di esperti invece di 4,1.
- Neanche il nuovo file sta interamente in VRAM sulla 5060 Ti 16 GB, a nessun contesto (vedi sotto).

## Corrispondenza dei tensori

La mappa completa l'ho ricavata confrontando i valori: ogni tensore BF16/F32 di UD-Q8_K_XL coincide
esattamente con un tensore ufficiale. Le dimensioni GGUF sono in ordine ggml (`ne0` prima), quelle
safetensors in ordine PyTorch, quindi `[2304, 3072]` GGUF corrisponde a `(3072, 2304)` ufficiale senza
trasposizione.

| GGUF (`blk.N.`) | ufficiale (`model.llm.layers.N.`) | trasformazione |
|---|---|---|
| `attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_output`, `attn_rel` | `attn.wq_du`, `wk_dv`, `wv_dv`, `gate_attn`, `wo_ud`, `wr_du` | nessuna |
| `attn_sink_proj`, `attn_q_clip`, `attn_rel_clip` | `attn.attn_sink_proj`, `q_l2_clip.scale`, `rel_l2_clip.scale` | nessuna |
| `attn_rel_bias` | `attn.rel_logits_proj.proj` (16, 1024) | **trasposto** |
| `attn_k_conv`, `attn_v_conv` (layer con conv statica) | `attn.k_sconv.weight`, `v_sconv.weight` (1024, 1, 4) | nessuna |
| `attn_k_conv`, `attn_v_conv` (layer 5, 11, 17, 23) | `attn.k_sconv.static_w`, `v_sconv.static_w` (4, 1024) | **trasposto e con i 4 tap invertiti** |
| `attn_k_conv_proj`, `attn_v_conv_proj` (5, 11, 17, 23) | `attn.k_sconv.weight_proj`, `v_sconv.weight_proj` | nessuna |
| `attn_{q,k,v}_inp_norm` (5, 11, 17, 23) | `{q,k,v}_input_norm` | nessuna |
| `attn_norm`, `ffn_norm`, `attn_post_conv`, `ffn_post_conv` | `attn_norm`, `mlp_norm`, `attn_sconv`, `mlp_sconv` | nessuna |
| `ffn_gate_inp`, `exp_probs_b.bias` | `mlp.gate.weight`, `mlp.gate.bias` | nessuna |
| `loop_q_ctrl_*`, `loop_k_ctrl_*`, `loop_v_ctrl_*`, `loop_ffn_ctrl_*` | `controllers.attn.*`, `controllers.k.*`, `controllers.v.*`, `controllers.mlp.*` | nessuna (nota: `q` ↔ `attn`, `ffn` ↔ `mlp`) |
| `loop_msg_query` (6-17), righe 0..3 | `middle_cycle_cross_pass_queries[2i]`, `…_kv_queries[2i]`, `…_kv_queries[2i+1]`, `…_queries[2i+1]` con i = N−6 | **riordino delle righe** |
| `attn_res_query` | `attn_res.attn_queries.{N−1}` | indice spostato di uno |
| `ffn_res_query` | `attn_res.mlp_queries.N` | nessuna |
| `ffn_gate_up_exps.weight` [2304, 2304, 128] | `mlp.experts.w13_weight` | **righe gate/up interlacciate**: riga 2i = gate i, riga 2i+1 = up i; ggml vuole 1152 righe gate e poi 1152 up |
| `ffn_down_exps.weight` [1152, 2304, 128] | `mlp.experts.w2_weight` | nessuna |
| `ffn_{gate_up,down}_exps.scale` F32[128] | `…_weight_amax / …_weight_outer_scale_denominator` (= 2688 = 6·448) | divisione |
| `token_embd`, `token_embd_norm`, `output`, `output_norm`, `output_res_query` | `embed`, `embed_norm`, `unembed`, `norm`, `attn_res.output_query` | nessuna |

Non usati: encoder visivo (`model.visual.*`) e `mtp.safetensors`.

### Formati degli esperti

- **NVFP4 (layer 0-19)**: `w13_weight` U8 (128, 2304, 1152), due valori E2M1 per byte con il valore pari nel
  nibble basso; `…_scale` float8_e4m3 (128, 2304, 144), una scala ogni 16 valori. Per il blocco ggml type 40
  (64 valori in 36 byte) basta riordinare i nibble: nel sotto-blocco da 16 il byte j contiene il valore j nel
  nibble basso e j+8 in quello alto. Le scale e4m3 si copiano così come sono: la decodifica UE4M3 ×0,5 di ggml
  con la tabella FP4 raddoppiata dà esattamente lo stesso valore (tutte le scale sono positive). La scala
  globale (amax/2688) va nel tensore `.scale` per esperto, applicato dopo il matvec. Verificato: identico
  byte per byte a UD-Q4_K_XL su tutti i 40 tensori e su tutte le 40 `.scale`.
- **MXFP8 (layer 20-23)**: `w13_weight` float8_e4m3 (128, 2304, 2304) e `…_scale` ue8m0 (128, 2304, 72).
  `hf_quant_config.json` dichiara blocchi 32×32, ma le scale sono salvate e variano per **ogni riga** a
  passi di 32 colonne (1×32). Valore = e4m3 · 2^(s−127). Il dequantizzato coincide esattamente con il BF16
  di UD-Q8_K_XL (errore 0,0).

## Il convertitore

`tools/convert_official.py` (numpy + torch, usa la GPU se c'è; `--verify` richiede anche il pacchetto `gguf`):

- copia header, metadati e tokenizer dal GGUF modello (UD-Q4_K_XL) senza toccarli;
- riscrive la tabella dei tensori: tutti gli esperti in NVFP4, e aggiunge `ffn_*_exps.scale` ai layer 20-23;
- esperti NVFP4: bit ufficiali riordinati, senza riquantizzare;
- esperti MXFP8: dequantizzati e riquantizzati in NVFP4. Scala globale per esperto amax/(6·448) come
  modelopt; per ogni blocco da 16 provo i codici e4m3 da 4 sotto a 8 sopra quello di amax_blocco/6 e tengo
  quello con l'errore quadratico minimo. Lo scarto tra la ricerca su 1, 2, 6 e 13 codici: errore relativo
  9,6%, 8,9%, 8,6% e 8,1%. Il primo esperto di ogni tensore viene ridecodificato come fa ggml per
  controllare la codifica;
- tutti gli altri tensori vengono copiati dal GGUF modello. Con `--verify` lo script controlla che
  coincidano con i pesi ufficiali dopo le trasformazioni della tabella (Q8_0 riquantizzando con
  `gguf.quants`) e che gli esperti NVFP4 coincidano con il modello: risultato 656/656 e "all".

Comando (152 s su questa macchina):

```
python tools/convert_official.py --official models/Inkling-2-Mini-official --template models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out models/Inkling-2-Mini-official-NVFP4.gguf --verify --stats stats.json
```

Il Python usato è quello di Unsloth Studio (`C:\Users\fullo\.unsloth\studio\unsloth_studio\Scripts\python.exe`),
che ha già torch CUDA, safetensors e gguf.

## Misure

### Errore degli esperti 20-23 (MXFP8 → NVFP4)

Errore relativo in norma L2 rispetto ai pesi MXFP8 dequantizzati, sui 1024 esperti (4 layer × 2 tensori ×
128). L'uscita è W·x con x gaussiane (64 vettori per esperto), non attivazioni reali.

| | pesi | uscita W·x |
|---|---|---|
| NVFP4 (nuovo file) | 8,14% (min 8,11, max 8,26) | 8,14% (min 8,05, max 8,31) |
| Q8_0 (UD-Q4_K_XL) | 0,55% (min 0,54, max 0,59) | 0,55% |

L'errore dell'NVFP4 è quello tipico del formato. Gli esperti dei layer 0-19 sono rilasciati già in NVFP4;
i layer 20-23 sono stati lasciati in MXFP8 da chi ha pubblicato il modello, forse perché più sensibili.
La misura di qualità qui sotto va in quella direzione.

### Dimensione e VRAM

| | file | pesi caricati (senza `token_embd`, che resta in RAM) | esperti | esperti 20-23 |
|---|---|---|---|---|
| UD-Q4_K_XL | 16,42 GiB | 15,95 GiB | 14,71 GiB | 4,03 GiB |
| nuovo NVFP4 | 14,52 GiB | 14,05 GiB | 12,81 GiB | 2,14 GiB |

Inkwell mette tutto in VRAM se pesi + riserva ≤ VRAM libera. La riserva è KV globale + KV SWA (0,23 GiB) +
1400 MiB di buffer fissi. Con il desktop acceso restano 14,81 GiB liberi su 15,90: anche a contesto minimo
servono 14,05 + 1,63 ≈ 15,68 GiB, quindi **non c'è contesto per cui tutti gli esperti stiano in VRAM**.
Mancano circa 0,9 GiB. A 32K con KV F16 (riserva 2,63 GiB) Inkwell sposta in RAM 6 tensori di esperti
(2,14 GiB) per il nuovo file e 8 (4,11 GiB) per UD-Q4_K_XL. La VRAM usata nelle prove è 15,76 GiB
(min 15,28, max 15,78) per il nuovo file e 15,73 GiB (min 15,57, max 15,78) per UD-Q4_K_XL: in entrambi i
casi la scheda è piena.

### Qualità a 32K

`inkwell ppl`, 32.767 token del corpus (sorgenti di llama.cpp), KV F16, confronto token per token con
UD-Q8_K_XL (`eval/q8xl_32k.bin`). Entrambe le prove sono state ripetute a GPU libera (nessun altro
`inkwell.exe`, 1,7-1,9 GB occupati dal desktop) e coincidono con quelle fatte mentre girava il server.

| | ppl | top-1 uguale a Q8_K_XL | ΔNLL | accordo per segmento (8 × 4K) |
|---|---|---|---|---|
| UD-Q8_K_XL (riferimento) | 2,2216 | - | - | - |
| UD-Q4_K_XL | 2,2228 | 98,69% | +0,00055 | 0,983 0,987 0,987 1,000 0,992 0,985 0,974 0,987 |
| **nuovo NVFP4** | 2,2241 | **97,60%** | **+0,00114** | 0,975 0,979 0,985 1,000 0,989 0,948 0,946 0,986 |
| UD-IQ3_XXS (dal README) | 2,2319 | 96,59% | +0,00462 | |

Il nuovo file si colloca tra UD-Q4_K_XL e UD-IQ3_XXS, più vicino al primo. Il ΔNLL raddoppia rispetto a
UD-Q4_K_XL ma resta un quarto di quello di IQ3_XXS.

### Velocità a 32K

`inkwell matrix <modello> f16 32768`: prefill di 32K token del corpus, poi 128 passi di generazione.
Ho fatto 3 ripetizioni per modello alternando i due modelli, ciascuna partita solo dopo aver controllato che
non girassero altri `inkwell.exe`. Riporto mediana (min-max).

| | generazione tok/s | prefill tok/s | pesi in RAM |
|---|---|---|---|
| UD-Q4_K_XL | 17,5 (16,2-17,6) | 179,0 (172,9-179,3) | 4,57 GiB |
| nuovo NVFP4 | **33,2** (32,0-33,4) | **200,1** (198,5-200,8) | 2,59 GiB |

Con la KV compressa, che è quella usata dalla modalità precisa, il nuovo file in RAM tiene solo 1,9 GiB. Sono altre
3 ripetizioni per configurazione, misurate nella notte del 2 dicembre a PC fermo: GPU sotto il 5% e VRAM del desktop
stabile a 1,4-1,6 GB per 10 minuti prima di ogni serie.

| nuovo NVFP4 | generazione tok/s | prefill tok/s | VRAM GiB | pesi in RAM |
|---|---|---|---|---|
| KV q8, 32K | 39,3 (39,2-39,3) | 256 (256-256) | 15,65 | 1,88 GiB |
| KV mista, 32K | 39,5 (39,5-39,5) | 256 (256-257) | 15,52 | 1,88 GiB |
| KV q4, 32K | 39,8 (39,8-39,8) | 257 (257-257) | 15,40 | 1,88 GiB |
| KV mista, 128K | 26,8 (26,6-26,8) | 192 (192-192) | 15,68 | 2,59 GiB |

Per confronto, il README riporta per UD-Q4_K_XL con KV mista 19,6 tok/s a 32K e 15,9 a 128K.

I "pesi in RAM" di `matrix` includono `token_embd` (0,46 GiB). A 32K la generazione dipende da quanti
esperti passano dal PCIe: la metà dei byte in RAM vale quasi il doppio della velocità.

## Comandi usati

```
# conversione e statistiche
python tools/convert_official.py --official models/Inkling-2-Mini-official --template models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out models/Inkling-2-Mini-official-NVFP4.gguf --verify --stats stats.json
# qualità (dalla cartella del repo, così inkwell.json trova il corpus; qui lo passo esplicito)
inkwell ppl --model models/Inkling-2-Mini-official-NVFP4.gguf --corpus C:\Users\fullo\.unsloth\llama.cpp --n 32768 --kv f16 --ref F:\Claude-Data\F--GitHub-Inference\eval\q8xl_32k.bin
inkwell ppl --model models/Inkling-2-Mini-UD-Q4_K_XL.gguf     --corpus C:\Users\fullo\.unsloth\llama.cpp --n 32768 --kv f16 --ref F:\Claude-Data\F--GitHub-Inference\eval\q8xl_32k.bin
# velocità, 3 volte per modello alternando
inkwell matrix models/Inkling-2-Mini-official-NVFP4.gguf f16 32768
inkwell matrix models/Inkling-2-Mini-UD-Q4_K_XL.gguf f16 32768
```

Script, log e statistiche per esperto: `F:\Claude-Data\F--GitHub-Inference\official\`
(`convert.log`, `stats.json`, `ppl_*.clean.log`, `bench.jsonl`, `bench.sh`, `all.sh`).

Attenzione: `inkwell ppl` senza `--corpus`, lanciato fuori dalla cartella del repo, non trova `inkwell.json`
e usa un corpus di default di 1.183 token. Il confronto con `--ref` esce allora senza senso (1% di accordo),
senza avvisare.

## Modifiche al motore che servirebbero (non fatte)

Per caricare e usare il file non serve nessuna modifica: tutti gli esperti usano il percorso NVFP4 già
esistente e le `.scale` per esperto sono già gestite come opzionali. Le modifiche utili sono altre:

1. **Far stare tutti gli esperti in VRAM.** Mancano circa 0,9 GiB. Le strade possibili:
   - misurare i buffer reali invece della riserva fissa di 1400 MiB;
   - spostare in RAM singoli esperti o fette di un tensore invece di tensori interi da 191-382 MB (oggi a 32K
     se ne spostano 2,14 GiB quando ne basterebbero circa 1,9);
   - quantizzare `output.weight` (469 MiB in Q8_0) in un formato più piccolo.
2. **Scegliere bene cosa va in RAM.** Oggi in RAM vanno prima gli esperti dei layer fuori dal loop. Con
   questo file sono NVFP4 come gli altri, quindi va bene. Per un ibrido tipo UD-Q4_K_XL conviene invece
   spostare per primi i tensori più grandi per byte letto a token, cioè i Q8_0 dei layer 20-23.
3. **`ppl`/`matrix` dovrebbero avvisare** quando il corpus è più corto di `--n`, oppure fermarsi se il
   riferimento ha una lunghezza diversa.
4. **Un ibrido possibile** (solo GGUF, nessuna modifica al motore): esperti 0-19 NVFP4 ufficiali e solo i
   layer 20-23 in un formato intermedio come Q6_K, o Q8_0 soltanto per `ffn_down`. Dovrebbe recuperare buona
   parte della qualità di UD-Q4_K_XL, con un file tra 15 e 15,5 GiB. Non l'ho provato.
