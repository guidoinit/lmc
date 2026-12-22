# LMC — LLM Model Creator

Applicazione **Python** con **interfaccia web** per **istruire (addestrare)**, **creare formati compatibili**, **leggere** e **interrogare** modelli di intelligenza artificiale compatibili con **Ollama** e **LM Studio**.

LMC non è un modello linguistico: è lo strumento che ti permette di costruire, addestrare, convertire, ispezionare e usare modelli in formato **GGUF** (il formato di llama.cpp, Ollama e LM Studio) direttamente sul tuo computer.

```
 Dataset JSONL ──► Addestra (LoRA o tiny da zero) ──► Cartella Hugging Face ──► Converti in GGUF
                                                                                      │
                       Chat in streaming ◄── LM Studio / Ollama / llama.cpp ◄──────────┘
```

---

## Funzionalità

| Area | Cosa puoi fare |
|---|---|
| **Addestra / istruisci** | Fine-tuning **LoRA** di un modello causale Hugging Face (locale o dall'Hub) con un dataset JSONL in formato chat, su **GPU NVIDIA (CUDA)** o **AMD (ROCm/HIP)** con fallback CPU; oppure **modello demo da zero** (mini-Llama + tokenizer BPE) addestrato in pochi secondi su CPU. |
| **Crea formati compatibili** | Conversione **Hugging Face → GGUF** di un'ampia gamma di architetture transformer (Llama/Mistral, Qwen2/Qwen3, GPT-2, GPT-J, GPT-NeoX, Falcon, BLOOM, MPT, Phi-2/Phi-3/Phi-4, Gemma 1/2/3, StableLM, OLMo/OLMo2, StarCoder/StarCoder2, Command-R, InternLM2, Baichuan, XVERSE, MiniCPM, Mixtral, Qwen2-MoE, Qwen3-MoE, T5, BERT) con quantizzazione **F16, F32, BF16, Q8_0, Q4_0**; download di modelli dall'Hub; **GGUF Builder** per creare file GGUF personalizzati con metadati tipizzati e tensori da `.npz`. |
| **Esporta e registra** | Generazione di **Modelfile** Ollama, salvataggio sidecar accanto al GGUF, **import automatico in LM Studio** (`lms import`) e **creazione in Ollama** (`ollama create`). |
| **Leggi i formati** | Registro unificato dei modelli (LM Studio, Ollama, cartelle locali) e **ispettore GGUF**: metadati, iperparametri, tokenizer, chat template, elenco tensori con **anteprima dequantizzata** (F32/F16/BF16/Q8_0/Q4_0). |
| **Interroga i modelli** | **Chat web in streaming** verso LM Studio (API OpenAI-compatibile), Ollama (`/api/chat`, con `num_gpu`/`main_gpu` opzionali) o direttamente su GGUF con `llama-cpp-python` (opzionale, **offload GPU automatico** con CUDA/ROCm/Metal). |
| **Wizard guidato** | Procedura passo passo per le operazioni sui modelli: **Converti in GGUF** (cartella locale, download dall'Hub, validazione, quantizzazione, avanzamento live, azioni finali), **Addestra** (LoRA o tiny con dataset, riepilogo, job live, conversione guidata del risultato) e **Usa o gestisci** (scegli un modello GGUF o una cartella Hugging Face: ispeziona, chat, importa in LM Studio, Modelfile/Ollama, copia percorso, elimina export e **Continua ad addestrare** con un nuovo fine-tuning LoRA). Stepper cliccabile, log in tempo reale e collegamenti diretti alle pagine avanzate. |
| **Interfaccia web** | Single-page app in italiano (FastAPI + HTML/CSS/JS senza dipendenze esterne): Dashboard, Wizard, Modelli, Chat, Crea & Converti, Addestra, Guida. |
| **CLI e API** | Comandi `python -m lmc ...` e API REST documentata su `/api/docs`. |

---

## Installazione

Requisiti: **Python ≥ 3.10** (testato su Python 3.14, macOS arm64). Nessuna dipendenza da Node.js o build frontend.

```bash
cd lmc
python3 -m pip install -r requirements.txt
```

`requirements.txt` installa tutto (interfaccia web + addestramento + download Hugging Face):

- **base**: `fastapi`, `uvicorn`, `python-multipart`, `numpy`, `httpx`
- **addestramento**: `torch`, `transformers`, `tokenizers`, `peft`, `accelerate`, `huggingface_hub`, `safetensors`

Se vuoi solo l'interfaccia web, il registro modelli, l'ispettore e la conversione GGUF (senza addestramento):

```bash
pip install fastapi uvicorn python-multipart numpy httpx
```

Opzionale, per interrogare i GGUF locali senza LM Studio/Ollama:

```bash
pip install llama-cpp-python
```

### Accelerazione GPU (NVIDIA CUDA / AMD ROCm)

LMC usa la GPU per l'**addestramento LoRA** (tramite PyTorch) e per l'**inferenza diretta GGUF** (tramite `llama-cpp-python` con `n_gpu_layers`). LM Studio e Ollama gestiscono l'offload GPU nelle proprie impostazioni; per Ollama LMC può passare anche `num_gpu`/`main_gpu` tra i parametri della chat.

**NVIDIA (CUDA)**

1. Installa i driver NVIDIA aggiornati.
2. Installa PyTorch con CUDA: su Linux/Windows la wheel `pip install torch` di solito include CUDA; in alternativa scegli la build CUDA dal selettore ufficiale su <https://pytorch.org/get-started/locally/>.
3. Per l'inferenza diretta ricompila `llama-cpp-python` con CUDA:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir
```

**AMD (ROCm / HIP)**

1. Installa ROCm e i driver per la tua GPU (ufficialmente Linux; il supporto su Windows dipende dalla build).
2. Installa PyTorch ROCm dal selettore su <https://pytorch.org/get-started/locally/> (es. `pip install torch --index-url https://download.pytorch.org/whl/rocmX.Y`, usando la versione ROCm corretta per il tuo sistema).
3. Per l'inferenza diretta ricompila `llama-cpp-python` con HIP, indicando il target gfx della tua GPU (es. `gfx1100` per Radeon RX 7000):

```bash
CMAKE_ARGS="-DGGML_HIP=on -DAMDGPU_TARGETS=gfx1100" pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir
```

PyTorch espone le GPU AMD ROCm tramite la stessa API `torch.cuda` delle NVIDIA: in LMC il device `auto` sceglie CUDA/ROCm se disponibile, altrimenti CPU; puoi forzare `cpu`, `cuda`, `cuda:N` o `rocm` nel campo Device di Addestra (o nel campo `device` dell'API `/api/train`). Su GPU scegli `float16`/`bfloat16` come dtype per ridurre la VRAM.

Verifica in qualsiasi momento da Dashboard → **Accelerazione GPU** oppure:

```bash
python -m lmc hardware          # riepilogo leggibile
python -m lmc hardware --json   # dettagli completi
```

Per l'inferenza diretta il numero di layer su GPU è automatico: `-1` (tutti) se `llama-cpp-python` è compilato con CUDA/ROCm/Metal, `0` (CPU) altrimenti. Puoi forzarlo con `LMC_N_GPU_LAYERS=N`, con il campo «GPU layers» nella Chat o con `params.n_gpu_layers` nell'API. Se il caricamento GPU fallisce, LMC ripiega automaticamente sulla CPU.

---

## Avvio rapido

```bash
python run.py
```

Apre `http://127.0.0.1:8765` nel browser. Opzioni: `--port 9000`, `--host 0.0.0.0`, `--no-browser`.

### Percorso dimostrativo completo (2 minuti)

1. **Addestra → Carica esempio → modalità «Da zero (tiny, demo)» → Avvia addestramento** (≈ 10 s su CPU).
2. Nel job completato premi **Converti in GGUF** → scegli **Q8_0** → **Converti in GGUF**.
3. Nel risultato premi **Importa in LM Studio** (oppure **Modelfile / Ollama** → *Crea in Ollama*).
4. **Chat**: seleziona il modello appena importato e scrivi ad es. *«Scrivi un saluto in italiano.»*.
5. **Modelli → Ispeziona** per vedere metadati, tokenizer, chat template e tensori del GGUF.

Per un fine-tuning reale: in **Addestra** scegli **LoRA su modello HF**, indica ad es. `HuggingFaceTB/SmolLM2-135M-Instruct` o `Qwen/Qwen2.5-0.5B-Instruct` (scaricato al primo uso) e un dataset come `examples/dataset_istruzioni.jsonl`.

---

## Le pagine dell'interfaccia

- **Wizard** — procedura guidata in 4–5 passi per le operazioni sui modelli:
  - **Converti in GGUF**: scegli una cartella Hugging Face locale (o scaricala dall'Hub), ispezionala con validazione immediata, imposta nome/quantizzazione/pre-tokenizer, segui la conversione con log e barra di avanzamento e al termine ispeziona il GGUF, importalo in LM Studio, crea il Modelfile/Ollama o apri la chat;
  - **Addestra un modello**: carica il dataset (esempio, salvato o incollato), scegli LoRA o tiny da zero, controlla il riepilogo, avvia il job con loss in tempo reale e poi passa direttamente alla conversione in GGUF del modello addestrato;
  - **Usa o gestisci un modello**: sfoglia e cerca i modelli GGUF di LM Studio, Ollama e LMC **oppure le cartelle Hugging Face locali** (run di addestramento e download), poi esegui l'operazione scelta: ispezione GGUF/HF, chat, import LM Studio, Modelfile/Ollama, copia percorso, elimina export e **Continua ad addestrare** (nuovo fine-tuning LoRA con un nuovo dataset). Per i modelli GGUF la sorgente HF viene cercata nei metadati dell'export (`hf_dir`); se non è disponibile (es. modelli LM Studio/Ollama), il wizard lo spiega e permette di scegliere un modello Hugging Face base (repo o cartella locale) da cui continuare. Stepper cliccabile per tornare ai passi precedenti.
- **Dashboard** — stato di LM Studio, Ollama e motore integrato (con pulsante *Avvia server* per LM Studio), libreria modelli, ambiente Python e spazio disco.
- **Modelli** — tabella con ricerca e filtri per origine. *Ispeziona* apre l'ispettore a schede:
  - **Panoramica**: architettura, quantizzazione, parametri, contesto, layer, tokenizer, chat template;
  - **Iperparametri**, **Tokenizer**, **Metadati** (tutti i KV GGUF, array grandi troncati con anteprima);
  - **Tensori**: elenco filtrabile con tipo, dimensioni GGUF (`ne`), elementi, byte e **Anteprima** (statistiche + primi valori dequantizzati);
  - **Esporta**: import LM Studio, Modelfile/Ollama, eliminazione (solo per gli export LMC).
- **Chat** — selezione modello e backend (`Automatico`, `LM Studio`, `Ollama`, `llama-cpp-python`), prompt di sistema, temperature, top-p, max token; risposte in streaming con rendering Markdown, blocco «Ragionamento» per i modelli che lo espongono, usage token, interruzione generazione.
- **Crea & Converti** — tre schede:
  1. *Hugging Face → GGUF*: ispezione cartella locale, download dall'Hub (con controllo spazio disco), scelta quantizzazione e pre-tokenizer, conversione come job in background con log e avanzamento; al termine: Ispeziona / Importa in LM Studio / Modelfile-Ollama.
  2. *GGUF personalizzato*: crea un GGUF da zero con architettura, context length, metadati JSON aggiuntivi e tensori opzionali da `.npz` (un array NumPy per tensore) quantizzati F16/F32/Q8_0/Q4_0/BF16.
  3. *Esportati*: elenco dei GGUF prodotti da LMC con metadati, Modelfile e azioni.
- **Addestra** — editor del dataset JSONL con analisi (esempi, conversazioni, ruoli, token stimati, errori per riga, anteprime), salvataggio/caricamento dataset, due modalità di training, job con barra di avanzamento, log, **sparkline della loss** e risultato.
- **Guida** — riferimento su GGUF, pipeline, integrazione LM Studio/Ollama, quantizzazioni, API e problemi comuni.

---

## Dettagli tecnici

### Formato GGUF (in puro Python)

`lmc/gguf.py` implementa lettore, scrittore e quantizzatore senza dipendere da llama.cpp:

- **GGUFReader** con `mmap`: legge header, **tutti i tipi di valore GGUF** (interi, float, bool, stringhe, array), info tensori e dequantizza al volo F32/F16/BF16/Q8_0/Q4_0. Valida dimensioni e offset (file troncati/corrotti vengono segnalati). Funziona anche su file enormi (es. 8 GB) in millisecondi perché non carica i pesi in RAM. Supporta GGUF v2 e v3, `general.alignment` personalizzato e tipi GGML sconosciuti (es. quantizzazioni K/IQ di modelli pubblicati) in sola lettura.
- **GGUFWriter**: file GGUF v3 con metadati tipizzati (inferenza automatica o `vtype` esplicito), tensori in **F32, F16, BF16, Q8_0, Q4_0**, allineamento a 32 byte per tensore, scrittura in streaming a blocchi di righe (non richiede il modello intero in memoria).
- **Quantizzazione**: Q8_0 (blocchi da 32: scala fp16 + 32 int8) e Q4_0 (scala fp16 + 32 nibble) implementate con NumPy secondo il formato ggml; F32/F16/BF16 con conversioni vettoriali.
- **Riepilogo** (`summary()`) pronto per l'ispettore: general, iperparametri dell'architettura, tokenizer, chat template, breakdown dei tipi tensore.

### Conversione Hugging Face → GGUF (`lmc/hf_convert.py`, `lmc/hf_architectures.py`, `lmc/hf_tokenizer.py`)

- **Architetture supportate** (riconosciute da `config.json`: `model_type` / `architectures`):
  - **Famiglia Llama**: Llama 2/3.x, Mistral, Mixtral (MoE → arch `llama`), CodeLlama e derivati con lo stesso layout;
  - **Qwen**: Qwen2 / Qwen2.5, Qwen3, Qwen2-MoE, Qwen3-MoE;
  - **GPT**: GPT-2, GPT-J, GPT-NeoX / Pythia, BLOOM, MPT;
  - **Falcon** (classico e nuove architetture multi-query), **Phi-2** (Phi-1/1.5/2), **Phi-3 / Phi-3.5 / Phi-4**;
  - **Gemma 1, Gemma 2, Gemma 3** (inclusi i pesi delle norme traslati di +1 come in llama.cpp);
  - **StableLM**, **OLMo / OLMo 2**, **StarCoder (GPT-BigCode) / StarCoder2**, **Cohere Command-R / Command-R7B (cohere2)**;
  - **InternLM2**, **Baichuan / Baichuan2**, **XVERSE**, **MiniCPM**;
  - **encoder / seq2seq**: **T5** e **BERT** (anche RoBERTa/DistilBERT per i nomi tensore più comuni).
- **Trasformazioni dei pesi** eseguite come in llama.cpp: permutazione RoPE di Q/K per Llama/Mistral/Mixtral/Baichuan/InternLM2/XVERSE/MiniCPM/OLMo, riordino dei QKV fusi (GPT-NeoX, BLOOM, Falcon), trasposizione dei pesi Conv1D (GPT-2), divisione di `W_pack`/`wqkv`, fusione di QKV e gate/up separati (Phi-3), impilamento degli esperti MoE in streaming (`ffn_*_exps.weight`), fattori RoPE stile Llama 3 (`rope_freqs.weight`) e LongRoPE (Phi-3/MiniCPM).
- **Tokenizer** (`lmc/hf_tokenizer.py`):
  - **BPE byte-level** stile GPT-2 / Llama 3 / Qwen / SmolLM / Falcon / BLOOM / StarCoder / OLMo / Command-R / Phi-4 (`tokenizer.json` o `vocab.json` + `merges.txt`);
  - **SentencePiece BPE e Unigram** (Llama 2, Mistral, Gemma, Phi-3, Baichuan, InternLM2, MiniCPM, XVERSE): legge `tokenizer.model` (con `sentencepiece` o con un parser protobuf interno che gestisce anche pezzi con NUL, es. InternLM2) oppure ricostruisce il vocabolario da `tokenizer.json` (anche senza `tokenizer.model`);
  - **T5-style Unigram** (`tokenizer.ggml.model = "t5"`, con `precompiled_charsmap`) e **WordPiece** per BERT (`vocab.txt`).
  - Vengono scritti token, score, tipi token, merge, id speciali (bos/eos/unk/pad/sep/mask/eot/eom), flag `add_bos/add_eos/add_space_prefix/clean_spaces`, `tokenizer.ggml.pre` (rilevato automaticamente o forzabile dall'interfaccia) e `chat_template`. I `tokenizer.ggml.pre` generati sono valori validi per llama.cpp (`qwen2`, `llama-bpe`, `smollm`, `gpt-2`, `default`, `falcon`, `bloom`, `mpt`, `phi-2`, `stablelm2`, `olmo`, `dbrx`, `starcoder`, `command-r`, ...).
- Pesi: letti **in streaming** da `model.safetensors` o da checkpoint **shardati** (`model.safetensors.index.json`), con supporto F32/F16/BF16 e conversione in quantizzazione di output; gli esperti MoE vengono impilati e quantizzati in streaming senza caricare l'intero layer in memoria.
- Come llama.cpp: **norme e bias restano in F32**; matrici 2D nel tipo scelto; `lm_head.weight` omesso se `tie_word_embeddings=True` (lm_head ricavato da `token_embd.weight` se non condiviso).
- La conversione è stata verificata confrontando metadati, nomi/forme dei tensori e valori numerici con il convertitore ufficiale `convert_hf_to_gguf.py` di llama.cpp su 26 architetture; i file prodotti con le architetture storiche sono stati verificati anche con il runtime llama.cpp di **LM Studio** (F16, Q8_0, Q4_0).

### Addestramento (`lmc/training.py`)

- **Dataset JSONL** — un oggetto per riga; formati accettati e normalizzati:
  - `{"messages":[{"role":"system|user|assistant","content":"..."}, ...]}` (consigliato)
  - `{"prompt":"...","response":"..."}`
  - `{"instruction":"...","input":"...","output":"..."}`
  - `{"text":"..."}` (completamento)
  - `{"conversations":[{"from":"human","value":"..."},{"from":"gpt","value":"..."}]}` (ShareGPT)
- **LoRA** (`mode="lora"`): carica tokenizer e modello (`AutoTokenizer`/`AutoModelForCausalLM`), applica LoRA con `peft` ai moduli lineari (`q/k/v/o_proj`, `gate/up/down_proj` o equivalenti), addestra con un loop PyTorch esplicito (AdamW, warmup + coseno, gradient clipping, gradient accumulation, device auto/cpu/cuda/cuda:N/rocm/mps; `auto` preferisce CUDA NVIDIA o ROCm/HIP AMD se visibili, altrimenti CPU). Il **masking del prompt** limita la loss ai turni dell'assistant: usa `return_assistant_tokens_mask` quando il chat template contiene `{% generation %}`, altrimenti ripiega su un calcolo a offset dei caratteri. Al termine salva l'adapter (`adapter/`) e il modello con LoRA fusa (`hf_model/`).
- **Da zero / tiny** (`mode="tiny"`): addestra un tokenizer BPE byte-level (con pre-tokenizzazione regex GPT-2, così la tokenizzazione coincide con `tokenizer.ggml.pre="gpt-2"` di llama.cpp) e un piccolo `LlamaForCausalLM` (default: hidden 128, 4 layer, 4 head, 2 KV, ctx 128, vocab 1024) su CPU in pochi secondi. Ogni conversazione/corpus è una sequenza di training a sé (niente concatenazione a blocchi). Il file `lmc_meta.json` salvato nella cartella HF fa sì che la conversione usi automaticamente il pre-tokenizer corretto.
- **Job in background** (`lmc/jobs.py`): i task di training, conversione e download girano in thread separati con avanzamento, log, risultato e **annullamento** cooperativo; l'interfaccia li segue via polling.

> Nota: la modalità *tiny* è pensata come demo didattica e per collaudare l'intera pipeline; la qualità delle risposte dipende da dati e step ed è ovviamente molto inferiore a un modello pre-addestrato. Per risultati reali usa LoRA su un modello Hugging Face.

### Backend di inferenza (`lmc/backends.py`)

| Backend | Come viene usato |
|---|---|
| **LM Studio** | API OpenAI-compatibile `POST /v1/chat/completions` (streaming SSE, `stream_options.include_usage`). Il caricamento del modello è JIT al primo messaggio. Import via `lms import -y -c --user-repo lmc/<nome> <file>`, avvio server via `lms server start`, elenco via `lms ls --json` (fallback: scansione di `~/.lmstudio/models`). |
| **Ollama** | `POST /api/chat` (streaming NDJSON). Scoperta da `~/.ollama/models/manifests` (con lettura del blob GGUF per i metadati) e da `GET /api/tags`; registrazione via `ollama create <nome> -f Modelfile`. Parametri GPU opzionali: `num_gpu` (layer su GPU, `-1` = tutti) e `main_gpu`. |
| **llama-cpp-python** (opzionale) | Inferenza diretta sul file GGUF (con fallback a completamento testuale se il modello non ha chat template). Offload GPU automatico (`n_gpu_layers=-1`) se la libreria è compilata con CUDA/ROCm/Metal; configurabile con `LMC_N_GPU_LAYERS`, campo «GPU layers» in Chat o `params.n_gpu_layers`; fallback CPU se il caricamento GPU fallisce. |
| **Locale** | I GGUF in `~/.lmc/exports` sono gestiti da LMC (ispezione, Modelfile, import, eliminazione). Per la chat serve LM Studio/Ollama oppure `llama-cpp-python`. |

### Modelfile Ollama (`lmc/modelfile.py`)

Genera `FROM`, `SYSTEM`, `TEMPLATE` (opzionale), `PARAMETER temperature/top_p/repeat_penalty/num_ctx/num_predict/stop`. Se il GGUF contiene già `tokenizer.chat_template`, Ollama lo usa automaticamente: il template nel Modelfile serve solo per personalizzarlo.

### Variabili d'ambiente

| Variabile | Default | Significato |
|---|---|---|
| `LMC_DATA_DIR` | `~/.lmc` | Cartella dati (exports, datasets, training, uploads, modelfiles, hf) |
| `LMC_HOST` / `LMC_PORT` | `127.0.0.1` / `8765` | Indirizzo e porta del server web |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Endpoint Ollama |
| `LMSTUDIO_HOST` | `http://127.0.0.1:1234` | Endpoint LM Studio |
| `LMSTUDIO_MODELS_DIR` | `~/.lmstudio/models` | Cartella modelli LM Studio |
| `OLLAMA_MODELS_DIR` | `~/.ollama/models` | Cartella modelli Ollama |
| `LMC_MODEL_DIRS` | — | Cartelle aggiuntive da scansionare per `.gguf` (separate da `:`) |
| `LMC_MAX_UPLOAD_MB` | `512` | Dimensione massima upload `.npz` nel builder |
| `LMC_N_GPU_LAYERS` | auto (`-1` con GPU, `0` senza) | Layer di `llama-cpp-python` da offloadare sulla GPU (`-1` = tutti, `0` = CPU) |
| `LMC_ALLOW_MPS` | disattivato | Imposta `1` per usare Apple Silicon MPS nell'addestramento (sperimentale) |
| `HF_TOKEN` | — | Token Hugging Face per repo gated (opzionale) |

---

## Struttura del progetto

```
lmc/
├── run.py                     # avvio rapido dell'interfaccia web
├── pyproject.toml             # pacchetto installabile (comando `lmc`)
├── requirements.txt           # dipendenze complete
├── requirements-dev.txt       # + pytest
├── examples/
│   ├── dataset_istruzioni.jsonl   # 10 conversazioni di esempio (italiano)
│   ├── dataset_cybersecurity.jsonl # 93 conversazioni su cybersecurity, ethical hacking e difesa (italiano)
│   └── corpus_tiny.txt            # corpus di testo per il modello demo
├── lmc/
│   ├── gguf.py                # lettore/scrittore GGUF, quantizzazione F16/Q8_0/Q4_0/BF16
│   ├── hf_convert.py          # convertitore Hugging Face → GGUF (+ SafeTensorsFile, streaming)
│   ├── hf_architectures.py    # specifiche delle architetture transformer (metadati + mappatura tensori)
│   ├── hf_tokenizer.py        # tokenizer HF (BPE, SentencePiece, T5, WordPiece) → metadati GGUF
│   ├── hf_hub.py              # download modelli dall'Hub con controllo spazio
│   ├── training.py            # dataset JSONL, masking, training LoRA e tiny
│   ├── hardware.py            # rilevamento GPU NVIDIA CUDA / AMD ROCm / Apple MPS e scelta device
│   ├── pipeline.py            # job di conversione e GGUF Builder
│   ├── registry.py            # scoperta modelli LM Studio / Ollama / locali + dettagli
│   ├── backends.py            # chat streaming: LM Studio, Ollama, llama-cpp-python
│   ├── modelfile.py           # generazione Modelfile e sidecar di esportazione
│   ├── jobs.py                # job manager in background (log, progresso, cancel)
│   ├── config.py              # percorsi, host, variabili d'ambiente
│   ├── cli.py                 # comandi `python -m lmc`
│   └── web/
│       ├── app.py             # API FastAPI
│       └── static/            # index.html, styles.css, app.js (SPA in italiano)
└── tests/                     # 51 test pytest (GGUF, conversione, architetture, training, GPU/hardware, API, wizard)
```

---

## API REST

Documentazione interattiva (Swagger): `http://127.0.0.1:8765/api/docs`.

| Metodo e percorso | Descrizione |
|---|---|
| `GET /api/config` | Configurazione, versioni dipendenze, capability, spazio disco, stato `hardware` (GPU) |
| `GET /api/hardware?refresh=1` | Rilevamento GPU NVIDIA/AMD (CUDA/ROCm), MPS, driver, offload `llama-cpp-python` e suggerimenti |
| `GET /api/status` | Stato backend (LM Studio, Ollama, llama.cpp) e contatori |
| `GET /api/models?refresh=1` | Elenco modelli (LM Studio, Ollama, locali) |
| `GET /api/model/detail?id=…` | Riepilogo GGUF completo (metadati, tokenizer, tensori) |
| `GET /api/model/hf-source?id=…` | Cerca la cartella Hugging Face sorgente di un export (sidecar `hf_dir`) per continuare l'addestramento |
| `GET /api/model/tensor?id=…&index=…` | Statistiche e primi valori di un tensore dequantizzato |
| `DELETE /api/model?id=…` | Elimina un export LMC (solo cartella exports) |
| `POST /api/chat` | Chat in streaming (NDJSON: `delta`, `reasoning`, `done`, `error`) |
| `POST /api/hf/inspect` | Ispeziona una cartella Hugging Face locale |
| `GET /api/hf/local` | Cartelle HF locali (download LMC e run di addestramento) |
| `POST /api/hf/download` | Avvia un job di download dall'Hub |
| `POST /api/convert` | Avvia un job di conversione HF → GGUF |
| `POST /api/gguf/build` | Crea un GGUF personalizzato (multipart: metadati + `.npz` opzionale) |
| `GET /api/exports` | Elenco export con metadati e Modelfile |
| `POST /api/modelfile` · `/api/modelfile/save` | Anteprima / salvataggio Modelfile |
| `POST /api/actions/lmstudio/import` | Import in LM Studio via `lms` |
| `POST /api/actions/ollama/create` | Salva il Modelfile e lancia `ollama create` |
| `POST /api/backends/lmstudio/start` | Avvia il server LM Studio (`lms server start`) |
| `GET/POST/DELETE /api/datasets…` | Gestione dataset JSONL salvati e validazione |
| `POST /api/train` | Avvia un job di addestramento (LoRA o tiny) |
| `GET /api/jobs` · `GET /api/jobs/{id}` · `POST /api/jobs/{id}/cancel` | Job: elenco, dettaglio con log, annullamento |

Esempio di chiamata chat:

```bash
curl -N -X POST http://127.0.0.1:8765/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"lm-studio:qwen2.5-0.5b-instruct","system":"Rispondi in italiano.",
       "messages":[{"role":"user","content":"Ciao!"}],
       "params":{"temperature":0.7,"max_tokens":256}}'
```

---

## CLI

```bash
python -m lmc serve [--host 127.0.0.1 --port 8765]   # avvia l'interfaccia web
python -m lmc models [--json]                       # elenca i modelli scoperti
python -m lmc inspect modello.gguf [--json] [--tensors N]
python -m lmc convert cartella_hf modello.gguf --quant Q8_0 [--name "Nome"] [--pre-type qwen2]
python -m lmc hardware [--json]                     # GPU NVIDIA/AMD e stato accelerazione CUDA/ROCm/MPS
python -m lmc modelfile modello.gguf [--name nome-ollama] [--system "Sei utile."]
```

---

## Test

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest -q
```

I test (40, circa 10 secondi) usano cartelle temporanee isolate e non toccano LM Studio/Ollama reali: coprono round-trip GGUF e quantizzazioni, errori di formato, conversione HF → GGUF (pesi, tokenizer, sharding, tied/untied), architetture transformer aggiuntive (GPT-2, BLOOM, Phi-3, Gemma, Mixtral, Qwen3-MoE, InternLM2, ...), dataset e masking, job di training tiny/LoRA/annullamento, wizard e tutti gli endpoint API principali.

---

## Limiti e note

- **Architetture di conversione**: sono supportate le famiglie elencate in *Dettagli tecnici* (Llama/Mistral, Qwen2/Qwen3, GPT-2, GPT-J, GPT-NeoX, Falcon, BLOOM, MPT, Phi-2/Phi-3/Phi-4, Gemma 1/2/3, StableLM, OLMo/OLMo2, StarCoder/StarCoder2, Command-R, InternLM2, Baichuan, XVERSE, MiniCPM, Mixtral, Qwen2-MoE, Qwen3-MoE, T5, BERT). Non sono convertibili: modelli multimodali/visione (vengono ignorati i pesi non testuali ove possibile), architetture ibride o non transformer (Mamba, RWKV, Jamba...), MoE con routing complesso non mappato (DeepSeek, GPT-OSS, Phi-MoE...), pesi FP8/int4 o già quantizzati nel checkpoint. LMC segnala le architetture non supportate con un messaggio esplicito; i GGUF di *qualsiasi* architettura restano comunque leggibili e ispezionabili.
- **Quantizzazioni**: LMC genera F32, F16, BF16, Q8_0 e Q4_0. Le K-quant (Q4_K_M, Q5_K_M, Q6_K, IQ…) presenti in modelli già pubblicati vengono lette, mostrate e sommate nelle statistiche, ma non generate; per quelle usa `llama-quantize` di llama.cpp sul GGUF F16 prodotto.
- **Embedding/visione**: i file `mmproj` e i modelli di embedding vengono ignorati o marcati come non chattabili.
- **Download dall'Hub**: richiede connessione e spazio disco; il job verifica lo spazio libero stimato prima di scaricare. I pesi in `pytorch_model.bin` (non safetensors) non sono supportati: risalva il modello con `safe_serialization=True`.
- **LM Studio**: l'import e l'avvio del server richiedono la CLI `lms` (inclusa in LM Studio, di solito `~/.lmstudio/bin/lms`). Senza CLI puoi comunque ispezionare, generare il Modelfile e copiare il GGUF a mano.
- **Ollama**: se la CLI `ollama` non è nel PATH (su macOS si trova in `/Applications/Ollama.app/Contents/Resources/ollama`), LMC salva il Modelfile e mostra il comando da eseguire.
- **Sicurezza**: l'app ascolta su `127.0.0.1` ed è pensata per uso locale; non espone autenticazione. Non usare `--host 0.0.0.0` su reti non fidate.
- **Prestazioni**: l'addestramento LoRA su modelli grandi è limitato dalla RAM/VRAM; su CPU/MPS funzionano bene modelli fino a ~0.5–1.5B con batch piccoli e `max_seq_len` ridotto. Il primo download di un modello HF occupa spazio in `~/.lmc/hf` e nella cache Hugging Face.
- **Modello tiny**: è un modello giocattolo (≈0,9M parametri) che memorizza il dataset di esempio; serve a dimostrare l'intera pipeline, non a rispondere a domande generiche.

---

## Risoluzione dei problemi

- **La chat con LM Studio non parte**: apri LM Studio → Developer → *Start Server* (oppure Dashboard → *Avvia server*). Il primo messaggio può richiedere tempo perché LM Studio carica il modello (JIT). Se hai importato un modello con LMC ma non compare nella chat, premi *Ricarica* in Modelli o riavvia il server.
- **`Failed to load model` in LM Studio**: controlla che il GGUF sia stato generato da LMC o da llama.cpp; i modelli sperimentali del GGUF Builder (senza tokenizer/tensori coerenti) non sono eseguibili in chat.
- **Ollama non trovato**: installa Ollama, avvialo, verifica `ollama --version`; LMC cerca anche il binario dentro `/Applications/Ollama.app`.
- **Errore "Dipendenze mancanti" in Addestra**: `pip install torch transformers peft accelerate tokenizers`.
- **Porta 8765 occupata**: `python run.py --port 8800` oppure `LMC_PORT=8800`.
- **Spazio disco insufficiente**: il download HF e alcuni backend di LM Studio richiedono spazio; il download viene bloccato se la stima supera lo spazio libero.
- **Reset dei dati LMC**: elimina `~/.lmc` (export, dataset, run di addestramento, modelfiles). I modelli LM Studio importati con LMC si trovano in `~/.lmstudio/models/lmc/`.

---

## Licenza

Progetto fornito così com'è per uso personale e didattico. I modelli e i dataset che scarichi o usi restano soggetti alle rispettive licenze.
