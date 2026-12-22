# LMC — LLM Model Creator: addestra, converti e ispeziona modelli AI in locale

**LMC (LLM Model Creator)** è un'applicazione Python con interfaccia web che permette di addestrare, convertire, leggere e interrogare modelli linguistici in formato **GGUF**, il formato usato da **Ollama**, **LM Studio** e *llama.cpp*. Non è un modello né un semplice client di chat: è un laboratorio locale che accompagna un modello dal dataset fino alla conversazione.

## Dal dataset alla chat, in un'unica pipeline

Il flusso di lavoro è lineare: si parte da un dataset in formato JSONL, si addestra un modello (fine-tuning **LoRA** su un modello Hugging Face oppure un piccolo modello "tiny" da zero, ottimo per fare pratica in pochi secondi su CPU), si ottiene una cartella in formato Hugging Face e la si converte in **GGUF** scegliendo la quantizzazione (F16, F32, BF16, Q8_0 o Q4_0). Da lì il file può essere importato in LM Studio, registrato in Ollama tramite un Modelfile generato automaticamente, oppure interrogato direttamente dalla chat integrata con risposte in streaming.

L'interfaccia, interamente in italiano e realizzata con FastAPI e HTML/CSS/JS senza dipendenze da Node.js, include una **Dashboard** con lo stato dei backend, un **Wizard** guidato passo passo per conversione, addestramento e gestione dei modelli, un **editor di dataset** con analisi e validazione, un **ispettore GGUF** a schede e una **chat** che supporta LM Studio, Ollama e, opzionalmente, `llama-cpp-python`.

## Sotto il cofano

Il cuore del progetto è un'implementazione **in puro Python** del formato GGUF (`lmc/gguf.py`): lettore con `mmap` capace di gestire file enormi senza caricarli in RAM, scrittore con metadati tipizzati e quantizzazione Q8_0/Q4_0 conforme a ggml, più un **GGUF Builder** per creare file personalizzati da array NumPy.

Il convertitore **Hugging Face → GGUF** copre un'ampia gamma di architetture transformer (Llama/Mistral, Qwen2/Qwen3, GPT-2, Falcon, Phi-2/3/4, Gemma 1/2/3, Mixtral, T5, BERT e molte altre), legge i pesi in streaming anche dai checkpoint shardati e ricostruisce i tokenizer BPE, SentencePiece e WordPiece. I file prodotti sono compatibili con il convertitore e il runtime ufficiali di *llama.cpp*.

Oltre all'interfaccia web, LMC offre una **CLI** (`python -m lmc`) e un'**API REST** documentata su `/api/docs`; i job di addestramento, conversione e download girano in background con log, avanzamento e annullamento.

## Come iniziare

```bash
git clone https://github.com/guidoinit/lmc.git
cd lmc
python3 -m pip install -r requirements.txt
python run.py
```

Il browser si apre su `http://127.0.0.1:8765`. Per una prova rapida bastano pochi minuti: carica il dataset di esempio, avvia l'addestramento demo, converti il risultato in GGUF e importalo in LM Studio o Ollama.

## Limiti

LMC è pensato per l'uso locale e non espone autenticazione. Genera quantizzazioni F32/F16/BF16/Q8_0/Q4_0 (le K-quant vengono lette e ispezionate, ma non prodotte) e non converte modelli multimodali, ibridi o già quantizzati. Il modello "tiny" è una demo didattica: per risultati reali conviene partire da un modello Hugging Face pre-addestrato e applicare LoRA.

Per chi vuole sperimentare con i modelli linguistici senza dipendere da servizi cloud, LMC è un modo compatto e trasparente per vedere — e toccare con mano — cosa succede tra un dataset e una risposta generata.

**Repository:** [github.com/guidoinit/lmc](https://github.com/guidoinit/lmc)
