"""Backend di inferenza: Ollama, LM Studio (API OpenAI-compatibile) e llama-cpp-python.

Tutti i backend espongono lo stesso generatore di eventi:
    {"type": "delta", "content": "..."}      testo generato
    {"type": "reasoning", "content": "..."}  ragionamento (se il modello lo espone)
    {"type": "done", "finish_reason": ..., "usage": {...}}
    {"type": "error", "message": "..."}
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any, Iterator

import httpx

from . import config, hardware
from . import registry

_READ_TIMEOUT = httpx.Timeout(connect=5.0, read=600.0, write=30.0, pool=5.0)


# ----------------------------------------------------------------------------
# Stato dei backend
# ----------------------------------------------------------------------------
def llama_cpp_available() -> bool:
    try:
        return importlib.util.find_spec("llama_cpp") is not None
    except Exception:
        return False


def backend_status() -> dict:
    lms_ok, lms_models = registry.lmstudio_server_models()
    ollama_ok = False
    ollama_models: list[str] = []
    ollama_error = None
    try:
        r = httpx.get(f"{config.OLLAMA_HOST}/api/tags", timeout=1.0)
        if r.status_code == 200:
            ollama_ok = True
            ollama_models = [str(m.get("name")) for m in r.json().get("models", [])]
        else:
            ollama_error = f"HTTP {r.status_code}"
    except Exception as e:
        ollama_error = str(e)
    return {
        "ollama": {
            "server": ollama_ok,
            "host": config.OLLAMA_HOST,
            "cli": config.find_ollama_cli(),
            "models": ollama_models,
            "error": None if ollama_ok else ollama_error,
        },
        "lmstudio": {
            "server": lms_ok,
            "host": config.LMSTUDIO_HOST,
            "cli": config.find_lms_cli(),
            "loaded_models": lms_models,
        },
        "llama_cpp": {"available": llama_cpp_available()},
    }


# ----------------------------------------------------------------------------
# Ollama
# ----------------------------------------------------------------------------
def ollama_chat(model: str, messages: list[dict], params: dict) -> Iterator[dict]:
    options: dict[str, Any] = {}
    if params.get("temperature") is not None:
        options["temperature"] = float(params["temperature"])
    if params.get("top_p") is not None:
        options["top_p"] = float(params["top_p"])
    if params.get("max_tokens"):
        options["num_predict"] = int(params["max_tokens"])
    if params.get("num_ctx"):
        options["num_ctx"] = int(params["num_ctx"])
    if params.get("seed") is not None:
        options["seed"] = int(params["seed"])
    # Accelerazione GPU gestita da Ollama: num_gpu = layer da mandare alla GPU
    # (default automatico di Ollama; -1 = tutti), main_gpu = GPU principale.
    if params.get("num_gpu") is not None:
        try:
            options["num_gpu"] = int(params["num_gpu"])
        except (TypeError, ValueError):
            pass
    if params.get("main_gpu") is not None:
        try:
            options["main_gpu"] = int(params["main_gpu"])
        except (TypeError, ValueError):
            pass
    payload = {"model": model, "messages": messages, "stream": True, "options": options}
    try:
        with httpx.stream("POST", f"{config.OLLAMA_HOST}/api/chat", json=payload, timeout=_READ_TIMEOUT) as r:
            if r.status_code != 200:
                body = r.read().decode("utf-8", errors="replace")[:500]
                yield {"type": "error", "message": f"Ollama HTTP {r.status_code}: {body}"}
                return
            usage: dict[str, Any] = {}
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in data:
                    yield {"type": "error", "message": str(data["error"])}
                    return
                msg = data.get("message") or {}
                if msg.get("thinking"):
                    yield {"type": "reasoning", "content": msg["thinking"]}
                if msg.get("content"):
                    yield {"type": "delta", "content": msg["content"]}
                if data.get("done"):
                    if data.get("prompt_eval_count") is not None:
                        usage["prompt_tokens"] = data.get("prompt_eval_count")
                    if data.get("eval_count") is not None:
                        usage["completion_tokens"] = data.get("eval_count")
                    yield {"type": "done", "finish_reason": data.get("done_reason") or "stop", "usage": usage}
                    return
            yield {"type": "done", "finish_reason": "stop", "usage": usage}
    except Exception as e:
        yield {"type": "error", "message": f"Errore di connessione a Ollama ({config.OLLAMA_HOST}): {e}"}


# ----------------------------------------------------------------------------
# LM Studio (API OpenAI-compatibile)
# ----------------------------------------------------------------------------
def lmstudio_chat(model: str, messages: list[dict], params: dict) -> Iterator[dict]:
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True,
                               "stream_options": {"include_usage": True}}
    if params.get("temperature") is not None:
        payload["temperature"] = float(params["temperature"])
    if params.get("top_p") is not None:
        payload["top_p"] = float(params["top_p"])
    if params.get("max_tokens"):
        payload["max_tokens"] = int(params["max_tokens"])
    if params.get("seed") is not None:
        payload["seed"] = int(params["seed"])
    usage: dict[str, Any] = {}
    finish_reason = None
    try:
        with httpx.stream("POST", f"{config.LMSTUDIO_HOST}/v1/chat/completions", json=payload,
                          timeout=_READ_TIMEOUT) as r:
            if r.status_code != 200:
                body = r.read().decode("utf-8", errors="replace")
                try:
                    err = json.loads(body).get("error", {})
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                except Exception:
                    msg = body
                yield {"type": "error", "message": f"LM Studio HTTP {r.status_code}: {msg[:800]}"}
                return
            for line in r.iter_lines():
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if not line or line == "[DONE]":
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict) and data.get("error"):
                    err = data["error"]
                    yield {"type": "error", "message": err.get("message", str(err)) if isinstance(err, dict) else str(err)}
                    return
                if data.get("usage"):
                    u = data["usage"]
                    usage = {
                        "prompt_tokens": u.get("prompt_tokens"),
                        "completion_tokens": u.get("completion_tokens"),
                        "total_tokens": u.get("total_tokens"),
                    }
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content"):
                        yield {"type": "reasoning", "content": delta["reasoning_content"]}
                    if delta.get("content"):
                        yield {"type": "delta", "content": delta["content"]}
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
            yield {"type": "done", "finish_reason": finish_reason or "stop", "usage": usage}
    except Exception as e:
        yield {"type": "error", "message": f"Errore di connessione a LM Studio ({config.LMSTUDIO_HOST}): {e}"}


# ----------------------------------------------------------------------------
# llama-cpp-python (inferenza GGUF diretta, opzionale)
# ----------------------------------------------------------------------------
_llama_cache: dict[str, Any] = {}


def _llama_n_gpu_layers(params: dict | None = None) -> int:
    """Layer da offloadare sulla GPU per llama-cpp-python.

    Ordine di precedenza: parametro della richiesta (n_gpu_layers/num_gpu),
    variabile d'ambiente LMC_N_GPU_LAYERS, default automatico (-1 = tutti i
    layer se la libreria è compilata con supporto GPU, altrimenti 0 = CPU).
    """
    if params:
        for key in ("n_gpu_layers", "num_gpu"):
            raw = params.get(key)
            if raw is not None and str(raw).strip() != "":
                try:
                    return max(-1, int(raw))
                except (TypeError, ValueError):
                    pass
    env_val = hardware.env_n_gpu_layers()
    if env_val is not None:
        return max(-1, env_val)
    info = hardware.llama_cpp_info()
    return max(-1, int(info.get("n_gpu_layers_default") or 0))


def _get_llama(path: str, n_ctx: int, n_gpu_layers: int = 0):
    from llama_cpp import Llama  # import ritardato: dipendenza opzionale

    key = f"{path}|{n_ctx}|{n_gpu_layers}"
    cached = _llama_cache.get(key)
    if cached is not None:
        return cached
    # libera i modelli caricati in precedenza per non saturare RAM/VRAM
    for k in list(_llama_cache.keys()):
        try:
            _llama_cache[k].close()
        except Exception:
            pass
        _llama_cache.pop(k, None)
    try:
        llm = Llama(model_path=path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers,
                    verbose=False, logits_all=False)
    except Exception:
        if n_gpu_layers == 0:
            raise
        # fallback su CPU se il backend GPU non riesce a caricare il modello
        llm = Llama(model_path=path, n_ctx=n_ctx, n_gpu_layers=0, verbose=False, logits_all=False)
    _llama_cache[key] = llm
    return llm


def llama_cpp_chat(path: str, messages: list[dict], params: dict) -> Iterator[dict]:
    if not llama_cpp_available():
        yield {
            "type": "error",
            "message": "Backend llama-cpp-python non installato. Installa con: pip install llama-cpp-python "
                       "oppure importa il modello in LM Studio / Ollama.",
        }
        return
    try:
        n_ctx = int(params.get("num_ctx") or 4096)
        n_gpu_layers = _llama_n_gpu_layers(params)
        llm = _get_llama(path, n_ctx, n_gpu_layers)
        kwargs: dict[str, Any] = {"messages": messages, "stream": True}
        if params.get("temperature") is not None:
            kwargs["temperature"] = float(params["temperature"])
        if params.get("top_p") is not None:
            kwargs["top_p"] = float(params["top_p"])
        if params.get("max_tokens"):
            kwargs["max_tokens"] = int(params["max_tokens"])
        if params.get("seed") is not None:
            kwargs["seed"] = int(params["seed"])
        try:
            stream = llm.create_chat_completion(**kwargs)
        except Exception:
            # il modello non ha un chat template utilizzabile: fallback testuale
            prompt = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) + "\nAssistant:"
            stream = llm.create_completion(prompt=prompt, stream=True, max_tokens=kwargs.get("max_tokens", 512),
                                           temperature=kwargs.get("temperature", 0.7))
            for chunk in stream:
                text = (chunk.get("choices") or [{}])[0].get("text")
                if text:
                    yield {"type": "delta", "content": text}
                fr = (chunk.get("choices") or [{}])[0].get("finish_reason")
                if fr:
                    yield {"type": "done", "finish_reason": fr, "usage": {}}
                    return
            yield {"type": "done", "finish_reason": "stop", "usage": {}}
            return
        last_usage: dict[str, Any] = {}
        finish_reason = None
        for chunk in stream:
            if chunk.get("usage"):
                last_usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    yield {"type": "delta", "content": delta["content"]}
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
        yield {"type": "done", "finish_reason": finish_reason or "stop", "usage": last_usage}
    except Exception as e:
        yield {"type": "error", "message": f"Errore llama-cpp-python: {e}"}


# ----------------------------------------------------------------------------
# Dispatcher
# ----------------------------------------------------------------------------
def resolve_backend(entry: dict | None, backend: str | None) -> str:
    """Sceglie il backend da usare per un modello."""
    if backend and backend != "auto":
        return backend
    if entry:
        src = entry.get("source")
        if src == "lm-studio":
            return "lmstudio"
        if src == "ollama":
            return "ollama"
        if src == "locale":
            return "llama_cpp" if llama_cpp_available() else "none"
    return backend or "lmstudio"


def chat_stream(backend: str, entry: dict, messages: list[dict], params: dict) -> Iterator[dict]:
    """Instrada la richiesta di chat verso il backend scelto."""
    if backend == "ollama":
        target = entry.get("api_id") or entry.get("key") or entry.get("name")
        yield from ollama_chat(str(target), messages, params)
        return
    if backend == "lmstudio":
        target = entry.get("api_id") or entry.get("key") or entry.get("name")
        yield from lmstudio_chat(str(target), messages, params)
        return
    if backend == "llama_cpp":
        path = entry.get("path")
        if not path or not Path(path).is_file():
            yield {"type": "error", "message": "File GGUF non disponibile per l'inferenza diretta"}
            return
        yield from llama_cpp_chat(str(path), messages, params)
        return
    if backend == "none":
        yield {
            "type": "error",
            "message": "Questo modello e' un file GGUF locale non ancora servito da un backend. "
                       "Importalo in LM Studio o registralo in Ollama dalla scheda Modelli (pulsante Ispeziona), "
                       "oppure installa il backend integrato con: pip install llama-cpp-python",
        }
        return
    yield {"type": "error", "message": f"Backend sconosciuto: {backend}"}


# ----------------------------------------------------------------------------
# Azioni sui backend (CLI LM Studio / Ollama)
# ----------------------------------------------------------------------------
def _run(cmd: list[str], timeout: float = 120.0, cwd: str | None = None) -> dict:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        return {"ok": False, "output": f"Timeout dopo {timeout:.0f}s durante: {' '.join(cmd)}"}
    except Exception as e:
        return {"ok": False, "output": f"Errore nell'esecuzione di {' '.join(cmd)}: {e}"}
    output = "\n".join(x for x in ((proc.stdout or "").strip(), (proc.stderr or "").strip()) if x)
    return {"ok": proc.returncode == 0, "output": output[-2000:], "returncode": proc.returncode}


def lmstudio_start_server() -> dict:
    lms = config.find_lms_cli()
    if not lms:
        return {"ok": False, "output": "CLI 'lms' non trovata: avvia il server dalla finestra Developer di LM Studio."}
    res = _run([lms, "server", "start"], timeout=60)
    return res


def lmstudio_import(gguf_path: str, user_repo: str | None = None, move: bool = False) -> dict:
    """Importa un GGUF in LM Studio tramite `lms import`."""
    lms = config.find_lms_cli()
    if not lms:
        return {"ok": False, "output": "CLI 'lms' non trovata: importa manualmente il file dalla scheda Modelli di LM Studio."}
    p = Path(gguf_path)
    if not p.is_file():
        return {"ok": False, "output": f"File non trovato: {p}"}
    slug = "".join(c.lower() if c.isalnum() else "-" for c in p.stem).strip("-") or "model"
    repo = user_repo or f"lmc/{slug}"
    cmd = [lms, "import", "-y", "--user-repo", repo, str(p)]
    if move:
        cmd.append("-L")  # hard-link invece di spostare
    else:
        cmd.append("-c")  # copia
    res = _run(cmd, timeout=180)
    registry.invalidate_cache()
    if res.get("ok"):
        res["output"] = (res.get("output") or "") + f"\nImportato in LM Studio come '{repo}'."
    return res


def ollama_create(name: str, modelfile_path: str, gguf_path: str | None = None) -> dict:
    """Crea un modello Ollama con `ollama create -f Modelfile`."""
    cli = config.find_ollama_cli()
    if not cli:
        return {
            "ok": False,
            "output": "CLI 'ollama' non trovata. Installa Ollama (https://ollama.com/download), avvialo e riprova: "
                      f"in alternativa esegui a mano: ollama create {name} -f {modelfile_path}",
        }
    mf = Path(modelfile_path)
    if not mf.is_file():
        return {"ok": False, "output": f"Modelfile non trovato: {mf}"}
    res = _run([cli, "create", name, "-f", mf.name], timeout=600, cwd=str(mf.parent))
    registry.invalidate_cache()
    return res
