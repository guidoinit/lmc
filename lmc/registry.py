"""Registro unificato dei modelli: LM Studio, Ollama e file GGUF locali/esportati."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from . import config
from .gguf import GGUFReader, GGUFError, human_size, parse_size_label

_CACHE_TTL = 2.5
_cache_lock = threading.Lock()
_cache: dict[str, Any] = {"ts": 0.0, "entries": [], "by_id": {}}


# ----------------------------------------------------------------------------
# Info rapide GGUF (in cache per path/mtime/dimensione)
# ----------------------------------------------------------------------------
@lru_cache(maxsize=512)
def _gguf_quick_cached(path: str, mtime_ns: int, size: int) -> dict:
    try:
        with GGUFReader.open(path) as r:
            s = r.quick_info()
        tok = s.get("tokenizer", {})
        tok.pop("chat_template", None)
        tok.pop("tokens_preview", None)
        return {"ok": True, "info": s}
    except Exception as e:  # file corrotto / non GGUF
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def gguf_quick(path: str | os.PathLike) -> dict:
    p = Path(path)
    try:
        st = p.stat()
    except OSError as e:
        return {"ok": False, "error": f"File non accessibile: {e}"}
    return _gguf_quick_cached(str(p), st.st_mtime_ns, st.st_size)


def invalidate_cache() -> None:
    with _cache_lock:
        _cache["ts"] = 0.0


# ----------------------------------------------------------------------------
# Backend: stato server
# ----------------------------------------------------------------------------
def check_http(url: str, timeout: float = 0.8) -> tuple[bool, str | None]:
    try:
        r = httpx.get(url, timeout=timeout)
        return (r.status_code < 500), None
    except Exception as e:
        return False, str(e)


def lmstudio_server_models() -> tuple[bool, list[str]]:
    try:
        r = httpx.get(f"{config.LMSTUDIO_HOST}/v1/models", timeout=1.0)
        if r.status_code == 200:
            data = r.json()
            return True, [str(m.get("id")) for m in data.get("data", [])]
        return True, []
    except Exception:
        return False, []


def _run_lms_json(args: list[str], timeout: float = 30.0) -> Any:
    lms = config.find_lms_cli()
    if not lms:
        return None
    try:
        proc = subprocess.run([lms, *args], capture_output=True, text=True, timeout=timeout)
    except Exception:
        return None
    out = (proc.stdout or "").strip()
    if not out:
        return None
    for opener, closer in (("[", "]"), ("{", "}")):
        i = out.find(opener)
        j = out.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(out[i:j + 1])
            except Exception:
                continue
    return None


# ----------------------------------------------------------------------------
# Entry
# ----------------------------------------------------------------------------
@dataclass
class ModelEntry:
    id: str
    name: str
    source: str                      # "lm-studio" | "ollama" | "locale"
    key: str | None = None           # chiave del backend (modelKey / nome ollama / path)
    api_id: str | None = None        # id usato nelle chiamate API del backend
    path: str | None = None
    available: bool = True
    size_bytes: int = 0
    architecture: str | None = None
    quantization: str | None = None
    params: str | None = None
    parameter_count: int | None = None
    context_length: int | None = None
    has_chat_template: bool | None = None
    chat: bool = True
    embedding: bool = False
    managed: bool = False            # file gestito da LMC (cartella exports)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    display_name: str | None = None

    def to_dict(self) -> dict:
        source_labels = {"lm-studio": "LM Studio", "ollama": "Ollama", "locale": "Locale"}
        d = {
            "id": self.id, "name": self.name, "source": self.source,
            "source_label": source_labels.get(self.source, self.source),
            "key": self.key, "api_id": self.api_id, "path": self.path,
            "available": self.available, "size_bytes": self.size_bytes,
            "size_human": human_size(self.size_bytes) if self.size_bytes else "—",
            "architecture": self.architecture, "quantization": self.quantization,
            "params": self.params, "parameter_count": self.parameter_count,
            "context_length": self.context_length,
            "has_chat_template": self.has_chat_template,
            "chat": self.chat, "embedding": self.embedding, "managed": self.managed,
            "notes": self.notes, "error": self.error, "display_name": self.display_name,
        }
        return d


def _id_for(source: str, key: str) -> str:
    return f"{source}:{key}"


def _apply_gguf_info(entry: ModelEntry) -> None:
    """Arricchisce l'entry con i metadati letti dal GGUF (se il file e' disponibile)."""
    if not entry.path or not Path(entry.path).is_file():
        return
    q = gguf_quick(entry.path)
    if not q.get("ok"):
        entry.error = q.get("error")
        if entry.architecture is None:
            entry.chat = False
        return
    info = q["info"]
    gen = info.get("general", {})
    arch = info.get("architecture", {})
    entry.architecture = entry.architecture or gen.get("architecture") or None
    entry.quantization = gen.get("quantization") or entry.quantization
    entry.parameter_count = gen.get("parameter_count")
    entry.params = entry.params or gen.get("size_label")
    entry.context_length = entry.context_length or (arch.get("context_length") or None)
    entry.has_chat_template = bool(info.get("tokenizer", {}).get("has_chat_template"))
    if gen.get("architecture") == "clip":
        entry.chat = False
        entry.embedding = True
        entry.notes.append("Encoder visione (mmproj/clip), non utilizzabile in chat")
    if not entry.size_bytes:
        entry.size_bytes = info.get("file", {}).get("size_bytes", 0)


# ----------------------------------------------------------------------------
# Scoperta per sorgente
# ----------------------------------------------------------------------------
def _discover_lmstudio() -> list[ModelEntry]:
    entries: list[ModelEntry] = []
    models_dir = config.LMSTUDIO_MODELS_DIR
    data = _run_lms_json(["ls", "--json"])
    if isinstance(data, list):
        for m in data:
            try:
                key = str(m.get("modelKey") or "").strip()
                rel = str(m.get("path") or "")
                if not key:
                    continue
                mtype = str(m.get("type") or "llm").lower()
                full_path = str(models_dir / rel) if rel else None
                entry = ModelEntry(
                    id=_id_for("lm-studio", key),
                    name=key,
                    source="lm-studio",
                    key=key,
                    api_id=str(m.get("indexedModelIdentifier") or key),
                    path=full_path,
                    available=bool(full_path and Path(full_path).is_file()),
                    size_bytes=int(m.get("sizeBytes") or 0),
                    architecture=m.get("architecture"),
                    quantization=(m.get("quantization") or {}).get("name") if isinstance(m.get("quantization"), dict) else None,
                    params=m.get("paramsString"),
                    context_length=m.get("maxContextLength"),
                    chat=(mtype not in ("embedding",)),
                    embedding=(mtype == "embedding"),
                    display_name=m.get("displayName"),
                )
                _apply_gguf_info(entry)
                entries.append(entry)
            except Exception:
                continue
        return entries

    # Fallback: scansione diretta della cartella modelli di LM Studio
    if models_dir.is_dir():
        for p in sorted(models_dir.rglob("*.gguf")):
            if p.name.lower().startswith("mmproj"):
                continue
            rel = p.relative_to(models_dir).as_posix()
            key = p.stem
            entry = ModelEntry(
                id=_id_for("lm-studio", key), name=key, source="lm-studio", key=key,
                api_id=rel, path=str(p), available=True, size_bytes=p.stat().st_size,
            )
            _apply_gguf_info(entry)
            entries.append(entry)
    return entries


def _ollama_blob_path(digest: str) -> Path:
    algo, _, hexpart = digest.partition(":")
    return config.OLLAMA_MODELS_DIR / "blobs" / f"{algo}-{hexpart}"


def _discover_ollama() -> list[ModelEntry]:
    entries: dict[str, ModelEntry] = {}

    # 1) manifest locali
    manifests_dir = config.OLLAMA_MODELS_DIR / "manifests"
    if manifests_dir.is_dir():
        for dirpath, _dirs, files in os.walk(manifests_dir):
            for fname in files:
                mpath = Path(dirpath) / fname
                try:
                    rel = mpath.relative_to(manifests_dir)
                except ValueError:
                    continue
                parts = rel.parts
                if len(parts) < 4:
                    continue
                registry, namespace, model, tag = parts[0], parts[1], parts[2], parts[3]
                if registry == "registry.ollama.ai" and namespace == "library":
                    name = f"{model}:{tag}"
                else:
                    name = f"{registry}/{namespace}/{model}:{tag}"
                try:
                    manifest = json.loads(mpath.read_text(encoding="utf-8"))
                except Exception:
                    continue
                model_layer = None
                for layer in manifest.get("layers", []):
                    if layer.get("mediaType") == "application/vnd.ollama.image.model":
                        model_layer = layer
                        break
                entry = ModelEntry(
                    id=_id_for("ollama", name), name=name, source="ollama", key=name,
                    api_id=name, available=False,
                )
                if model_layer:
                    blob = _ollama_blob_path(str(model_layer.get("digest", "")))
                    entry.size_bytes = int(model_layer.get("size") or 0)
                    if blob.is_file():
                        entry.path = str(blob)
                        entry.available = True
                    else:
                        entry.available = False
                        entry.notes.append("Blob del modello non presente in ~/.ollama/models/blobs")
                        entry.chat = False
                else:
                    entry.notes.append("Manifest senza layer modello")
                    entry.chat = False
                _apply_gguf_info(entry)
                if entry.available and not entry.size_bytes and entry.path:
                    entry.size_bytes = Path(entry.path).stat().st_size
                entries[name] = entry

    # 2) server Ollama (se attivo)
    try:
        r = httpx.get(f"{config.OLLAMA_HOST}/api/tags", timeout=1.0)
        if r.status_code == 200:
            for m in r.json().get("models", []):
                name = str(m.get("name") or m.get("model") or "")
                if not name:
                    continue
                details = m.get("details") or {}
                if name in entries:
                    e = entries[name]
                    e.available = True
                    e.size_bytes = e.size_bytes or int(m.get("size") or 0)
                    if not e.params:
                        e.params = details.get("parameter_size")
                    if not e.quantization:
                        e.quantization = details.get("quantization_level")
                    if not e.architecture:
                        e.architecture = details.get("family")
                    e.chat = True
                    continue
                entry = ModelEntry(
                    id=_id_for("ollama", name), name=name, source="ollama", key=name, api_id=name,
                    available=True, size_bytes=int(m.get("size") or 0),
                    architecture=details.get("family"), quantization=details.get("quantization_level"),
                    params=details.get("parameter_size"), chat=True,
                )
                # prova a risolvere il blob locale per i metadati GGUF
                entries[name] = entry
    except Exception:
        pass
    return list(entries.values())


def _scan_local_dir(root: Path, source: str = "locale") -> list[ModelEntry]:
    out: list[ModelEntry] = []
    if not root.is_dir():
        return out
    exports_real = config.EXPORTS_DIR.resolve()
    for p in sorted(root.rglob("*.gguf")):
        if p.name.lower().startswith("mmproj"):
            continue
        try:
            real = p.resolve()
            managed = exports_real in real.parents or real.parent == exports_real
            rel_key = str(real)
            entry = ModelEntry(
                id=_id_for(source, hashlib.sha1(rel_key.encode()).hexdigest()[:12]),
                name=p.stem, source=source, key=rel_key, path=str(p), available=True,
                size_bytes=p.stat().st_size, managed=managed,
            )
            _apply_gguf_info(entry)
            out.append(entry)
        except OSError:
            continue
    return out


# ----------------------------------------------------------------------------
# API pubblica
# ----------------------------------------------------------------------------
def list_models(force: bool = False) -> list[dict]:
    """Elenca tutti i modelli scoperti (con cache breve)."""
    now = time.time()
    if not force:
        with _cache_lock:
            if now - _cache["ts"] < _CACHE_TTL and _cache["entries"]:
                return _cache["entries"]
    config.ensure_dirs()
    entries: list[ModelEntry] = []
    entries += _discover_lmstudio()
    entries += _discover_ollama()
    entries += _scan_local_dir(config.EXPORTS_DIR)
    for d in config.EXTRA_MODEL_DIRS:
        entries += _scan_local_dir(d)

    # dedup per id
    seen: set[str] = set()
    unique: list[ModelEntry] = []
    for e in entries:
        if e.id in seen:
            continue
        seen.add(e.id)
        unique.append(e)

    order = {"lm-studio": 0, "ollama": 1, "locale": 2}
    unique.sort(key=lambda e: (order.get(e.source, 9), e.name.lower()))
    result = [e.to_dict() for e in unique]
    with _cache_lock:
        _cache["ts"] = time.time()
        _cache["entries"] = result
        _cache["by_id"] = {e["id"]: e for e in result}
    return result


def find_model(model_id: str, force: bool = False) -> dict | None:
    list_models(force=force)
    with _cache_lock:
        entry = _cache["by_id"].get(model_id)
    if entry:
        return entry
    # ricerca per nome/alias
    for e in list_models(force=force):
        if model_id in (e.get("key"), e.get("name"), e.get("api_id")):
            return e
    return None


def model_detail(model_id: str) -> dict:
    """Dettaglio completo: entry + riepilogo GGUF (metadati, tensori, tokenizer)."""
    entry = find_model(model_id, force=True)
    if entry is None:
        raise KeyError(f"Modello non trovato: {model_id}")
    detail: dict[str, Any] = {"model": entry, "gguf": None, "error": None}
    path = entry.get("path")
    if not path or not Path(path).is_file():
        detail["error"] = "File GGUF non disponibile su disco: impossibile leggere i metadati."
        return detail
    try:
        with GGUFReader.open(path) as r:
            detail["gguf"] = r.summary()
    except (GGUFError, Exception) as e:
        detail["error"] = str(e)
    return detail


def delete_export(model_id: str) -> dict:
    """Elimina un GGUF esportato da LMC (solo file dentro la cartella exports)."""
    entry = find_model(model_id, force=True)
    if entry is None:
        raise KeyError("Modello non trovato")
    if not entry.get("managed") or not entry.get("path"):
        raise PermissionError("E' possibile eliminare solo i modelli esportati da LMC")
    p = Path(entry["path"]).resolve()
    exports_real = config.EXPORTS_DIR.resolve()
    if exports_real not in p.parents:
        raise PermissionError("Percorso non consentito")
    removed = []
    for f in (p, p.with_suffix(".Modelfile"), p.with_suffix(p.suffix + ".json")):
        if f.is_file():
            f.unlink()
            removed.append(str(f))
    invalidate_cache()
    return {"removed": removed}
