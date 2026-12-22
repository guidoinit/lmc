"""API REST e interfaccia web di LMC (FastAPI)."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import shutil
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import backends, config, hardware, hf_convert, hf_hub, modelfile, pipeline, registry, training
from ..gguf import READABLE_TYPES, GGUFError, GGUFReader, human_size
from ..jobs import JobContext
from ..jobs import jobs as job_manager

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title=config.APP_NAME, version=config.VERSION, docs_url="/api/docs", redoc_url=None)


# ----------------------------------------------------------------------------
# Utility
# ----------------------------------------------------------------------------
def _ver(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except Exception:
        return None


def _require_model(model_id: str) -> dict:
    entry = registry.find_model(model_id, force=True)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Modello non trovato: {model_id}")
    return entry


def _job_dict(job: Any) -> dict:
    return job.to_dict(with_logs=True)


def _clean_stops(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [s.strip() for s in value.splitlines() if s.strip()]
    if isinstance(value, list):
        return [str(s) for s in value if str(s)]
    return []


# ----------------------------------------------------------------------------
# Modelli di richiesta
# ----------------------------------------------------------------------------
class ChatReq(BaseModel):
    model_id: str
    backend: str = "auto"
    messages: list[dict[str, Any]] = Field(default_factory=list)
    system: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


class ImportReq(BaseModel):
    model_id: str
    user_repo: str | None = None


class OllamaCreateReq(BaseModel):
    model_id: str
    name: str
    system_prompt: str = ""
    template: str = ""
    temperature: float = 0.7
    top_p: float = 0.9
    num_ctx: int | None = None
    repeat_penalty: float = 1.1
    stops: Any = None


class ModelfileReq(BaseModel):
    model_id: str
    system_prompt: str = ""
    template: str = ""
    temperature: float = 0.7
    top_p: float = 0.9
    num_ctx: int | None = None
    num_predict: int | None = None
    repeat_penalty: float = 1.1
    stops: Any = None


class PathReq(BaseModel):
    path: str


class HFDownloadReq(BaseModel):
    repo_id: str
    token: str | None = None


class ConvertReq(BaseModel):
    hf_dir: str
    name: str | None = None
    outtype: str = "F16"
    pre_type: str | None = None


class DatasetReq(BaseModel):
    name: str
    text: str


class ValidateReq(BaseModel):
    text: str


class TrainReq(BaseModel):
    mode: str = "lora"
    output_name: str = "modello-lmc"
    dataset_text: str = ""
    dataset_name: str | None = None
    # LoRA
    base_model: str = ""
    device: str = "auto"
    dtype: str = "float32"
    epochs: int = 1
    max_steps: int = 0
    lr: float | None = None
    batch_size: int = 1
    grad_accum: int = 4
    max_seq_len: int = 512
    lora_r: int = 16
    lora_alpha: int | None = None
    lora_dropout: float = 0.05
    mask_prompt: bool = True
    target_modules: str = ""
    seed: int = 42
    # tiny
    corpus: str = ""
    vocab_size: int = 1024
    hidden_size: int = 128
    layers: int = 4
    heads: int = 4
    kv_heads: int = 2


# ----------------------------------------------------------------------------
# Frontend
# ----------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


# ----------------------------------------------------------------------------
# Configurazione e stato
# ----------------------------------------------------------------------------
@app.get("/api/config")
def api_config() -> dict:
    config.ensure_dirs()
    usage = shutil.disk_usage(config.DATA_DIR)
    deps = {
        "torch": _ver("torch"), "transformers": _ver("transformers"), "peft": _ver("peft"),
        "tokenizers": _ver("tokenizers"), "accelerate": _ver("accelerate"),
        "safetensors": _ver("safetensors"), "huggingface_hub": _ver("huggingface_hub"),
        "llama_cpp": _ver("llama-cpp-python"), "numpy": _ver("numpy"),
        "fastapi": _ver("fastapi"), "uvicorn": _ver("uvicorn"),
    }
    return {
        "config": config.config_dict(),
        "deps": deps,
        "hardware": hardware.hardware_summary(),
        "capabilities": {
            "train_lora": bool(deps["torch"] and deps["transformers"] and deps["peft"]),
            "train_tiny": bool(deps["torch"] and deps["transformers"] and deps["tokenizers"]),
            "download_hf": bool(deps["huggingface_hub"]),
            "llama_cpp": bool(deps["llama_cpp"]),
            "convert": True,
            "supported_architectures": hf_convert.supported_summary(),
        },
        "system": {
            "python": platform.python_version(), "platform": platform.platform(),
            "os": f"{platform.system()} {platform.release()}".strip(),
            "machine": platform.machine(),
            "disk_free": usage.free, "disk_total": usage.total,
            "disk_free_human": human_size(usage.free), "disk_total_human": human_size(usage.total),
        },
    }


@app.get("/api/hardware")
def api_hardware(refresh: bool = False) -> dict:
    """Stato dell'accelerazione GPU (NVIDIA CUDA, AMD ROCm/HIP, Apple MPS)."""
    return hardware.hardware_summary(force=refresh)


@app.get("/api/status")
def api_status() -> dict:
    models = registry.list_models()
    by_source = {"lm-studio": 0, "ollama": 0, "locale": 0}
    for m in models:
        by_source[m["source"]] = by_source.get(m["source"], 0) + 1
    all_jobs = job_manager.list()
    return {
        "backends": backends.backend_status(),
        "models": {
            "count": len(models), "by_source": by_source,
            "chat_ready": sum(1 for m in models if m.get("chat")),
        },
        "jobs": {
            "active": sum(1 for j in all_jobs if j["status"] in ("queued", "running")),
            "total": len(all_jobs),
        },
        "exports_count": sum(1 for m in models if m.get("managed")),
    }


# ----------------------------------------------------------------------------
# Modelli (lettura / ispezione / eliminazione)
# ----------------------------------------------------------------------------
@app.get("/api/models")
def api_models(refresh: bool = False) -> dict:
    models = registry.list_models(force=refresh)
    return {"models": models, "count": len(models)}


@app.get("/api/model/detail")
def api_model_detail(id: str = Query(...)) -> dict:
    try:
        return registry.model_detail(id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/model/tensor")
def api_model_tensor(id: str = Query(...), index: int = Query(...)) -> dict:
    entry = _require_model(id)
    path = entry.get("path")
    if not path or not Path(path).is_file():
        raise HTTPException(status_code=400, detail="File GGUF non disponibile su disco")
    try:
        with GGUFReader.open(path) as r:
            t = r.tensor(index)
            info = {"index": index, "name": t.name, "dims": list(t.dims), "shape": list(t.shape),
                    "type": t.type_name, "n_elements": t.n_elements, "n_bytes": t.n_bytes}
            if t.type_name not in READABLE_TYPES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Anteprima non disponibile per il tipo {t.type_name}: LMC dequantizza F32/F16/BF16/Q8_0/Q4_0.",
                )
            if t.n_elements > 4_000_000:
                raise HTTPException(status_code=400, detail="Tensore troppo grande per l'anteprima (max 4M elementi)")
            arr = r.read_tensor(t).astype(np.float64)
            flat = arr.reshape(-1)
            sample = [round(float(v), 5) for v in flat[:16]]
            info["stats"] = {
                "mean": round(float(flat.mean()), 6), "std": round(float(flat.std()), 6),
                "min": round(float(flat.min()), 6), "max": round(float(flat.max()), 6),
                "abs_mean": round(float(np.abs(flat).mean()), 6),
                "zeros_pct": round(float((flat == 0).mean() * 100), 2),
            }
            info["sample"] = sample
            if arr.ndim >= 2:
                rows, cols = arr.reshape(-1, arr.shape[-1]).shape
                info["matrix_preview"] = {
                    "rows": rows, "cols": cols,
                    "first_row": [round(float(v), 5) for v in arr.reshape(-1, arr.shape[-1])[0][:16]],
                }
            return info
    except HTTPException:
        raise
    except KeyError:
        raise HTTPException(status_code=404, detail="Tensore non trovato")
    except GGUFError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.get("/api/model/hf-source")
def api_model_hf_source(id: str = Query(...)) -> dict:
    """Cerca la cartella Hugging Face sorgente di un modello (per continuare l'addestramento)."""
    entry = _require_model(id)
    path = entry.get("path")
    out: dict[str, Any] = {
        "model_id": id, "name": entry.get("display_name") or entry.get("name"),
        "path": path, "hf_dir": None, "exists": False, "reason": None,
    }
    if not path:
        out["reason"] = "il modello non ha un file GGUF locale (es. modello Ollama senza percorso)"
        return out
    try:
        info = modelfile.read_export_info(Path(path))
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"impossibile leggere i metadati dell'export: {e}"
        return out
    meta = info.get("meta") or {}
    cand = meta.get("hf_dir") or meta.get("hf_model_dir") or meta.get("source_hf_dir")
    if isinstance(cand, str) and cand.strip():
        hf = Path(cand).expanduser()
        out["checked"] = str(hf)
        if hf.is_dir() and (hf / "config.json").is_file():
            out["hf_dir"] = str(hf)
            out["exists"] = True
            return out
        out["reason"] = f"la cartella Hugging Face di origine non esiste più: {hf}"
        return out
    out["reason"] = "nessuna cartella Hugging Face sorgente registrata nei metadati dell'export"
    return out


@app.delete("/api/model")
def api_model_delete(id: str = Query(...)) -> dict:
    try:
        return registry.delete_export(id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))


# ----------------------------------------------------------------------------
# Chat (streaming NDJSON)
# ----------------------------------------------------------------------------
@app.post("/api/chat")
def api_chat(req: ChatReq) -> StreamingResponse:
    entry = _require_model(req.model_id)
    messages: list[dict] = []
    if req.system.strip():
        messages.append({"role": "system", "content": req.system.strip()})
    for m in req.messages:
        role = str(m.get("role") or "user")
        if role not in ("system", "user", "assistant"):
            role = "user"
        content = m.get("content")
        if content is None:
            continue
        messages.append({"role": role, "content": str(content)})
    if not messages:
        raise HTTPException(status_code=400, detail="Nessun messaggio da inviare")
    backend = backends.resolve_backend(entry, req.backend)

    def gen() -> Iterator[str]:
        try:
            for event in backends.chat_stream(backend, entry, messages, req.params or {}):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as e:  # noqa: BLE001
            yield json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------------------
# Backend e azioni di esportazione
# ----------------------------------------------------------------------------
@app.get("/api/backends/status")
def api_backends_status() -> dict:
    return backends.backend_status()


@app.post("/api/backends/lmstudio/start")
def api_lmstudio_start() -> dict:
    res = backends.lmstudio_start_server()
    res["backends"] = backends.backend_status()
    return res


@app.post("/api/actions/lmstudio/import")
def api_lmstudio_import(req: ImportReq) -> dict:
    entry = _require_model(req.model_id)
    path = entry.get("path")
    if not path or not Path(path).is_file():
        raise HTTPException(status_code=400, detail="File GGUF non disponibile su disco")
    res = backends.lmstudio_import(path, req.user_repo)
    registry.invalidate_cache()
    return res


@app.post("/api/actions/ollama/create")
def api_ollama_create(req: OllamaCreateReq) -> dict:
    entry = _require_model(req.model_id)
    path = entry.get("path")
    if not path or not Path(path).is_file():
        raise HTTPException(status_code=400, detail="File GGUF non disponibile su disco")
    name = modelfile.sanitize_model_name(req.name)
    if not name:
        raise HTTPException(status_code=400, detail="Nome modello non valido")
    mf_dir = config.DATA_DIR / "modelfiles"
    mf_dir.mkdir(parents=True, exist_ok=True)
    mf_path = mf_dir / f"{name.replace('/', '_').replace(':', '_')}.Modelfile"
    stops = _clean_stops(req.stops)
    text = modelfile.build_modelfile(
        Path(path).name, system_prompt=req.system_prompt, template=req.template,
        temperature=req.temperature, top_p=req.top_p, num_ctx=req.num_ctx,
        repeat_penalty=req.repeat_penalty, stops=stops, from_abs=str(Path(path).resolve()),
    )
    mf_path.write_text(text, encoding="utf-8")
    res = backends.ollama_create(name, str(mf_path))
    res.update({"modelfile": text, "modelfile_path": str(mf_path), "ollama_name": name})
    return res


@app.post("/api/modelfile")
def api_modelfile(req: ModelfileReq) -> dict:
    entry = _require_model(req.model_id)
    path = Path(entry["path"]) if entry.get("path") else Path(entry["name"] + ".gguf")
    stops = _clean_stops(req.stops)
    text = modelfile.build_modelfile(
        path.name, system_prompt=req.system_prompt, template=req.template,
        temperature=req.temperature, top_p=req.top_p, num_ctx=req.num_ctx,
        num_predict=req.num_predict, repeat_penalty=req.repeat_penalty, stops=stops,
    )
    return {"modelfile": text, "suggested_name": modelfile.sanitize_model_name(entry["name"]), "gguf_name": path.name}


@app.post("/api/modelfile/save")
def api_modelfile_save(req: ModelfileReq) -> dict:
    entry = _require_model(req.model_id)
    if not entry.get("managed") or not entry.get("path"):
        raise HTTPException(status_code=403, detail="Il Modelfile puo' essere salvato solo per i GGUF esportati da LMC")
    path = Path(entry["path"])
    mf = modelfile.build_modelfile(
        path.name, system_prompt=req.system_prompt, template=req.template,
        temperature=req.temperature, top_p=req.top_p, num_ctx=req.num_ctx,
        num_predict=req.num_predict, repeat_penalty=req.repeat_penalty, stops=_clean_stops(req.stops),
    )
    meta = {
        "system_prompt": req.system_prompt, "template": req.template, "temperature": req.temperature,
        "top_p": req.top_p, "num_ctx": req.num_ctx, "num_predict": req.num_predict,
        "repeat_penalty": req.repeat_penalty, "stops": _clean_stops(req.stops),
    }
    written = modelfile.write_sidecars(path, meta, modelfile=mf)
    return {"modelfile": mf, "paths": written}


@app.get("/api/exports")
def api_exports() -> dict:
    models = registry.list_models(force=True)
    exports = []
    for m in models:
        if not m.get("managed") or not m.get("path"):
            continue
        info = modelfile.read_export_info(m["path"])
        exports.append({**m, "meta": info.get("meta") or {}, "modelfile": info.get("modelfile")})
    exports.sort(key=lambda e: Path(e["path"]).stat().st_mtime, reverse=True)
    return {"exports": exports, "count": len(exports)}


# ----------------------------------------------------------------------------
# Hugging Face: ispezione, download, conversione
# ----------------------------------------------------------------------------
@app.post("/api/hf/inspect")
def api_hf_inspect(req: PathReq) -> dict:
    return hf_convert.inspect_hf_dir(Path(req.path).expanduser())


@app.get("/api/hf/local")
def api_hf_local() -> dict:
    dirs = hf_hub.list_local_hf_dirs()
    return {"dirs": dirs, "count": len(dirs)}


@app.post("/api/hf/download")
def api_hf_download(req: HFDownloadReq) -> dict:
    if not req.repo_id.strip():
        raise HTTPException(status_code=400, detail="Specifica un repo Hugging Face")
    job = job_manager.create_job(
        "download", f"Download HF: {req.repo_id.strip()}",
        lambda ctx: hf_hub.job_download_hf(ctx, {"repo_id": req.repo_id, "token": req.token}),
        meta={"repo_id": req.repo_id},
    )
    return _job_dict(job)


def _run_convert_job(ctx: JobContext, req: dict) -> dict:
    return pipeline.job_convert(ctx, req)


@app.post("/api/convert")
def api_convert(req: ConvertReq) -> dict:
    hf_dir = Path(req.hf_dir).expanduser()
    if not hf_dir.is_dir():
        raise HTTPException(status_code=400, detail=f"Cartella Hugging Face non trovata: {hf_dir}")
    info = hf_convert.inspect_hf_dir(hf_dir)
    if not info.get("supported"):
        raise HTTPException(status_code=400, detail="Modello non convertibile: " + "; ".join(info.get("errors") or ["architettura non supportata"]))
    if not info.get("has_tokenizer") or not info.get("has_safetensors"):
        raise HTTPException(status_code=400, detail="La cartella deve contenere tokenizer.json e pesi .safetensors")
    if req.outtype.upper() not in ("F16", "F32", "BF16", "Q8_0", "Q4_0"):
        raise HTTPException(status_code=400, detail=f"Quantizzazione non supportata: {req.outtype}")
    name = (req.name or "").strip() or hf_dir.name
    payload = {"hf_dir": str(hf_dir), "name": name, "outtype": req.outtype.upper(), "pre_type": req.pre_type}
    job = job_manager.create_job("convert", f"Conversione GGUF: {name}", lambda ctx: _run_convert_job(ctx, payload),
                                 meta={"hf_dir": str(hf_dir), "outtype": payload["outtype"], "name": name})
    return _job_dict(job)


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
_DATASET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,60}$")


def _dataset_path(name: str) -> Path:
    if not _DATASET_NAME_RE.match(name or ""):
        raise HTTPException(status_code=400, detail="Nome dataset non valido (lettere, numeri, - e _)")
    return config.DATASETS_DIR / f"{name}.jsonl"


@app.get("/api/datasets")
def api_datasets() -> dict:
    config.ensure_dirs()
    out = []
    for f in sorted(config.DATASETS_DIR.glob("*.jsonl")):
        st = f.stat()
        out.append({
            "name": f.stem, "file": str(f), "size_bytes": st.st_size,
            "size_human": human_size(st.st_size), "modified": st.st_mtime,
        })
    return {"datasets": out, "count": len(out)}


@app.post("/api/datasets/validate")
def api_datasets_validate(req: ValidateReq) -> dict:
    return training.validate_dataset(req.text)


@app.post("/api/datasets")
def api_datasets_save(req: DatasetReq) -> dict:
    path = _dataset_path(req.name)
    stats = training.validate_dataset(req.text)
    if stats["examples"] == 0 or stats["errors"] > 0:
        raise HTTPException(status_code=400, detail=f"Dataset non valido: {stats['errors']} errori, {stats['examples']} esempi validi")
    config.ensure_dirs()
    path.write_text(req.text, encoding="utf-8")
    return {"saved": True, "name": req.name, "file": str(path), "stats": stats}


@app.get("/api/datasets/{name}")
def api_datasets_get(name: str) -> dict:
    path = _dataset_path(name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Dataset non trovato")
    text = path.read_text(encoding="utf-8")
    return {"name": name, "text": text, "stats": training.validate_dataset(text)}


@app.delete("/api/datasets/{name}")
def api_datasets_delete(name: str) -> dict:
    path = _dataset_path(name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Dataset non trovato")
    path.unlink()
    return {"deleted": True, "name": name}


# ----------------------------------------------------------------------------
# Addestramento
# ----------------------------------------------------------------------------
@app.post("/api/train")
def api_train(req: TrainReq) -> dict:
    data = req.model_dump()
    mode = (data.get("mode") or "lora").lower()
    if mode not in ("lora", "tiny"):
        raise HTTPException(status_code=400, detail="Modalita' non valida: usa 'lora' o 'tiny'")
    if not data.get("dataset_text", "").strip() and data.get("dataset_name"):
        path = _dataset_path(str(data["dataset_name"]))
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Dataset salvato non trovato")
        data["dataset_text"] = path.read_text(encoding="utf-8")
    caps = {
        "lora": bool(_ver("torch") and _ver("transformers") and _ver("peft")),
        "tiny": bool(_ver("torch") and _ver("transformers") and _ver("tokenizers")),
    }
    if not caps[mode]:
        need = "torch, transformers, peft, accelerate" if mode == "lora" else "torch, transformers, tokenizers"
        raise HTTPException(status_code=400, detail=f"Dipendenze mancanti per l'addestramento ({need}). Installa con: pip install {need}")
    if not str(data.get("dataset_text") or "").strip() and not (mode == "tiny" and str(data.get("corpus") or "").strip()):
        raise HTTPException(status_code=400, detail="Fornisci un dataset JSONL (oppure, in modalita' tiny, un corpus di testo)")
    if str(data.get("dataset_text") or "").strip():
        try:
            training.parse_dataset_strict(str(data["dataset_text"]))
        except training.DatasetError as e:
            raise HTTPException(status_code=400, detail=f"Dataset non valido: {e}")
    if mode == "lora" and not str(data.get("base_model") or "").strip():
        raise HTTPException(status_code=400, detail="Specifica il modello base per il fine-tuning LoRA")
    name = (str(data.get("output_name") or "").strip() or ("modello-lora" if mode == "lora" else "tiny-llama"))
    data["output_name"] = name
    data["lr"] = (float(req.lr) if req.lr else (2e-4 if mode == "lora" else 3e-3))
    data["lora_alpha"] = int(req.lora_alpha) if req.lora_alpha else int(data.get("lora_r", 16)) * 2
    payload = {k: v for k, v in data.items() if k != "dataset_name"}
    title = f"{'LoRA' if mode == 'lora' else 'Da zero'}: {name}"
    job = job_manager.create_job("train", title, lambda ctx: training.job_train(ctx, payload),
                                 meta={"mode": mode, "output_name": name, "base_model": data.get("base_model") or None})
    return _job_dict(job)


# ----------------------------------------------------------------------------
# Job
# ----------------------------------------------------------------------------
@app.get("/api/jobs")
def api_jobs() -> dict:
    return {"jobs": job_manager.list(with_logs=False), "count": len(job_manager.list())}


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str) -> dict:
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job non trovato")
    return _job_dict(job)


@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str) -> dict:
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job non trovato")
    ok = job_manager.cancel(job_id)
    return {"cancelled": ok, "job": _job_dict(job)}


# ----------------------------------------------------------------------------
# GGUF Builder (creazione formato personalizzato)
# ----------------------------------------------------------------------------
@app.post("/api/gguf/build")
async def api_gguf_build(
    name: str = Form("custom-model"),
    architecture: str = Form("custom"),
    context_length: int = Form(0),
    quantization: str = Form("F16"),
    metadata: str = Form(""),
    file: UploadFile | None = File(None),
) -> dict:
    npz_bytes: bytes | None = None
    if file is not None and file.filename:
        max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
        npz_bytes = await file.read(max_bytes + 1)
        if len(npz_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail=f"File troppo grande (max {config.MAX_UPLOAD_MB} MB)")
        if not file.filename.lower().endswith(".npz"):
            raise HTTPException(status_code=400, detail="Carica un archivio .npz (NumPy) con i tensori")
    try:
        return pipeline.build_custom_gguf(
            name=name, architecture=architecture, context_length=context_length,
            quantization=quantization, metadata_json=metadata, npz_bytes=npz_bytes,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


# ----------------------------------------------------------------------------
# File statici (montati per ultimi)
# ----------------------------------------------------------------------------
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.exception_handler(404)
async def not_found_handler(request: Any, exc: Any) -> JSONResponse:  # pragma: no cover
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": getattr(exc, "detail", "Non trovato")}, status_code=404)
    # per il frontend (hash routing) qualsiasi percorso sconosciuto mostra index.html
    return FileResponse(STATIC_DIR / "index.html")
