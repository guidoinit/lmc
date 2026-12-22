"""Pipeline operative: conversione HF -> GGUF come job e creazione GGUF personalizzati."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from . import config, registry
from .gguf import (
    FILE_TYPE_FOR_QUANT,
    WRITABLE_TYPES,
    GGUFReader,
    GGUFWriter,
    human_size,
    parse_size_label,
)
from .hf_convert import convert_hf_to_gguf, inspect_hf_dir
from .jobs import JobCancelled, JobContext
from .modelfile import sanitize_model_name, write_sidecars


def unique_path(directory: Path, stem: str, suffix: str) -> Path:
    """Percorso libero nella cartella: stem.suffix, stem-2.suffix, ..."""
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / f"{stem}{suffix}"
    n = 2
    while p.exists():
        p = directory / f"{stem}-{n}{suffix}"
        n += 1
    return p


def _entry_for_path(path: Path) -> dict | None:
    registry.invalidate_cache()
    target = path.resolve()
    for e in registry.list_models(force=True):
        ep = e.get("path")
        if ep:
            try:
                if Path(ep).resolve() == target:
                    return e
            except OSError:
                continue
    return None


def job_convert(ctx: JobContext, req: dict) -> dict:
    """Job: converte una cartella Hugging Face locale in GGUF dentro EXPORTS_DIR."""
    hf_dir = Path(str(req.get("hf_dir") or "")).expanduser()
    outtype = str(req.get("outtype") or "F16").upper().strip()
    name = str(req.get("name") or "").strip() or hf_dir.name
    pre_type = str(req.get("pre_type") or "").strip() or None
    if outtype not in FILE_TYPE_FOR_QUANT:
        raise ValueError(f"Quantizzazione non supportata: {outtype}. Usa: {', '.join(FILE_TYPE_FOR_QUANT)}")
    if not hf_dir.is_dir():
        raise ValueError(f"Cartella Hugging Face non trovata: {hf_dir}")
    info = inspect_hf_dir(hf_dir)
    if not info.get("valid"):
        raise ValueError("Cartella Hugging Face non valida: " + "; ".join(info.get("errors") or ["config.json o tokenizer mancanti"]))
    if not info.get("supported"):
        raise ValueError("Architettura non supportata dalla conversione: " + "; ".join(info.get("errors") or ["tipo modello sconosciuto"]))
    if not info.get("has_safetensors"):
        raise ValueError("La cartella deve contenere pesi in formato .safetensors")

    config.ensure_dirs()
    slug = sanitize_model_name(name) or "modello"
    out = unique_path(config.EXPORTS_DIR, f"{slug}-{outtype.lower()}", ".gguf")
    ctx.log(f"Sorgente: {hf_dir}")
    ctx.log(f"Destinazione: {out} | quantizzazione: {outtype} | pre-tokenizer: {pre_type or 'automatico'}")

    last_milestone = [-1]

    def progress(done: int, total: int, msg: str) -> None:
        ctx.check_cancel()
        frac = done / max(1, total)
        ctx.set_progress(frac, msg)
        m = int(frac * 10)
        if m != last_milestone[0]:
            last_milestone[0] = m
            if m > 0:
                ctx.log(f"Avanzamento {min(100, m * 10)}% — {msg}")

    try:
        result = convert_hf_to_gguf(
            hf_dir, out, outtype, model_name=name, pre_type=pre_type,
            progress=progress, log=ctx.log,
        )
    except JobCancelled:
        for f in (out, out.with_name(out.name + ".tmp")):
            try:
                f.unlink()
            except OSError:
                pass
        raise
    except Exception:
        try:
            out.with_name(out.name + ".tmp").unlink()
        except OSError:
            pass
        raise

    meta = {
        "source": "conversion", "hf_dir": str(hf_dir), "model_name": name, "outtype": outtype,
        "architecture": result["architecture"], "tensor_count": result["tensor_count"],
        "parameter_count": result["parameter_count"], "parameter_label": result["parameter_label"],
        "has_chat_template": result["has_chat_template"],
    }
    write_sidecars(out, meta)

    ctx.set_progress(0.99, "Registrazione del modello...")
    entry = _entry_for_path(out)
    result.update({
        "model_id": entry["id"] if entry else None,
        "export_path": str(out),
        "human_size": human_size(result["size_bytes"]),
    })
    ctx.log(f"Modello pronto: {out.name} ({human_size(result['size_bytes'])})")
    return result


def build_custom_gguf(
    name: str,
    architecture: str,
    context_length: int,
    quantization: str,
    metadata_json: str | None = None,
    npz_bytes: bytes | None = None,
) -> dict:
    """Crea un file GGUF ex-novo con metadati personalizzati e tensori opzionali da .npz."""
    name = (name or "").strip() or "custom-model"
    arch = re.sub(r"[^a-z0-9_]+", "_", (architecture or "custom").strip().lower()).strip("_") or "custom"
    if not re.match(r"^[a-z][a-z0-9_]{0,40}$", arch):
        raise ValueError("Architettura non valida: usa lettere minuscole, numeri e underscore (es. llama, custom)")
    quant = (quantization or "F16").upper().strip()
    if quant not in WRITABLE_TYPES:
        raise ValueError(f"Quantizzazione non supportata: {quant}. Supportate: {', '.join(WRITABLE_TYPES)}")
    warnings: list[str] = []

    extra: dict[str, Any] = {}
    if metadata_json and metadata_json.strip():
        try:
            parsed = json.loads(metadata_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Metadati JSON non validi: {e.msg} (riga {e.lineno})")
        if not isinstance(parsed, dict):
            raise ValueError("I metadati devono essere un oggetto JSON {chiave: valore}")
        extra = parsed

    tensors: list[tuple[str, np.ndarray, str]] = []
    if npz_bytes:
        try:
            npz = np.load(io.BytesIO(npz_bytes), allow_pickle=False)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"File .npz non valido: {e}")
        for key in npz.files:
            tname = key.strip()
            if not tname:
                warnings.append("Tensore con nome vuoto ignorato")
                continue
            try:
                arr = np.asarray(npz[key])
            except Exception as e:  # noqa: BLE001
                warnings.append(f"Tensore '{tname}' non leggibile ({e}): ignorato")
                continue
            if arr.dtype.kind not in "fiub":
                warnings.append(f"Tensore '{tname}' con dtype {arr.dtype} non supportato: ignorato")
                continue
            if arr.dtype.kind in "iub" or arr.dtype == np.float64:
                arr = arr.astype(np.float32)
            elif arr.dtype == np.float16:
                arr = arr.astype(np.float16)
            else:
                arr = arr.astype(np.float32)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            ttype = quant
            if arr.ndim <= 1 or arr.shape[-1] % 32 != 0:
                ttype = "F32" if arr.ndim <= 1 else "F16"
                if quant in ("Q8_0", "Q4_0"):
                    warnings.append(
                        f"Tensore '{tname}' {list(arr.shape)}: uso {ttype} (per {quant} serve l'ultima dimensione multipla di 32)"
                    )
            tensors.append((tname, arr, ttype))

    n_params = sum(int(arr.size) for _, arr, _ in tensors)
    config.ensure_dirs()
    slug = sanitize_model_name(name) or "custom"
    out = unique_path(config.EXPORTS_DIR, f"{slug}-custom", ".gguf")

    writer = GGUFWriter(out)
    writer.add_kv("general.architecture", arch)
    writer.add_kv("general.name", name)
    try:
        ctx_len = int(context_length or 0)
    except (TypeError, ValueError):
        ctx_len = 0
    if ctx_len > 0:
        writer.add_kv(f"{arch}.context_length", ctx_len, "UINT32")
    writer.add_kv("general.file_type", FILE_TYPE_FOR_QUANT.get(quant if tensors else "F32", 0), "UINT32")
    writer.add_kv("general.quantization_version", 2, "UINT32")
    if tensors:
        writer.add_kv("general.size_label", parse_size_label(n_params))
    for k, v in extra.items():
        if k in ("general.architecture", "general.name"):
            warnings.append(f"Chiave '{k}' ignorata: gestita automaticamente")
            continue
        if not isinstance(k, str) or not k.strip():
            warnings.append("Chiave metadato vuota ignorata")
            continue
        try:
            writer.add_kv(k, v)
        except Exception as e:  # noqa: BLE001
            warnings.append(f"Metadato '{k}' ignorato ({e})")
    for tname, arr, ttype in tensors:
        try:
            writer.add_tensor(tname, arr, ttype)
        except Exception as e:  # noqa: BLE001
            warnings.append(f"Tensore '{tname}' ignorato ({e})")
    writer.write(out)

    meta = {"source": "builder", "model_name": name, "outtype": quant, "architecture": arch,
            "tensor_count": len(tensors), "parameter_count": n_params}
    write_sidecars(out, meta)
    entry = _entry_for_path(out)
    with GGUFReader.open(out) as r:
        summary = r.summary()
    return {
        "model_id": entry["id"] if entry else None, "export_path": str(out), "name": out.name,
        "size_bytes": out.stat().st_size, "human_size": human_size(out.stat().st_size),
        "warnings": warnings, "summary": summary,
    }
