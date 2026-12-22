"""Download di modelli Hugging Face (safetensors + tokenizer) tramite huggingface_hub."""
from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

from . import config
from .jobs import JobContext

_ALLOW = [
    "*.json", "*.safetensors", "*.txt", "*.jinja", "*.model",
    "tokenizer*", "chat_template*", "special_tokens_map.json", "vocab*", "merges*",
]
_IGNORE = [
    "*.bin", "*.pth", "*.pt", "*.h5", "*.msgpack", "*.onnx", "*.gguf", "*.tiktoken",
    "original/*", "onnx/*", "flax_model*", "tf_model*", "*.ot", "*.mlmodel", "*.mlpackage",
]


def _slug(repo_id: str) -> str:
    s = repo_id.strip().replace("\\", "/").strip("/")
    s = re.sub(r"[^A-Za-z0-9._-]+", "--", s)
    return s or "modello-hf"


def job_download_hf(ctx: JobContext, req: dict) -> dict:
    """Scarica un modello dal Hugging Face Hub nella cartella HF_DIR."""
    repo_id = str(req.get("repo_id") or "").strip()
    if not repo_id or "/" not in repo_id:
        raise ValueError("Specifica un repo Hugging Face valido, ad esempio 'Qwen/Qwen2.5-0.5B-Instruct'")
    try:
        from huggingface_hub import HfApi, snapshot_download
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"huggingface_hub non installato: pip install huggingface_hub [{e}]")

    config.ensure_dirs()
    target = config.HF_DIR / _slug(repo_id)
    token = str(req.get("token") or os.environ.get("HF_TOKEN") or "").strip() or None
    ctx.set_progress(0.02, "Interrogazione Hugging Face Hub...")
    ctx.log(f"Repo: {repo_id} | destinazione: {target}")

    # stima dimensione e controllo spazio disco
    total_bytes = 0
    try:
        api = HfApi()
        info = api.model_info(repo_id, files_metadata=True, token=token)
        for sib in (info.siblings or []):
            fname = str(getattr(sib, "rfilename", ""))
            size = getattr(sib, "size", None)
            if size is None:
                continue
            if any(Path(fname).match(p) for p in _ALLOW) and not any(Path(fname).match(p) for p in _IGNORE):
                total_bytes += int(size)
        ctx.log(f"Dimensione stimata file necessari: {total_bytes / 1e6:.1f} MB")
    except Exception as e:  # noqa: BLE001
        ctx.log(f"Impossibile stimare la dimensione ({type(e).__name__}: {str(e)[:200]}). Procedo comunque.")

    free = shutil.disk_usage(config.HF_DIR).free
    ctx.log(f"Spazio libero su disco: {free / 1e9:.2f} GB")
    if total_bytes and total_bytes * 1.15 > free:
        raise RuntimeError(
            f"Spazio disco insufficiente: servono ~{total_bytes / 1e9:.2f} GB ma sono liberi {free / 1e9:.2f} GB. "
            "Libera spazio o scegli un modello piu' piccolo."
        )
    ctx.check_cancel()
    ctx.set_progress(0.08, "Download in corso (puo' richiedere alcuni minuti)...")
    t0 = time.time()
    try:
        local = snapshot_download(
            repo_id=repo_id, local_dir=str(target), allow_patterns=_ALLOW,
            ignore_patterns=_IGNORE, token=token,
        )
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Download non riuscito: {type(e).__name__}: {str(e)[:400]}")
    ctx.check_cancel()
    size = sum(p.stat().st_size for p in Path(local).rglob("*") if p.is_file())
    files = sorted(p.name for p in Path(local).iterdir() if p.is_file())
    ctx.log(f"Scaricati {len(files)} file ({size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")
    ctx.set_progress(1.0, "Download completato")
    return {"hf_dir": str(local), "repo_id": repo_id, "size_bytes": size, "files": files}


def list_local_hf_dirs() -> list[dict]:
    """Elenca le cartelle Hugging Face locali utilizzabili (download LMC e run di addestramento)."""
    from .hf_convert import inspect_hf_dir

    found: list[dict] = []
    candidates: list[tuple[Path, str]] = []
    if config.HF_DIR.is_dir():
        for d in sorted(config.HF_DIR.iterdir()):
            if d.is_dir() and (d / "config.json").is_file():
                candidates.append((d, "download"))
    if config.TRAINING_DIR.is_dir():
        for run in sorted(config.TRAINING_DIR.iterdir(), reverse=True):
            hf = run / "hf_model"
            if hf.is_dir() and (hf / "config.json").is_file():
                candidates.append((hf, "training"))
    for d, origin in candidates:
        try:
            info = inspect_hf_dir(d)
            found.append({
                "path": str(d), "name": d.parent.name if origin == "training" else d.name,
                "origin": origin, "valid": info.get("valid", False),
                "supported": info.get("supported", False), "model_type": info.get("model_type"),
                "parameter_label": info.get("parameter_label"), "has_chat_template": info.get("has_chat_template", False),
                "errors": info.get("errors", []),
            })
        except Exception:
            continue
    return found
