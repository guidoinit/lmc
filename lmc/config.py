"""Configurazione centrale di LMC (percorsi, host dei backend, costanti)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

APP_NAME = "LMC — LLM Model Creator"
VERSION = "1.0.0"

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _p(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser()


# ----------------------------------------------------------------------------
# Cartelle dati dell'applicazione
# ----------------------------------------------------------------------------
DATA_DIR = _p(os.environ.get("LMC_DATA_DIR", Path.home() / ".lmc"))
EXPORTS_DIR = DATA_DIR / "exports"       # GGUF creati/esportati da LMC
DATASETS_DIR = DATA_DIR / "datasets"     # dataset di istruzione (JSONL)
TRAINING_DIR = DATA_DIR / "training"     # run di addestramento (checkpoint HF, adapter LoRA)
UPLOADS_DIR = DATA_DIR / "uploads"       # file caricati temporaneamente
HF_DIR = DATA_DIR / "hf"                 # modelli Hugging Face locali (opzionale)


def ensure_dirs() -> None:
    for d in (DATA_DIR, EXPORTS_DIR, DATASETS_DIR, TRAINING_DIR, UPLOADS_DIR, HF_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Backend di inferenza
# ----------------------------------------------------------------------------
def _normalize_host(value: str) -> str:
    value = value.strip().rstrip("/")
    if not value.startswith(("http://", "https://")):
        value = "http://" + value
    return value


OLLAMA_HOST = _normalize_host(os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
LMSTUDIO_HOST = _normalize_host(os.environ.get("LMSTUDIO_HOST", "http://127.0.0.1:1234"))

LMSTUDIO_MODELS_DIR = _p(os.environ.get("LMSTUDIO_MODELS_DIR", Path.home() / ".lmstudio" / "models"))
OLLAMA_MODELS_DIR = _p(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models"))

EXTRA_MODEL_DIRS = [
    _p(p) for p in os.environ.get("LMC_MODEL_DIRS", "").split(os.pathsep) if p.strip()
]

# Limiti
MAX_UPLOAD_MB = int(os.environ.get("LMC_MAX_UPLOAD_MB", "512"))
WEB_HOST = os.environ.get("LMC_HOST", "127.0.0.1")
WEB_PORT = int(os.environ.get("LMC_PORT", "8765"))


def find_lms_cli() -> str | None:
    """Percorso dell'eseguibile `lms` di LM Studio, se presente."""
    candidates = [
        shutil.which("lms"),
        str(Path.home() / ".lmstudio" / "bin" / "lms"),
        str(Path.home() / ".cache" / "lm-studio" / "bin" / "lms"),
        "/usr/local/bin/lms",
        "/opt/homebrew/bin/lms",
    ]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return None


def find_ollama_cli() -> str | None:
    """Percorso dell'eseguibile `ollama`, se presente."""
    candidates = [
        shutil.which("ollama"),
        "/Applications/Ollama.app/Contents/Resources/ollama",
        "/usr/local/bin/ollama",
        "/opt/homebrew/bin/ollama",
        str(Path.home() / ".local" / "bin" / "ollama"),
    ]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return None


def config_dict() -> dict:
    lms = find_lms_cli()
    ollama = find_ollama_cli()
    return {
        "app": APP_NAME,
        "version": VERSION,
        "data_dir": str(DATA_DIR),
        "exports_dir": str(EXPORTS_DIR),
        "datasets_dir": str(DATASETS_DIR),
        "training_dir": str(TRAINING_DIR),
        "hf_dir": str(HF_DIR),
        "ollama_host": OLLAMA_HOST,
        "lmstudio_host": LMSTUDIO_HOST,
        "lmstudio_models_dir": str(LMSTUDIO_MODELS_DIR),
        "ollama_models_dir": str(OLLAMA_MODELS_DIR),
        "extra_model_dirs": [str(p) for p in EXTRA_MODEL_DIRS],
        "lms_cli": lms,
        "ollama_cli": ollama,
        "max_upload_mb": MAX_UPLOAD_MB,
    }
