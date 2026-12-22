"""Rilevamento hardware e scelta dell'accelerazione GPU (NVIDIA CUDA, AMD ROCm/HIP, Apple MPS).

LMC addestra con PyTorch: le build CUDA (NVIDIA) e ROCm/HIP (AMD) espongono
entrambe i dispositivi tramite l'API ``torch.cuda`` (con ``torch.version.hip``
valorizzato nelle build ROCm). Qui normalizziamo queste informazioni in una
descrizione unica usata da training, backend di inferenza, API e interfaccia.

L'inferenza diretta GGUF (llama-cpp-python) usa ``n_gpu_layers``: se la libreria
è compilata con supporto GPU (CUDA/ROCm/Metal) il default è -1 (tutti i layer).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

_CACHE: dict[str, Any] = {}


# ----------------------------------------------------------------------------
# Utility
# ----------------------------------------------------------------------------
def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def mps_allowed() -> bool:
    """MPS è disattivato di default (in alcuni ambienti Metal fa chiudere il processo)."""
    return _env_flag("LMC_ALLOW_MPS")


def env_n_gpu_layers() -> int | None:
    """Valore di LMC_N_GPU_LAYERS se impostato e valido, altrimenti None."""
    raw = os.environ.get("LMC_N_GPU_LAYERS")
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def vendor_from_name(name: str | None) -> str:
    n = (name or "").lower()
    if any(k in n for k in ("nvidia", "geforce", "quadro", "tesla", "rtx", "gtx")):
        return "nvidia"
    if any(k in n for k in ("amd", "radeon", "instinct", "firepro")):
        return "amd"
    if any(k in n for k in ("apple", "metal")):
        return "apple"
    return "other"


def clear_cache() -> None:
    _CACHE.clear()


# ----------------------------------------------------------------------------
# PyTorch e dispositivi CUDA / ROCm / MPS
# ----------------------------------------------------------------------------
def torch_info(force: bool = False) -> dict[str, Any]:
    """Informazioni su PyTorch e sulle GPU visibili (CUDA NVIDIA o ROCm AMD)."""
    if not force and isinstance(_CACHE.get("torch"), dict):
        return _CACHE["torch"]
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda": None,
        "hip": None,
        "gpu_backend": None,   # "cuda" (NVIDIA) | "rocm" (AMD) | None
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "mps_built": False,
        "mps_available": False,
    }
    try:
        import torch
    except Exception:
        _CACHE["torch"] = info
        return info
    info["installed"] = True
    info["version"] = getattr(torch, "__version__", None)
    ver = getattr(torch, "version", None)
    cuda_ver = getattr(ver, "cuda", None)
    hip_ver = getattr(ver, "hip", None)
    info["cuda"] = cuda_ver
    info["hip"] = hip_ver
    if hip_ver:
        info["gpu_backend"] = "rocm"
    elif cuda_ver:
        info["gpu_backend"] = "cuda"

    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None:
        try:
            info["mps_built"] = bool(mps.is_built())
        except Exception:
            pass
        try:
            info["mps_available"] = bool(mps.is_available())
        except Exception:
            pass

    try:
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    info["cuda_available"] = cuda_ok
    if cuda_ok:
        try:
            count = int(torch.cuda.device_count())
        except Exception:
            count = 0
        info["device_count"] = count
        for i in range(count):
            dev: dict[str, Any] = {
                "index": i,
                "name": f"GPU {i}",
                "vendor": "amd" if info["gpu_backend"] == "rocm" else "nvidia",
                "backend": info["gpu_backend"] or "cuda",
                "memory_total": None,
            }
            try:
                name = str(torch.cuda.get_device_name(i))
                dev["name"] = name
                if info["gpu_backend"] != "rocm":
                    dev["vendor"] = vendor_from_name(name)
            except Exception:
                pass
            try:
                props = torch.cuda.get_device_properties(i)
                total = getattr(props, "total_memory", None)
                if total is not None:
                    dev["memory_total"] = int(total)
            except Exception:
                pass
            info["devices"].append(dev)
    _CACHE["torch"] = info
    return info


def resolve_device(pref: str | None = "auto", *, info: dict | None = None,
                   allow_mps: bool | None = None) -> dict[str, Any]:
    """Traduce la preferenza utente nel device PyTorch effettivo.

    Preferenze accettate: ``auto``, ``cpu``, ``cuda``, ``cuda:N``, ``rocm``
    (alias ``hip``/``amd``), ``mps``, ``gpu``. Restituisce un dizionario con
    ``device`` (stringa per PyTorch), ``label`` leggibile, ``backend``,
    ``vendor``, ``name``, ``requested`` e ``note`` (eventuale fallback).
    """
    tinfo = info if info is not None else torch_info()
    if allow_mps is None:
        allow_mps = mps_allowed()
    want = (pref or "auto").strip().lower() or "auto"

    cuda_ok = bool(tinfo.get("cuda_available")) and int(tinfo.get("device_count") or 0) > 0
    backend_build = tinfo.get("gpu_backend")  # "cuda" | "rocm" | None
    devices = tinfo.get("devices") or []
    mps_ok = bool(tinfo.get("mps_available"))

    def make(device: str, note: str | None = None) -> dict[str, Any]:
        idx: int | None = None
        if device == "cuda":
            idx = 0
        elif device.startswith("cuda:"):
            try:
                idx = int(device.split(":", 1)[1])
            except ValueError:
                idx = -1
        name = None
        vendor = None
        backend = "cpu"
        if idx is not None and cuda_ok and idx >= 0:
            dev = next((d for d in devices if int(d.get("index", -1)) == idx), None)
            if dev:
                name = dev.get("name")
                vendor = dev.get("vendor")
            backend = backend_build or "cuda"
        elif device == "mps":
            name = "Apple Silicon (MPS)"
            vendor = "apple"
            backend = "mps"
        label = device
        if name:
            label = f"{device} · {name}"
            if backend == "rocm":
                label += " (ROCm/HIP)"
        return {
            "device": device,
            "label": label,
            "backend": backend,
            "vendor": vendor,
            "name": name,
            "requested": want,
            "note": note,
        }

    def cpu(note: str | None = None) -> dict[str, Any]:
        return make("cpu", note)

    if want == "cpu":
        return make("cpu")

    if want in ("auto", "gpu"):
        if cuda_ok:
            return make("cuda")
        if want == "gpu" and mps_ok and allow_mps:
            return make("mps")
        if want == "gpu":
            return cpu("Nessuna GPU utilizzabile da PyTorch (CUDA/ROCm/MPS): uso CPU.")
        return cpu()

    if want in ("rocm", "hip", "amd"):
        if cuda_ok and backend_build == "rocm":
            return make("cuda")
        if cuda_ok and backend_build == "cuda":
            return cpu("Selezionato ROCm/AMD ma PyTorch usa CUDA (NVIDIA): uso CPU. "
                       "Per una GPU AMD serve una build di PyTorch ROCm.")
        if backend_build == "rocm":
            return cpu("PyTorch ROCm installato ma nessuna GPU AMD visibile: uso CPU.")
        return cpu("ROCm non disponibile in questa build di PyTorch: per una GPU AMD "
                   "installa PyTorch ROCm (Linux, driver ROCm) e riprova. Uso CPU.")

    if want == "cuda" or want.startswith("cuda:"):
        if not cuda_ok:
            if backend_build == "rocm":
                return cpu("Nessuna GPU AMD visibile a PyTorch ROCm: uso CPU.")
            if backend_build == "cuda":
                return cpu("PyTorch CUDA non vede GPU NVIDIA disponibili: uso CPU.")
            return cpu("CUDA non disponibile (PyTorch senza CUDA o driver NVIDIA assente): uso CPU. "
                       "Per una GPU NVIDIA installa la build CUDA di PyTorch.")
        if ":" in want:
            try:
                idx = int(want.split(":", 1)[1])
            except ValueError:
                return cpu(f"Indice GPU non valido in '{want}': uso CPU.")
            count = int(tinfo.get("device_count") or 0)
            if idx < 0 or idx >= count:
                return cpu(f"Device cuda:{idx} non disponibile ({count} GPU visibili): uso CPU.")
            return make(f"cuda:{idx}")
        return make("cuda")

    if want == "mps":
        if not mps_ok:
            return cpu("MPS non disponibile su questo sistema: uso CPU.")
        if not allow_mps:
            return cpu("MPS non usato per stabilità (in alcuni ambienti Metal causa l'arresto del processo): "
                       "uso CPU. Imposta LMC_ALLOW_MPS=1 per forzarlo.")
        return make("mps")

    return cpu(f"Device '{want}' non riconosciuto: uso CPU.")


# ----------------------------------------------------------------------------
# Driver / strumenti di sistema (utili quando PyTorch non vede la GPU)
# ----------------------------------------------------------------------------
def driver_info(force: bool = False) -> dict[str, Any]:
    if not force and isinstance(_CACHE.get("drivers"), dict):
        return _CACHE["drivers"]
    nvidia_smi = shutil.which("nvidia-smi")
    info: dict[str, Any] = {
        "nvidia_smi": bool(nvidia_smi),
        "nvidia_smi_gpus": [],
        "amd_smi": bool(shutil.which("amd-smi")),
        "rocm_smi": bool(shutil.which("rocm-smi")),
        "rocminfo": bool(shutil.which("rocminfo")),
        "amd_kfd": Path("/dev/kfd").exists(),
    }
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3,
            )
            if proc.returncode == 0:
                for line in (proc.stdout or "").splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if not parts or not parts[0]:
                        continue
                    gpu: dict[str, Any] = {"name": parts[0], "memory_total": None, "driver": None}
                    if len(parts) > 1:
                        try:
                            gpu["memory_total"] = int(float(parts[1])) * 1024 * 1024
                        except ValueError:
                            pass
                    if len(parts) > 2:
                        gpu["driver"] = parts[2] or None
                    info["nvidia_smi_gpus"].append(gpu)
        except Exception:
            pass
    _CACHE["drivers"] = info
    return info


# ----------------------------------------------------------------------------
# llama-cpp-python (inferenza GGUF diretta)
# ----------------------------------------------------------------------------
def llama_cpp_info(force: bool = False) -> dict[str, Any]:
    if not force and isinstance(_CACHE.get("llama_cpp"), dict):
        return _CACHE["llama_cpp"]
    out: dict[str, Any] = {
        "available": False,
        "version": None,
        "gpu_offload": False,
        "max_devices": 0,
        "n_gpu_layers_default": 0,
    }
    try:
        import llama_cpp
    except Exception:
        _CACHE["llama_cpp"] = out
        return out
    out["available"] = True
    out["version"] = getattr(llama_cpp, "__version__", None)
    try:
        fn = getattr(llama_cpp, "llama_supports_gpu_offload", None)
        if callable(fn):
            out["gpu_offload"] = bool(fn())
    except Exception:
        pass
    try:
        fn = getattr(llama_cpp, "llama_max_devices", None)
        if callable(fn):
            out["max_devices"] = int(fn())
    except Exception:
        pass
    env_layers = env_n_gpu_layers()
    if env_layers is not None:
        out["n_gpu_layers_default"] = max(-1, env_layers)
    else:
        out["n_gpu_layers_default"] = -1 if out["gpu_offload"] else 0
    _CACHE["llama_cpp"] = out
    return out


# ----------------------------------------------------------------------------
# Riepilogo completo per API / dashboard / CLI
# ----------------------------------------------------------------------------
def _build_hints(t: dict[str, Any], l: dict[str, Any], d: dict[str, Any],
                 devices: list[dict[str, Any]]) -> list[str]:
    hints: list[str] = []
    if not t.get("installed"):
        hints.append("PyTorch non installato: esegui pip install -r requirements.txt per usare "
                     "addestramento e rilevamento GPU.")
        return hints
    cuda_ok = bool(t.get("cuda_available")) and int(t.get("device_count") or 0) > 0
    nvidia_hw = bool(
        d.get("nvidia_smi") or d.get("nvidia_smi_gpus")
        or any(x.get("vendor") == "nvidia" for x in devices)
    )
    amd_hw = bool(
        d.get("amd_smi") or d.get("rocm_smi") or d.get("rocminfo") or d.get("amd_kfd")
        or any(x.get("vendor") == "amd" for x in devices)
    )
    if nvidia_hw and not (cuda_ok and t.get("gpu_backend") == "cuda"):
        hints.append("GPU NVIDIA rilevata ma PyTorch non usa CUDA: installa la build CUDA di "
                     "PyTorch dal selettore ufficiale https://pytorch.org/get-started/locally/ "
                     "(su Linux/Windows la wheel pip standard di solito include CUDA).")
    if amd_hw and not (cuda_ok and t.get("gpu_backend") == "rocm"):
        hints.append("GPU AMD rilevata ma PyTorch non usa ROCm: su Linux con ROCm installato "
                     "installa PyTorch ROCm dal selettore ufficiale "
                     "https://pytorch.org/get-started/locally/ (wheel con index-url "
                     "https://download.pytorch.org/whl/rocmX.Y).")
    if t.get("mps_available") and not mps_allowed():
        hints.append("Apple Silicon (MPS) disponibile ma disattivato per stabilità: imposta "
                     "LMC_ALLOW_MPS=1 per usarlo nell'addestramento (sperimentale).")
    if l.get("available") and not l.get("gpu_offload"):
        hints.append("llama-cpp-python è compilato senza supporto GPU: reinstallalo con "
                     "CMAKE_ARGS=\"-DGGML_CUDA=on\" (NVIDIA) oppure "
                     "CMAKE_ARGS=\"-DGGML_HIP=on -DAMDGPU_TARGETS=<gfx...>\" (AMD) e "
                     "pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir.")
    elif not l.get("available"):
        hints.append("Per l'inferenza GGUF diretta installa llama-cpp-python: su GPU NVIDIA/AMD "
                     "va compilato con CUDA o ROCm (vedi Guida).")
    return hints


def hardware_summary(force: bool = False) -> dict[str, Any]:
    """Riepilogo JSON-serializzabile dello stato GPU per dashboard, API e CLI."""
    if not force and isinstance(_CACHE.get("summary"), dict):
        return _CACHE["summary"]
    t = torch_info(force)
    l = llama_cpp_info(force)
    d = driver_info(force)
    auto = resolve_device("auto", info=t)
    devices = [dict(x) for x in (t.get("devices") or [])]
    mps = {"available": bool(t.get("mps_available")), "enabled": mps_allowed()}

    backend = "cpu"
    vendor: str | None = None
    if t.get("cuda_available") and int(t.get("device_count") or 0) > 0:
        backend = t.get("gpu_backend") or "cuda"
        vendor = "amd" if backend == "rocm" else "nvidia"
        if devices and devices[0].get("vendor") in ("nvidia", "amd"):
            vendor = devices[0]["vendor"]
    elif mps["available"]:
        backend = "mps"
        vendor = "apple"
    elif d.get("nvidia_smi") or d.get("nvidia_smi_gpus"):
        vendor = "nvidia"
    elif d.get("amd_smi") or d.get("rocm_smi") or d.get("rocminfo") or d.get("amd_kfd"):
        vendor = "amd"

    summary: dict[str, Any] = {
        "backend": backend,
        "vendor": vendor,
        "devices": devices,
        "mps": mps,
        "drivers": d,
        "torch": {
            "installed": bool(t.get("installed")),
            "version": t.get("version"),
            "cuda": t.get("cuda"),
            "hip": t.get("hip"),
            "gpu_backend": t.get("gpu_backend"),
            "cuda_available": bool(t.get("cuda_available")),
            "device_count": int(t.get("device_count") or 0),
            "mps_available": bool(t.get("mps_available")),
        },
        "training": {
            "requested": "auto",
            "device": auto["device"],
            "label": auto["label"],
            "note": auto["note"],
        },
        "llama_cpp": l,
        "hints": _build_hints(t, l, d, devices),
    }
    _CACHE["summary"] = summary
    return summary
