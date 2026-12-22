"""Generazione di Modelfile per Ollama e metadati di esportazione."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path


def _quote(text: str) -> str:
    """Racchiude un testo in un blocco Modelfile con tripli apici."""
    text = text.replace('"""', '\\"\\"\\"')
    return f'"""{text}"""'


def sanitize_model_name(name: str) -> str:
    """Nome modello valido per Ollama (minuscolo, lettere/numeri/.-_/:)."""
    n = name.strip().lower()
    n = re.sub(r"[^a-z0-9._:/-]+", "-", n)
    n = re.sub(r"-{2,}", "-", n).strip("-/:")
    return n or "modello-lmc"


def build_modelfile(
    gguf_filename: str,
    system_prompt: str = "",
    template: str = "",
    temperature: float = 0.7,
    top_p: float = 0.9,
    num_ctx: int | None = None,
    num_predict: int | None = None,
    repeat_penalty: float = 1.1,
    stops: list[str] | None = None,
    from_abs: str | None = None,
) -> str:
    """Costruisce il testo di un Modelfile Ollama che parte da un file GGUF locale.

    Se from_abs e' indicato, FROM usa quel percorso assoluto; altrimenti './<gguf_filename>'.
    """
    lines: list[str] = [
        "# Modelfile generato da LMC — LLM Model Creator",
        f"# {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"FROM {from_abs if from_abs else './' + gguf_filename}",
        "",
    ]
    if template.strip():
        lines += ["TEMPLATE " + _quote(template.strip()), ""]
    if system_prompt.strip():
        lines += ["SYSTEM " + _quote(system_prompt.strip()), ""]
    lines.append(f"PARAMETER temperature {float(temperature):g}")
    lines.append(f"PARAMETER top_p {float(top_p):g}")
    lines.append(f"PARAMETER repeat_penalty {float(repeat_penalty):g}")
    if num_ctx:
        lines.append(f"PARAMETER num_ctx {int(num_ctx)}")
    if num_predict:
        lines.append(f"PARAMETER num_predict {int(num_predict)}")
    for s in (stops or []):
        if s:
            lines.append(f"PARAMETER stop {json.dumps(s)}")
    lines.append("")
    return "\n".join(lines)


def write_sidecars(gguf_path: str | Path, meta: dict | None = None, modelfile: str | None = None) -> dict:
    """Scrive accanto al GGUF il Modelfile e un file .json con i metadati di esportazione."""
    p = Path(gguf_path)
    written = {}
    mf_path = p.with_suffix(".Modelfile")
    mf_path.write_text(modelfile or build_modelfile(p.name, **{k: v for k, v in (meta or {}).items() if k in _MF_KEYS}), encoding="utf-8")
    written["modelfile"] = str(mf_path)
    meta_path = p.with_suffix(p.suffix + ".json")
    payload = {"exported_at": time.strftime("%Y-%m-%d %H:%M:%S"), **(meta or {})}
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    written["meta"] = str(meta_path)
    return written


_MF_KEYS = {"system_prompt", "template", "temperature", "top_p", "num_ctx", "num_predict", "repeat_penalty", "stops"}


def read_export_info(gguf_path: str | Path) -> dict:
    """Legge i sidecar (Modelfile e metadati) di un GGUF esportato."""
    p = Path(gguf_path)
    info: dict = {"modelfile_path": None, "modelfile": None, "meta": {}}
    mf = p.with_suffix(".Modelfile")
    if mf.is_file():
        info["modelfile_path"] = str(mf)
        info["modelfile"] = mf.read_text(encoding="utf-8")
    meta = p.with_suffix(p.suffix + ".json")
    if meta.is_file():
        try:
            info["meta"] = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:
            info["meta"] = {}
    return info
