"""Convertitore da modelli Hugging Face (cartella locale, safetensors) a GGUF.

Supporta un'ampia famiglia di architetture transformer (Llama, Mistral, Qwen2/3, GPT-2,
GPT-J, GPT-NeoX, Falcon, BLOOM, MPT, Phi-2/Phi-3, Gemma 1/2/3, StableLM, OLMo/OLMo2,
StarCoder/StarCoder2, Command-R, InternLM2, Baichuan, XVERSE, MiniCPM, ...) e i relativi
tokenizer (BPE byte-level, SentencePiece BPE/Unigram, T5-style, WordPiece).

I tensori vengono letti in streaming dai file safetensors e quantizzati a blocchi,
senza caricare l'intero modello in memoria; le trasformazioni (permutazione RoPE di Q/K,
riordino QKV, trasposizioni, ...) avvengono sul singolo tensore.
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from .gguf import (
    FILE_TYPE_FOR_QUANT,
    ArrayTensorSource,
    GGUFWriter,
    TensorSource,
    bf16_bytes_to_float32,
    parse_size_label,
    quantize_rows,
    tensor_nbytes,
)
from .hf_architectures import (
    ARCH_SPECS,
    HFConvertError,
    SUPPORTED_MODEL_TYPES,
    ArchSpec,
    Ctx,
    ExtraTensor,
    Plan,
    Task,
    find_spec,
    supported_summary,
)
from .hf_tokenizer import (
    TokenizerData,
    TokenizerError,
    add_tokenizer_to_writer,
    load_hf_tokenizer,
)

__all__ = [
    "HFConvertError", "convert_hf_to_gguf", "SafeTensorsFile", "inspect_hf_dir",
    "SUPPORTED_MODEL_TYPES", "supported_summary", "load_hf_tokenizer",
]


# ----------------------------------------------------------------------------
# Lettore safetensors minimale (mmap, supporta F32/F16/BF16 e interi)
# ----------------------------------------------------------------------------
_ST_DTYPES: dict[str, tuple[str, int]] = {
    "F64": ("<f8", 8),
    "F32": ("<f4", 4),
    "F16": ("<f2", 2),
    "BF16": ("<u2", 2),
    "I64": ("<i8", 8),
    "I32": ("<i4", 4),
    "I16": ("<i2", 2),
    "I8": ("<i1", 1),
    "U8": ("<u1", 1),
    "BOOL": ("?", 1),
}


class SafeTensorsFile:
    """Accesso in sola lettura a un file .safetensors tramite mmap."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        try:
            self.file_size = self.path.stat().st_size
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            if self.file_size < 8:
                raise HFConvertError(f"File safetensors non valido: {self.path}")
            (header_len,) = struct.unpack_from("<Q", self._mm, 0)
            if header_len <= 0 or 8 + header_len > self.file_size:
                raise HFConvertError(f"Header safetensors non valido: {self.path}")
            header = json.loads(self._mm[8:8 + header_len].decode("utf-8"))
            self.metadata: dict[str, str] = header.pop("__metadata__", {}) or {}
            self.tensors: dict[str, dict[str, Any]] = header
            self.data_start = 8 + header_len
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            self._mm = None
        fh = getattr(self, "_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
            self._fh = None

    def __enter__(self) -> "SafeTensorsFile":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def keys(self) -> list[str]:
        return list(self.tensors.keys())

    def shape_dtype(self, name: str) -> tuple[tuple[int, ...], str]:
        info = self.tensors[name]
        return tuple(int(s) for s in info["shape"]), str(info["dtype"])

    def read(self, name: str, row_start: int = 0, row_end: int | None = None) -> np.ndarray:
        """Legge il tensore (o un intervallo di righe lungo la prima dimensione) come float32."""
        if name not in self.tensors:
            raise KeyError(name)
        info = self.tensors[name]
        dtype = str(info["dtype"])
        if dtype not in _ST_DTYPES:
            raise HFConvertError(
                f"Tipo safetensors {dtype} non supportato per il tensore {name!r} "
                "(formati quantizzati come FP8/int4 richiedono dequantizzazione preliminare)"
            )
        shape = tuple(int(s) for s in info["shape"])
        start, end = info["data_offsets"]
        np_dtype, itemsize = _ST_DTYPES[dtype]
        rows = shape[0] if len(shape) > 0 else 1
        if row_end is None or row_end > rows:
            row_end = rows
        row_start = max(0, min(int(row_start), rows))
        row_end = max(row_start, min(int(row_end), rows))
        row_elems = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
        byte_start = start + row_start * row_elems * itemsize
        byte_end = start + row_end * row_elems * itemsize
        if byte_end > end or end > (self.file_size - self.data_start):
            raise HFConvertError(f"Offset safetensors non validi per il tensore {name!r}")
        raw = memoryview(self._mm)[self.data_start + byte_start:self.data_start + byte_end]
        count = (row_end - row_start) * row_elems
        if dtype == "BF16":
            arr = bf16_bytes_to_float32(raw, count)
        else:
            arr = np.frombuffer(raw, dtype=np.dtype(np_dtype), count=count)
            if dtype == "F64":
                arr = arr.astype(np.float32)
            elif dtype in ("I64", "I32", "I16", "I8", "U8", "BOOL"):
                arr = arr.astype(np.float32)
        out_shape = (row_end - row_start,) + shape[1:]
        return np.asarray(arr, dtype=np.float32).reshape(out_shape)


# ----------------------------------------------------------------------------
# Tensori HF -> GGUF in streaming
# ----------------------------------------------------------------------------
class HFWeightSource(TensorSource):
    """Tensore di un modello HF letto a blocchi di righe da un file safetensors."""

    def __init__(self, st_file: SafeTensorsFile, hf_name: str, gguf_name: str, ggml_type: str,
                 chunk_rows: int = 512):
        self.st_file = st_file
        self.hf_name = hf_name
        self.name = gguf_name
        npy_shape, _dtype = st_file.shape_dtype(hf_name)
        self.shape = tuple(int(s) for s in npy_shape) if npy_shape else (1,)
        self.ggml_type = ggml_type
        self.chunk_rows = max(1, int(chunk_rows))
        tensor_nbytes(self.shape, ggml_type)  # validazione

    def iter_encoded_chunks(self) -> Iterator[bytes]:
        rows = self.shape[0] if len(self.shape) > 0 else 1
        if len(self.shape) <= 1:
            arr = self.st_file.read(self.hf_name)
            yield quantize_rows(arr.reshape(1, -1), self.ggml_type)
            return
        for start in range(0, rows, self.chunk_rows):
            arr = self.st_file.read(self.hf_name, start, start + self.chunk_rows)
            yield quantize_rows(arr.reshape(arr.shape[0], -1), self.ggml_type)


class StackedHFSource(TensorSource):
    """Piu' tensori HF impilati lungo la dimensione 0 (es. esperti MoE), letti in streaming."""

    def __init__(self, parts: list[tuple[SafeTensorsFile, str]], gguf_name: str, ggml_type: str,
                 chunk_rows: int = 256):
        self.parts = parts
        self.name = gguf_name
        self.ggml_type = ggml_type
        self.chunk_rows = max(1, int(chunk_rows))
        first_shape, _ = parts[0][0].shape_dtype(parts[0][1])
        for st, hf_name in parts[1:]:
            shp, _ = st.shape_dtype(hf_name)
            if tuple(shp) != tuple(first_shape):
                raise HFConvertError(
                    f"Tensori da impilare con forme diverse: {hf_name} {shp} != {first_shape}"
                )
        self.part_shape = tuple(int(s) for s in first_shape)
        self.shape = (len(parts),) + self.part_shape
        tensor_nbytes(self.shape, ggml_type)  # validazione

    def iter_encoded_chunks(self) -> Iterator[bytes]:
        for st, hf_name in self.parts:
            rows = self.part_shape[0] if len(self.part_shape) > 0 else 1
            if len(self.part_shape) <= 1:
                arr = st.read(hf_name)
                yield quantize_rows(arr.reshape(1, -1), self.ggml_type)
                continue
            for start in range(0, rows, self.chunk_rows):
                arr = st.read(hf_name, start, start + self.chunk_rows)
                yield quantize_rows(arr.reshape(arr.shape[0], -1), self.ggml_type)


# ----------------------------------------------------------------------------
# Utilità
# ----------------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception as e:  # noqa: BLE001
        raise HFConvertError(f"Impossibile leggere {path.name}: {e}")


def _read_config(hf_dir: Path) -> dict:
    cfg = _read_json(hf_dir / "config.json")
    if cfg and isinstance(cfg.get("text_config"), dict):
        # modelli multimodali (es. Gemma3ForConditionalGeneration): usa la parte testuale
        merged = dict(cfg)
        merged.update(cfg["text_config"])
        merged.setdefault("architectures", cfg.get("architectures"))
        cfg = merged
    return cfg


def _is_norm_tensor(name: str) -> bool:
    return "norm" in name and (name.endswith(".weight") or name.endswith(".bias"))


def _tensor_type_for(arr_ndim: int, name: str, outtype: str) -> str:
    if arr_ndim <= 1 or _is_norm_tensor(name) or name.startswith("rope_") or name in ("position_embd.weight", "token_types.weight"):
        return "F32"
    return outtype


def _find_safetensors(hf_dir: Path) -> dict[str, Path]:
    """Mappa nome tensore -> file safetensors."""
    index_path = hf_dir / "model.safetensors.index.json"
    mapping: dict[str, Path] = {}
    if index_path.is_file():
        try:
            index = _read_json(index_path)
            weight_map = index.get("weight_map") or {}
        except Exception as e:  # noqa: BLE001
            raise HFConvertError(f"Indice safetensors non valido: {e}")
        for tname, fname in weight_map.items():
            p = hf_dir / fname
            if not p.is_file():
                raise HFConvertError(f"File di pesi mancante: {fname}")
            mapping[str(tname)] = p
        return mapping
    files = sorted(hf_dir.glob("*.safetensors"))
    if not files:
        raise HFConvertError(
            "Nessun file .safetensors trovato nella cartella. Se il modello usa pytorch_model.bin, "
            "salvalo di nuovo con `save_pretrained(..., safe_serialization=True)`."
        )
    for f in files:
        with SafeTensorsFile(f) as st:
            for name in st.keys():
                mapping[name] = f
    return mapping


def _has_tokenizer_files(hf_dir: Path) -> bool:
    return any((hf_dir / n).is_file() for n in (
        "tokenizer.json", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
        "vocab.json", "vocab.txt",
    ))


def _apply_tokenizer_defaults(tok: TokenizerData, arch: str) -> None:
    """Piccoli aggiustamenti per modello (flag non deducibili dal solo tokenizer.json)."""
    if arch in ("gemma", "gemma2", "gemma3") and tok.kind == "spm":
        if tok.add_space_prefix is None:
            tok.add_space_prefix = False
    if arch == "phi2" and tok.add_bos is None:
        tok.add_bos = False
    if arch == "internlm2":
        # per le chat model il token di fine turno <|im_end|> sostituisce l'eos classico
        try:
            idx = tok.tokens.index("<|im_end|>")
        except ValueError:
            idx = -1
        if idx >= 0:
            tok.eos_id = idx
    if arch in ("command-r", "cohere2") and tok.add_bos is None:
        # Cohere usa BOS automatico nel template; il tokenizer non aggiunge nulla di implicito
        pass


# ----------------------------------------------------------------------------
# Ispezione cartella Hugging Face
# ----------------------------------------------------------------------------
def inspect_hf_dir(hf_dir: str | os.PathLike) -> dict:
    """Riepilogo di una cartella di modello Hugging Face (senza caricare i pesi)."""
    hf_dir = Path(hf_dir)
    out: dict[str, Any] = {"path": str(hf_dir), "exists": hf_dir.is_dir(), "valid": False, "errors": []}
    if not hf_dir.is_dir():
        out["errors"].append("Cartella non trovata")
        return out
    cfg_path = hf_dir / "config.json"
    if not cfg_path.is_file():
        out["errors"].append("config.json mancante")
        return out
    try:
        cfg = _read_config(hf_dir)
        spec = find_spec(cfg)
    except HFConvertError as e:
        out["errors"].append(str(e))
        cfg = {}
        spec = None
    out["config"] = {k: cfg.get(k) for k in (
        "model_type", "architectures", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "max_position_embeddings", "vocab_size",
        "tie_word_embeddings", "rms_norm_eps", "torch_dtype", "dtype",
        "n_embd", "n_head", "n_layer", "n_positions", "d_model", "n_heads", "n_layers",
        "max_seq_len", "rotary_pct", "partial_rotary_factor", "rope_theta", "rope_scaling",
        "rope_parameters",
    ) if k in cfg}
    out["model_type"] = cfg.get("model_type")
    out["supported"] = spec is not None
    if spec is not None:
        out["gguf_architecture"] = spec.arch
        out["architecture_label"] = spec.label
    else:
        mt = cfg.get("model_type")
        archs = cfg.get("architectures")
        out["errors"].append(
            f"Architettura non supportata (model_type={mt!r}, architectures={archs!r}). "
            f"Supportate: {', '.join(SUPPORTED_MODEL_TYPES)}."
        )
    files = sorted(p.name for p in hf_dir.iterdir() if p.is_file())
    out["files"] = files
    out["has_tokenizer"] = _has_tokenizer_files(hf_dir)
    out["has_safetensors"] = any(f.endswith(".safetensors") for f in files) or (hf_dir / "model.safetensors.index.json").is_file()
    out["has_chat_template"] = bool(
        _read_json(hf_dir / "tokenizer_config.json").get("chat_template")
        or _read_json(hf_dir / "chat_template.json").get("chat_template")
        or (hf_dir / "chat_template.jinja").is_file()
    )
    if not out["has_tokenizer"]:
        out["errors"].append("File del tokenizer mancanti (tokenizer.json, tokenizer.model, vocab.json o vocab.txt)")
    total = 0
    tensors = 0
    try:
        files_map = _find_safetensors(hf_dir)
        st_files: dict[Path, SafeTensorsFile] = {}
        try:
            for f in set(files_map.values()):
                st_files[f] = SafeTensorsFile(f)
            for tname, fpath in files_map.items():
                tensors += 1
                total += int(np.prod(st_files[fpath].shape_dtype(tname)[0], dtype=np.int64))
        finally:
            for st in st_files.values():
                st.close()
        out["tensor_count"] = tensors
        out["parameter_count"] = total
        out["parameter_label"] = parse_size_label(total)
        out["valid"] = spec is not None and out["has_tokenizer"] and out["has_safetensors"]
        if not out["has_safetensors"]:
            out["errors"].append("Pesi .safetensors non trovati nella cartella")
    except HFConvertError as e:
        out["errors"].append(str(e))
    return out


def detect_model_type(config: dict) -> str:
    """Compatibilità: restituisce il model_type se supportato, altrimenti solleva errore."""
    spec = find_spec(config)
    if spec is None:
        raise HFConvertError(
            f"Architettura non supportata (model_type={config.get('model_type')!r}). "
            f"Supportate: {', '.join(SUPPORTED_MODEL_TYPES)}."
        )
    return str(config.get("model_type"))


# ----------------------------------------------------------------------------
# Conversione
# ----------------------------------------------------------------------------
def convert_hf_to_gguf(
    hf_dir: str | os.PathLike,
    output_path: str | os.PathLike,
    outtype: str = "F16",
    model_name: str | None = None,
    pre_type: str | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Converte una cartella di modello Hugging Face in un file GGUF.

    outtype: "F16" (consigliato), "F32", "BF16", "Q8_0", "Q4_0".
    Restituisce un dizionario con il riepilogo della conversione.
    """
    t0 = time.time()
    hf_dir = Path(hf_dir).expanduser().resolve()
    output_path = Path(output_path).expanduser()
    outtype = outtype.upper().strip()
    if outtype not in FILE_TYPE_FOR_QUANT:
        raise HFConvertError(f"Quantizzazione '{outtype}' non supportata. Usa: {', '.join(FILE_TYPE_FOR_QUANT)}")
    if not hf_dir.is_dir():
        raise HFConvertError(f"Cartella modello non trovata: {hf_dir}")

    def say(msg: str) -> None:
        if log:
            log(msg)

    def tick(done: int, total: int, msg: str) -> None:
        if progress:
            progress(done, total, msg)

    cfg = _read_config(hf_dir)
    if not cfg:
        raise HFConvertError("config.json mancante o vuoto")
    spec = find_spec(cfg)
    if spec is None:
        raise HFConvertError(
            f"Architettura non supportata (model_type={cfg.get('model_type')!r}, "
            f"architectures={cfg.get('architectures')!r}). "
            f"Supportate: {', '.join(SUPPORTED_MODEL_TYPES)}."
        )
    arch = spec.arch
    model_type = str(cfg.get("model_type") or spec.model_types[0]).lower()
    name = model_name or str(cfg.get("_name_or_path") or "").strip() or hf_dir.name
    if not name or name in (".", "/"):
        name = hf_dir.name

    say(f"Modello: {hf_dir.name} | tipo={model_type} -> architettura GGUF '{arch}' ({spec.label})")

    # ---- tokenizer (prima dei tensori: serve la dimensione del vocabolario) ----
    if not pre_type:
        lmc_meta = hf_dir / "lmc_meta.json"
        if lmc_meta.is_file():
            try:
                pre_type = json.loads(lmc_meta.read_text(encoding="utf-8")).get("pre_type") or None
            except Exception:
                pre_type = None
    try:
        cfg_for_tok = dict(cfg)
        cfg_for_tok["_lmc_arch"] = arch
        tok = load_hf_tokenizer(hf_dir, cfg_for_tok, pre_type=pre_type, arch=arch,
                                tok_model=(spec.tokenizer if spec.tokenizer != "auto" else "auto"))
    except TokenizerError as e:
        raise HFConvertError(str(e))
    _apply_tokenizer_defaults(tok, arch)
    say(f"Tokenizer: modello={tok.tokenizer_model}, pre={tok.pre!r} | {len(tok.tokens)} token"
        + (f", {len(tok.merges)} merge" if tok.merges else "")
        + f" | bos={tok.bos_id} eos={tok.eos_id} unk={tok.unk_id} pad={tok.pad_id}"
        + f" | chat_template={'si' if tok.chat_template else 'no'}")

    # ---- pesi ----
    files_map = _find_safetensors(hf_dir)
    present = set(files_map.keys())
    plan: Plan = spec.build(cfg, present, len(tok.tokens))
    ctx_tensors: set[str] = set()
    used_hf: set[str] = set()

    st_cache: dict[Path, SafeTensorsFile] = {}

    def get_st(path: Path) -> SafeTensorsFile:
        if path not in st_cache:
            st_cache[path] = SafeTensorsFile(path)
        return st_cache[path]

    writer = GGUFWriter(output_path)
    total_params = 0
    tensor_count = 0
    try:
        def add_streaming(hf_name: str, gguf_name: str) -> None:
            nonlocal total_params, tensor_count
            st = get_st(files_map[hf_name])
            shape, _dtype = st.shape_dtype(hf_name)
            ttype = _tensor_type_for(len(shape), gguf_name, outtype)
            src = HFWeightSource(st, hf_name, gguf_name, ttype)
            writer.add_tensor(gguf_name, src)
            ctx_tensors.add(gguf_name)
            used_hf.add(hf_name)
            total_params += src.n_elements()
            tensor_count += 1

        def add_materialized(arr: np.ndarray, gguf_name: str) -> None:
            nonlocal total_params, tensor_count
            arr = np.asarray(arr)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            if arr.dtype.kind not in "fiub":
                arr = arr.astype(np.float32)
            elif arr.dtype != np.float32 and arr.dtype != np.float16:
                arr = arr.astype(np.float32)
            arr = np.ascontiguousarray(arr)
            ttype = _tensor_type_for(arr.ndim, gguf_name, outtype)
            if ttype in ("Q8_0", "Q4_0") and arr.ndim >= 1 and arr.shape[-1] % 32 != 0:
                raise HFConvertError(
                    f"Tensore {gguf_name!r} con ultima dimensione {arr.shape[-1]} non multipla di 32: "
                    f"non quantizzabile in {ttype}. Usa F16/F32/BF16."
                )
            src = ArrayTensorSource(gguf_name, arr, ttype)
            writer.add_tensor(gguf_name, src)
            ctx_tensors.add(gguf_name)
            total_params += src.n_elements()
            tensor_count += 1

        # esegue i task; per le trasformazioni serve il contesto (lo ricaviamo dal plan)
        # Ctx viene ricostruito qui sotto tramite il builder: lo chiediamo al modulo architetture.
        from . import hf_architectures as _hfa
        # trucco: il Plan non contiene Ctx; lo ricostruiamo con gli stessi parametri usati dal builder
        # (i builder lo passano nelle closure solo per i task con fn: lo salviamo in plan)
        ctx: Ctx | None = getattr(plan, "ctx", None)

        def add_stacked(hf_names: tuple[str, ...], gguf_name: str) -> None:
            nonlocal total_params, tensor_count
            parts = []
            for hf_name in hf_names:
                if hf_name not in files_map:
                    raise HFConvertError(f"Tensore obbligatorio mancante: {hf_name}")
                parts.append((get_st(files_map[hf_name]), hf_name))
                used_hf.add(hf_name)
            first_shape, _ = parts[0][0].shape_dtype(parts[0][1])
            # tipo: F32 se il tensore risultante e' una norma; altrimenti il tipo richiesto
            ttype = "F32" if (_is_norm_tensor(gguf_name) or len(first_shape) <= 1) else outtype
            src = StackedHFSource(parts, gguf_name, ttype)
            writer.add_tensor(gguf_name, src)
            ctx_tensors.add(gguf_name)
            total_params += src.n_elements()
            tensor_count += 1

        # 1) task senza trasformazione -> streaming; con trasformazione -> materializza
        for task in plan.tasks:
            if task.fn is None:
                if len(task.outputs) != 1 or len(task.hf_names) < 1:
                    raise HFConvertError("Piano tensori non valido (task di copia senza trasformazione)")
                if len(task.hf_names) == 1:
                    add_streaming(task.hf_names[0], task.outputs[0])
                else:
                    add_stacked(task.hf_names, task.outputs[0])
                continue
            missing = [n for n in task.hf_names if n not in present]
            if missing:
                raise HFConvertError("Tensore obbligatorio mancante: " + ", ".join(missing))
            arrays = [get_st(files_map[n]).read(n) for n in task.hf_names]
            if ctx is None:
                raise HFConvertError("Errore interno: contesto di conversione mancante")
            for hf_name in task.hf_names:
                used_hf.add(hf_name)
            result = task.fn(arrays, ctx)
            for out_name, arr in result.items():
                add_materialized(arr, out_name)

        # 2) output.weight / lm_head
        if "output.weight" not in ctx_tensors:
            emb = next((t.outputs[0] for t in plan.tasks if t.fn is None and t.outputs and t.outputs[0] == "token_embd.weight"), None)
            tie = cfg.get("tie_word_embeddings")
            if tie is None:
                tie = True
            if tie or emb is None:
                say("lm_head/output assente (embedding condivisi): output.weight omesso.")
            else:
                # copia lo stesso file/righe di token_embd come output.weight
                emb_hf = next((t.hf_names[0] for t in plan.tasks if t.fn is None and t.outputs and t.outputs[0] == "token_embd.weight"), None)
                if emb_hf is not None:
                    say("ATTENZIONE: lm_head.weight assente; uso token_embd.weight come output.weight.")
                    add_streaming(emb_hf, "output.weight")

        # 3) tensori generati (fattori RoPE, ...)
        for et in plan.extra_tensors:
            add_materialized(et.array, et.name)

        say(f"Tensori da convertire: {tensor_count} | parametri: {total_params:,} ({parse_size_label(total_params)}) -> {outtype}"
            + (" (norme/bias in F32)" if outtype != "F32" else ""))

        ignored = sorted(present - used_hf)
        if ignored:
            say(f"Tensori ignorati ({len(ignored)}): {', '.join(ignored[:6])}{' ...' if len(ignored) > 6 else ''}")

        # ---- metadati generali ----
        writer.add_kv("general.architecture", arch)
        writer.add_kv("general.name", name)
        writer.add_kv("general.size_label", parse_size_label(total_params))
        writer.add_kv("general.file_type", FILE_TYPE_FOR_QUANT[outtype], "UINT32")
        writer.add_kv("general.quantization_version", 2, "UINT32")

        # ---- iperparametri specifici dell'architettura ----
        seen_kv: set[str] = {
            "general.architecture", "general.name", "general.size_label",
            "general.file_type", "general.quantization_version",
        }
        for key, value, vtype in plan.kvs:
            if key in seen_kv:
                continue
            seen_kv.add(key)
            writer.add_kv(key, value, vtype)

        # ---- tokenizer ----
        add_tokenizer_to_writer(writer, tok)

        total = len(writer._tensors)  # noqa: SLF001

        def write_progress(idx: int, tname: str) -> None:
            tick(idx, total, f"Scrittura tensore {idx}/{total}: {tname}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer.write(output_path, progress=write_progress)
    finally:
        for st in st_cache.values():
            st.close()

    size = output_path.stat().st_size if output_path.exists() else 0
    elapsed = time.time() - t0
    say(f"GGUF creato: {output_path} ({size / 1024 / 1024:.2f} MB) in {elapsed:.1f}s")
    tick(1, 1, "Conversione completata")

    def _ctx_get(key: str, default: Any = None) -> Any:
        if ctx is not None:
            val = getattr(ctx, key, None)
            if val is not None:
                return val
        return default

    return {
        "output_path": str(output_path),
        "output_name": output_path.name,
        "size_bytes": size,
        "architecture": arch,
        "architecture_label": spec.label,
        "model_type": model_type,
        "outtype": outtype,
        "pre_type": tok.pre,
        "tokenizer_model": tok.tokenizer_model,
        "tensor_count": tensor_count,
        "parameter_count": total_params,
        "parameter_label": parse_size_label(total_params),
        "vocab_size": len(tok.tokens),
        "context_length": int(_ctx_get("context_length", 0) or 0) or None,
        "has_chat_template": bool(tok.chat_template),
        "ignored_tensors": ignored,
        "elapsed_seconds": round(elapsed, 2),
    }
