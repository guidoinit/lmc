"""Lettore, scrittore e quantizzatore GGUF (v2/v3) in puro Python + NumPy.

Il formato GGUF e' il formato di file usato da llama.cpp, Ollama e LM Studio.

Funzionalita':
  * GGUFReader  -> legge header, metadati (tutti i tipi GGUF), elenco tensori e
                   tensori (dequantizzando F32/F16/BF16/Q8_0/Q4_0).
  * GGUFWriter  -> crea file GGUF v3 con metadati tipizzati e tensori in
                   F32 / F16 / BF16 / Q8_0 / Q4_0.
  * quantizza   -> routine di quantizzazione/dequantizzazione vettoriali (NumPy).
"""
from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF" in little-endian
GGUF_DEFAULT_ALIGNMENT = 32
GGUF_SUPPORTED_VERSIONS = (2, 3)


class GGUFError(Exception):
    """Errore generico di formato GGUF."""


class GGUFUnsupportedError(GGUFError):
    """Caratteristica GGUF non supportata da questo modulo."""


# ----------------------------------------------------------------------------
# Tipi di valore GGUF (metadati)
# ----------------------------------------------------------------------------
class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


_VALUE_TYPE_NAMES = {t.name: t for t in GGUFValueType}

_SCALAR_STRUCT = {
    GGUFValueType.UINT8: "<B",
    GGUFValueType.INT8: "<b",
    GGUFValueType.UINT16: "<H",
    GGUFValueType.INT16: "<h",
    GGUFValueType.UINT32: "<I",
    GGUFValueType.INT32: "<i",
    GGUFValueType.FLOAT32: "<f",
    GGUFValueType.BOOL: "<?",
    GGUFValueType.UINT64: "<Q",
    GGUFValueType.INT64: "<q",
    GGUFValueType.FLOAT64: "<d",
}

_SCALAR_NUMPY = {
    GGUFValueType.UINT8: "<u1",
    GGUFValueType.INT8: "<i1",
    GGUFValueType.UINT16: "<u2",
    GGUFValueType.INT16: "<i2",
    GGUFValueType.UINT32: "<u4",
    GGUFValueType.INT32: "<i4",
    GGUFValueType.FLOAT32: "<f4",
    GGUFValueType.BOOL: "?",
    GGUFValueType.UINT64: "<u8",
    GGUFValueType.INT64: "<i8",
    GGUFValueType.FLOAT64: "<f8",
}

_NUMERIC_VALUE_TYPES = list(_SCALAR_STRUCT.keys())


def _coerce_value_type(vtype: Any) -> GGUFValueType:
    if isinstance(vtype, GGUFValueType):
        return vtype
    if isinstance(vtype, int):
        return GGUFValueType(vtype)
    name = str(vtype).strip().upper()
    if name not in _VALUE_TYPE_NAMES:
        raise ValueError(f"Tipo valore GGUF sconosciuto: {vtype!r}")
    return _VALUE_TYPE_NAMES[name]


def infer_value_type(value: Any) -> tuple[GGUFValueType, GGUFValueType | None]:
    """Inferisce (tipo, tipo_elemento) per un valore Python."""
    if isinstance(value, (bool, np.bool_)):
        return GGUFValueType.BOOL, None
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if -(2**31) <= iv < 2**31:
            return GGUFValueType.INT32, None
        if 0 <= iv < 2**64:
            return GGUFValueType.UINT64, None
        return GGUFValueType.INT64, None
    if isinstance(value, (float, np.floating)):
        return GGUFValueType.FLOAT32, None
    if isinstance(value, str):
        return GGUFValueType.STRING, None
    if isinstance(value, (list, tuple, np.ndarray)):
        seq = list(value)
        if not seq:
            raise ValueError("Array vuoto: specificare esplicitamente il tipo degli elementi (vtype)")
        if all(isinstance(v, (bool, np.bool_)) for v in seq):
            return GGUFValueType.ARRAY, GGUFValueType.BOOL
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in seq):
            return GGUFValueType.ARRAY, GGUFValueType.INT32
        if all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in seq):
            return GGUFValueType.ARRAY, GGUFValueType.FLOAT32
        if all(isinstance(v, str) for v in seq):
            return GGUFValueType.ARRAY, GGUFValueType.STRING
        raise ValueError("Array con elementi di tipo eterogeneo o non supportato")
    raise ValueError(f"Tipo di valore non supportato per GGUF: {type(value).__name__}")


# ----------------------------------------------------------------------------
# Tipi tensore GGML
# ----------------------------------------------------------------------------
GGML_TYPE_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
}

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8",
    34: "TQ1_0", 35: "TQ2_0", 36: "IQ4_NL_4_4", 37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8", 39: "MXFP4",
}

_GGML_IDS = {v: k for k, v in GGML_TYPE_NAMES.items()}

WRITABLE_TYPES = ("F32", "F16", "BF16", "Q8_0", "Q4_0")
READABLE_TYPES = ("F32", "F16", "BF16", "Q8_0", "Q4_0")

# general.file_type -> etichetta llama.cpp
FILE_TYPE_LABELS: dict[int, str] = {
    0: "ALL_F32", 1: "MOSTLY_F16", 2: "MOSTLY_Q4_0", 3: "MOSTLY_Q4_1", 7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0", 9: "MOSTLY_Q5_1", 10: "MOSTLY_Q2_K", 11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M", 13: "MOSTLY_Q3_K_L", 14: "MOSTLY_Q4_K_S", 15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S", 17: "MOSTLY_Q5_K_M", 18: "MOSTLY_Q6_K", 19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS", 21: "MOSTLY_IQ3_XXS", 22: "MOSTLY_IQ1_S", 23: "MOSTLY_IQ4_NL",
    24: "MOSTLY_IQ3_S", 25: "MOSTLY_IQ3_M", 26: "MOSTLY_IQ2_S", 27: "MOSTLY_IQ2_M",
    28: "MOSTLY_IQ4_XS", 29: "MOSTLY_IQ1_M", 30: "MOSTLY_BF16", 31: "MOSTLY_TQ1_0",
    32: "MOSTLY_TQ2_0", 33: "MOSTLY_MXFP4_MOE", 36: "MOSTLY_BF16",
}

# file_type da usare quando scriviamo un modello con una certa quantizzazione
FILE_TYPE_FOR_QUANT = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 7, "BF16": 30}


def ggml_type_name(type_id: int) -> str:
    return GGML_TYPE_NAMES.get(int(type_id), f"Sconosciuto({int(type_id)})")


def ggml_type_id(name: str | int) -> int:
    if isinstance(name, (int, np.integer)):
        return int(name)
    key = str(name).strip().upper()
    if key not in _GGML_IDS:
        raise ValueError(f"Tipo tensore GGML non supportato: {name!r}. Supportati: {', '.join(WRITABLE_TYPES)}")
    return _GGML_IDS[key]


def human_size(n: int | float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TB"


def parse_size_label(size: int | float) -> str:
    """Etichetta tipo '0.3B', '1.5B', '135M' a partire dal numero di parametri."""
    if size >= 1e12:
        return f"{size / 1e12:.2f}T"
    if size >= 1e9:
        return f"{size / 1e9:.2f}B"
    if size >= 1e6:
        return f"{size / 1e6:.1f}M"
    if size >= 1e3:
        return f"{size / 1e3:.1f}K"
    return str(int(size))


# ----------------------------------------------------------------------------
# Quantizzazione / conversione tipi tensore
# ----------------------------------------------------------------------------
def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _rows2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    cols = arr.shape[-1]
    return arr.reshape(-1, cols)


def tensor_nbytes(shape: Sequence[int], ggml_type: str | int) -> int:
    """Numero di byte occupati da un tensore del dato tipo e forma (ordine NumPy)."""
    shape = tuple(int(s) for s in shape)
    n_el = int(np.prod(shape, dtype=np.int64)) if len(shape) else 1
    gid = ggml_type_id(ggml_type) if isinstance(ggml_type, str) else int(ggml_type)
    info = GGML_TYPE_INFO.get(gid)
    if info is None:
        raise GGUFUnsupportedError(f"Dimensione non nota per il tipo GGML {gid}")
    block, tsize = info
    if block == 1:
        return n_el * tsize
    cols = shape[-1] if len(shape) else 1
    if cols % block != 0:
        raise ValueError(
            f"La quantizzazione {ggml_type_name(gid)} richiede l'ultima dimensione "
            f"multipla di {block} (trovata {cols})"
        )
    rows = n_el // cols
    return rows * (cols // block) * tsize


_Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
_Q4_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])


def float32_to_bf16_bytes(x: np.ndarray) -> bytes:
    """Converte float32 in BF16 (little-endian) con arrotondamento al piu' vicino pari."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    rounded = u + 0x7FFF + lsb
    b = ((rounded >> 16) & 0xFFFF).astype("<u2")
    return b.tobytes()


def bf16_bytes_to_float32(raw: bytes | memoryview, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype="<u2", count=count).astype(np.uint32) << 16
    return b.view(np.float32)


def quantize_q8_0_rows(rows: np.ndarray) -> bytes:
    """Quantizza una matrice (rows, cols) in blocchi Q8_0 (cols multiplo di 32)."""
    x = np.ascontiguousarray(rows, dtype=np.float32)
    n_rows, cols = x.shape
    xb = x.reshape(n_rows, cols // 32, 32)
    amax = np.max(np.abs(xb), axis=2)
    d = (amax / 127.0).astype(np.float32)
    inv = np.zeros_like(d)
    nz = d != 0
    inv[nz] = 1.0 / d[nz]
    q = np.clip(np.rint(xb * inv[..., None]), -127, 127).astype(np.int8)
    blocks = np.zeros((n_rows, cols // 32), dtype=_Q8_0_DTYPE)
    blocks["d"] = d.astype(np.float16)
    blocks["qs"] = q
    return blocks.tobytes()


def dequantize_q8_0(raw: bytes | memoryview, shape: Sequence[int]) -> np.ndarray:
    shape = tuple(int(s) for s in shape)
    cols = shape[-1]
    n_rows = int(np.prod(shape[:-1], dtype=np.int64)) if len(shape) > 1 else 1
    blocks = np.frombuffer(raw, dtype=_Q8_0_DTYPE, count=n_rows * (cols // 32)).reshape(n_rows, cols // 32)
    x = blocks["qs"].astype(np.float32) * blocks["d"].astype(np.float32)[..., None]
    return x.reshape(shape)


def quantize_q4_0_rows(rows: np.ndarray) -> bytes:
    """Quantizza una matrice (rows, cols) in blocchi Q4_0 (cols multiplo di 32)."""
    x = np.ascontiguousarray(rows, dtype=np.float32)
    n_rows, cols = x.shape
    xb = x.reshape(n_rows, cols // 32, 32)
    idx = np.argmax(np.abs(xb), axis=2, keepdims=True)
    maxv = np.take_along_axis(xb, idx, axis=2)[..., 0]
    d = (maxv / -8.0).astype(np.float32)
    inv = np.zeros_like(d)
    nz = d != 0
    inv[nz] = 1.0 / d[nz]
    q = np.trunc(xb * inv[..., None] + 8.5).astype(np.int32)
    q = np.clip(q, 0, 15).astype(np.uint8)
    blocks = np.zeros((n_rows, cols // 32), dtype=_Q4_0_DTYPE)
    blocks["d"] = d.astype(np.float16)
    blocks["qs"] = (q[..., :16] | (q[..., 16:] << 4)).astype(np.uint8)
    return blocks.tobytes()


def dequantize_q4_0(raw: bytes | memoryview, shape: Sequence[int]) -> np.ndarray:
    shape = tuple(int(s) for s in shape)
    cols = shape[-1]
    n_rows = int(np.prod(shape[:-1], dtype=np.int64)) if len(shape) > 1 else 1
    blocks = np.frombuffer(raw, dtype=_Q4_0_DTYPE, count=n_rows * (cols // 32)).reshape(n_rows, cols // 32)
    qs = blocks["qs"]
    lo = (qs & 0x0F).astype(np.int16) - 8
    hi = (qs >> 4).astype(np.int16) - 8
    q = np.concatenate([lo, hi], axis=-1).astype(np.float32)
    x = q * blocks["d"].astype(np.float32)[..., None]
    return x.reshape(shape)


def quantize_rows(rows: np.ndarray, ggml_type: str) -> bytes:
    """Serializza una matrice (rows, cols) float nel tipo GGML richiesto."""
    gid = ggml_type_id(ggml_type)
    x = np.ascontiguousarray(rows, dtype=np.float32)
    if gid == 0:  # F32
        return np.ascontiguousarray(x, dtype="<f4").tobytes()
    if gid == 1:  # F16
        return np.ascontiguousarray(x, dtype="<f2").tobytes()
    if gid == 30:  # BF16
        return float32_to_bf16_bytes(x)
    if gid == 8:  # Q8_0
        if x.shape[-1] % 32 != 0:
            raise ValueError("Q8_0 richiede l'ultima dimensione multipla di 32")
        return quantize_q8_0_rows(x)
    if gid == 2:  # Q4_0
        if x.shape[-1] % 32 != 0:
            raise ValueError("Q4_0 richiede l'ultima dimensione multipla di 32")
        return quantize_q4_0_rows(x)
    raise GGUFUnsupportedError(f"Scrittura non supportata per il tipo {ggml_type_name(gid)}")


def dequantize_raw(raw: bytes | memoryview, shape: Sequence[int], ggml_type: str | int) -> np.ndarray:
    gid = ggml_type_id(ggml_type) if isinstance(ggml_type, str) else int(ggml_type)
    shape = tuple(int(s) for s in shape)
    count = int(np.prod(shape, dtype=np.int64)) if len(shape) else 1
    if gid == 0:
        return np.frombuffer(raw, dtype="<f4", count=count).reshape(shape).copy()
    if gid == 1:
        return np.frombuffer(raw, dtype="<f2", count=count).reshape(shape).astype(np.float32)
    if gid == 30:
        return bf16_bytes_to_float32(raw, count).reshape(shape).copy()
    if gid == 8:
        return dequantize_q8_0(raw, shape)
    if gid == 2:
        return dequantize_q4_0(raw, shape)
    raise GGUFUnsupportedError(
        f"Anteprima del tensore non disponibile per il tipo {ggml_type_name(gid)}"
    )


# ----------------------------------------------------------------------------
# Sorgenti tensore per lo scrittore (supporto streaming a blocchi di righe)
# ----------------------------------------------------------------------------
class TensorSource:
    """Sorgente di un tensore da scrivere in GGUF (forma in ordine NumPy)."""

    name: str = ""
    shape: tuple[int, ...] = ()
    ggml_type: str = "F32"
    chunk_rows: int = 1024

    def n_bytes(self) -> int:
        return tensor_nbytes(self.shape, self.ggml_type)

    def n_elements(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) if self.shape else 1

    def iter_encoded_chunks(self) -> Iterator[bytes]:  # pragma: no cover - astratto
        raise NotImplementedError


class ArrayTensorSource(TensorSource):
    """Tensore in memoria (ndarray NumPy)."""

    def __init__(self, name: str, array: np.ndarray, ggml_type: str | None = None, chunk_rows: int = 1024):
        arr = np.asarray(array)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if ggml_type is None or ggml_type == "auto":
            ggml_type = "F16" if arr.dtype == np.float16 else "F32"
        self.name = name
        self.array = arr
        self.shape = tuple(int(s) for s in arr.shape)
        self.ggml_type = str(ggml_type).upper()
        self.chunk_rows = max(1, int(chunk_rows))
        tensor_nbytes(self.shape, self.ggml_type)  # validazione immediata

    def iter_encoded_chunks(self) -> Iterator[bytes]:
        if self.ggml_type in ("F32", "F16", "BF16"):
            yield quantize_rows(_rows2d(self.array), self.ggml_type)
            return
        rows = _rows2d(self.array)
        for start in range(0, rows.shape[0], self.chunk_rows):
            yield quantize_rows(rows[start:start + self.chunk_rows], self.ggml_type)


# ----------------------------------------------------------------------------
# Scrittore GGUF
# ----------------------------------------------------------------------------
class GGUFWriter:
    """Scrittore di file GGUF v2/v3.

    Esempio:
        w = GGUFWriter("modello.gguf")
        w.add_kv("general.architecture", "llama")
        w.add_tensor("token_embd.weight", np.zeros((32000, 64), dtype=np.float32), "F16")
        w.write()
    """

    def __init__(self, path: str | os.PathLike, version: int = 3, alignment: int | None = None):
        self.path = Path(path)
        self.version = int(version)
        if self.version not in (2, 3):
            raise ValueError("Versione GGUF supportata: 2 o 3")
        self._alignment = GGUF_DEFAULT_ALIGNMENT if alignment is None else int(alignment)
        self._kvs: list[tuple[str, GGUFValueType, Any, GGUFValueType | None]] = []
        self._tensors: list[TensorSource] = []
        self._tensor_names: set[str] = set()

    # -- metadati ------------------------------------------------------------
    def add_kv(self, key: str, value: Any, vtype: Any = None) -> "GGUFWriter":
        if not isinstance(key, str) or not key:
            raise ValueError("Chiave metadato non valida")
        if vtype is None:
            vt, elem = infer_value_type(value)
            if vt == GGUFValueType.ARRAY:
                assert elem is not None
                value = self._normalize_array(value, elem)
            else:
                value = self._normalize_scalar(value, vt)
        else:
            t = _coerce_value_type(vtype)
            if isinstance(value, (list, tuple, np.ndarray)):
                if t == GGUFValueType.ARRAY:
                    raise ValueError("Per gli array specificare il tipo degli elementi (es. 'INT32', 'STRING')")
                elem = t
                vt = GGUFValueType.ARRAY
                value = self._normalize_array(value, elem)
            elif t == GGUFValueType.ARRAY:
                raise ValueError("Tipo ARRAY richiesto per un valore non lista")
            else:
                vt, elem = t, None
                value = self._normalize_scalar(value, vt)
        if key == "general.alignment":
            self._alignment = int(value)
        self._kvs.append((key, vt, value, elem))
        return self

    def add_kvs(self, values: dict[str, Any]) -> "GGUFWriter":
        for k, v in values.items():
            self.add_kv(k, v)
        return self

    @staticmethod
    def _normalize_scalar(value: Any, vt: GGUFValueType) -> Any:
        if vt == GGUFValueType.STRING:
            return str(value)
        if vt == GGUFValueType.BOOL:
            return bool(value)
        if vt in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64):
            return float(value)
        if vt == GGUFValueType.ARRAY:
            raise ValueError("Tipo ARRAY non valido per uno scalare")
        return int(value)

    @staticmethod
    def _normalize_array(value: Any, elem: GGUFValueType) -> list:
        if elem == GGUFValueType.STRING:
            return [str(v) for v in value]
        if elem == GGUFValueType.BOOL:
            return [bool(v) for v in value]
        if elem == GGUFValueType.ARRAY:
            raise ValueError("Array annidati non supportati")
        if elem in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64):
            return np.asarray(value, dtype=np.float64).tolist()
        return np.asarray(value, dtype=np.int64).tolist()

    # -- tensori -------------------------------------------------------------
    def add_tensor(self, name: str, tensor: Any, ggml_type: str | None = None) -> "GGUFWriter":
        if isinstance(tensor, TensorSource):
            src = tensor
            if name:
                src.name = name
        else:
            src = ArrayTensorSource(name, np.asarray(tensor), ggml_type)
        if not src.name:
            raise ValueError("Nome tensore mancante")
        if src.name in self._tensor_names:
            raise ValueError(f"Tensore duplicato: {src.name}")
        if src.ggml_type not in WRITABLE_TYPES:
            raise GGUFUnsupportedError(
                f"Tipo {src.ggml_type} non scrivibile. Supportati: {', '.join(WRITABLE_TYPES)}"
            )
        src.n_bytes()  # validazione forma/tipo
        self._tensors.append(src)
        self._tensor_names.add(src.name)
        return self

    # -- serializzazione -----------------------------------------------------
    def _tensor_layout(self, alignment: int) -> tuple[list[tuple[TensorSource, int, int]], int]:
        layout: list[tuple[TensorSource, int, int]] = []
        cursor = 0
        for src in self._tensors:
            offset = align_up(cursor, alignment)
            size = src.n_bytes()
            layout.append((src, offset, size))
            cursor = offset + size
        return layout, cursor

    def write(self, path: str | os.PathLike | None = None,
              progress: "Callable[[int, str], None] | None" = None) -> Path:
        target = Path(path) if path else self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        alignment = self._alignment
        if alignment <= 0 or (alignment & (alignment - 1)) != 0 or alignment > (1 << 20):
            raise ValueError("general.alignment deve essere una potenza di 2 (max 1 MiB)")

        layout, _data_size = self._tensor_layout(alignment)

        # --- header + metadati + info tensori ---
        buf = bytearray()
        buf += struct.pack("<II", GGUF_MAGIC, self.version)
        buf += struct.pack("<QQ", len(self._tensors), len(self._kvs))
        for key, vt, value, elem in self._kvs:
            kb = key.encode("utf-8")
            buf += struct.pack("<Q", len(kb)) + kb
            buf += struct.pack("<I", int(vt))
            if vt == GGUFValueType.ARRAY:
                assert elem is not None
                buf += self._pack_array(elem, value)
            else:
                buf += self._pack_scalar(vt, value)
        for src, offset, size in layout:
            nb = src.name.encode("utf-8")
            dims = list(reversed(src.shape))  # GGUF: ne[0] = dimensione piu' interna
            buf += struct.pack("<Q", len(nb)) + nb
            buf += struct.pack("<I", len(dims))
            buf += struct.pack(f"<{len(dims)}Q", *dims)
            buf += struct.pack("<I", ggml_type_id(src.ggml_type))
            buf += struct.pack("<Q", offset)

        # padding fino all'inizio della sezione dati
        data_start = align_up(len(buf), alignment)
        buf += b"\x00" * (data_start - len(buf))

        tmp = target.with_name(target.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(buf)
            cursor = data_start
            for idx, (src, offset, size) in enumerate(layout, start=1):
                abs_off = data_start + offset
                if abs_off > cursor:
                    f.write(b"\x00" * (abs_off - cursor))
                    cursor = abs_off
                written = 0
                for chunk in src.iter_encoded_chunks():
                    f.write(chunk)
                    written += len(chunk)
                if written != size:
                    raise GGUFError(
                        f"Tensore {src.name}: scritti {written} byte invece di {size}"
                    )
                cursor += written
                if progress:
                    progress(idx, src.name)
        os.replace(tmp, target)
        return target

    @staticmethod
    def _pack_scalar(vt: GGUFValueType, value: Any) -> bytes:
        if vt == GGUFValueType.STRING:
            b = str(value).encode("utf-8")
            return struct.pack("<Q", len(b)) + b
        return struct.pack(_SCALAR_STRUCT[vt], value)

    @staticmethod
    def _pack_array(elem: GGUFValueType, values: list) -> bytes:
        out = bytearray(struct.pack("<IQ", int(elem), len(values)))
        if elem == GGUFValueType.STRING:
            for s in values:
                b = str(s).encode("utf-8")
                out += struct.pack("<Q", len(b)) + b
        elif elem == GGUFValueType.BOOL:
            out += np.asarray(values, dtype=np.uint8).tobytes()
        else:
            out += np.asarray(values, dtype=_SCALAR_NUMPY[elem]).tobytes()
        return bytes(out)

    def __repr__(self) -> str:  # pragma: no cover
        return f"GGUFWriter(path={str(self.path)!r}, kvs={len(self._kvs)}, tensors={len(self._tensors)})"


# ----------------------------------------------------------------------------
# Lettore GGUF
# ----------------------------------------------------------------------------
@dataclass
class TensorInfo:
    name: str
    dims: tuple[int, ...]        # ordine GGUF (ne[0] = dimensione piu' interna)
    shape: tuple[int, ...]       # ordine NumPy (inversione di dims)
    ggml_type: int
    type_name: str
    offset: int                  # relativo all'inizio della sezione dati
    abs_offset: int              # offset assoluto nel file
    n_elements: int
    n_bytes: int


@dataclass
class GGUFReader:
    """Lettore GGUF con accesso memory-mapped (non carica i tensori in RAM)."""

    path: Path
    version: int = 0
    tensor_count: int = 0
    metadata_count: int = 0
    alignment: int = GGUF_DEFAULT_ALIGNMENT
    data_offset: int = 0
    file_size: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    kv_types: dict[str, str] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    _mm: Any = field(default=None, repr=False, compare=False)
    _file: Any = field(default=None, repr=False, compare=False)

    # -- costruttore -----------------------------------------------------------
    @classmethod
    def open(cls, path: str | os.PathLike) -> "GGUFReader":
        self = cls(path=Path(path))
        self._open()
        return self

    def _open(self) -> None:
        if not self.path.is_file():
            raise GGUFError(f"File non trovato: {self.path}")
        self.file_size = self.path.stat().st_size
        if self.file_size < 24:
            raise GGUFError("File troppo piccolo per essere un GGUF")
        self._file = open(self.path, "rb")
        try:
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._parse()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    # -- primitive di lettura --------------------------------------------------
    def _need(self, pos: int, n: int) -> None:
        if pos < 0 or n < 0 or pos + n > self.file_size:
            raise GGUFError("File GGUF troncato o corrotto (lettura oltre la fine del file)")

    def _unpack(self, fmt: str, pos: int) -> tuple[Any, ...]:
        self._need(pos, struct.calcsize(fmt))
        return struct.unpack_from(fmt, self._mm, pos)

    def _read_str(self, pos: int) -> tuple[str, int]:
        (n,) = self._unpack("<Q", pos)
        pos += 8
        if n > self.file_size - pos:
            raise GGUFError("Stringa GGUF non valida (lunghezza oltre la fine del file)")
        raw = self._mm[pos:pos + n]
        pos += n
        return raw.decode("utf-8", errors="replace"), pos

    def _read_value(self, vtype: GGUFValueType, pos: int) -> tuple[Any, int]:
        if vtype == GGUFValueType.STRING:
            return self._read_str(pos)
        if vtype == GGUFValueType.ARRAY:
            elem_id, count = self._unpack("<IQ", pos)
            pos += 12
            try:
                elem = GGUFValueType(elem_id)
            except ValueError:
                raise GGUFError(f"Tipo elemento array GGUF sconosciuto: {elem_id}")
            if elem == GGUFValueType.ARRAY:
                raise GGUFUnsupportedError("Array di array non supportati")
            if elem == GGUFValueType.STRING:
                out: list[Any] = []
                for _ in range(count):
                    s, pos = self._read_str(pos)
                    out.append(s)
                return out, pos
            dt = np.dtype(_SCALAR_NUMPY[elem]).newbyteorder("<")
            nbytes = dt.itemsize * count
            self._need(pos, nbytes)
            arr = np.frombuffer(self._mm, dtype=dt, count=count, offset=pos)
            if elem == GGUFValueType.BOOL:
                out = arr.astype(bool).tolist()
            elif elem in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64):
                out = arr.astype(float).tolist()
            else:
                out = arr.astype(np.int64).tolist()
            return out, pos + nbytes
        fmt = _SCALAR_STRUCT[vtype]
        (val,) = self._unpack(fmt, pos)
        size = struct.calcsize(fmt)
        if vtype == GGUFValueType.BOOL:
            val = bool(val)
        return val, pos + size

    # -- parsing ---------------------------------------------------------------
    def _parse(self) -> None:
        p = 0
        magic, version, n_tensors, n_kv = self._unpack("<IIQQ", 0)
        if magic != GGUF_MAGIC:
            raise GGUFError("Non e' un file GGUF (magic non valido)")
        if version not in GGUF_SUPPORTED_VERSIONS:
            raise GGUFUnsupportedError(
                f"Versione GGUF {version} non supportata (supportate: {GGUF_SUPPORTED_VERSIONS})"
            )
        self.version, self.tensor_count, self.metadata_count = version, n_tensors, n_kv
        if n_kv > 1_000_000 or n_tensors > 10_000_000:
            raise GGUFError("Header GGUF non plausibile (conteggi eccessivi)")
        p = 24
        for _ in range(n_kv):
            key, p = self._read_str(p)
            (vt_id,) = self._unpack("<I", p)
            p += 4
            try:
                vt = GGUFValueType(vt_id)
            except ValueError:
                raise GGUFError(f"Tipo valore GGUF sconosciuto ({vt_id}) per la chiave {key!r}")
            if vt == GGUFValueType.ARRAY:
                (elem_id,) = self._unpack("<I", p)
                try:
                    elem_type = GGUFValueType(elem_id)
                except ValueError:
                    raise GGUFError(f"Tipo elemento array GGUF sconosciuto ({elem_id}) per la chiave {key!r}")
                self.kv_types[key] = f"ARRAY[{elem_type.name}]"
            else:
                self.kv_types[key] = vt.name
            value, p = self._read_value(vt, p)
            self.metadata[key] = value

        alignment = self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        try:
            alignment = int(alignment)
        except Exception:
            alignment = GGUF_DEFAULT_ALIGNMENT
        if alignment <= 0 or (alignment & (alignment - 1)) != 0 or alignment > (1 << 24):
            raise GGUFError(f"Allineamento GGUF non valido: {alignment}")
        self.alignment = alignment

        raw_infos: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name, p = self._read_str(p)
            (n_dims,) = self._unpack("<I", p)
            p += 4
            if n_dims > 8:
                raise GGUFError(f"Tensore {name!r}: numero di dimensioni non valido ({n_dims})")
            self._need(p, 8 * n_dims + 12)
            dims = struct.unpack_from(f"<{n_dims}Q", self._mm, p) if n_dims else ()
            p += 8 * n_dims
            (gtype,) = struct.unpack_from("<I", self._mm, p)
            p += 4
            (offset,) = struct.unpack_from("<Q", self._mm, p)
            p += 8
            raw_infos.append((name, tuple(int(d) for d in dims), int(gtype), int(offset)))

        self.data_offset = align_up(p, alignment)
        if self.data_offset > self.file_size:
            raise GGUFError("File GGUF troncato: sezione dati mancante")
        data_size = self.file_size - self.data_offset

        # offset ordinati per calcolare i limiti reali di ogni tensore
        sorted_offsets = sorted({o for _, _, _, o in raw_infos})
        next_offset: dict[int, int] = {}
        for i, off in enumerate(sorted_offsets):
            next_offset[off] = sorted_offsets[i + 1] if i + 1 < len(sorted_offsets) else data_size

        for name, dims, gtype, offset in raw_infos:
            shape = tuple(reversed(dims))
            n_elements = int(np.prod(shape, dtype=np.int64)) if shape else 1
            gap = next_offset.get(offset, data_size) - offset
            if offset < 0 or offset > data_size:
                raise GGUFError(f"Tensore {name!r}: offset non valido")
            size: int | None = None
            try:
                calc = tensor_nbytes(shape, gtype)
            except (GGUFUnsupportedError, ValueError):
                calc = None
            if calc is not None:
                if calc > gap:
                    raise GGUFError(
                        f"Tensore {name!r}: servono {calc} byte ma lo spazio disponibile e' {gap} "
                        "(file GGUF troncato o corrotto)"
                    )
                size = calc
            else:
                # tipo GGML sconosciuto: usiamo lo spazio tra questo offset e il successivo
                size = gap
            self.tensors.append(TensorInfo(
                name=name, dims=dims, shape=shape, ggml_type=gtype,
                type_name=ggml_type_name(gtype), offset=offset,
                abs_offset=self.data_offset + offset, n_elements=n_elements, n_bytes=int(size),
            ))

    @staticmethod
    def _infer_elem_type(value: list) -> GGUFValueType:
        if not value:
            return GGUFValueType.STRING
        v0 = value[0]
        if isinstance(v0, bool):
            return GGUFValueType.BOOL
        if isinstance(v0, int):
            return GGUFValueType.INT32
        if isinstance(v0, float):
            return GGUFValueType.FLOAT32
        return GGUFValueType.STRING

    # -- API pubblica ----------------------------------------------------------
    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", ""))

    def tensor(self, name_or_index: str | int) -> TensorInfo:
        if isinstance(name_or_index, int) or (isinstance(name_or_index, str) and name_or_index.isdigit()):
            idx = int(name_or_index)
            if 0 <= idx < len(self.tensors):
                return self.tensors[idx]
            raise KeyError(f"Indice tensore fuori intervallo: {idx} (tensori: {len(self.tensors)})")
        for t in self.tensors:
            if t.name == name_or_index:
                return t
        raise KeyError(f"Tensore non trovato: {name_or_index}")

    def raw_tensor(self, name_or_index: str | int | TensorInfo) -> memoryview:
        t = name_or_index if isinstance(name_or_index, TensorInfo) else self.tensor(name_or_index)
        return memoryview(self._mm)[t.abs_offset:t.abs_offset + t.n_bytes]

    def read_tensor(self, name_or_index: str | int | TensorInfo) -> np.ndarray:
        """Legge e (se necessario) dequantizza un tensore in un array float32."""
        t = name_or_index if isinstance(name_or_index, TensorInfo) else self.tensor(name_or_index)
        return dequantize_raw(self.raw_tensor(t), t.shape, t.ggml_type)

    def get_chat_template(self) -> str | None:
        tpl = self.metadata.get("tokenizer.chat_template")
        return tpl if isinstance(tpl, str) and tpl.strip() else None

    # -- riepilogo strutturato -------------------------------------------------
    def quick_info(self) -> dict:
        """Informazioni sintetiche (per elenchi e schede modello)."""
        return build_model_summary(self, full=False)

    def summary(self) -> dict:
        """Riepilogo completo per l'ispettore GGUF (array grandi troncati)."""
        return build_model_summary(self, full=True)


def _value_type_name(vt: GGUFValueType) -> str:
    return vt.name


def _truncate(value: Any, preview_items: int = 12, keep_full_below: int = 64) -> Any:
    if isinstance(value, list):
        if len(value) > keep_full_below:
            return {
                "__array__": True,
                "count": len(value),
                "preview": value[:preview_items],
            }
        return value
    return value


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def build_model_summary(reader: GGUFReader, full: bool = True) -> dict:
    """Costruisce un riepilogo JSON-serializzabile di un file GGUF."""
    kv = reader.metadata
    arch = reader.architecture

    def a(name: str, default: Any = None) -> Any:
        if arch and f"{arch}.{name}" in kv:
            return kv[f"{arch}.{name}"]
        return kv.get(name, default)

    # --- statistiche tensori ---
    total_params = sum(t.n_elements for t in reader.tensors)
    total_bytes = sum(t.n_bytes for t in reader.tensors)
    type_breakdown: dict[str, dict[str, int]] = {}
    for t in reader.tensors:
        b = type_breakdown.setdefault(t.type_name, {"count": 0, "params": 0, "bytes": 0})
        b["count"] += 1
        b["params"] += t.n_elements
        b["bytes"] += t.n_bytes
    dominant_type = max(type_breakdown.items(), key=lambda kv_: kv_[1]["params"])[0] if type_breakdown else "?"

    file_type = _as_int(kv.get("general.file_type", -1), -1)
    file_type_label = FILE_TYPE_LABELS.get(file_type) if file_type >= 0 else None
    ft_quant = None
    if file_type_label:
        ft_quant = file_type_label.replace("MOSTLY_", "").replace("ALL_", "")
        if ft_quant == "F16":
            ft_quant = "F16"
    quantization = dominant_type
    if file_type_label and file_type not in (0, 1) and not dominant_type.startswith("IQ"):
        quantization = ft_quant or dominant_type
    elif file_type in (0, 1):
        quantization = "F32" if file_type == 0 else "F16"

    ctx_len = _as_int(a("context_length", kv.get("general.context_length", 0)))
    emb_len = _as_int(a("embedding_length", kv.get("general.embedding_length", 0)))
    n_layers = _as_int(a("block_count", kv.get("general.block_count", 0)))
    ffn_len = _as_int(a("feed_forward_length", kv.get("general.feed_forward_length", 0)))
    n_heads = _as_int(a("attention.head_count", kv.get("general.attention.head_count", 0)))
    n_kv_heads = _as_int(a("attention.head_count_kv", kv.get("general.attention.head_count_kv", 0)))
    rope_dim = _as_int(a("rope.dimension_count", 0))
    key_length = _as_int(a("attention.key_length", 0))
    head_dim = key_length or rope_dim or (emb_len // n_heads if n_heads else 0)
    rms_eps = a("attention.layer_norm_rms_epsilon", kv.get("general.attention.layer_norm_rms_epsilon"))
    if rms_eps is None:
        rms_eps = a("attention.layer_norm_epsilon")
    rope_base = a("rope.freq_base")
    vocab_size = _as_int(a("vocab_size", kv.get("general.vocab_size", 0)))

    size_label = kv.get("general.size_label") or parse_size_label(total_params)

    # --- tokenizer ---
    t_model = kv.get("tokenizer.ggml.model")
    tokens = kv.get("tokenizer.ggml.tokens") or []
    token_types = kv.get("tokenizer.ggml.token_type") or []
    merges = kv.get("tokenizer.ggml.merges") or []
    scores = kv.get("tokenizer.ggml.scores") or []
    bos_id = kv.get("tokenizer.ggml.bos_token_id")
    eos_id = kv.get("tokenizer.ggml.eos_token_id")
    unk_id = kv.get("tokenizer.ggml.unknown_token_id")
    pad_id = kv.get("tokenizer.ggml.padding_token_id")

    def tok_at(idx: Any) -> str | None:
        try:
            i = int(idx)
            if 0 <= i < len(tokens):
                return tokens[i]
        except Exception:
            pass
        return None

    token_type_names = {0: "undefined", 1: "normal", 2: "unknown", 3: "control", 4: "user_defined", 5: "unused", 6: "byte"}
    token_type_counts: dict[str, int] = {}
    if token_types:
        for tt in token_types:
            nm = token_type_names.get(int(tt), str(tt))
            token_type_counts[nm] = token_type_counts.get(nm, 0) + 1

    chat_template = reader.get_chat_template()
    tokenizer = {
        "model": t_model,
        "token_count": len(tokens),
        "merge_count": len(merges),
        "score_count": len(scores),
        "token_types": token_type_counts,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "unknown_token_id": unk_id,
        "padding_token_id": pad_id,
        "bos_token": tok_at(bos_id),
        "eos_token": tok_at(eos_id),
        "unknown_token": tok_at(unk_id),
        "padding_token": tok_at(pad_id),
        "add_bos_token": kv.get("tokenizer.ggml.add_bos_token"),
        "add_eos_token": kv.get("tokenizer.ggml.add_eos_token"),
        "has_chat_template": bool(chat_template),
        "chat_template": chat_template,
        "tokens_preview": tokens[:12],
    }

    hyperparams: dict[str, Any] = {}
    if arch:
        prefix = arch + "."
        for k, v in kv.items():
            if k.startswith(prefix):
                hyperparams[k[len(prefix):]] = _truncate(v)

    result: dict[str, Any] = {
        "file": {
            "path": str(reader.path),
            "name": reader.path.name,
            "size_bytes": reader.file_size,
            "size_human": human_size(reader.file_size),
            "gguf_version": reader.version,
            "tensor_count": reader.tensor_count,
            "metadata_count": reader.metadata_count,
            "alignment": reader.alignment,
            "data_offset": reader.data_offset,
            "data_size_bytes": max(0, reader.file_size - reader.data_offset),
        },
        "general": {
            "architecture": arch,
            "name": kv.get("general.name"),
            "basename": kv.get("general.basename"),
            "size_label": size_label,
            "parameter_count": total_params,
            "parameter_label": size_label,
            "file_type": file_type if file_type >= 0 else None,
            "file_type_label": file_type_label,
            "quantization": quantization,
            "quantization_version": kv.get("general.quantization_version"),
            "dominant_tensor_type": dominant_type,
            "tensor_types": type_breakdown,
            "tensor_bytes": total_bytes,
            "author": kv.get("general.author"),
            "license": kv.get("general.license"),
            "description": kv.get("general.description"),
            "chat_template": chat_template,
        },
        "architecture": {
            "context_length": ctx_len,
            "embedding_length": emb_len,
            "block_count": n_layers,
            "feed_forward_length": ffn_len,
            "head_count": n_heads,
            "head_count_kv": n_kv_heads,
            "head_dim": head_dim,
            "rope_dimension_count": rope_dim or head_dim,
            "rope_freq_base": rope_base,
            "rms_epsilon": rms_eps,
            "vocab_size": vocab_size or len(tokens),
        },
        "hyperparams": hyperparams,
        "tokenizer": tokenizer,
    }

    if full:
        result["tensors"] = [
            {
                "index": i,
                "name": t.name,
                "dims": list(t.dims),
                "shape": list(t.shape),
                "type": t.type_name,
                "n_elements": t.n_elements,
                "n_bytes": t.n_bytes,
                "offset": t.offset,
                "readable": t.type_name in READABLE_TYPES,
            }
            for i, t in enumerate(reader.tensors)
        ]
        result["metadata"] = [
            {"key": k, "type": reader.kv_types.get(k, "?"), "value": _truncate(v)}
            for k, v in kv.items()
        ]
    return result
