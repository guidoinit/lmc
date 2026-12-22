"""Test del modulo GGUF: metadati, tensori, quantizzazione, gestione errori."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from lmc.gguf import (
    GGUFError,
    GGUFReader,
    GGUFUnsupportedError,
    GGUFValueType,
    GGUFWriter,
    ArrayTensorSource,
    bf16_bytes_to_float32,
    dequantize_q4_0,
    dequantize_q8_0,
    float32_to_bf16_bytes,
    ggml_type_name,
    parse_size_label,
    quantize_q4_0_rows,
    quantize_q8_0_rows,
    tensor_nbytes,
)


def _sample_array(seed: int = 0, shape=(128, 64)) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def test_kv_roundtrip_all_types(tmp_path: Path):
    out = tmp_path / "kv.gguf"
    w = GGUFWriter(out)
    w.add_kv("test.u8", 200, "UINT8")
    w.add_kv("test.i8", -5, "INT8")
    w.add_kv("test.u16", 60000, "UINT16")
    w.add_kv("test.i16", -1234, "INT16")
    w.add_kv("test.u32", 4000000000, "UINT32")
    w.add_kv("test.i32", -42)                       # inferito INT32
    w.add_kv("test.f32", 0.25)                      # inferito FLOAT32
    w.add_kv("test.bool", True)
    w.add_kv("test.str", "ciao è ünicode ✓")
    w.add_kv("test.u64", 2**40)                     # inferito UINT64
    w.add_kv("test.i64", -(2**40), "INT64")
    w.add_kv("test.f64", 3.141592653589793, "FLOAT64")
    w.add_kv("test.arr_str", ["a", "bb", ""])
    w.add_kv("test.arr_i32", [1, -2, 3], "INT32")
    w.add_kv("test.arr_u32", [0, 2**31], "UINT32")
    w.add_kv("test.arr_f32", [0.5, -1.5], "FLOAT32")
    w.add_kv("test.arr_bool", [True, False, True], "BOOL")
    w.add_kv("test.arr_f64", [1.25, 2.5], "FLOAT64")
    w.add_kv("test.arr_empty", [], "STRING")
    w.write()

    with GGUFReader.open(out) as r:
        m = r.metadata
        assert m["test.u8"] == 200
        assert m["test.i8"] == -5
        assert m["test.u16"] == 60000
        assert m["test.i16"] == -1234
        assert m["test.u32"] == 4000000000
        assert m["test.i32"] == -42
        assert m["test.f32"] == pytest.approx(0.25)
        assert m["test.bool"] is True
        assert m["test.str"] == "ciao è ünicode ✓"
        assert m["test.u64"] == 2**40
        assert m["test.i64"] == -(2**40)
        assert m["test.f64"] == pytest.approx(3.141592653589793)
        assert m["test.arr_str"] == ["a", "bb", ""]
        assert m["test.arr_i32"] == [1, -2, 3]
        assert m["test.arr_u32"] == [0, 2**31]
        assert m["test.arr_f32"] == [0.5, -1.5]
        assert m["test.arr_bool"] == [True, False, True]
        assert m["test.arr_f64"] == [1.25, 2.5]
        assert m["test.arr_empty"] == []
        assert r.kv_types["test.arr_str"] == "ARRAY[STRING]"
        assert r.kv_types["test.arr_i32"] == "ARRAY[INT32]"
        assert r.kv_types["test.f32"] == "FLOAT32"
        assert r.kv_types["test.bool"] == "BOOL"
        assert r.version == 3
        assert r.metadata_count == 19
        assert r.tensor_count == 0


def test_writer_v2_and_unknown_key_order(tmp_path: Path):
    out = tmp_path / "v2.gguf"
    w = GGUFWriter(out, version=2)
    w.add_kv("zeta", 1).add_kv("alpha", "x")
    w.add_tensor("t", np.arange(8, dtype=np.float32).reshape(2, 4), "F32")
    w.write()
    with GGUFReader.open(out) as r:
        assert r.version == 2
        assert list(r.metadata.keys()) == ["zeta", "alpha"]
        np.testing.assert_allclose(r.read_tensor("t"), np.arange(8, dtype=np.float32).reshape(2, 4))


def test_tensors_roundtrip_and_quantization(tmp_path: Path):
    out = tmp_path / "tensors.gguf"
    x = _sample_array(1, (128, 64))
    vec = np.linspace(-1, 1, 64, dtype=np.float32)
    w = GGUFWriter(out)
    w.add_kv("general.architecture", "llama")
    w.add_tensor("f32", x, "F32")
    w.add_tensor("f16", x, "F16")
    w.add_tensor("bf16", x, "BF16")
    w.add_tensor("q8", x, "Q8_0")
    w.add_tensor("q4", x, "Q4_0")
    w.add_tensor("vec", vec, "F32")
    w.add_tensor("auto_f32", x)  # tipo automatico F32
    w.write()

    with GGUFReader.open(out) as r:
        assert r.tensor_count == 7
        # dims in ordine GGUF (ne[0] = dimensione interna), shape in ordine NumPy
        t = r.tensor("f32")
        assert t.dims == (64, 128)
        assert t.shape == (128, 64)
        assert [t.name for t in r.tensors] == ["f32", "f16", "bf16", "q8", "q4", "vec", "auto_f32"]
        assert r.tensor(0).name == "f32"
        # F32 esatto
        np.testing.assert_array_equal(r.read_tensor("f32"), x)
        # F16 / BF16
        assert np.abs(r.read_tensor("f16") - x).max() < 2e-3
        assert np.abs(r.read_tensor("bf16") - x).max() < 2e-2
        # Q8_0: errore molto piccolo
        e8 = np.abs(r.read_tensor("q8") - x)
        assert e8.mean() < 0.01 and e8.max() < 0.05
        # Q4_0: errore contenuto (deviazione std ~1)
        e4 = np.abs(r.read_tensor("q4") - x)
        assert e4.mean() < 0.12 and e4.max() < 0.6
        # vettore 1D
        np.testing.assert_array_equal(r.read_tensor("vec"), vec)
        # byte grezzi
        raw = r.raw_tensor("f32")
        assert len(raw) == x.size * 4
        assert r.read_tensor("auto_f32").shape == (128, 64)
        with pytest.raises(KeyError):
            r.tensor("inesistente")


def test_quantization_functions_directly():
    x = _sample_array(2, (4, 96))
    q8 = dequantize_q8_0(quantize_q8_0_rows(x), x.shape)
    q4 = dequantize_q4_0(quantize_q4_0_rows(x), x.shape)
    assert q8.shape == x.shape and q4.shape == x.shape
    assert np.abs(q8 - x).mean() < 0.01
    assert np.abs(q4 - x).mean() < 0.12

    # blocco di zeri -> nessun NaN
    z = np.zeros((2, 32), dtype=np.float32)
    assert np.isfinite(dequantize_q8_0(quantize_q8_0_rows(z), z.shape)).all()
    assert np.isfinite(dequantize_q4_0(quantize_q4_0_rows(z), z.shape)).all()
    assert np.abs(dequantize_q4_0(quantize_q4_0_rows(z), z.shape)).max() == 0

    # BF16 roundtrip
    v = np.array([0.0, 1.0, -2.5, 3.14159, 1e-4], dtype=np.float32)
    back = bf16_bytes_to_float32(float32_to_bf16_bytes(v), len(v))
    assert np.allclose(back, v, rtol=1e-2)

    # dimensioni attese
    assert tensor_nbytes((128, 64), "F32") == 128 * 64 * 4
    assert tensor_nbytes((128, 64), "F16") == 128 * 64 * 2
    assert tensor_nbytes((128, 64), "Q8_0") == 128 * 2 * 34
    assert tensor_nbytes((128, 64), "Q4_0") == 128 * 2 * 18
    assert tensor_nbytes((64,), "F32") == 256
    with pytest.raises(ValueError):
        tensor_nbytes((10, 48), "Q8_0")
    assert ggml_type_name(12) == "Q4_K"
    assert ggml_type_name(999).startswith("Sconosciuto")


def test_custom_alignment_and_metadata_validation(tmp_path: Path):
    out = tmp_path / "align.gguf"
    w = GGUFWriter(out)
    w.add_kv("general.architecture", "prova")
    w.add_kv("general.alignment", 64, "UINT32")
    w.add_tensor("a", np.ones((4, 32), dtype=np.float32), "F32")
    w.add_tensor("b", np.zeros((4, 32), dtype=np.float32), "F16")
    w.write()
    with GGUFReader.open(out) as r:
        assert r.alignment == 64
        assert r.data_offset % 64 == 0
        assert r.tensors[1].offset % 64 == 0
        np.testing.assert_array_equal(r.read_tensor("a"), np.ones((4, 32), dtype=np.float32))
        assert r.read_tensor("b").sum() == 0


def test_writer_validation_errors(tmp_path: Path):
    w = GGUFWriter(tmp_path / "x.gguf")
    w.add_tensor("a", np.ones((8, 32), dtype=np.float32), "F32")
    with pytest.raises(ValueError):
        w.add_tensor("a", np.ones((8, 32), dtype=np.float32), "F32")  # duplicato
    with pytest.raises(ValueError):
        w.add_tensor("q", np.ones((8, 48), dtype=np.float32), "Q8_0")  # 48 non multiplo di 32
    with pytest.raises(GGUFUnsupportedError):
        w.add_tensor("k", np.ones((8, 256), dtype=np.float32), "Q4_K")
    with pytest.raises(ValueError):
        w.add_kv("vuoto", [])
    with pytest.raises(ValueError):
        w.add_kv("cattivo", object())
    with pytest.raises(ValueError):
        GGUFWriter(tmp_path / "y.gguf", version=1)
    # ArrayTensorSource diretto
    src = ArrayTensorSource("s", np.ones((16, 32), dtype=np.float32), "Q8_0")
    assert src.n_bytes() == 16 * 34


def test_reader_errors(tmp_path: Path):
    with pytest.raises(GGUFError):
        GGUFReader.open(tmp_path / "manca.gguf")
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOTAGGUF" + b"\x00" * 64)
    with pytest.raises(GGUFError):
        GGUFReader.open(bad)
    # versione non supportata
    v1 = tmp_path / "v1.gguf"
    v1.write_bytes(struct.pack("<IIQQ", 0x46554747, 1, 0, 0) + b"\x00" * 32)
    with pytest.raises(GGUFUnsupportedError):
        GGUFReader.open(v1)
    # file troncato
    trunc = tmp_path / "trunc.gguf"
    good = tmp_path / "good.gguf"
    w = GGUFWriter(good)
    w.add_kv("general.architecture", "llama")
    w.add_tensor("big", np.ones((64, 64), dtype=np.float32), "F32")
    w.write()
    data = good.read_bytes()
    trunc.write_bytes(data[:-100])
    # il lettore apre l'header (i tensori sono memory-mapped) ma il file risulta troncato
    with pytest.raises(GGUFError):
        GGUFReader.open(trunc)


def test_summary_fields(tmp_path: Path):
    out = tmp_path / "model.gguf"
    w = GGUFWriter(out)
    w.add_kv("general.architecture", "llama")
    w.add_kv("general.name", "Modello di prova")
    w.add_kv("general.file_type", 7, "UINT32")
    w.add_kv("general.quantization_version", 2, "UINT32")
    w.add_kv("llama.context_length", 2048, "UINT32")
    w.add_kv("llama.embedding_length", 64, "UINT32")
    w.add_kv("llama.block_count", 2, "UINT32")
    w.add_kv("llama.feed_forward_length", 128, "UINT32")
    w.add_kv("llama.attention.head_count", 4, "UINT32")
    w.add_kv("llama.attention.head_count_kv", 2, "UINT32")
    w.add_kv("llama.attention.layer_norm_rms_epsilon", 1e-5, "FLOAT32")
    w.add_kv("llama.rope.dimension_count", 16, "UINT32")
    w.add_kv("llama.rope.freq_base", 10000.0, "FLOAT32")
    w.add_kv("tokenizer.ggml.model", "gpt2")
    w.add_kv("tokenizer.ggml.tokens", ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] + [f"t{i}" for i in range(97)], "STRING")
    w.add_kv("tokenizer.ggml.token_type", [3, 3, 3] + [1] * 97, "INT32")
    w.add_kv("tokenizer.ggml.merges", ["a b", "c d"], "STRING")
    w.add_kv("tokenizer.ggml.bos_token_id", 0, "UINT32")
    w.add_kv("tokenizer.ggml.eos_token_id", 2, "UINT32")
    w.add_kv("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}")
    w.add_kv("tokenizer.huggingface.json", "{}")
    w.add_tensor("token_embd.weight", np.ones((100, 64), dtype=np.float32), "Q8_0")
    w.add_tensor("blk.0.attn_norm.weight", np.ones(64, dtype=np.float32), "F32")
    w.add_tensor("output_norm.weight", np.ones(64, dtype=np.float32), "F32")
    w.write()

    with GGUFReader.open(out) as r:
        s = r.summary()
        assert s["file"]["tensor_count"] == 3
        assert s["general"]["architecture"] == "llama"
        assert s["general"]["name"] == "Modello di prova"
        assert s["general"]["quantization"] == "Q8_0"
        assert s["general"]["file_type_label"] == "MOSTLY_Q8_0"
        assert s["architecture"]["context_length"] == 2048
        assert s["architecture"]["head_dim"] == 16
        assert s["architecture"]["head_count_kv"] == 2
        assert s["hyperparams"]["embedding_length"] == 64
        tk = s["tokenizer"]
        assert tk["model"] == "gpt2" and tk["token_count"] == 100 and tk["merge_count"] == 2
        assert tk["bos_token"] == "<|endoftext|>" and tk["eos_token"] == "<|im_end|>"
        assert tk["has_chat_template"] is True and "messages" in tk["chat_template"]
        assert tk["token_types"]["control"] == 3 and tk["token_types"]["normal"] == 97
        assert len(tk["tokens_preview"]) == 12
        assert len(s["tensors"]) == 3
        by_name = {t["name"]: t for t in s["tensors"]}
        assert by_name["token_embd.weight"]["dims"] == [64, 100]
        assert by_name["token_embd.weight"]["readable"] is True
        assert len(s["metadata"]) == r.metadata_count
        # array grandi troncati nel riepilogo
        meta = {m["key"]: m for m in s["metadata"]}
        assert meta["tokenizer.ggml.tokens"]["value"]["__array__"] is True
        assert meta["tokenizer.ggml.tokens"]["value"]["count"] == 100
        # quick_info non include tensori/metadati completi
        q = r.quick_info()
        assert "tensors" not in q and "metadata" not in q
        assert q["general"]["quantization"] == "Q8_0"
        assert parse_size_label(902_144) == "902.1K"
