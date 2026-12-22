"""Test del convertitore Hugging Face -> GGUF."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from lmc.gguf import GGUFReader
from lmc.hf_convert import HFConvertError, SafeTensorsFile, convert_hf_to_gguf, inspect_hf_dir


def test_inspect_hf_dir(tiny_hf_dir: Path):
    info = inspect_hf_dir(tiny_hf_dir)
    assert info["exists"] and info["valid"] and info["supported"]
    assert info["model_type"] == "llama"
    assert info["gguf_architecture"] == "llama"
    assert info["tensor_count"] == 20  # embed + 2 layer x 9 tensori + norm finale
    assert info["parameter_count"] > 0
    assert info["has_tokenizer"] and info["has_safetensors"] and info["has_chat_template"]
    assert info["errors"] == []

    missing = inspect_hf_dir(tiny_hf_dir / "non-esiste")
    assert not missing["exists"] and not missing["valid"]


def test_convert_f32_matches_original_weights(tiny_hf_dir: Path, tmp_path: Path):
    out = tmp_path / "modello-f32.gguf"
    messages: list[str] = []
    res = convert_hf_to_gguf(tiny_hf_dir, out, "F32", model_name="Tiny F32", log=messages.append)
    assert out.is_file() and res["output_name"] == "modello-f32.gguf"
    assert res["architecture"] == "llama" and res["outtype"] == "F32"
    assert res["parameter_label"].endswith("K")
    assert any("Tensori da convertire" in m for m in messages)

    st = SafeTensorsFile(tiny_hf_dir / "model.safetensors")
    try:
        with GGUFReader.open(out) as r:
            # metadati essenziali
            assert r.metadata["general.architecture"] == "llama"
            assert r.metadata["general.name"] == "Tiny F32"
            assert r.metadata["general.file_type"] == 0
            assert r.metadata["general.quantization_version"] == 2
            assert r.metadata["llama.context_length"] == 128
            assert r.metadata["llama.embedding_length"] == 64
            assert r.metadata["llama.block_count"] == 2
            assert r.metadata["llama.feed_forward_length"] == 128
            assert r.metadata["llama.attention.head_count"] == 4
            assert r.metadata["llama.attention.head_count_kv"] == 2
            assert r.metadata["llama.rope.dimension_count"] == 16
            assert r.metadata["llama.rope.freq_base"] == pytest.approx(10000.0)
            assert r.metadata["llama.attention.layer_norm_rms_epsilon"] == pytest.approx(1e-6)
            # tokenizer
            assert r.metadata["tokenizer.ggml.model"] == "gpt2"
            assert r.metadata["tokenizer.ggml.pre"] in ("gpt-2", "smollm", "llama-bpe", "default")
            assert len(r.metadata["tokenizer.ggml.tokens"]) == len(r.metadata["tokenizer.ggml.token_type"])
            assert len(r.metadata["tokenizer.ggml.tokens"]) >= 290
            assert len(r.metadata["tokenizer.ggml.merges"]) > 0
            assert r.metadata["tokenizer.ggml.bos_token_id"] == 0
            assert r.metadata["tokenizer.ggml.eos_token_id"] == 0
            assert r.metadata["tokenizer.ggml.unknown_token_id"] == 0
            # chat template letta da chat_template.jinja
            tpl = r.get_chat_template()
            assert tpl and "add_generation_prompt" in tpl and "generation" in tpl

            # mappatura e valori dei tensori
            mapping = {
                "model.embed_tokens.weight": "token_embd.weight",
                "model.norm.weight": "output_norm.weight",
                "model.layers.0.input_layernorm.weight": "blk.0.attn_norm.weight",
                "model.layers.0.self_attn.o_proj.weight": "blk.0.attn_output.weight",
                "model.layers.1.mlp.down_proj.weight": "blk.1.ffn_down.weight",
                "model.layers.0.mlp.gate_proj.weight": "blk.0.ffn_gate.weight",
                "model.layers.1.mlp.up_proj.weight": "blk.1.ffn_up.weight",
                "model.layers.0.post_attention_layernorm.weight": "blk.0.ffn_norm.weight",
            }
            for hf_name, gguf_name in mapping.items():
                original = st.read(hf_name)
                converted = r.read_tensor(gguf_name)
                assert converted.shape == original.shape, gguf_name
                np.testing.assert_allclose(converted, original, rtol=0, atol=1e-6)

            # Q e K subiscono la permutazione RoPE stile llama.cpp (layout split-half -> interleaved)
            def _rope_permute(w: np.ndarray, n_head: int) -> np.ndarray:
                return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)

            for hf_name, gguf_name, n_head in (
                ("model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight", 4),
                ("model.layers.1.self_attn.k_proj.weight", "blk.1.attn_k.weight", 2),
            ):
                original = _rope_permute(st.read(hf_name), n_head)
                converted = r.read_tensor(gguf_name)
                assert converted.shape == original.shape, gguf_name
                np.testing.assert_allclose(converted, original, rtol=0, atol=1e-6)
            # V non viene permutato
            np.testing.assert_allclose(
                r.read_tensor("blk.0.attn_v.weight"),
                st.read("model.layers.0.self_attn.v_proj.weight"), rtol=0, atol=1e-6,
            )
            # embedding condivisi: output.weight omesso (tie_word_embeddings=True)
            assert not any(t.name == "output.weight" for t in r.tensors)
            # numero di tensori: 1 embed + 2 layer x 9 + 1 norm finale = 20
            assert len(r.tensors) == 20
            assert all(t.type_name == "F32" for t in r.tensors)
    finally:
        st.close()


def test_convert_quantized_types(tiny_hf_dir: Path, tmp_path: Path):
    sizes = {}
    for q in ("F32", "F16", "Q8_0", "Q4_0", "BF16"):
        out = tmp_path / f"m-{q}.gguf"
        res = convert_hf_to_gguf(tiny_hf_dir, out, q, model_name="Tiny")
        sizes[q] = out.stat().st_size
        assert res["outtype"] == q
        with GGUFReader.open(out) as r:
            s = r.summary()
            assert s["general"]["quantization"] == q
            types = {t.name: t.type_name for t in r.tensors}
            # norme e bias restano in F32
            assert types["output_norm.weight"] == "F32"
            assert types["blk.0.attn_norm.weight"] == "F32"
            assert types["blk.1.ffn_norm.weight"] == "F32"
            # matrici nel tipo richiesto
            assert types["token_embd.weight"] == q
            assert types["blk.0.attn_q.weight"] == q
            if q == "F16":
                assert s["general"]["file_type"] == 1
            if q == "Q8_0":
                assert s["general"]["file_type"] == 7
                # errore di quantizzazione Q8 molto basso
                st = SafeTensorsFile(tiny_hf_dir / "model.safetensors")
                ref = st.read("model.layers.0.mlp.up_proj.weight")
                st.close()
                got = r.read_tensor("blk.0.ffn_up.weight")
                assert np.abs(got - ref).mean() < 0.01
    assert sizes["Q4_0"] < sizes["Q8_0"] < sizes["F16"] < sizes["F32"]
    assert sizes["BF16"] == pytest.approx(sizes["F16"], rel=0.15)


def test_untied_model_writes_output_weight(tiny_hf_factory, tmp_path: Path):
    d = tiny_hf_factory(tie=False)
    out = tmp_path / "untied.gguf"
    res = convert_hf_to_gguf(d, out, "F32")
    assert res["has_chat_template"] is True
    with GGUFReader.open(out) as r:
        names = [t.name for t in r.tensors]
        assert "output.weight" in names
        assert len(r.tensors) == 21
        st = SafeTensorsFile(d / "model.safetensors")
        np.testing.assert_allclose(r.read_tensor("output.weight"), st.read("lm_head.weight"), atol=1e-6)
        st.close()


def test_sharded_safetensors(tiny_hf_dir: Path, tmp_path: Path):
    from safetensors.numpy import save_file

    pytest.importorskip("safetensors")
    d = tmp_path / "sharded"
    shutil.copytree(tiny_hf_dir, d)
    st = SafeTensorsFile(d / "model.safetensors")
    arrays = {k: st.read(k) for k in st.keys()}
    st.close()
    keys = sorted(arrays.keys())
    half = len(keys) // 2
    s1 = {k: arrays[k] for k in keys[:half]}
    s2 = {k: arrays[k] for k in keys[half:]}
    save_file(s1, str(d / "model-00001-of-00002.safetensors"))
    save_file(s2, str(d / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (d / "model.safetensors").unlink()

    out = tmp_path / "sharded.gguf"
    res = convert_hf_to_gguf(d, out, "F32", model_name="Sharded")
    assert res["tensor_count"] == 20
    with GGUFReader.open(out) as r:
        np.testing.assert_allclose(r.read_tensor("token_embd.weight"), arrays["model.embed_tokens.weight"], atol=1e-6)
        np.testing.assert_allclose(r.read_tensor("blk.1.ffn_down.weight"), arrays["model.layers.1.mlp.down_proj.weight"], atol=1e-6)


def test_unsupported_architecture_and_missing_files(tmp_path: Path):
    bad = tmp_path / "bad-model"
    bad.mkdir()
    (bad / "config.json").write_text(json.dumps({"model_type": "architettura_inesistente", "architectures": ["UnknownForCausalLM"]}))
    info = inspect_hf_dir(bad)
    assert not info["valid"] and not info["supported"]
    assert info["errors"]
    with pytest.raises(HFConvertError):
        convert_hf_to_gguf(bad, tmp_path / "x.gguf")

    # un'architettura transformer in precedenza rifiutata (GPT-NeoX) ora e' supportata
    gptneox = tmp_path / "gpt-neox"
    gptneox.mkdir()
    (gptneox / "config.json").write_text(json.dumps({
        "model_type": "gpt_neox", "architectures": ["GPTNeoXForCausalLM"],
        "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
        "intermediate_size": 128, "max_position_embeddings": 128, "vocab_size": 320,
    }))
    info2 = inspect_hf_dir(gptneox)
    assert info2["supported"] and info2["gguf_architecture"] == "gptneox"

    # cartella senza tokenizer.json
    no_tok = tmp_path / "no-tok"
    no_tok.mkdir()
    (no_tok / "config.json").write_text(json.dumps({
        "model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 100,
    }))
    info = inspect_hf_dir(no_tok)
    assert not info["valid"]
    assert any("tokenizer" in e.lower() for e in info["errors"])

    # output non valido / quantizzazione sconosciuta
    with pytest.raises(HFConvertError):
        convert_hf_to_gguf(tmp_path / "inesistente", tmp_path / "x.gguf")
