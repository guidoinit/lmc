"""Test delle nuove architetture transformer (HF -> GGUF) e dei tokenizer.

I modelli sono sintetici e minuscoli (costruiti con NumPy/safetensors): i test non
richiedono torch e girano in pochi decimi di secondo.
"""
from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from lmc.gguf import GGUFReader
from lmc.hf_convert import HFConvertError, convert_hf_to_gguf, inspect_hf_dir, supported_summary

safetensors_numpy = pytest.importorskip("safetensors.numpy")


# ----------------------------------------------------------------------------
# Helper: file modello sintetici
# ----------------------------------------------------------------------------
def _save(d: Path, tensors: dict[str, np.ndarray]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    safetensors_numpy.save_file({k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()}, str(d / "model.safetensors"))


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj), encoding="utf-8")


def _bpe_tokenizer(d: Path, n_vocab: int) -> None:
    """Tokenizer BPE byte-level minimale (8 token: <|endoftext|> + t1..t7)."""
    d.mkdir(parents=True, exist_ok=True)
    vocab = {"<|endoftext|>": 0}
    for i in range(1, n_vocab):
        vocab[f"t{i}"] = i
    tok_json = {
        "version": "1.0",
        "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": True, "normalized": False}],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": ["t1 t2"]},
    }
    _write_json(d / "tokenizer.json", tok_json)
    _write_json(d / "tokenizer_config.json", {
        "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>",
        "add_bos_token": False, "add_eos_token": False,
        "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
    })


def _spm_unigram_tokenizer(d: Path) -> None:
    """Tokenizer SentencePiece Unigram minimale dentro tokenizer.json (senza tokenizer.model)."""
    d.mkdir(parents=True, exist_ok=True)
    pieces = [
        ["<pad>", 0.0], ["<eos>", 0.0], ["<bos>", 0.0], ["<unk>", 0.0],
        ["<0x00>", 0.0], ["▁Ciao", -1.0], ["▁a", -2.0], ["▁b", -3.0],
    ]
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": True, "normalized": False},
            {"id": 1, "content": "<eos>", "special": True, "normalized": False},
            {"id": 2, "content": "<bos>", "special": True, "normalized": False},
            {"id": 3, "content": "<unk>", "special": True, "normalized": False},
            {"id": 7, "content": "<start_of_turn>", "special": False, "normalized": False},
        ],
        "model": {"type": "Unigram", "unk_id": 3, "vocab": pieces},
        "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]},
    }
    _write_json(d / "tokenizer.json", tok_json)
    _write_json(d / "tokenizer_config.json", {
        "bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>",
        "add_bos_token": True, "add_eos_token": False, "chat_template": "{{ messages }}",
    })


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_len(field: int, payload: bytes) -> bytes:
    return _pb_varint((field << 3) | 2) + _pb_varint(len(payload)) + payload


def _write_spm_model_file(d: Path, pieces: list[tuple[str, float, int]]) -> None:
    """Scrive un tokenizer.model protobuf (SentencePiece ModelProto) minimale."""
    d.mkdir(parents=True, exist_ok=True)
    msg = bytearray()
    for piece, score, ptype in pieces:
        pb = _pb_len(1, piece.encode("utf-8"))
        pb += _pb_varint((2 << 3) | 5) + struct.pack("<f", float(score))
        pb += _pb_varint((3 << 3) | 0) + _pb_varint(ptype)
        msg += _pb_len(1, pb)
    # NormalizerSpec: add_dummy_prefix=False (field 3), remove_extra_whitespaces=False (field 4)
    norm = _pb_varint((3 << 3) | 0) + _pb_varint(0) + _pb_varint((4 << 3) | 0) + _pb_varint(0)
    msg += _pb_len(3, norm)
    (d / "tokenizer.model").write_bytes(bytes(msg))


# ----------------------------------------------------------------------------
# GPT-2: trasposizione Conv1D, output condiviso omesso
# ----------------------------------------------------------------------------
def test_gpt2_transpose_and_metadata(tmp_path: Path):
    d = tmp_path / "gpt2"
    n_vocab, hidden, n_pos, n_head = 8, 8, 16, 2
    _bpe_tokenizer(d, n_vocab)
    rng = np.random.default_rng(0)
    c_attn_in = rng.standard_normal((hidden, 3 * hidden)).astype(np.float32)   # Conv1D: [in, out]
    c_proj_in = rng.standard_normal((hidden, hidden)).astype(np.float32)
    c_fc_in = rng.standard_normal((hidden, 4 * hidden)).astype(np.float32)
    c_proj2_in = rng.standard_normal((4 * hidden, hidden)).astype(np.float32)
    tensors = {
        "transformer.wte.weight": rng.standard_normal((n_vocab, hidden)),
        "transformer.wpe.weight": rng.standard_normal((n_pos, hidden)),
        "transformer.ln_f.weight": np.ones(hidden), "transformer.ln_f.bias": np.zeros(hidden),
        "transformer.h.0.ln_1.weight": np.ones(hidden), "transformer.h.0.ln_1.bias": np.zeros(hidden),
        "transformer.h.0.ln_2.weight": np.ones(hidden), "transformer.h.0.ln_2.bias": np.zeros(hidden),
        "transformer.h.0.attn.c_attn.weight": c_attn_in, "transformer.h.0.attn.c_attn.bias": rng.standard_normal(3 * hidden),
        "transformer.h.0.attn.c_proj.weight": c_proj_in, "transformer.h.0.attn.c_proj.bias": rng.standard_normal(hidden),
        "transformer.h.0.mlp.c_fc.weight": c_fc_in, "transformer.h.0.mlp.c_fc.bias": rng.standard_normal(4 * hidden),
        "transformer.h.0.mlp.c_proj.weight": c_proj2_in, "transformer.h.0.mlp.c_proj.bias": rng.standard_normal(hidden),
    }
    _save(d, tensors)
    _write_json(d / "config.json", {
        "model_type": "gpt2", "architectures": ["GPT2LMHeadModel"], "vocab_size": n_vocab,
        "n_positions": n_pos, "n_ctx": n_pos, "n_embd": hidden, "n_layer": 1, "n_head": n_head,
        "layer_norm_epsilon": 1e-5, "tie_word_embeddings": True, "bos_token_id": 0, "eos_token_id": 0,
    })
    info = inspect_hf_dir(d)
    assert info["supported"] and info["valid"] and info["gguf_architecture"] == "gpt2"

    out = tmp_path / "gpt2.gguf"
    res = convert_hf_to_gguf(d, out, "F32")
    assert res["architecture"] == "gpt2" and res["pre_type"] == "gpt-2" and res["tokenizer_model"] == "gpt2"
    with GGUFReader.open(out) as r:
        md = r.metadata
        assert md["gpt2.block_count"] == 1
        assert md["gpt2.context_length"] == n_pos
        assert md["gpt2.embedding_length"] == hidden
        assert md["gpt2.feed_forward_length"] == 4 * hidden
        assert md["gpt2.attention.head_count"] == n_head
        assert md["gpt2.attention.layer_norm_epsilon"] == pytest.approx(1e-5)
        # Conv1D [in, out] -> [out, in]
        np.testing.assert_allclose(r.read_tensor("blk.0.attn_qkv.weight"), c_attn_in.T, atol=1e-6)
        np.testing.assert_allclose(r.read_tensor("blk.0.ffn_up.weight"), c_fc_in.T, atol=1e-6)
        np.testing.assert_allclose(r.read_tensor("blk.0.ffn_down.weight"), c_proj2_in.T, atol=1e-6)
        # i bias non vengono trasposti
        np.testing.assert_allclose(r.read_tensor("blk.0.attn_qkv.bias"), tensors["transformer.h.0.attn.c_attn.bias"], atol=1e-6)
        assert r.metadata["position_embd.weight"] if "position_embd.weight" in r.metadata else True
        np.testing.assert_allclose(r.read_tensor("position_embd.weight"), tensors["transformer.wpe.weight"], atol=1e-6)
        # embedding condivisi: niente output.weight
        names = {t.name for t in r.tensors}
        assert "output.weight" not in names
        assert len(r.tensors) == 16


# ----------------------------------------------------------------------------
# BLOOM: QKV riordinato + nomi senza prefisso "transformer."
# ----------------------------------------------------------------------------
def test_bloom_reorders_qkv_and_supports_prefixless_names(tmp_path: Path):
    d = tmp_path / "bloom"
    n_vocab, hidden, n_head = 8, 8, 2
    _bpe_tokenizer(d, n_vocab)
    rng = np.random.default_rng(1)
    qkv_w = np.arange(3 * hidden * hidden, dtype=np.float32).reshape(3 * hidden, hidden)
    qkv_b = np.arange(3 * hidden, dtype=np.float32)
    tensors = {
        "word_embeddings.weight": rng.standard_normal((n_vocab, hidden)),
        "word_embeddings_layernorm.weight": np.ones(hidden), "word_embeddings_layernorm.bias": np.zeros(hidden),
        "ln_f.weight": np.ones(hidden), "ln_f.bias": np.zeros(hidden),
        "h.0.input_layernorm.weight": np.ones(hidden), "h.0.input_layernorm.bias": np.zeros(hidden),
        "h.0.post_attention_layernorm.weight": np.ones(hidden), "h.0.post_attention_layernorm.bias": np.zeros(hidden),
        "h.0.self_attention.query_key_value.weight": qkv_w, "h.0.self_attention.query_key_value.bias": qkv_b,
        "h.0.self_attention.dense.weight": rng.standard_normal((hidden, hidden)), "h.0.self_attention.dense.bias": np.zeros(hidden),
        "h.0.mlp.dense_h_to_4h.weight": rng.standard_normal((4 * hidden, hidden)), "h.0.mlp.dense_h_to_4h.bias": np.zeros(4 * hidden),
        "h.0.mlp.dense_4h_to_h.weight": rng.standard_normal((hidden, 4 * hidden)), "h.0.mlp.dense_4h_to_h.bias": np.zeros(hidden),
    }
    _save(d, tensors)
    _write_json(d / "config.json", {
        "model_type": "bloom", "architectures": ["BloomForCausalLM"], "vocab_size": n_vocab,
        "hidden_size": hidden, "n_layer": 1, "n_head": n_head, "layer_norm_epsilon": 1e-5,
        "tie_word_embeddings": True,
    })
    out = tmp_path / "bloom.gguf"
    res = convert_hf_to_gguf(d, out, "F32")
    assert res["architecture"] == "bloom" and res["pre_type"] == "bloom"
    # atteso: [tutti i Q, tutti i K, tutti i V]
    x = qkv_w.reshape(3 * hidden, hidden).reshape(n_head, 3, hidden // n_head, hidden)
    qkv_w_out = np.concatenate([x[:, 0], x[:, 1], x[:, 2]], axis=0).reshape(qkv_w.shape)
    xb = qkv_b.reshape(n_head, 3, hidden // n_head)
    qkv_b_out = np.concatenate([xb[:, 0], xb[:, 1], xb[:, 2]], axis=0).reshape(qkv_b.shape)
    with GGUFReader.open(out) as r:
        assert r.metadata["bloom.block_count"] == 1
        assert r.metadata["bloom.attention.head_count"] == n_head
        assert r.metadata["bloom.attention.head_count_kv"] == n_head
        assert "bloom.attention.layer_norm_epsilon" in r.metadata
        np.testing.assert_allclose(r.read_tensor("blk.0.attn_qkv.weight"), qkv_w_out, atol=1e-6)
        np.testing.assert_allclose(r.read_tensor("blk.0.attn_qkv.bias"), qkv_b_out, atol=1e-6)
        names = {t.name for t in r.tensors}
        assert {"token_embd_norm.weight", "token_embd_norm.bias", "token_embd.weight", "output_norm.weight"} <= names


# ----------------------------------------------------------------------------
# Phi-3: tensori fusi (qkv_proj / gate_up_proj) e variante separata
# ----------------------------------------------------------------------------
def _phi3_dir(d: Path, fused: bool) -> tuple[Path, dict[str, np.ndarray]]:
    n_vocab, hidden, inter, n_head, n_kv = 8, 8, 16, 2, 1
    head_dim = hidden // n_head
    _bpe_tokenizer(d, n_vocab)
    rng = np.random.default_rng(2)
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.standard_normal((n_vocab, hidden)),
        "model.norm.weight": np.ones(hidden),
        "lm_head.weight": rng.standard_normal((n_vocab, hidden)),
        "model.layers.0.input_layernorm.weight": np.ones(hidden),
        "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((hidden, hidden)),
        "model.layers.0.post_attention_layernorm.weight": np.ones(hidden),
        "model.layers.0.mlp.down_proj.weight": rng.standard_normal((hidden, inter)),
    }
    if fused:
        tensors["model.layers.0.self_attn.qkv_proj.weight"] = rng.standard_normal(((n_head + 2 * n_kv) * head_dim, hidden))
        tensors["model.layers.0.mlp.gate_up_proj.weight"] = rng.standard_normal((2 * inter, hidden))
    else:
        tensors["model.layers.0.self_attn.q_proj.weight"] = rng.standard_normal((n_head * head_dim, hidden))
        tensors["model.layers.0.self_attn.k_proj.weight"] = rng.standard_normal((n_kv * head_dim, hidden))
        tensors["model.layers.0.self_attn.v_proj.weight"] = rng.standard_normal((n_kv * head_dim, hidden))
        tensors["model.layers.0.mlp.gate_proj.weight"] = rng.standard_normal((inter, hidden))
        tensors["model.layers.0.mlp.up_proj.weight"] = rng.standard_normal((inter, hidden))
    _save(d, tensors)
    _write_json(d / "config.json", {
        "model_type": "phi3", "architectures": ["Phi3ForCausalLM"], "vocab_size": n_vocab,
        "hidden_size": hidden, "intermediate_size": inter, "num_hidden_layers": 1,
        "num_attention_heads": n_head, "num_key_value_heads": n_kv, "max_position_embeddings": 32,
        "original_max_position_embeddings": 32, "rms_norm_eps": 1e-5, "sliding_window": 16,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "tie_word_embeddings": False,
    })
    return d, tensors


def test_phi3_fused_tensors(tmp_path: Path):
    d, t = _phi3_dir(tmp_path / "phi3-fused", fused=True)
    out = tmp_path / "phi3-fused.gguf"
    res = convert_hf_to_gguf(d, out, "F32")
    assert res["architecture"] == "phi3"
    with GGUFReader.open(out) as r:
        md = r.metadata
        assert md["phi3.attention.head_count"] == 2
        assert md["phi3.attention.head_count_kv"] == 1
        assert md["phi3.attention.layer_norm_rms_epsilon"] == pytest.approx(1e-5)
        assert md["phi3.rope.dimension_count"] == 4
        assert md["phi3.rope.freq_base"] == pytest.approx(10000.0)
        assert md["phi3.rope.scaling.original_context_length"] == 32
        assert md["phi3.attention.sliding_window"] == 16
        np.testing.assert_allclose(r.read_tensor("blk.0.attn_qkv.weight"), t["model.layers.0.self_attn.qkv_proj.weight"], atol=1e-6)
        np.testing.assert_allclose(r.read_tensor("blk.0.ffn_up.weight"), t["model.layers.0.mlp.gate_up_proj.weight"], atol=1e-6)
        assert "blk.0.ffn_gate.weight" not in {x.name for x in r.tensors}


def test_phi3_separate_tensors_are_fused(tmp_path: Path):
    d, t = _phi3_dir(tmp_path / "phi3-sep", fused=False)
    out = tmp_path / "phi3-sep.gguf"
    convert_hf_to_gguf(d, out, "F32")
    qkv = np.concatenate([
        t["model.layers.0.self_attn.q_proj.weight"], t["model.layers.0.self_attn.k_proj.weight"],
        t["model.layers.0.self_attn.v_proj.weight"],
    ], axis=0)
    gate_up = np.concatenate([t["model.layers.0.mlp.gate_proj.weight"], t["model.layers.0.mlp.up_proj.weight"]], axis=0)
    with GGUFReader.open(out) as r:
        np.testing.assert_allclose(r.read_tensor("blk.0.attn_qkv.weight"), qkv, atol=1e-6)
        np.testing.assert_allclose(r.read_tensor("blk.0.ffn_up.weight"), gate_up, atol=1e-6)


# ----------------------------------------------------------------------------
# Gemma: norme +1, tokenizer SentencePiece (Unigram) da tokenizer.json
# ----------------------------------------------------------------------------
def test_gemma_norm_shift_and_spm_tokenizer(tmp_path: Path):
    d = tmp_path / "gemma"
    n_vocab, hidden, inter, n_head, n_kv, head_dim = 8, 8, 16, 2, 1, 4
    _spm_unigram_tokenizer(d)
    rng = np.random.default_rng(3)
    input_ln = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8], dtype=np.float32)
    post_ln = np.array([-0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8], dtype=np.float32)
    final_ln = np.array([0.2, 0.2, -0.1, 0.0, 0.3, -0.4, 0.5, 0.6], dtype=np.float32)
    tensors = {
        "model.embed_tokens.weight": rng.standard_normal((n_vocab, hidden)),
        "model.norm.weight": final_ln,
        "model.layers.0.input_layernorm.weight": input_ln,
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((n_head * head_dim, hidden)),
        "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((n_kv * head_dim, hidden)),
        "model.layers.0.self_attn.v_proj.weight": rng.standard_normal((n_kv * head_dim, hidden)),
        "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((hidden, hidden)),
        "model.layers.0.post_attention_layernorm.weight": post_ln,
        "model.layers.0.mlp.gate_proj.weight": rng.standard_normal((inter, hidden)),
        "model.layers.0.mlp.up_proj.weight": rng.standard_normal((inter, hidden)),
        "model.layers.0.mlp.down_proj.weight": rng.standard_normal((hidden, inter)),
    }
    _save(d, tensors)
    _write_json(d / "config.json", {
        "model_type": "gemma", "architectures": ["GemmaForCausalLM"], "vocab_size": n_vocab,
        "hidden_size": hidden, "intermediate_size": inter, "num_hidden_layers": 1,
        "num_attention_heads": n_head, "num_key_value_heads": n_kv, "head_dim": head_dim,
        "max_position_embeddings": 32, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    })
    out = tmp_path / "gemma.gguf"
    res = convert_hf_to_gguf(d, out, "F32")
    assert res["architecture"] == "gemma" and res["tokenizer_model"] == "llama" and res["pre_type"] == "default"
    with GGUFReader.open(out) as r:
        md = r.metadata
        assert md["tokenizer.ggml.model"] == "llama"
        assert md["tokenizer.ggml.pre"] == "default"
        assert len(md["tokenizer.ggml.tokens"]) == n_vocab
        assert len(md["tokenizer.ggml.scores"]) == n_vocab
        assert md["tokenizer.ggml.scores"][5] == pytest.approx(-1.0)
        assert md["tokenizer.ggml.tokens"][:5] == ["<pad>", "<eos>", "<bos>", "<unk>", "<0x00>"]
        assert md["tokenizer.ggml.token_type"][0] == 3          # CONTROL
        assert md["tokenizer.ggml.token_type"][4] == 6          # BYTE
        assert md["tokenizer.ggml.token_type"][5] == 1          # NORMAL
        assert md["tokenizer.ggml.bos_token_id"] == 2
        assert md["tokenizer.ggml.eos_token_id"] == 1
        assert md["tokenizer.ggml.add_space_prefix"] is False
        assert md["gemma.attention.key_length"] == head_dim
        assert md["gemma.attention.value_length"] == head_dim
        assert md["gemma.rope.freq_base"] == pytest.approx(10000.0)
        assert md["gemma.attention.layer_norm_rms_epsilon"] == pytest.approx(1e-6)
        # le norme Gemma sono salvate come weight + 1
        np.testing.assert_allclose(r.read_tensor("blk.0.attn_norm.weight"), input_ln + 1.0, atol=1e-6)
        np.testing.assert_allclose(r.read_tensor("blk.0.ffn_norm.weight"), post_ln + 1.0, atol=1e-6)
        np.testing.assert_allclose(r.read_tensor("output_norm.weight"), final_ln + 1.0, atol=1e-6)
        # Q/K/V non vengono ne' permutati ne' fusi
        np.testing.assert_allclose(r.read_tensor("blk.0.attn_q.weight"), tensors["model.layers.0.self_attn.q_proj.weight"], atol=1e-6)
        assert "output.weight" not in {t.name for t in r.tensors}


# ----------------------------------------------------------------------------
# Mixtral e Qwen3-MoE: esperti impilati e metadati MoE
# ----------------------------------------------------------------------------
def _moe_tensors(rng: np.random.Generator, n_vocab: int, hidden: int, inter: int, n_heads: int, n_kv: int,
                 head_dim: int, n_experts: int, expert_prefix: str, wnames: tuple[str, str, str]) -> dict[str, np.ndarray]:
    g_name, u_name, d_name = wnames
    t: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.standard_normal((n_vocab, hidden)),
        "model.norm.weight": np.ones(hidden),
        "lm_head.weight": rng.standard_normal((n_vocab, hidden)),
        "model.layers.0.input_layernorm.weight": np.ones(hidden),
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((n_heads * head_dim, hidden)),
        "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((n_kv * head_dim, hidden)),
        "model.layers.0.self_attn.v_proj.weight": rng.standard_normal((n_kv * head_dim, hidden)),
        "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((hidden, hidden)),
        "model.layers.0.post_attention_layernorm.weight": np.ones(hidden),
        "model.layers.0.mlp.gate.weight": rng.standard_normal((n_experts, hidden)),
    }
    for e in range(n_experts):
        t[f"{expert_prefix}.{e}.{g_name}.weight"] = rng.standard_normal((inter, hidden))
        t[f"{expert_prefix}.{e}.{u_name}.weight"] = rng.standard_normal((inter, hidden))
        t[f"{expert_prefix}.{e}.{d_name}.weight"] = rng.standard_normal((hidden, inter))
    return t


def test_qwen3_moe_stacks_experts(tmp_path: Path):
    d = tmp_path / "qwen3moe"
    n_vocab, hidden, inter, n_heads, n_kv, head_dim, n_experts = 8, 8, 12, 2, 1, 4, 2
    _bpe_tokenizer(d, n_vocab)
    rng = np.random.default_rng(4)
    t = _moe_tensors(rng, n_vocab, hidden, inter, n_heads, n_kv, head_dim, n_experts,
                     "model.layers.0.mlp.experts", ("gate_proj", "up_proj", "down_proj"))
    t["model.layers.0.self_attn.q_norm.weight"] = np.ones(head_dim)
    t["model.layers.0.self_attn.k_norm.weight"] = np.ones(head_dim)
    _save(d, t)
    _write_json(d / "config.json", {
        "model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"], "vocab_size": n_vocab,
        "hidden_size": hidden, "intermediate_size": 16, "moe_intermediate_size": inter,
        "num_hidden_layers": 1, "num_attention_heads": n_heads, "num_key_value_heads": n_kv,
        "head_dim": head_dim, "max_position_embeddings": 32, "rms_norm_eps": 1e-6,
        "num_experts": n_experts, "num_experts_per_tok": 1, "rope_theta": 10000.0,
        "tie_word_embeddings": False,
    })
    out = tmp_path / "qwen3moe.gguf"
    res = convert_hf_to_gguf(d, out, "F32")
    assert res["architecture"] == "qwen3moe" and res["pre_type"] == "qwen2"
    with GGUFReader.open(out) as r:
        md = r.metadata
        assert md["qwen3moe.expert_count"] == n_experts
        assert md["qwen3moe.expert_used_count"] == 1
        assert md["qwen3moe.expert_feed_forward_length"] == inter
        gate_stack = np.stack([t[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(n_experts)], axis=0)
        up_stack = np.stack([t[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] for e in range(n_experts)], axis=0)
        down_stack = np.stack([t[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(n_experts)], axis=0)
        gate = r.tensor("blk.0.ffn_gate_exps.weight")
        assert gate.shape == (n_experts, inter, hidden)
        np.testing.assert_allclose(r.read_tensor(gate), gate_stack, atol=1e-6)
        assert r.tensor("blk.0.ffn_up_exps.weight").shape == (n_experts, inter, hidden)
        np.testing.assert_allclose(r.read_tensor("blk.0.ffn_up_exps.weight"), up_stack, atol=1e-6)
        assert r.tensor("blk.0.ffn_down_exps.weight").shape == (n_experts, hidden, inter)
        np.testing.assert_allclose(r.read_tensor("blk.0.ffn_down_exps.weight"), down_stack, atol=1e-6)
        np.testing.assert_allclose(r.read_tensor("blk.0.ffn_gate_inp.weight"), t["model.layers.0.mlp.gate.weight"], atol=1e-6)
        names = {x.name for x in r.tensors}
        assert {"blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"} <= names
        assert "blk.0.ffn_gate.weight" not in names


def test_mixtral_uses_llama_arch(tmp_path: Path):
    d = tmp_path / "mixtral"
    n_vocab, hidden, inter, n_heads, n_kv, head_dim, n_experts = 8, 8, 8, 2, 1, 4, 2
    _bpe_tokenizer(d, n_vocab)
    rng = np.random.default_rng(5)
    t = _moe_tensors(rng, n_vocab, hidden, inter, n_heads, n_kv, head_dim, n_experts,
                     "model.layers.0.block_sparse_moe.experts", ("w1", "w3", "w2"))
    t["model.layers.0.block_sparse_moe.gate.weight"] = t.pop("model.layers.0.mlp.gate.weight")
    _save(d, t)
    _write_json(d / "config.json", {
        "model_type": "mixtral", "architectures": ["MixtralForCausalLM"], "vocab_size": n_vocab,
        "hidden_size": hidden, "intermediate_size": inter, "num_hidden_layers": 1,
        "num_attention_heads": n_heads, "num_key_value_heads": n_kv, "head_dim": head_dim,
        "max_position_embeddings": 32, "rms_norm_eps": 1e-5, "num_local_experts": n_experts,
        "num_experts_per_tok": 1, "rope_theta": 1000000.0, "tie_word_embeddings": False,
    })
    out = tmp_path / "mixtral.gguf"
    res = convert_hf_to_gguf(d, out, "F32")
    assert res["architecture"] == "llama"
    with GGUFReader.open(out) as r:
        md = r.metadata
        assert md["general.architecture"] == "llama"
        assert md["llama.expert_count"] == n_experts
        assert md["llama.expert_used_count"] == 1
        assert md["llama.rope.freq_base"] == pytest.approx(1000000.0)
        names = {x.name for x in r.tensors}
        assert {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_inp.weight"} <= names
        assert r.tensor("blk.0.ffn_gate_exps.weight").shape == (n_experts, inter, hidden)
        # Q permutato stile llama.cpp (n_heads = 2)
        q = t["model.layers.0.self_attn.q_proj.weight"]
        q_perm = q.reshape(n_heads, 2, q.shape[0] // n_heads // 2, q.shape[1]).swapaxes(1, 2).reshape(q.shape)
        np.testing.assert_allclose(r.read_tensor("blk.0.attn_q.weight"), q_perm, atol=1e-6)


# ----------------------------------------------------------------------------
# InternLM2: tokenizer.model protobuf con pezzo NUL e override eos <|im_end|>
# ----------------------------------------------------------------------------
def test_internlm2_spm_model_parser_and_tokenizer_defaults(tmp_path: Path):
    d = tmp_path / "internlm2"
    n_vocab, hidden, inter, n_heads, n_kv = 8, 8, 16, 2, 1
    head_dim = hidden // n_heads
    pieces = [
        ("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("</s>", 0.0, 3), ("<pad>", 0.0, 3),
        ("▁Ciao", -1.0, 1), ("\x00", -5.0, 4), ("<|im_end|>", -1000.0, 4), ("▁mondo", -2.0, 1),
    ]
    _write_spm_model_file(d, pieces)
    _write_json(d / "tokenizer_config.json", {
        "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>",
        "added_tokens_decoder": {
            "0": {"content": "<unk>", "special": True},
            "1": {"content": "<s>", "special": True},
            "2": {"content": "</s>", "special": True},
            "3": {"content": "<pad>", "special": True},
            "6": {"content": "<|im_end|>", "special": True},
        },
    })
    rng = np.random.default_rng(6)
    t = {
        "model.tok_embeddings.weight": rng.standard_normal((n_vocab, hidden)),
        "model.norm.weight": np.ones(hidden),
        "output.weight": rng.standard_normal((n_vocab, hidden)),
        "model.layers.0.attention_norm.weight": np.ones(hidden),
        "model.layers.0.ffn_norm.weight": np.ones(hidden),
        "model.layers.0.attention.wqkv.weight": rng.standard_normal(((n_heads + 2 * n_kv) * head_dim, hidden)),
        "model.layers.0.attention.wo.weight": rng.standard_normal((hidden, hidden)),
        "model.layers.0.feed_forward.w1.weight": rng.standard_normal((inter, hidden)),
        "model.layers.0.feed_forward.w2.weight": rng.standard_normal((hidden, inter)),
        "model.layers.0.feed_forward.w3.weight": rng.standard_normal((inter, hidden)),
    }
    _save(d, t)
    _write_json(d / "config.json", {
        "model_type": "internlm2", "architectures": ["InternLM2ForCausalLM"], "vocab_size": n_vocab,
        "hidden_size": hidden, "intermediate_size": inter, "num_hidden_layers": 1,
        "num_attention_heads": n_heads, "num_key_value_heads": n_kv, "max_position_embeddings": 32,
        "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": False,
    })
    out = tmp_path / "internlm2.gguf"
    res = convert_hf_to_gguf(d, out, "F32")
    assert res["architecture"] == "internlm2" and res["tokenizer_model"] == "llama"
    with GGUFReader.open(out) as r:
        md = r.metadata
        assert md["tokenizer.ggml.tokens"][5] == "🐉"            # pezzo NUL sostituito
        assert md["tokenizer.ggml.token_type"][5] == 4            # USER_DEFINED
        assert md["tokenizer.ggml.eos_token_id"] == 6             # <|im_end|> per la chat
        assert md["tokenizer.ggml.unknown_token_id"] == 0
        assert md["tokenizer.ggml.add_space_prefix"] is False
        names = {x.name for x in r.tensors}
        # wqkv fuso viene diviso in Q/K/V (con permutazione RoPE di Q e K)
        assert {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"} <= names
        assert "blk.0.attn_qkv.weight" not in names


# ----------------------------------------------------------------------------
# Registro architetture
# ----------------------------------------------------------------------------
def test_supported_architectures_registry():
    summary = supported_summary()
    archs = {s["arch"] for s in summary}
    assert {"llama", "qwen2", "qwen3", "gpt2", "gptj", "gptneox", "falcon", "bloom", "mpt",
            "phi2", "phi3", "gemma", "gemma2", "gemma3", "stablelm", "olmo", "olmo2",
            "starcoder", "starcoder2", "command-r", "cohere2", "internlm2", "baichuan",
            "xverse", "minicpm", "qwen2moe", "qwen3moe", "bert", "t5"} <= archs
    assert len(summary) >= 25


def test_quantized_conversion_with_new_architectures(tmp_path: Path):
    """Q8_0/Q4_0 funzionano anche con tensori trasformati/impilati."""
    d = tmp_path / "qwen3moe-q"
    n_vocab, hidden, inter, n_heads, n_kv, head_dim, n_experts = 8, 32, 32, 4, 2, 8, 2
    _bpe_tokenizer(d, n_vocab)
    rng = np.random.default_rng(7)
    t = _moe_tensors(rng, n_vocab, hidden, inter, n_heads, n_kv, head_dim, n_experts,
                     "model.layers.0.mlp.experts", ("gate_proj", "up_proj", "down_proj"))
    _save(d, t)
    _write_json(d / "config.json", {
        "model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"], "vocab_size": n_vocab,
        "hidden_size": hidden, "intermediate_size": 32, "moe_intermediate_size": inter,
        "num_hidden_layers": 1, "num_attention_heads": n_heads, "num_key_value_heads": n_kv,
        "head_dim": head_dim, "max_position_embeddings": 32, "rms_norm_eps": 1e-6,
        "num_experts": n_experts, "num_experts_per_tok": 1, "rope_theta": 10000.0,
        "tie_word_embeddings": False,
    })
    out = tmp_path / "qwen3moe-q8.gguf"
    res = convert_hf_to_gguf(d, out, "Q8_0")
    assert res["outtype"] == "Q8_0"
    with GGUFReader.open(out) as r:
        gate_stack = np.stack([t[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(n_experts)], axis=0)
        t_gate = r.tensor("blk.0.ffn_gate_exps.weight")
        assert t_gate.type_name == "Q8_0" and t_gate.shape == (n_experts, inter, hidden)
        got = r.read_tensor(t_gate)
        assert np.abs(got - gate_stack).mean() < 0.01
        assert r.tensor("blk.0.attn_norm.weight").type_name == "F32"
