"""Configurazione condivisa dei test: ambiente isolato (cartelle temporanee) e fixture."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ambiente isolato: nessuna interferenza con LM Studio / Ollama / dati reali dell'utente
_TMP = Path(tempfile.mkdtemp(prefix="lmc-tests-"))
os.environ["LMC_DATA_DIR"] = str(_TMP / "data")
os.environ["LMSTUDIO_MODELS_DIR"] = str(_TMP / "lmstudio-models")
os.environ["OLLAMA_MODELS_DIR"] = str(_TMP / "ollama-models")
os.environ["LMC_MODEL_DIRS"] = ""
os.environ["LMSTUDIO_HOST"] = "http://127.0.0.1:59997"
os.environ["OLLAMA_HOST"] = "http://127.0.0.1:59996"


@pytest.fixture(autouse=True)
def _isolate_backends(monkeypatch):
    """Evita di invocare le CLI reali di LM Studio/Ollama durante i test."""
    from lmc import config, registry

    monkeypatch.setattr(config, "find_lms_cli", lambda: None)
    monkeypatch.setattr(config, "find_ollama_cli", lambda: None)
    registry.invalidate_cache()
    yield
    registry.invalidate_cache()


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    shutil.rmtree(_TMP, ignore_errors=True)


# ----------------------------------------------------------------------------
# Fixture: modello Hugging Face "tiny" (Llama + tokenizer BPE) salvato su disco
# ----------------------------------------------------------------------------
def _build_tiny_hf(target: Path, tie: bool = True, seed: int = 0) -> Path:
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    texts = [
        "Ciao come stai oggi?", "Buongiorno a tutti!", "Il gatto dorme sul divano.",
        "Oggi è una bella giornata e il sole splende.", "GGUF è il formato di Ollama e LM Studio.",
        "Un modello linguistico prevede la parola successiva.", "1 2 3 4 5 6 7 8 9 0",
    ] * 30
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), min_frequency=1,
    ))
    chat_tpl = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
        "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}<|im_end|>\n{% endgeneration %}"
        "{% else %}{{ m['content'] }}<|im_end|>\n{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe, eos_token="<|endoftext|>", bos_token="<|endoftext|>",
        unk_token="<|endoftext|>", chat_template=chat_tpl,
    )
    target.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(target)
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
        tie_word_embeddings=tie, rms_norm_eps=1e-6, rope_theta=10000.0,
    )
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(target)
    return target


@pytest.fixture(scope="session")
def tiny_hf_factory():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    counter = {"n": 0}

    def make(tie: bool = True) -> Path:
        counter["n"] += 1
        d = _TMP / "hf" / f"tiny_{counter['n']}"
        return _build_tiny_hf(d, tie=tie, seed=counter["n"])

    return make


@pytest.fixture(scope="session")
def tiny_hf_dir(tiny_hf_factory) -> Path:
    return tiny_hf_factory(tie=True)
