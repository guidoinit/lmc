"""Test di dataset, tokenizzazione con masking, addestramento tiny/LoRA e job."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from lmc.jobs import JobContext, jobs
from lmc.training import (
    DEFAULT_TINY_CORPUS,
    TINY_CHAT_TEMPLATE,
    BatchStream,
    DatasetError,
    job_train,
    normalize_example,
    parse_dataset_strict,
    render_chatml,
    tokenize_example,
    validate_dataset,
)


def _wait(job, timeout: float = 120.0):
    t = time.time()
    while job.status in ("queued", "running") and time.time() - t < timeout:
        time.sleep(0.2)
    return job


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def test_normalize_example_formats():
    msgs = normalize_example({"messages": [{"role": "user", "content": "ciao"}, {"role": "assistant", "content": "ehi"}]})
    assert msgs["messages"][1]["content"] == "ehi"

    pr = normalize_example({"prompt": "domanda", "response": "risposta", "system": "sys"})
    assert [m["role"] for m in pr["messages"]] == ["system", "user", "assistant"]

    alp = normalize_example({"instruction": "Traduci", "input": "casa", "output": "house"})
    assert alp["messages"][0]["content"] == "Traduci\n\ncasa"

    sg = normalize_example({"conversations": [{"from": "human", "value": "ciao"}, {"from": "gpt", "value": "salve"}]})
    assert sg["messages"] == [{"role": "user", "content": "ciao"}, {"role": "assistant", "content": "salve"}]

    assert normalize_example({"text": "solo testo"}) == {"text": "solo testo"}

    with pytest.raises(DatasetError):
        normalize_example({"messages": [{"role": "user", "content": "senza risposta"}]})
    with pytest.raises(DatasetError):
        normalize_example({"messages": [{"role": "boss", "content": "x"}, {"role": "assistant", "content": "y"}]})
    with pytest.raises(DatasetError):
        normalize_example({"foo": "bar"})
    with pytest.raises(DatasetError):
        normalize_example("stringa")


def test_validate_dataset_stats_and_errors():
    text = "\n".join([
        json.dumps({"messages": [{"role": "user", "content": "ciao"}, {"role": "assistant", "content": "ehi"}]}),
        "",
        json.dumps({"prompt": "p", "response": "r"}),
        json.dumps({"text": "documento di testo"}),
        "{non json",
        json.dumps({"messages": [{"role": "user", "content": "manca assistente"}]}),
    ])
    stats = validate_dataset(text)
    assert stats["examples"] == 3 and stats["valid_examples"] == 3
    assert stats["chat_examples"] == 2 and stats["text_examples"] == 1
    assert stats["errors"] == 2
    assert {e["line"] for e in stats["error_details"]} == {5, 6}
    assert stats["roles"]["assistant"] == 2
    assert stats["approx_tokens"] > 0
    assert len(stats["previews"]) == 3
    assert stats["ok"] is False

    good = "\n".join([json.dumps({"prompt": "a", "response": "b"})] * 3)
    gs = validate_dataset(good)
    assert gs["ok"] is True and gs["examples"] == 3

    with pytest.raises(DatasetError, match="Riga 4"):
        parse_dataset_strict(good + "\n{rotto")
    with pytest.raises(DatasetError):
        parse_dataset_strict("   ")


# ----------------------------------------------------------------------------
# Tokenizzazione e masking
# ----------------------------------------------------------------------------
def _tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    texts = ["Ciao come stai?", "Sto bene grazie!", "Il gatto dorme sul divano.", "GGUF è un formato."] * 20
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), min_frequency=1,
    ))
    return PreTrainedTokenizerFast(
        tokenizer_object=bpe, eos_token="<|endoftext|>", bos_token="<|endoftext|>",
        unk_token="<|endoftext|>", chat_template=TINY_CHAT_TEMPLATE,
    )


def test_tokenize_example_masks_prompt():
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    tok = _tiny_tokenizer()
    ex = {"messages": [{"role": "user", "content": "Ciao come stai?"}, {"role": "assistant", "content": "Sto bene grazie!"}]}
    out = tokenize_example(ex, tok, max_seq_len=128, mask_prompt=True)
    assert out is not None
    ids, labels = out["input_ids"], out["labels"]
    assert len(ids) == len(labels) and 2 <= len(ids) <= 128
    # i token del prompt utente sono mascherati (-100), quelli della risposta no
    text_user = tok.decode([i for i, l in zip(ids, labels) if l == -100])
    text_assistant = tok.decode([i for i, l in zip(ids, labels) if l != -100])
    assert "Ciao come stai?" in text_user
    assert "Sto bene grazie!" in text_assistant
    assert "Sto bene grazie!" not in text_user.replace("<|im_start|>assistant", "")
    # senza masking tutte le label sono attive
    out2 = tokenize_example(ex, tok, max_seq_len=128, mask_prompt=False)
    assert out2["labels"] == out2["input_ids"]
    # troncamento
    out3 = tokenize_example(ex, tok, max_seq_len=8, mask_prompt=False)
    assert len(out3["input_ids"]) == 8
    # esempio di solo testo: aggiunge eos
    out4 = tokenize_example({"text": "Ciao come stai?"}, tok, max_seq_len=64)
    assert out4["input_ids"][-1] == tok.eos_token_id and out4["labels"] == out4["input_ids"]


def test_batch_stream_shapes():
    samples = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"input_ids": [4, 5, 6, 7, 8], "labels": [4, 5, 6, 7, 8]},
    ]
    stream = BatchStream(samples, batch_size=2, pad_id=0, seed=1)
    ids, labels, attn = stream.next()
    assert ids.shape == (2, 5) and labels.shape == (2, 5) and attn.shape == (2, 5)
    assert (labels[:, 0] >= 0).sum() == 1  # solo il secondo campione ha label attiva in posizione 0
    assert sorted(attn.sum(dim=1).tolist()) == [3, 5]  # lunghezze reali dei due campioni
    assert (labels[attn == 0] == -100).all()  # il padding e' mascherato


def _sample_dataset() -> str:
    return "\n".join(json.dumps(x, ensure_ascii=False) for x in [
        {"messages": [{"role": "user", "content": "Che cos'è GGUF?"}, {"role": "assistant", "content": "GGUF è il formato usato da Ollama e LM Studio."}]},
        {"messages": [{"role": "user", "content": "Scrivi un saluto."}, {"role": "assistant", "content": "Ciao! Come posso aiutarti oggi?"}]},
        {"messages": [{"role": "user", "content": "Come stai?"}, {"role": "assistant", "content": "Sto bene, grazie!"}]},
    ])


# ----------------------------------------------------------------------------
# Job di addestramento
# ----------------------------------------------------------------------------
def test_tiny_training_and_conversion(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    req = {
        "mode": "tiny", "output_name": "test-tiny", "dataset_text": _sample_dataset(),
        "corpus": DEFAULT_TINY_CORPUS, "vocab_size": 400, "max_steps": 25, "batch_size": 4,
        "hidden_size": 64, "layers": 2, "heads": 4, "kv_heads": 2, "max_seq_len": 64,
        "lr": 0.005, "seed": 1,
    }
    job = _wait(jobs.create_job("train", "test tiny", lambda ctx: job_train(ctx, req)))
    assert job.status == "completed", job.error
    r = job.result
    assert r["mode"] == "tiny" and r["steps"] == 25
    assert r["final_loss"] < r["first_loss"]
    hf_dir = Path(r["hf_model_dir"])
    assert (hf_dir / "config.json").is_file() and (hf_dir / "model.safetensors").is_file()
    assert (hf_dir / "tokenizer.json").is_file()
    # lmc_meta.json indica il pre-tokenizer corretto per la conversione
    assert json.loads((hf_dir / "lmc_meta.json").read_text())["pre_type"] == "gpt-2"
    assert (Path(r["run_dir"]) / "training.json").is_file()

    # conversione in GGUF: il pre-tokenizer viene dedotto automaticamente
    from lmc.gguf import GGUFReader
    from lmc.hf_convert import convert_hf_to_gguf

    out = tmp_path / "tiny.gguf"
    conv = convert_hf_to_gguf(hf_dir, out, "Q8_0")
    assert conv["pre_type"] == "gpt-2" and conv["architecture"] == "llama"
    with GGUFReader.open(out) as rr:
        s = rr.summary()
        assert s["general"]["quantization"] == "Q8_0"
        assert s["tokenizer"]["model"] == "gpt2"
        assert s["tokenizer"]["has_chat_template"] is True
        assert s["architecture"]["context_length"] == 64


def test_lora_training_job(tiny_hf_dir: Path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    req = {
        "mode": "lora", "output_name": "test-lora", "base_model": str(tiny_hf_dir),
        "dataset_text": _sample_dataset(), "max_steps": 4, "batch_size": 1, "grad_accum": 1,
        "max_seq_len": 64, "lr": 0.005, "lora_r": 8, "device": "cpu", "seed": 3,
    }
    job = _wait(jobs.create_job("train", "test lora", lambda ctx: job_train(ctx, req)))
    assert job.status == "completed", job.error
    r = job.result
    assert r["mode"] == "lora" and r["steps"] == 4
    assert r["trainable_params"] > 0 and r["trainable_params"] < r["total_params"]
    assert r["merge_error"] is None and r["convertible"] is True
    hf_dir = Path(r["hf_model_dir"])
    assert (hf_dir / "config.json").is_file() and (hf_dir / "model.safetensors").is_file()
    assert (Path(r["adapter_dir"]) / "adapter_config.json").is_file()
    assert r["final_loss"] == pytest.approx(sum(r["losses"][-4:]) / 4, abs=1e-3)


def test_job_cancel_tiny():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    req = {
        "mode": "tiny", "output_name": "test-cancel", "dataset_text": _sample_dataset(),
        "corpus": DEFAULT_TINY_CORPUS, "vocab_size": 350, "max_steps": 5000, "batch_size": 8,
        "hidden_size": 128, "layers": 4, "heads": 4, "kv_heads": 2, "max_seq_len": 128, "lr": 0.003,
    }
    job = jobs.create_job("train", "test cancel", lambda ctx: job_train(ctx, req))
    t = time.time()
    while job.status == "queued" and time.time() - t < 15:
        time.sleep(0.1)
    assert jobs.cancel(job.id) or job.status not in ("queued", "running")
    _wait(job, timeout=30)
    assert job.status == "cancelled"
    assert "annullato" in (job.error or "").lower()
