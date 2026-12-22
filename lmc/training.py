"""Addestramento di modelli: dataset JSONL, fine-tuning LoRA e modello demo da zero.

Due modalita':
  * "lora" -> fine-tuning con LoRA (peft) di un modello causale Hugging Face
              (repo Hub o cartella locale), poi merge e salvataggio in formato HF.
  * "tiny" -> addestra da zero un piccolo modello Llama (tokenizer BPE + pesi)
              su CPU: utile per provare l'intera pipeline senza scaricare nulla.

Il risultato di entrambe e' una cartella Hugging Face convertibile in GGUF con
lmc.hf_convert (e quindi utilizzabile in Ollama / LM Studio).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

from . import config
from .gguf import parse_size_label
from .jobs import JobContext
from .modelfile import sanitize_model_name

SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

TINY_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "<|im_start|>{{ m['role'] }}\n"
    "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}<|im_end|>\n{% endgeneration %}"
    "{% else %}{{ m['content'] }}<|im_end|>\n{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

DEFAULT_TINY_CORPUS = (
    "L' intelligenza artificiale studia come i computer possono imparare dai dati.\n\n"
    "Un modello linguistico prevede la parola successiva in una frase.\n\n"
    "Ollama e LM Studio eseguono modelli in formato GGUF sul computer locale.\n\n"
    "Per addestrare un modello servono dati di qualita' e pazienza.\n\n"
    "Ciao! Come posso aiutarti oggi?\n\n"
    "Buongiorno, sono un assistente virtuale e rispondo in italiano."
)


class DatasetError(ValueError):
    """Errore di validazione del dataset."""


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
_ROLE_ALIASES = {
    "human": "user", "user": "user", "utente": "user",
    "gpt": "assistant", "assistant": "assistant", "bot": "assistant", "assistente": "assistant",
    "system": "system", "sistema": "system",
}


def _norm_messages(msgs: Any) -> list[dict]:
    if not isinstance(msgs, list) or not msgs:
        raise DatasetError("'messages' deve essere una lista non vuota")
    out: list[dict] = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            raise DatasetError(f"messages[{i}] non e' un oggetto")
        raw_role = m.get("role", m.get("from"))
        role = _ROLE_ALIASES.get(str(raw_role).strip().lower()) if raw_role is not None else None
        if role is None:
            raise DatasetError(f"messages[{i}]: ruolo non valido {raw_role!r} (usa system/user/assistant)")
        content = m.get("content", m.get("value"))
        if content is None:
            raise DatasetError(f"messages[{i}]: contenuto mancante")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        out.append({"role": role, "content": content})
    if not any(m["role"] == "assistant" for m in out):
        raise DatasetError("La conversazione deve contenere almeno un messaggio 'assistant'")
    return out


def normalize_example(obj: Any) -> dict:
    """Converte un oggetto JSON in un esempio standard {'messages': ...} o {'text': ...}."""
    if not isinstance(obj, dict):
        raise DatasetError("L'esempio deve essere un oggetto JSON")
    if "messages" in obj:
        return {"messages": _norm_messages(obj["messages"])}
    if "conversations" in obj:  # formato ShareGPT
        return {"messages": _norm_messages(obj["conversations"])}
    if "prompt" in obj and "response" in obj:
        p, r = obj["prompt"], obj["response"]
        if not isinstance(p, str) or not isinstance(r, str):
            raise DatasetError("'prompt' e 'response' devono essere stringhe")
        msgs = [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
        if obj.get("system"):
            msgs.insert(0, {"role": "system", "content": str(obj["system"])})
        return {"messages": msgs}
    if "instruction" in obj and "output" in obj:  # formato Alpaca
        instr, out = str(obj["instruction"]), str(obj["output"])
        inp = str(obj.get("input") or "").strip()
        user = f"{instr}\n\n{inp}" if inp else instr
        msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": out}]
        if obj.get("system"):
            msgs.insert(0, {"role": "system", "content": str(obj["system"])})
        return {"messages": msgs}
    if "text" in obj and isinstance(obj["text"], str) and obj["text"].strip():
        return {"text": obj["text"]}
    raise DatasetError(
        "Formato non riconosciuto. Usa {'messages':[{'role':'user','content':'...'},"
        "{'role':'assistant','content':'...'}]} oppure {'prompt':..., 'response':...} o {'text':...}"
    )


def parse_dataset_strict(text: str) -> list[dict]:
    if not text or not text.strip():
        raise DatasetError("Dataset vuoto")
    examples: list[dict] = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise DatasetError(f"Riga {n}: JSON non valido ({e.msg})")
        try:
            examples.append(normalize_example(obj))
        except DatasetError as e:
            raise DatasetError(f"Riga {n}: {e}")
    if not examples:
        raise DatasetError("Il dataset non contiene esempi validi")
    return examples


def render_chatml(messages: list[dict]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def _example_to_text(example: dict, tok: Any = None) -> str:
    if "text" in example:
        return example["text"]
    msgs = example["messages"]
    if tok is not None and getattr(tok, "chat_template", None):
        try:
            out = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            if isinstance(out, str) and out:
                return out
        except Exception:
            pass
    return render_chatml(msgs)


def validate_dataset(text: str, preview_chars: int = 500) -> dict:
    """Analizza un dataset JSONL e restituisce statistiche, errori ed anteprime."""
    examples: list[dict] = []
    errors: list[dict] = []
    total_lines = 0
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        total_lines += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append({"line": n, "error": f"JSON non valido: {e.msg}"})
            continue
        try:
            examples.append(normalize_example(obj))
        except DatasetError as e:
            errors.append({"line": n, "error": str(e)})
    roles: dict[str, int] = {}
    n_messages = 0
    total_chars = 0
    assistant_chars = 0
    n_chat = n_text = 0
    previews: list[dict] = []
    for ex in examples:
        if "text" in ex:
            n_text += 1
            total_chars += len(ex["text"])
            if len(previews) < 3:
                previews.append({"type": "text", "text": ex["text"][:preview_chars]})
        else:
            n_chat += 1
            for m in ex["messages"]:
                roles[m["role"]] = roles.get(m["role"], 0) + 1
                n_messages += 1
                total_chars += len(m["content"])
                if m["role"] == "assistant":
                    assistant_chars += len(m["content"])
            if len(previews) < 3:
                previews.append({
                    "type": "chat",
                    "turns": len(ex["messages"]),
                    "text": render_chatml(ex["messages"])[:preview_chars],
                })
    return {
        "ok": len(examples) > 0 and len(errors) == 0,
        "lines": total_lines,
        "examples": len(examples),
        "valid_examples": len(examples),
        "chat_examples": n_chat,
        "text_examples": n_text,
        "messages": n_messages,
        "roles": roles,
        "total_chars": total_chars,
        "assistant_chars": assistant_chars,
        "approx_tokens": int(total_chars / 3.6),
        "errors": len(errors),
        "error_details": errors[:15],
        "previews": previews,
    }


# ----------------------------------------------------------------------------
# Tokenizzazione per il training causale
# ----------------------------------------------------------------------------
def _masked_labels(text: str, msgs: list[dict], tok: Any, max_seq_len: int) -> tuple[list[int] | None, list[int] | None]:
    """Calcola ids e labels con loss solo sui turni dell'assistant (se possibile)."""
    # 1) metodo nativo di transformers (richiede {% generation %} nel template)
    tpl = getattr(tok, "chat_template", None) or ""
    if isinstance(tpl, list):
        tpl = " ".join(str(x) for x in tpl)
    try:
        if "{% generation" not in str(tpl).replace(" ", ""):
            raise ValueError("template senza {% generation %}: uso il metodo a offset")
        enc = tok.apply_chat_template(msgs, tokenize=True, return_assistant_tokens_mask=True,
                                      return_dict=True, add_generation_prompt=False)
        ids = list(enc["input_ids"])
        mask = list(enc.get("assistant_masks") or [])
        if len(mask) == len(ids) and any(mask[:max_seq_len]):
            ids = ids[:max_seq_len]
            mask = mask[:max_seq_len]
            labels = [t if m else -100 for t, m in zip(ids, mask)]
            if len(ids) >= 2 and any(l != -100 for l in labels):
                return ids, labels
    except Exception:
        pass
    # 2) metodo basato sugli offset: trova i contenuti assistant nel testo renderizzato
    spans: list[tuple[int, int]] = []
    cursor = 0
    for m in msgs:
        if m["role"] != "assistant" or not m["content"]:
            continue
        idx = text.find(m["content"], cursor)
        if idx == -1:
            spans = []
            break
        end = idx + len(m["content"])
        line_end = text.find("\n", end)
        if line_end != -1 and line_end - end <= 32:  # include <|im_end|> / <|eot_id|> finali
            end = line_end + 1
        spans.append((idx, end))
        cursor = end
    if not spans:
        return None, None
    try:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    except Exception:
        return None, None
    ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    labels: list[int] = []
    for tid, (s, e) in zip(ids, offsets):
        inside = any(e > a and s < b for a, b in spans)
        labels.append(tid if inside else -100)
    ids = ids[:max_seq_len]
    labels = labels[:max_seq_len]
    if len(ids) < 2 or not any(l != -100 for l in labels):
        return None, None
    return ids, labels


def tokenize_example(example: dict, tok: Any, max_seq_len: int, mask_prompt: bool = True) -> dict | None:
    """Trasforma un esempio in {'input_ids': [...], 'labels': [...]} troncato a max_seq_len."""
    if "text" in example:
        ids = list(tok(example["text"], add_special_tokens=False)["input_ids"])
        eos = getattr(tok, "eos_token_id", None)
        if eos is not None and (not ids or ids[-1] != eos):
            ids.append(int(eos))
        ids = ids[:max_seq_len]
        if len(ids) < 2:
            return None
        return {"input_ids": ids, "labels": list(ids)}
    msgs = example["messages"]
    text: str | None = None
    if getattr(tok, "chat_template", None):
        try:
            t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            if isinstance(t, str) and t:
                text = t
        except Exception:
            text = None
    if text is None:
        text = render_chatml(msgs)
    if mask_prompt:
        ids, labels = _masked_labels(text, msgs, tok, max_seq_len)
        if ids is not None and labels is not None:
            return {"input_ids": ids, "labels": labels}
    ids = list(tok(text, add_special_tokens=False)["input_ids"])[:max_seq_len]
    if len(ids) < 2:
        return None
    return {"input_ids": ids, "labels": list(ids)}


class BatchStream:
    """Generatore infinito di batch padded (input_ids, labels, attention_mask) per PyTorch."""

    def __init__(self, samples: list[dict], batch_size: int, pad_id: int, seed: int = 42):
        self.samples = samples
        self.batch_size = max(1, int(batch_size))
        self.pad_id = int(pad_id)
        self.rng = random.Random(seed)
        self._order: list[int] = []
        self._pos = 0

    def _next_index(self) -> int:
        if self._pos >= len(self._order):
            self._order = list(range(len(self.samples)))
            self.rng.shuffle(self._order)
            self._pos = 0
        idx = self._order[self._pos]
        self._pos += 1
        return idx

    def next(self):
        import torch

        batch = [self.samples[self._next_index()] for _ in range(self.batch_size)]
        maxlen = max(len(s["input_ids"]) for s in batch)
        input_ids, labels, attn = [], [], []
        for s in batch:
            pad = maxlen - len(s["input_ids"])
            input_ids.append(s["input_ids"] + [self.pad_id] * pad)
            labels.append(s["labels"] + [-100] * pad)
            attn.append([1] * len(s["input_ids"]) + [0] * pad)
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attn, dtype=torch.long),
        )


def _lr_factor(step: int, total_steps: int, warmup: int) -> float:
    """Warmup lineare + decadimento coseno fino al 10% del learning rate."""
    if total_steps <= 1:
        return 1.0
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


# ----------------------------------------------------------------------------
# Job di addestramento
# ----------------------------------------------------------------------------
def job_train(ctx: JobContext, req: dict) -> dict:
    mode = str(req.get("mode") or "lora").lower()
    if mode == "tiny":
        return _train_tiny(ctx, req)
    if mode == "lora":
        return _train_lora(ctx, req)
    raise ValueError(f"Modalita' di addestramento sconosciuta: {mode}")


def _run_dir_for(name: str) -> Path:
    config.ensure_dirs()
    ts = time.strftime("%Y%m%d-%H%M%S")
    base = config.TRAINING_DIR / f"{name}-{ts}"
    candidate = base
    n = 1
    while candidate.exists():
        n += 1
        candidate = config.TRAINING_DIR / f"{name}-{ts}-{n}"
    candidate.mkdir(parents=True)
    return candidate


def _save_run_meta(run_dir: Path, data: dict) -> None:
    try:
        (run_dir / "training.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception:
        pass


def _train_lora(ctx: JobContext, req: dict) -> dict:
    t_start = time.time()
    ctx.log("Caricamento di torch / transformers / peft...")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "Dipendenze di addestramento mancanti (torch, transformers, peft). "
            f"Installa con: pip install torch transformers peft accelerate  [{e}]"
        )

    base_model = str(req.get("base_model") or "").strip()
    if not base_model:
        raise ValueError("Specifica il modello base (repo Hugging Face o cartella locale)")
    name = sanitize_model_name(str(req.get("output_name") or "modello-lora"))
    dataset_text = str(req.get("dataset_text") or "")
    examples = parse_dataset_strict(dataset_text)

    epochs = max(1, int(req.get("epochs") or 1))
    max_steps = int(req.get("max_steps") or 0)
    lr = float(req.get("lr") or 2e-4)
    bs = max(1, int(req.get("batch_size") or 1))
    grad_accum = max(1, int(req.get("grad_accum") or 4))
    max_seq_len = max(16, int(req.get("max_seq_len") or 512))
    lora_r = max(1, int(req.get("lora_r") or 16))
    lora_alpha = int(req.get("lora_alpha") or lora_r * 2)
    lora_dropout = float(req.get("lora_dropout") if req.get("lora_dropout") is not None else 0.05)
    mask_prompt = bool(req.get("mask_prompt", True))
    seed = int(req.get("seed") or 42)
    run_dir = _run_dir_for(name)
    ctx.log(f"Cartella run: {run_dir}")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    is_local = Path(base_model).expanduser().is_dir()
    source = str(Path(base_model).expanduser()) if is_local else base_model
    ctx.log(f"Modello base: {base_model} ({'cartella locale' if is_local else 'Hugging Face Hub'})")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(source, use_fast=True, trust_remote_code=False)
    if tok.pad_token is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.add_special_tokens({"pad_token": "<|pad|>"})
    pad_id = int(tok.pad_token_id)
    has_tpl = bool(getattr(tok, "chat_template", None))
    ctx.log(f"Tokenizer caricato: vocab {len(tok)} | chat_template {'presente' if has_tpl else 'assente (uso ChatML)'}")

    dtype_name = str(req.get("dtype") or "float32").lower()
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}.get(dtype_name, torch.float32)
    ctx.log("Caricamento del modello (puo' richiedere qualche minuto)...")
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, trust_remote_code=False)
    n_total = sum(p.numel() for p in model.parameters())
    ctx.log(f"Modello caricato in {time.time() - t0:.1f}s | parametri totali: {n_total:,} ({parse_size_label(n_total)})")

    dev_pref = str(req.get("device") or "auto").lower()
    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    # MPS su alcuni Mac/ambienti (Metal compiler non disponibile) può far abortire l'intero
    # processo con SIGABRT: di default usiamo CUDA se presente, altrimenti CPU.
    allow_mps = os.environ.get("LMC_ALLOW_MPS", "").strip().lower() in ("1", "true", "yes", "on")
    if dev_pref == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = dev_pref
    if device == "mps":
        if not mps_available:
            device = "cpu"
        elif not allow_mps:
            ctx.log("MPS non usato per stabilità (in alcuni ambienti Metal causa l'arresto del processo): uso CPU. "
                    "Imposta LMC_ALLOW_MPS=1 per forzarlo.")
            device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if device not in ("cpu", "cuda", "mps"):
        device = "cpu"
    ctx.log(f"Device di addestramento: {device} | dtype: {dtype_name}")
    model.to(device)
    model.config.use_cache = False

    # --- LoRA ---
    linear_names = {n.split(".")[-1] for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
    want = str(req.get("target_modules") or "").strip()
    if want:
        targets = [t.strip() for t in want.replace(" ", ",").split(",") if t.strip() in linear_names]
    else:
        targets = [t for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") if t in linear_names]
        if not targets:
            targets = [t for t in ("c_attn", "c_proj", "c_fc", "query_key_value", "dense", "W_pack") if t in linear_names]
    if not targets:
        raise RuntimeError("Nessun modulo lineare adatto alla LoRA trovato nel modello")
    lora_cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                          bias="none", task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    ctx.log(f"LoRA applicata: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}, moduli={', '.join(targets)}")
    ctx.log(f"Parametri addestrabili: {n_train:,} ({100.0 * n_train / max(1, n_total):.2f}% del totale)")

    # --- dataset tokenizzato ---
    samples: list[dict] = []
    skipped = 0
    for ex in examples:
        s = tokenize_example(ex, tok, max_seq_len, mask_prompt)
        if s is None:
            skipped += 1
        else:
            samples.append(s)
    if not samples:
        raise ValueError("Nessun esempio utilizzabile dopo la tokenizzazione (troppo corti?)")
    avg_len = sum(len(s["input_ids"]) for s in samples) / len(samples)
    ctx.log(f"Dataset tokenizzato: {len(samples)} esempi (scartati {skipped}) | lunghezza media {avg_len:.1f} token | mask prompt: {'si' if mask_prompt else 'no'}")

    n = len(samples)
    micro_per_epoch = max(1, math.ceil(n / bs))
    if max_steps > 0:
        total_steps = max_steps
    else:
        total_steps = max(1, (micro_per_epoch * epochs) // grad_accum)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    warmup = min(10, max(1, total_steps // 10))
    stream = BatchStream(samples, bs, pad_id, seed)
    ctx.log(f"Avvio addestramento: {total_steps} step ottimizzatore | batch {bs} x accumulo {grad_accum} | lr max {lr:g} | max_seq_len {max_seq_len}")

    model.train()
    losses: list[float] = []
    t0 = time.time()
    last_log = 0
    for step in range(1, total_steps + 1):
        ctx.check_cancel()
        lr_now = lr * _lr_factor(step - 1, total_steps, warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            ids, labels, attn = stream.next()
            ids, labels, attn = ids.to(device), labels.to(device), attn.to(device)
            out = model(input_ids=ids, attention_mask=attn, labels=labels)
            loss = out.loss / grad_accum
            loss.backward()
            step_loss += float(loss.detach().float().cpu())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(step_loss)
        ctx.set_progress(step / total_steps, f"Step {step}/{total_steps} — loss {step_loss:.4f}")
        log_every = max(1, total_steps // 12)
        if step == 1 or step == total_steps or step - last_log >= log_every:
            last_log = step
            ctx.log(f"step {step:>4}/{total_steps} | loss {step_loss:.4f} | lr {lr_now:.2e} | {time.time() - t0:.1f}s")

    tail = losses[-min(10, len(losses)):]
    final_loss = sum(tail) / len(tail)
    ctx.log(f"Addestramento concluso in {time.time() - t0:.1f}s | loss iniziale {losses[0]:.4f} -> finale {final_loss:.4f}")

    # --- salvataggio adapter e modello merged ---
    ctx.set_progress(0.95, "Salvataggio adapter LoRA...")
    adapter_dir = run_dir / "adapter"
    model.save_pretrained(adapter_dir)
    ctx.log(f"Adapter LoRA salvato: {adapter_dir}")
    ctx.set_progress(0.97, "Merge LoRA nel modello base...")
    hf_dir: Path | None = None
    merge_error: str | None = None
    try:
        with torch.no_grad():
            model = model.to("cpu")
            merged = model.merge_and_unload()
            hf_dir = run_dir / "hf_model"
            merged.save_pretrained(hf_dir)
            tok.save_pretrained(hf_dir)
        ctx.log(f"Modello HF (merged) salvato: {hf_dir}")
    except Exception as e:  # noqa: BLE001
        merge_error = f"{type(e).__name__}: {e}"
        ctx.log(f"ATTENZIONE: merge non riuscito ({merge_error}). Resta disponibile l'adapter LoRA.")
        hf_dir = None
    if device == "mps":
        try:
            torch.mps.empty_cache()
        except Exception:
            pass

    elapsed = round(time.time() - t_start, 1)
    result = {
        "mode": "lora", "run_dir": str(run_dir), "hf_model_dir": str(hf_dir) if hf_dir else None,
        "adapter_dir": str(adapter_dir), "base_model": base_model, "output_name": name,
        "steps": total_steps, "epochs": epochs, "final_loss": round(final_loss, 4),
        "first_loss": round(losses[0], 4), "losses": [round(x, 4) for x in losses[:200]],
        "trainable_params": n_train, "total_params": n_total, "device": device, "dtype": dtype_name,
        "lora_r": lora_r, "lora_alpha": lora_alpha, "target_modules": targets,
        "dataset_examples": len(samples), "max_seq_len": max_seq_len, "merge_error": merge_error,
        "elapsed_seconds": elapsed, "convertible": bool(hf_dir),
    }
    _save_run_meta(run_dir, {**result, "request": {k: v for k, v in req.items() if k != "dataset_text"},
                             "created_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    return result


def _train_tiny(ctx: JobContext, req: dict) -> dict:
    t_start = time.time()
    ctx.log("Caricamento di torch / transformers / tokenizers...")
    try:
        import torch
        from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "Dipendenze mancanti (torch, transformers, tokenizers). "
            f"Installa con: pip install torch transformers tokenizers  [{e}]"
        )

    name = sanitize_model_name(str(req.get("output_name") or "tiny-llama"))
    dataset_text = str(req.get("dataset_text") or "")
    examples: list[dict] = parse_dataset_strict(dataset_text) if dataset_text.strip() else []
    corpus = str(req.get("corpus") or "").strip()
    if not examples and not corpus:
        raise ValueError("Serve un dataset e/o un corpus di testo per addestrare il modello da zero")

    vocab_size = int(req.get("vocab_size") or 1024)
    vocab_size = max(300, min(8192, vocab_size))
    steps = max(1, int(req.get("max_steps") or 200))
    bs = max(1, int(req.get("batch_size") or 8))
    lr = float(req.get("lr") or 3e-3)
    seed = int(req.get("seed") or 42)
    hidden = max(32, int(req.get("hidden_size") or 128))
    layers = max(1, int(req.get("layers") or 4))
    heads = max(1, int(req.get("heads") or 4))
    kv_heads = max(1, int(req.get("kv_heads") or max(1, heads // 2)))
    kv_heads = min(kv_heads, heads)
    if hidden % heads != 0:
        raise ValueError("hidden_size deve essere divisibile per heads")
    seq_len = int(req.get("max_seq_len") or 128)
    seq_len = max(32, min(1024, seq_len))

    run_dir = _run_dir_for(name)
    ctx.log(f"Cartella run: {run_dir}")

    # --- testi per il tokenizer ---
    texts: list[str] = []
    for ex in examples:
        if "text" in ex:
            texts.append(ex["text"])
        else:
            texts.append(render_chatml(ex["messages"]))
    if corpus:
        parts = [p.strip() for p in corpus.split("\n\n") if p.strip()]
        texts.extend(parts or [corpus])
    total_chars = sum(len(t) for t in texts)
    ctx.log(f"Corpus: {len(texts)} documenti, {total_chars:,} caratteri")
    if total_chars < 50:
        raise ValueError("Testo troppo breve per addestrare il modello (minimo ~50 caratteri)")

    # --- tokenizer BPE byte-level con pre-tokenizzazione stile GPT-2 ---
    # (stesso regex usato da llama.cpp per tokenizer.ggml.pre = "gpt-2", cosi' la
    #  tokenizzazione in LM Studio/Ollama coincide con quella di Hugging Face)
    gpt2_pattern = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(gpt2_pattern), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), min_frequency=1,
    )
    bpe.train_from_iterator(texts, trainer)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe, eos_token="<|endoftext|>", bos_token="<|endoftext|>",
        unk_token="<|endoftext|>", model_max_length=seq_len, chat_template=TINY_CHAT_TEMPLATE,
    )
    real_vocab = len(tok)
    ctx.log(f"Tokenizer BPE byte-level addestrato: {real_vocab} token (richiesti {vocab_size})")

    # --- modello Llama ---
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=real_vocab, hidden_size=hidden, intermediate_size=hidden * 3,
        num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv_heads,
        max_position_embeddings=seq_len, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
        tie_word_embeddings=True, rms_norm_eps=1e-5, rope_theta=10000.0,
    )
    model = LlamaForCausalLM(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    ctx.log(f"Modello Llama: hidden={hidden}, layers={layers}, heads={heads}, kv_heads={kv_heads}, "
            f"ctx={seq_len}, vocab={real_vocab} | parametri: {n_params:,} ({parse_size_label(n_params)})")

    # --- sequenze di addestramento: ogni conversazione/documento e' una sequenza a se' ---
    # (niente concatenazione a blocchi: il modello vede ogni esempio per intero)
    eos_id = int(tok.eos_token_id)
    pad_id = eos_id
    samples: list[list[int]] = []

    def add_sequence(text: str) -> None:
        ids = [int(i) for i in tok(text, add_special_tokens=False)["input_ids"]]
        if not ids:
            return
        if len(ids) > seq_len - 1:
            for start in range(0, len(ids), seq_len - 1):
                chunk = ids[start:start + seq_len - 1]
                if len(chunk) >= 4:
                    samples.append(chunk + [eos_id])
        else:
            samples.append(ids + [eos_id])

    for ex in examples:
        if "text" in ex:
            add_sequence(ex["text"])
        else:
            add_sequence(render_chatml(ex["messages"]))
    if corpus:
        for part in [p.strip() for p in corpus.split("\n\n") if p.strip()]:
            add_sequence(part)
    if len(samples) < 2:
        ctx.log("Pochi esempi: le sequenze vengono ripetute per formare i batch")
        samples = samples * max(2, math.ceil(8 / max(1, len(samples))))
    total_tokens = sum(len(s) for s in samples)
    avg_tokens = total_tokens / len(samples)
    ctx.log(f"Dati di addestramento: {len(samples)} sequenze, {total_tokens:,} token (media {avg_tokens:.1f}, max {seq_len})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(10, max(1, steps // 10))
    rng = random.Random(seed)
    model.train()
    losses: list[float] = []
    t0 = time.time()
    last_log = 0
    for step in range(1, steps + 1):
        ctx.check_cancel()
        lr_now = lr * _lr_factor(step - 1, steps, warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr_now
        batch = [rng.choice(samples) for _ in range(bs)]
        maxlen = max(len(s) for s in batch)
        x = torch.full((bs, maxlen), pad_id, dtype=torch.long)
        y = torch.full((bs, maxlen), -100, dtype=torch.long)
        attn = torch.zeros((bs, maxlen), dtype=torch.long)
        for bi, seq in enumerate(batch):
            x[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            y[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn[bi, :len(seq)] = 1
        out = model(input_ids=x, attention_mask=attn, labels=y)
        loss = out.loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_val = float(loss.detach().cpu())
        losses.append(loss_val)
        ctx.set_progress(step / steps, f"Step {step}/{steps} — loss {loss_val:.4f}")
        log_every = max(1, steps // 12)
        if step == 1 or step == steps or step - last_log >= log_every:
            last_log = step
            ctx.log(f"step {step:>4}/{steps} | loss {loss_val:.4f} | lr {lr_now:.2e} | perplexity {math.exp(min(loss_val, 20)):.1f} | {time.time() - t0:.1f}s")

    tail = losses[-min(10, len(losses)):]
    final_loss = sum(tail) / len(tail)
    ctx.log(f"Addestramento concluso in {time.time() - t0:.1f}s | loss iniziale {losses[0]:.4f} -> finale {final_loss:.4f}")

    ctx.set_progress(0.97, "Salvataggio modello Hugging Face...")
    hf_dir = run_dir / "hf_model"
    with torch.no_grad():
        model.save_pretrained(hf_dir)
    tok.save_pretrained(hf_dir)
    (hf_dir / "lmc_meta.json").write_text(json.dumps({"pre_type": "gpt-2", "source": "lmc-tiny"}), encoding="utf-8")
    ctx.log(f"Modello HF salvato: {hf_dir}")

    elapsed = round(time.time() - t_start, 1)
    result = {
        "mode": "tiny", "run_dir": str(run_dir), "hf_model_dir": str(hf_dir), "output_name": name,
        "steps": steps, "final_loss": round(final_loss, 4), "first_loss": round(losses[0], 4),
        "losses": [round(x, 4) for x in losses[:300]], "vocab_size": real_vocab,
        "parameter_count": n_params, "parameter_label": parse_size_label(n_params),
        "hidden_size": hidden, "layers": layers, "heads": heads, "max_seq_len": seq_len,
        "device": "cpu", "dataset_examples": len(examples), "elapsed_seconds": elapsed,
        "convertible": True,
    }
    _save_run_meta(run_dir, {**result, "request": {k: v for k, v in req.items() if k != "dataset_text"},
                             "created_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    return result
