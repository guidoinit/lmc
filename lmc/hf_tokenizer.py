"""Tokenizer Hugging Face -> metadati GGUF.

Supporta:
  * BPE byte-level stile GPT-2 / Llama 3 / Qwen / SmolLM (tokenizer.json o vocab.json + merges.txt)
  * SentencePiece (BPE e Unigram) tramite tokenizer.model (se ``sentencepiece`` e' installato)
    oppure ricostruito da tokenizer.json (Llama 2, Mistral, Gemma, Phi-3, Baichuan, ...)
  * Unigram "t5-style" (tokenizer.json con vocabolario a lista [piece, score])
  * WordPiece in stile BERT (vocab.txt) per i modelli encoder (BERT, RoBERTa, ...)

Produce una struttura :class:`TokenizerData` pronta per essere scritta nel file GGUF.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Tipi token GGUF (SentencePieceTokenTypes in llama.cpp)
TOK_NORMAL = 1
TOK_UNKNOWN = 2
TOK_CONTROL = 3
TOK_USER_DEFINED = 4
TOK_UNUSED = 5
TOK_BYTE = 6

_BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_spm_last_norm: dict = {}


class TokenizerError(Exception):
    """Errore nel caricamento del tokenizer Hugging Face."""


@dataclass
class TokenizerData:
    tokens: list[str]
    token_types: list[int]
    merges: list[str] = field(default_factory=list)
    scores: list[float] | None = None
    bos_id: int | None = None
    eos_id: int | None = None
    unk_id: int | None = None
    pad_id: int | None = None
    sep_id: int | None = None
    cls_id: int | None = None
    mask_id: int | None = None
    eot_id: int | None = None
    eom_id: int | None = None
    add_bos: bool | None = None
    add_eos: bool | None = None
    add_sep: bool | None = None
    add_space_prefix: bool | None = None
    remove_extra_whitespaces: bool | None = None
    clean_spaces: bool | None = None
    chat_template: str | None = None
    tokenizer_model: str = "gpt2"
    pre: str = "gpt-2"
    kind: str = "bpe"  # bpe | spm | unigram | t5 | bert
    flags: dict[str, Any] = field(default_factory=dict)
    tokenizer_class: str | None = None

    def __len__(self) -> int:
        return len(self.tokens)


# ----------------------------------------------------------------------------
# Utilità
# ----------------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception as e:  # noqa: BLE001
        raise TokenizerError(f"Impossibile leggere {path.name}: {e}")


def _read_json_any(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception as e:  # noqa: BLE001
        raise TokenizerError(f"Impossibile leggere {path.name}: {e}")


def _looks_special(token: str) -> bool:
    """Stessa euristica di llama.cpp per token aggiunti che sembrano speciali."""
    if token in ("<pad>", "<mask>", "<2mass>", "[@BOS@]"):
        return True
    if token.startswith("<|") and token.endswith("|>"):
        return True
    if token.startswith("<｜") and token.endswith("｜>"):
        return True
    if token.startswith("<unused") and token.endswith(">"):
        return True
    return False


def _token_id_from_spec(spec: Any, vocab: dict[str, int], added_by_content: dict[str, int]) -> int | None:
    if spec is None:
        return None
    if isinstance(spec, dict):
        spec = spec.get("content")
    if isinstance(spec, bool):
        return None
    if isinstance(spec, int):
        return spec
    if isinstance(spec, str):
        if spec in added_by_content:
            return added_by_content[spec]
        if spec in vocab:
            return vocab[spec]
    return None


def _chat_template_from(hf_dir: Path, tok_json: Any, tok_cfg: dict) -> str | None:
    tpl: Any = tok_cfg.get("chat_template")
    if tpl is None and isinstance(tok_json, dict):
        tpl = tok_json.get("chat_template")
    if tpl is None:
        tj = hf_dir / "chat_template.json"
        if tj.is_file():
            tpl = _read_json(tj).get("chat_template")
    if tpl is None:
        jinja = hf_dir / "chat_template.jinja"
        if jinja.is_file():
            tpl = jinja.read_text(encoding="utf-8")
    if isinstance(tpl, list) and tpl:
        # lista di template nominati: usiamo quello di default (o il primo)
        chosen = None
        for item in tpl:
            if isinstance(item, dict) and item.get("name") in (None, "default", "tool_use", "rag"):
                chosen = item
                if item.get("name") == "default":
                    break
        if chosen is None:
            chosen = tpl[0]
        tpl = chosen.get("template") if isinstance(chosen, dict) else str(chosen)
    elif isinstance(tpl, dict):
        tpl = tpl.get("default") or next(iter(tpl.values()), None)
    if tpl is not None and not isinstance(tpl, str):
        tpl = str(tpl)
    if isinstance(tpl, str) and not tpl.strip():
        return None
    return tpl


def _collect_added_tokens(
    tok_json: Any, tok_cfg: dict, special_map: dict, added_json: dict
) -> dict[int, dict[str, Any]]:
    """Raccoglie i token aggiunti da tokenizer.json / tokenizer_config / added_tokens.json."""
    added: dict[int, dict[str, Any]] = {}
    # added_tokens.json: {content: id}
    for content, tid in (added_json or {}).items():
        try:
            tid_i = int(tid)
        except (TypeError, ValueError):
            continue
        if isinstance(content, str):
            added[tid_i] = {"id": tid_i, "content": content, "special": False}
    # tokenizer_config.json -> added_tokens_decoder: {"id": {content, special, ...}}
    dec = tok_cfg.get("added_tokens_decoder")
    if isinstance(dec, dict):
        for k, v in dec.items():
            try:
                tid_i = int(k)
            except (TypeError, ValueError):
                continue
            if not isinstance(v, dict) or "content" not in v:
                continue
            added[tid_i] = {
                "id": tid_i,
                "content": str(v.get("content", "")),
                "special": bool(v.get("special", False)),
            }
    # tokenizer.json -> added_tokens: [{"id", "content", "special"}]
    if isinstance(tok_json, dict):
        for a in tok_json.get("added_tokens") or []:
            try:
                tid_i = int(a.get("id"))
            except (TypeError, ValueError):
                continue
            content = str(a.get("content", ""))
            prev = added.get(tid_i)
            special = bool(a.get("special", prev.get("special", False) if prev else False))
            added[tid_i] = {"id": tid_i, "content": content, "special": special}
    return added


def _special_spec(tok_cfg: dict, special_map: dict, tok_json: Any, config: dict, name: str) -> Any:
    for src in (tok_cfg, special_map):
        if name in src and src[name] is not None:
            return src[name]
    if isinstance(tok_json, dict) and tok_json.get(name) is not None:
        return tok_json.get(name)
    return None


# ----------------------------------------------------------------------------
# Rilevamento pre-tokenizer (tokenizer.ggml.pre)
# ----------------------------------------------------------------------------
def _detect_pre_type(arch: str, config: dict, tokens: list[str], tok_json: Any, tok_cfg: dict, model_type: str) -> str:
    model_type = (model_type or "").lower()
    arch = (arch or "").lower()
    tok_set = set(tokens)

    if arch in ("gemma", "gemma2", "gemma3", "gemma3n", "gemma-embedding", "gemma2-embedding"):
        return "default"
    if arch in ("qwen2", "qwen2moe", "qwen3", "qwen3moe"):
        # in llama.cpp Qwen2, Qwen2.5, Qwen3 e le varianti MoE usano tutti il pre-tokenizer "qwen2"
        return "qwen2"
    if arch in ("falcon",):
        # Falcon 3 usa un pre-tokenizer diverso ("falcon3")
        if "<|start_header_id|>" in tok_set or "falcon3" in str(tok_cfg.get("tokenizer_class", "")).lower():
            return "falcon3"
        return "falcon"
    if arch in ("bloom",):
        return "bloom"
    if arch in ("mpt",):
        return "mpt"
    if arch in ("phi2",):
        return "phi-2"
    if arch in ("phi3",):
        # Phi-3 classico usa SentencePiece ("default"); Phi-4-mini/recenti usano un BPE stile GPT-4o
        pre_json = json.dumps((tok_json or {}).get("pre_tokenizer") or {})
        if "\\p{Lu}" in pre_json and "\\r\\n" in pre_json:
            return "gpt-4o"
        return "default"
    if arch in ("stablelm",):
        return "stablelm2"
    if arch in ("olmo",):
        return "olmo"
    if arch in ("olmo2", "olmo3"):
        pre_json = json.dumps((tok_json or {}).get("pre_tokenizer") or {})
        if "\\p{Lu}" in pre_json and "\\r\\n" in pre_json:
            return "dbrx"
        return "olmo"
    if arch in ("starcoder2",):
        return "starcoder"
    if arch in ("starcoder",):
        return "gpt-2"
    if arch in ("command-r", "cohere2"):
        return "command-r"
    if arch in ("refact",):
        return "refact"
    if arch in ("gpt2", "gptj"):
        return "gpt-2"
    if arch == "gptneox":
        # il tokenizer GPT-NeoX/Pythia e' lo stesso di OLMo (llama.cpp usa il pre "olmo")
        return "olmo"

    # famiglia Llama (SPM -> default; BPE byte-level -> riconoscimento euristico)
    if "<|start_header_id|>" in tok_set:
        return "llama-bpe"
    if "<|im_start|>" in tok_set and "<|im_end|>" in tok_set:
        return "smollm"
    pre_json = json.dumps((tok_json or {}).get("pre_tokenizer") or {})
    if "\\p{Lu}" in pre_json and "\\r\\n" in pre_json:
        return "gpt-4o"
    return "gpt-2"


# ----------------------------------------------------------------------------
# Costruzione vocabolari
# ----------------------------------------------------------------------------
def _ensure_size(capacity: int) -> tuple[list[str | None], list[int], list[float]]:
    return [None] * capacity, [TOK_UNUSED] * capacity, [-10000.0] * capacity


def _finalize_tokens(tokens: list[str | None], types: list[int], scores: list[float] | None) -> tuple[list[str], list[int]]:
    out_tokens: list[str] = []
    for i, t in enumerate(tokens):
        out_tokens.append(t if t is not None else f"[PAD{i}]")
    return out_tokens, types



# ----------------------------------------------------------------------------
# Parser protobuf minimale per tokenizer.model (SentencePiece ModelProto)
# ----------------------------------------------------------------------------
def _pb_fields(data: bytes):
    """Generatore (field_number, wire_type, value) per un messaggio protobuf."""
    pos = 0
    n = len(data)
    while pos < n:
        # varint chiave
        key = 0
        shift = 0
        while True:
            if pos >= n:
                return
            b = data[pos]
            pos += 1
            key |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
            if shift > 70:
                return
        field_no = key >> 3
        wire = key & 7
        if wire == 0:  # varint
            val = 0
            shift = 0
            while pos < n:
                b = data[pos]
                pos += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            yield field_no, wire, val
        elif wire == 1:  # 64 bit
            if pos + 8 > n:
                return
            yield field_no, wire, data[pos:pos + 8]
            pos += 8
        elif wire == 2:  # length-delimited
            ln = 0
            shift = 0
            while pos < n:
                b = data[pos]
                pos += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            if pos + ln > n:
                return
            yield field_no, wire, data[pos:pos + ln]
            pos += ln
        elif wire == 5:  # 32 bit
            if pos + 4 > n:
                return
            yield field_no, wire, data[pos:pos + 4]
            pos += 4
        else:
            return


def _parse_spm_model(path: Path) -> tuple[list[tuple[str, float, int]], dict]:
    """Legge pezzi, score e tipi da tokenizer.model senza dipendere da sentencepiece."""
    data = path.read_bytes()
    pieces: list[tuple[str, float, int]] = []
    norm: dict = {}
    for fno, wire, val in _pb_fields(data):
        if fno == 1 and wire == 2:  # SentencePiece
            piece = ""
            score = 0.0
            ptype = 1
            for f2, w2, v2 in _pb_fields(val):
                if f2 == 1 and w2 == 2:
                    piece = v2.decode("utf-8", errors="replace")
                elif f2 == 2 and w2 == 5:
                    score = float(struct_unpack_f32(v2))
                elif f2 == 3 and w2 == 0:
                    ptype = int(v2)
            pieces.append((piece, score, ptype))
        elif fno == 3 and wire == 2:  # NormalizerSpec
            for f2, w2, v2 in _pb_fields(val):
                if f2 == 3 and w2 == 0:
                    norm["add_dummy_prefix"] = bool(v2)
                elif f2 == 4 and w2 == 0:
                    norm["remove_extra_whitespaces"] = bool(v2)
                elif f2 == 2 and w2 == 2 and v2:
                    norm["precompiled_charsmap"] = bytes(v2)
    return pieces, norm


def struct_unpack_f32(raw: bytes) -> float:
    import struct
    return struct.unpack("<f", raw)[0]


def _sentencepiece_from_parser(path: Path, vocab_size: int, added: dict[int, dict]) -> tuple[list[str], list[int], list[float], dict]:
    pieces, norm = _parse_spm_model(path)
    spm_size = len(pieces)
    size = max(vocab_size, spm_size)
    tokens, types, scores = _ensure_size(size)
    for tid, (piece, score, ptype) in enumerate(pieces[:size]):
        tokens[tid] = piece
        scores[tid] = score
        if ptype in (TOK_NORMAL, TOK_UNKNOWN, TOK_CONTROL, TOK_USER_DEFINED, TOK_UNUSED, TOK_BYTE):
            types[tid] = ptype
        else:
            types[tid] = TOK_NORMAL
        if piece.startswith("[UNUSED"):
            types[tid] = TOK_UNUSED
        if piece == "\x00":
            tokens[tid] = "🐉"
    out_tokens, out_types, out_scores = _overlay_added_tokens(tokens, types, scores, added, size, spm_style=True)
    return out_tokens, out_types, out_scores, norm


def _sentencepiece_from_model(path: Path, vocab_size: int, added: dict[int, dict], tok_cfg: dict) -> tuple[list[str], list[int], list[float]]:
    from sentencepiece import SentencePieceProcessor

    sp = SentencePieceProcessor()
    sp.LoadFromFile(str(path))
    spm_size = int(sp.vocab_size())
    size = max(vocab_size, spm_size)
    tokens, types, scores = _ensure_size(size)
    for tid in range(min(spm_size, size)):
        tokens[tid] = sp.id_to_piece(tid)
        scores[tid] = float(sp.get_score(tid))
        if sp.is_unknown(tid):
            types[tid] = TOK_UNKNOWN
        elif sp.is_control(tid):
            types[tid] = TOK_CONTROL
        elif sp.is_unused(tid):
            types[tid] = TOK_UNUSED
        elif sp.is_byte(tid):
            types[tid] = TOK_BYTE
        else:
            types[tid] = TOK_NORMAL
    return _overlay_added_tokens(tokens, types, scores, added, size, spm_style=True)


def _overlay_added_tokens(
    tokens: list[str | None], types: list[int], scores: list[float] | None,
    added: dict[int, dict], size: int, spm_style: bool = True,
) -> tuple[list[str], list[int], list[float]]:
    """Applica added_tokens (speciali / user-defined) sopra il vocabolario base."""
    for tid, a in sorted(added.items()):
        if tid < 0 or tid >= size:
            continue
        content = str(a.get("content", ""))
        special = bool(a.get("special", False))
        if special or _looks_special(content):
            types[tid] = TOK_CONTROL
            text = content
        else:
            types[tid] = TOK_USER_DEFINED
            text = content.replace("▁", " ") if spm_style else content
        tokens[tid] = text
        if scores is not None:
            scores[tid] = -1000.0
    out_tokens, out_types = _finalize_tokens(tokens, types, scores)
    return out_tokens, out_types, scores  # type: ignore[return-value]


def _vocab_from_tokenizer_json_spm(
    tok_json: Any, vocab_size: int, added: dict[int, dict]
) -> tuple[list[str], list[int], list[float]] | None:
    """Costruisce tokens/scores/tipi in stile SentencePiece da tokenizer.json."""
    if not isinstance(tok_json, dict):
        return None
    model = tok_json.get("model") or {}
    mtype = model.get("type")
    vocab = model.get("vocab")
    if mtype == "Unigram" or (mtype is None and isinstance(vocab, list)):
        # vocabolario Unigram: lista [[piece, score], ...]
        entries: list[tuple[str, float, int | None]] = []
        if isinstance(vocab, list):
            for item in vocab:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    entries.append((str(item[0]), float(item[1]), len(entries)))
        elif isinstance(vocab, dict):
            for piece, score in vocab.items():
                entries.append((str(piece), float(score), len(entries)))
        if not entries:
            return None
        size = max(vocab_size, len(entries))
        tokens, types, scores = _ensure_size(size)
        for piece, score, tid in entries:
            if tid is not None and tid < size:
                tokens[tid] = piece
                scores[tid] = score
                types[tid] = TOK_BYTE if _BYTE_TOKEN_RE.match(piece) else TOK_NORMAL
        return _overlay_added_tokens(tokens, types, scores, added, size, spm_style=True)

    if mtype == "BPE" and isinstance(vocab, dict):
        # BPE stile SentencePiece (Llama 2, Mistral, Gemma, Phi-3, ...)
        reverse: dict[int, str] = {}
        for tok, idx in vocab.items():
            try:
                reverse[int(idx)] = str(tok)
            except (TypeError, ValueError):
                continue
        size = max(vocab_size, (max(reverse) + 1) if reverse else 0)
        tokens, types, scores = _ensure_size(size)
        for tid, tok in reverse.items():
            if 0 <= tid < size:
                tokens[tid] = tok
                types[tid] = TOK_BYTE if _BYTE_TOKEN_RE.match(tok) else TOK_NORMAL
                scores[tid] = 0.0
        # gli id mancanti restano UNUSED; la fusione (merge) prende priorita' in base al rank
        merges = _parse_merges(model.get("merges"))
        for rank, merge in enumerate(merges):
            a, b = merge.split(" ", 1)
            merged = a + b
            tid = vocab.get(merged)
            if tid is None:
                # alcuni vocabolari usano lo spazio normale al posto di ▁
                continue
            try:
                tid_i = int(tid)
            except (TypeError, ValueError):
                continue
            if 0 <= tid_i < size:
                scores[tid_i] = -float(rank + 1)
        # token sconosciuto
        unk = model.get("unk_token")
        if isinstance(unk, str) and unk in vocab:
            ui = int(vocab[unk])
            if 0 <= ui < size:
                types[ui] = TOK_UNKNOWN
        return _overlay_added_tokens(tokens, types, scores, added, size, spm_style=True)
    return None


def _parse_merges(raw: Any) -> list[str]:
    merges: list[str] = []
    if not isinstance(raw, list):
        return merges
    for m in raw:
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            a, b = str(m[0]), str(m[1])
            if " " in a or " " in b:
                a = a.replace(" ", chr(ord(" ") + 256))
                b = b.replace(" ", chr(ord(" ") + 256))
            merges.append(f"{a} {b}")
        else:
            raise TokenizerError(f"Formato merge non riconosciuto: {m!r}")
    return merges


def _vocab_from_gpt2(
    tok_json: Any, hf_dir: Path, config: dict, added: dict[int, dict]
) -> tuple[list[str], list[int], list[str]] | None:
    """Vocabolario BPE byte-level (GPT-2 / Llama 3 / Qwen / SmolLM)."""
    model = (tok_json or {}).get("model") or {} if isinstance(tok_json, dict) else {}
    vocab = model.get("vocab")
    merges: list[str] = []
    if isinstance(vocab, dict) and (model.get("type") in (None, "BPE")):
        merges = _parse_merges(model.get("merges"))
    else:
        # fallback: vocab.json + merges.txt (tokenizer lenti GPT-2)
        vocab_json = hf_dir / "vocab.json"
        merges_txt = hf_dir / "merges.txt"
        if not vocab_json.is_file():
            return None
        vocab = _read_json(vocab_json)
        if merges_txt.is_file():
            for line in merges_txt.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) == 2:
                    merges.append(f"{parts[0]} {parts[1]}")
    if not isinstance(vocab, dict) or not vocab:
        return None
    reverse: dict[int, str] = {}
    for tok, idx in vocab.items():
        try:
            reverse[int(idx)] = str(tok)
        except (TypeError, ValueError):
            continue
    if not reverse:
        return None
    max_vocab = max(reverse)
    cfg_vocab = int(config.get("vocab_size") or 0)
    size = max(max_vocab + 1, (max(added) + 1) if added else 0, cfg_vocab if cfg_vocab >= max_vocab + 1 else 0)
    tokens: list[str | None] = [None] * size
    types = [TOK_UNUSED] * size
    for tid, tok in reverse.items():
        if 0 <= tid < size:
            tokens[tid] = tok
            types[tid] = TOK_NORMAL
    for tid, a in sorted(added.items()):
        if tid < 0 or tid >= size:
            continue
        content = str(a.get("content", ""))
        tokens[tid] = content
        if a.get("special") or _looks_special(content):
            types[tid] = TOK_CONTROL
        else:
            types[tid] = TOK_USER_DEFINED
    out_tokens, out_types = _finalize_tokens(tokens, types, None)
    return out_tokens, out_types, merges


def _spm_from_model_file(hf_dir: Path, config: dict, tok_cfg: dict, tok_json: Any, added: dict[int, dict], vocab_size: int):
    """Prova a leggere tokenizer.model (SentencePiece) e applica i token aggiunti."""
    _spm_last_norm.clear()
    model_path = None
    for name in ("tokenizer.model", "spiece.model", "sentencepiece.bpe.model"):
        p = hf_dir / name
        if p.is_file():
            model_path = p
            break
    if model_path is None:
        return None
    try:
        return _sentencepiece_from_model(model_path, vocab_size, added, tok_cfg)
    except Exception:  # noqa: BLE001 - fallback: parser protobuf puro (es. pezzi con NUL)
        try:
            tokens, types, scores, norm = _sentencepiece_from_parser(model_path, vocab_size, added)
            _spm_last_norm.clear()
            _spm_last_norm.update(norm)
            return tokens, types, scores
        except Exception as e2:  # noqa: BLE001
            raise TokenizerError(f"tokenizer.model non valido ({model_path.name}): {e2}")


def _vocab_t5(tok_json: Any, config: dict, added: dict[int, dict]) -> tuple[list[str], list[int], list[float]] | None:
    """Tokenizer T5 legacy: tokenizer.json con vocabolario Unigram [piece, score]."""
    if not isinstance(tok_json, dict):
        return None
    model = tok_json.get("model") or {}
    vocab = model.get("vocab")
    if not isinstance(vocab, list):
        return None
    tokens_list: list[tuple[str, float]] = []
    for item in vocab:
        if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
            tokens_list.append((item[0], float(item[1])))
    if not tokens_list:
        return None
    size = max(len(tokens_list), int(config.get("vocab_size") or 0), (max(added) + 1) if added else 0)
    tokens, types, scores = _ensure_size(size)
    for tid, (piece, score) in enumerate(tokens_list):
        if tid >= size:
            break
        tokens[tid] = piece
        scores[tid] = score
        types[tid] = TOK_BYTE if _BYTE_TOKEN_RE.match(piece) else TOK_NORMAL
    unk = model.get("unk_id")
    if isinstance(unk, int) and 0 <= unk < size:
        types[unk] = TOK_UNKNOWN
    # i token aggiunti T5 (<extra_id_N>) sono speciali
    for tid, a in sorted(added.items()):
        if tid < 0 or tid >= size:
            continue
        tokens[tid] = str(a.get("content", ""))
        scores[tid] = -1000.0
        types[tid] = TOK_CONTROL if (a.get("special") or _looks_special(str(a.get("content", "")))) else TOK_USER_DEFINED
    out_tokens, out_types = _finalize_tokens(tokens, types, scores)
    return out_tokens, out_types, scores


def _vocab_bert(hf_dir: Path, config: dict, added: dict[int, dict]) -> tuple[list[str], list[int]] | None:
    """WordPiece: vocab.txt (una voce per riga)."""
    for name in ("vocab.txt",):
        p = hf_dir / name
        if not p.is_file():
            continue
        lines = [ln.rstrip("\n") for ln in p.read_text(encoding="utf-8").splitlines()]
        if not lines:
            continue
        size = max(len(lines), int(config.get("vocab_size") or 0))
        tokens: list[str | None] = [None] * size
        types = [TOK_UNUSED] * size
        for i, tok in enumerate(lines):
            if tok in ("[CLS]", "[SEP]", "[PAD]", "[MASK]", "[UNK]"):
                types[i] = TOK_CONTROL
            elif tok.startswith("[") and tok.endswith("]"):
                types[i] = TOK_USER_DEFINED
            else:
                types[i] = TOK_NORMAL
            # "phantom space" vocab come in llama.cpp: "##x" -> "x", gli altri -> "▁x"
            if types[i] == TOK_CONTROL:
                tokens[i] = tok
            elif tok.startswith("##"):
                tokens[i] = tok[2:]
            else:
                tokens[i] = "▁" + tok
        for tid, a in sorted(added.items()):
            if 0 <= tid < size:
                tokens[tid] = str(a.get("content", ""))
                types[tid] = TOK_CONTROL if (a.get("special") or _looks_special(str(a.get("content", "")))) else TOK_USER_DEFINED
        out_tokens, out_types = _finalize_tokens(tokens, types, None)
        return out_tokens, out_types
    return None


# ----------------------------------------------------------------------------
# Rilevamento dei token speciali e flag
# ----------------------------------------------------------------------------
def _fill_specials(tok: TokenizerData, vocab: dict[str, int], added_content: dict[str, int],
                   tok_cfg: dict, special_map: dict, tok_json: Any, config: dict) -> None:
    def resolve(typ: str) -> int | None:
        tid = _token_id_from_spec(_special_spec(tok_cfg, special_map, tok_json, config, f"{typ}_token"),
                                  vocab, added_content)
        if tid is None:
            cfg_val = config.get(f"{typ}_token_id")
            if isinstance(cfg_val, int) and not isinstance(cfg_val, bool):
                tid = cfg_val
            elif isinstance(cfg_val, list) and cfg_val and isinstance(cfg_val[0], int):
                tid = int(cfg_val[0])
        if tid is None and isinstance(tok_json, dict):
            tid = _token_id_from_spec(tok_json.get(f"{typ}_token"), vocab, added_content)
        if tid is None and typ == "eos":
            # tokenizer_config 'eos_token' puo' essere una lista [eos, eot]
            v = tok_cfg.get("eos_token")
            if isinstance(v, list) and v:
                tid = _token_id_from_spec(v[0], vocab, added_content)
        if tid is None and typ == "pad":
            v = tok_cfg.get("pad_token")
            if v is None and config.get("pad_token_id") is None:
                pass
        return tid

    tok.bos_id = resolve("bos")
    tok.eos_id = resolve("eos")
    tok.unk_id = resolve("unk")
    tok.pad_id = resolve("pad")
    tok.sep_id = resolve("sep")
    tok.cls_id = resolve("cls")
    tok.mask_id = resolve("mask")
    tok.eot_id = _token_id_from_spec(tok_cfg.get("eot_token"), vocab, added_content)
    if tok.eot_id is None:
        ev = config.get("eot_token_id")
        tok.eot_id = int(ev) if isinstance(ev, int) else None
    tok.eom_id = _token_id_from_spec(tok_cfg.get("eom_token"), vocab, added_content)

    # flag add_*_token espliciti da tokenizer_config
    for typ in ("bos", "eos", "sep"):
        v = tok_cfg.get(f"add_{typ}_token")
        if isinstance(v, bool):
            setattr(tok, f"add_{typ}", v)

    # post_processor: ByteLevel / RobertaProcessing / TemplateProcessing
    post = (tok_json or {}).get("post_processor") if isinstance(tok_json, dict) else None
    if isinstance(post, dict):
        procs = post.get("processors") or [post]
        for proc in procs:
            if not isinstance(proc, dict):
                continue
            ptype = proc.get("type")
            if ptype == "ByteLevel":
                if tok.add_bos is None:
                    tok.add_bos = False
                if tok.add_eos is None:
                    tok.add_eos = False
            elif ptype == "RobertaProcessing":
                tok.add_bos = True
                tok.add_eos = True
                tok.add_sep = True
            elif ptype == "TemplateProcessing":
                single = proc.get("single") or []
                first = single[0].get("SpecialToken", {}).get("id") if single and isinstance(single[0], dict) else None
                last = single[-1].get("SpecialToken", {}).get("id") if single and isinstance(single[-1], dict) else None
                if first:
                    if tok.add_bos is None:
                        tok.add_bos = True
                    if first in tok_cfg.get("bos_token", "") if isinstance(tok_cfg.get("bos_token"), str) else False:
                        pass
                if last:
                    if tok.add_eos is None:
                        tok.add_eos = True

    # clean_up_tokenization_spaces
    cs = tok_cfg.get("clean_up_tokenization_spaces")
    if isinstance(cs, bool):
        tok.clean_spaces = cs

    # add_prefix_space / add_space_prefix
    aps = tok_cfg.get("add_prefix_space")
    if isinstance(aps, bool):
        tok.add_space_prefix = aps


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def load_hf_tokenizer(
    hf_dir: Path,
    config: dict,
    pre_type: str | None = None,
    arch: str | None = None,
    tok_model: str = "auto",
) -> TokenizerData:
    """Carica il tokenizer di una cartella Hugging Face e lo converte in TokenizerData."""
    hf_dir = Path(hf_dir)
    tok_json = _read_json_any(hf_dir / "tokenizer.json")
    tok_cfg = _read_json(hf_dir / "tokenizer_config.json")
    special_map = _read_json(hf_dir / "special_tokens_map.json")
    added_json = _read_json(hf_dir / "added_tokens.json")
    added = _collect_added_tokens(tok_json, tok_cfg, special_map, added_json)
    added_content = {str(a["content"]): tid for tid, a in sorted(added.items())}
    model_type = str(config.get("model_type") or "").lower()
    tok_class = str(tok_cfg.get("tokenizer_class") or "")
    vocab_size_cfg = int(config.get("vocab_size") or 0)
    vocab_size_added = (max(added) + 1) if added else 0

    has_tj = isinstance(tok_json, dict) and bool(tok_json)
    has_spm_model = any((hf_dir / n).is_file() for n in ("tokenizer.model", "spiece.model", "sentencepiece.bpe.model"))
    has_vocab_json = (hf_dir / "vocab.json").is_file()
    has_vocab_txt = (hf_dir / "vocab.txt").is_file()
    if not has_tj and not has_spm_model and not has_vocab_json and not has_vocab_txt:
        raise TokenizerError(
            "tokenizer.json non trovato nella cartella del modello: servono i file del tokenizer "
            "(tokenizer.json, oppure tokenizer.model, oppure vocab.json + merges.txt)"
        )

    tj_model = (tok_json or {}).get("model") if has_tj else None
    tj_type = tj_model.get("type") if isinstance(tj_model, dict) else None
    tj_vocab = tj_model.get("vocab") if isinstance(tj_model, dict) else None
    # tokenizer T5 legacy: vocabolario a lista senza "type"
    is_t5_style = isinstance(tj_vocab, list) and (tj_type is None) and bool(tj_vocab) and isinstance(tj_vocab[0], (list, tuple))
    # rileva SentencePiece
    is_spm = False
    spm_hint = False
    if isinstance(tj_model, dict):
        if tj_type == "Unigram":
            spm_hint = True
        elif tj_type == "BPE":
            vocab = tj_vocab if isinstance(tj_vocab, dict) else {}
            sample = list(vocab.keys())[:5000] if isinstance(vocab, dict) else []
            has_sp_mark = any("▁" in t for t in sample)
            has_byte_level_mark = any("Ġ" in t for t in sample)
            byte_fallback = bool(tj_model.get("byte_fallback"))
            decoder_txt = json.dumps((tok_json or {}).get("decoder") or {})
            spm_decoder = ("ByteFallback" in decoder_txt) or ("Fuse" in decoder_txt and "Replace" in decoder_txt and "▁" in decoder_txt)
            if byte_fallback or (has_sp_mark and not has_byte_level_mark and spm_decoder):
                spm_hint = True
    if is_t5_style:
        is_spm = False
    elif tok_model == "gpt2":
        is_spm = False
    elif tok_model == "llama":
        # il modello richiede SentencePiece: usa tokenizer.model se c'e', altrimenti tokenizer.json SPM
        is_spm = has_spm_model or spm_hint
        if not is_spm:
            # alcuni modelli Gemma3 usano un tokenizer BPE byte-level: lascia decidere i file presenti
            is_spm = (not has_tj) and has_spm_model
    elif isinstance(tj_model, dict):
        is_spm = spm_hint
    elif not has_tj:
        # niente tokenizer.json: tokenizer.model -> SPM; vocab.json -> GPT2; vocab.txt -> BERT
        if has_spm_model:
            is_spm = True
    if tok_class and any(k in tok_class for k in ("LlamaTokenizer", "GemmaTokenizer", "CodeLlamaTokenizer",
                                                    "SentencePiece")):
        if has_spm_model and tok_class not in ("T5Tokenizer", "T5TokenizerFast"):
            is_spm = True

    if arch is None:
        arch = str(config.get("_lmc_arch") or model_type)

    def finish(tokens: list[str], token_types: list[int], merges: list[str], scores: list[float] | None,
               tokenizer_model: str, pre: str, kind: str, vocab_for_ids: dict[str, int] | None = None) -> TokenizerData:
        tok = TokenizerData(tokens=tokens, token_types=token_types, merges=merges, scores=scores,
                            tokenizer_model=tokenizer_model, pre=pre, kind=kind, tokenizer_class=tok_class or None)
        # vocabolario per risolvere i token speciali
        id_by_content: dict[str, int] = {}
        for i, t in enumerate(tokens):
            id_by_content.setdefault(t, i)
        if vocab_for_ids:
            for k, v in vocab_for_ids.items():
                id_by_content.setdefault(k, v)
        _fill_specials(tok, vocab_for_ids or {}, added_content or id_by_content, tok_cfg, special_map, tok_json, config)
        tpl = _chat_template_from(hf_dir, tok_json, tok_cfg)
        tok.chat_template = tpl
        return tok

    # ---- T5 legacy / Unigram t5-style ----
    if is_t5_style or tok_model == "t5":
        res = _vocab_t5(tok_json, config, added)
        if res is None and has_spm_model:
            res2 = _spm_from_model_file(hf_dir, config, tok_cfg, tok_json, added, vocab_size_cfg)
            if res2 is not None:
                tokens, types, scores = res2
                tok = finish(tokens, types, [], scores, "t5", "default", "t5")
                # flag normalizer T5
                norm = (tok_json or {}).get("normalizer") if has_tj else None
                if isinstance(norm, dict):
                    if "remove_extra_whitespaces" in norm:
                        tok.remove_extra_whitespaces = bool(norm["remove_extra_whitespaces"])
                    if norm.get("precompiled_charsmap"):
                        try:
                            import base64
                            tok.flags["precompiled_charsmap"] = base64.b64decode(norm["precompiled_charsmap"])
                        except Exception:
                            pass
                if tok.add_space_prefix is None:
                    tok.add_space_prefix = True
                if tok.remove_extra_whitespaces is None:
                    tok.remove_extra_whitespaces = True
                if "precompiled_charsmap" in _spm_last_norm:
                    tok.flags["precompiled_charsmap"] = _spm_last_norm["precompiled_charsmap"]
                return tok
        if res is None:
            raise TokenizerError("Tokenizer T5/Unigram non riconosciuto o non valido")
        tokens, types, scores = res
        tok = finish(tokens, types, [], scores, "t5", "default", "t5")
        tok.add_space_prefix = True
        tok.remove_extra_whitespaces = True
        norm = (tok_json or {}).get("normalizer") if isinstance(tok_json, dict) else None
        if isinstance(norm, dict):
            if isinstance(norm.get("remove_extra_whitespaces"), bool):
                tok.remove_extra_whitespaces = norm["remove_extra_whitespaces"]
            cm = norm.get("precompiled_charsmap")
            if isinstance(cm, str) and cm:
                try:
                    import base64
                    tok.flags["precompiled_charsmap"] = base64.b64decode(cm)
                except Exception:
                    pass
        return tok

    # ---- SentencePiece (modello "llama") ----
    if is_spm or (tok_model == "auto" and not has_tj and has_spm_model):
        vocab_size = vocab_size_cfg
        res = None
        if has_spm_model:
            res = _spm_from_model_file(hf_dir, config, tok_cfg, tok_json, added, vocab_size)
        if res is None and has_tj:
            res = _vocab_from_tokenizer_json_spm(tok_json, vocab_size, added)
        if res is None:
            raise TokenizerError(
                "Tokenizer SentencePiece non riconosciuto: manca tokenizer.model e tokenizer.json "
                "non contiene un vocabolario SentencePiece valido"
            )
        tokens, types, scores = res
        tok_pre = "default"
        tok = finish(tokens, types, [], scores, "llama", tok_pre, "spm")
        if tok.add_space_prefix is None and "add_dummy_prefix" in _spm_last_norm:
            tok.add_space_prefix = bool(_spm_last_norm["add_dummy_prefix"])
        if tok.remove_extra_whitespaces is None and "remove_extra_whitespaces" in _spm_last_norm:
            # il default runtime per SPM e' true; scriviamo solo se disattivato
            if not _spm_last_norm["remove_extra_whitespaces"]:
                tok.remove_extra_whitespaces = False
        return tok

    # ---- BERT / WordPiece ----
    if tok_model == "bert" or (not has_tj and has_vocab_txt and not has_vocab_json and not has_spm_model):
        res_b = _vocab_bert(hf_dir, config, added)
        if res_b is not None:
            tokens, types = res_b
            tok = finish(tokens, types, [], None, "bert", "gpt-2", "bert")
            tok.add_sep = True
            if tok.pad_id is None:
                tok.pad_id = 0
            if tok.unk_id is None:
                tok.unk_id = 100
            if tok.cls_id is None:
                tok.cls_id = 101
            if tok.sep_id is None:
                tok.sep_id = 102
            if tok.mask_id is None:
                tok.mask_id = 103
            return tok

    # ---- BPE byte-level (GPT-2 family) ----
    res_bpe = _vocab_from_gpt2(tok_json, hf_dir, config, added)
    if res_bpe is None:
        # ultimo tentativo: SPM da tokenizer.model
        if has_spm_model:
            vocab_size = vocab_size_cfg
            res = _spm_from_model_file(hf_dir, config, tok_cfg, tok_json, added, vocab_size)
            if res is not None:
                tokens, types, scores = res
                tok = finish(tokens, types, [], scores, "llama", "default", "spm")
                if tok.add_space_prefix is None and "add_dummy_prefix" in _spm_last_norm:
                    tok.add_space_prefix = bool(_spm_last_norm["add_dummy_prefix"])
                return tok
        raise TokenizerError(
            "Tokenizzatore non supportato: serve tokenizer.json (BPE/SentencePiece), "
            "tokenizer.model, vocab.json+merges.txt oppure vocab.txt (BERT)."
        )
    tokens, types, merges = res_bpe
    pre = pre_type or _detect_pre_type(arch, config, tokens, tok_json, tok_cfg, model_type)
    vocab_dict: dict[str, int] = {}
    if isinstance(tj_vocab, dict):
        for k, v in tj_vocab.items():
            try:
                vocab_dict[str(k)] = int(v)
            except (TypeError, ValueError):
                pass
    if not vocab_dict:
        vocab_dict = {t: i for i, t in enumerate(tokens)}
    tok = finish(tokens, types, merges, None, "gpt2", pre, "bpe", vocab_for_ids=vocab_dict)
    return tok


# ----------------------------------------------------------------------------
# Scrittura dei metadati del tokenizer nel GGUF
# ----------------------------------------------------------------------------
def add_tokenizer_to_writer(writer: Any, tok: TokenizerData) -> None:
    """Aggiunge al GGUFWriter tutti i metadati ``tokenizer.*``."""
    writer.add_kv("tokenizer.ggml.model", tok.tokenizer_model)
    if tok.pre:
        writer.add_kv("tokenizer.ggml.pre", tok.pre)
    writer.add_kv("tokenizer.ggml.tokens", tok.tokens, "STRING")
    writer.add_kv("tokenizer.ggml.token_type", tok.token_types, "INT32")
    if tok.scores is not None:
        writer.add_kv("tokenizer.ggml.scores", tok.scores, "FLOAT32")
    if tok.merges:
        writer.add_kv("tokenizer.ggml.merges", tok.merges, "STRING")
    if tok.bos_id is not None:
        writer.add_kv("tokenizer.ggml.bos_token_id", tok.bos_id, "UINT32")
    if tok.eos_id is not None:
        writer.add_kv("tokenizer.ggml.eos_token_id", tok.eos_id, "UINT32")
    if tok.unk_id is not None:
        writer.add_kv("tokenizer.ggml.unknown_token_id", tok.unk_id, "UINT32")
    if tok.pad_id is not None:
        writer.add_kv("tokenizer.ggml.padding_token_id", tok.pad_id, "UINT32")
    if tok.sep_id is not None:
        writer.add_kv("tokenizer.ggml.seperator_token_id", tok.sep_id, "UINT32")
    if tok.mask_id is not None:
        writer.add_kv("tokenizer.ggml.mask_token_id", tok.mask_id, "UINT32")
    if tok.eot_id is not None:
        writer.add_kv("tokenizer.ggml.eot_token_id", tok.eot_id, "UINT32")
    if tok.eom_id is not None:
        writer.add_kv("tokenizer.ggml.eom_token_id", tok.eom_id, "UINT32")
    if tok.add_bos is not None:
        writer.add_kv("tokenizer.ggml.add_bos_token", bool(tok.add_bos), "BOOL")
    if tok.add_eos is not None:
        writer.add_kv("tokenizer.ggml.add_eos_token", bool(tok.add_eos), "BOOL")
    if tok.add_sep is not None:
        writer.add_kv("tokenizer.ggml.add_sep_token", bool(tok.add_sep), "BOOL")
    if tok.add_space_prefix is not None:
        writer.add_kv("tokenizer.ggml.add_space_prefix", bool(tok.add_space_prefix), "BOOL")
    if tok.remove_extra_whitespaces is not None:
        writer.add_kv("tokenizer.ggml.remove_extra_whitespaces", bool(tok.remove_extra_whitespaces), "BOOL")
    if tok.clean_spaces is not None:
        writer.add_kv("tokenizer.ggml.clean_spaces", bool(tok.clean_spaces), "BOOL")
    for k, v in tok.flags.items():
        key = k if k.startswith("tokenizer.") else f"tokenizer.ggml.{k}"
        if isinstance(v, (bytes, bytearray)):
            writer.add_kv(key, list(v), "UINT8")
        else:
            writer.add_kv(key, v)
    if tok.chat_template:
        writer.add_kv("tokenizer.chat_template", tok.chat_template)
