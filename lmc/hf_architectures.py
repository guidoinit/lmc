"""Specifiche delle architetture transformer supportate dal convertitore HF -> GGUF.

Ogni architettura e' descritta da:
  * ``arch``: nome dell'architettura GGUF (general.architecture)
  * ``model_types``: valori di config.json "model_type" riconosciuti
  * ``build``: funzione che produce metadati GGUF e piano dei tensori (con eventuali
    trasformazioni: permutazione RoPE di Q/K, riordino QKV fuso, trasposizioni Conv1D, ...)

I nomi dei tensori e le chiavi dei metadati seguono il formato di llama.cpp / GGUF.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


class HFConvertError(Exception):
    """Errore durante la conversione Hugging Face -> GGUF."""


# ----------------------------------------------------------------------------
# Strutture dati
# ----------------------------------------------------------------------------
@dataclass
class Task:
    """Un tensore di output (o piu' output derivati da trasformazioni)."""

    outputs: tuple[str, ...] = ()
    hf_names: tuple[str, ...] = ()
    fn: Callable[[list[np.ndarray], "Ctx"], dict[str, np.ndarray]] | None = None


@dataclass
class ExtraTensor:
    name: str
    array: np.ndarray
    ggml_type: str | None = None


@dataclass
class Ctx:
    arch: str
    model_type: str
    cfg: dict
    present: set[str]
    n_layers: int
    hidden: int
    inter: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    tok_vocab_size: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class Plan:
    arch: str
    kvs: list[tuple[str, Any, str | None]]
    tasks: list[Task]
    extra_tensors: list[ExtraTensor] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    ctx: "Ctx | None" = None


@dataclass
class ArchSpec:
    arch: str
    model_types: tuple[str, ...]
    label: str
    build: Callable[[dict, set[str], int], Plan]
    hf_archs: tuple[str, ...] = ()
    tokenizer: str = "auto"  # auto | gpt2 | llama | t5 | bert


# ----------------------------------------------------------------------------
# Utility di configurazione
# ----------------------------------------------------------------------------
def g(cfg: dict, *keys: Any, default: Any = None) -> Any:
    """Primo valore non None tra le chiavi indicate."""
    for k in keys:
        if callable(k):
            v = k(cfg)
        else:
            v = cfg.get(k)
        if v is not None:
            return v
    return default


def gs(hf_dir: str, base: str, names: list[str]) -> Any:  # pragma: no cover - helper futuro
    for n in names:
        if f"{base}.{n}.weight" in hf_dir:
            return f"{base}.{n}"
    return None


def _rope_params(cfg: dict) -> dict:
    rp = cfg.get("rope_parameters")
    if not isinstance(rp, dict) or not rp:
        rp = cfg.get("rope_scaling")
    return rp if isinstance(rp, dict) else {}


def _rope_sub(cfg: dict, which: str = "full_attention") -> dict:
    """Parametri RoPE per un tipo di layer ('full_attention' / 'sliding_attention')."""
    rp = _rope_params(cfg)
    if isinstance(rp.get(which), dict):
        merged = {k: v for k, v in rp.items() if not isinstance(v, dict)}
        merged.update(rp[which])
        return merged
    return rp


def rope_theta(cfg: dict, default: float = 10000.0, which: str = "full_attention") -> float:
    rp = _rope_sub(cfg, which)
    t = rp.get("rope_theta", rp.get("theta"))
    if t is None:
        t = g(cfg, "rope_theta", "rotary_emb_base")
    return float(t) if t is not None else float(default)


def rope_theta_opt(cfg: dict, which: str = "full_attention") -> float | None:
    rp = _rope_sub(cfg, which)
    t = rp.get("rope_theta", rp.get("theta"))
    if t is None and which == "sliding_attention":
        t = g(cfg, "local_rope_theta", "rope_local_theta", "rope_theta_local",
              "swa_rope_theta", "rope_local_base_freq")
    if t is None:
        t = g(cfg, "rope_theta", "rotary_emb_base", "global_rope_theta",
              "rope_global_theta", "rope_theta_global")
    return float(t) if t is not None else None


def partial_rotary_factor(cfg: dict) -> float:
    rp = _rope_params(cfg)
    v = g(cfg, "partial_rotary_factor", "rope_pct", "rope_percent", "rotary_pct")
    if v is None:
        v = rp.get("partial_rotary_factor")
    return float(v) if v is not None else 1.0


def n_layers_of(cfg: dict) -> int:
    return int(g(cfg, "num_hidden_layers", "n_layer", "n_layers", "num_layers", default=0))


def hidden_of(cfg: dict) -> int:
    return int(g(cfg, "hidden_size", "n_embd", "d_model", "dim", default=0))


def inter_of(cfg: dict) -> int:
    v = g(cfg, "intermediate_size", "n_inner", "hidden_dim", "d_ff")
    if v is None:
        h = hidden_of(cfg)
        v = 4 * h
    return int(v)


def heads_of(cfg: dict) -> int:
    return int(g(cfg, "num_attention_heads", "n_head", "n_heads", "num_heads", default=0))


def kv_heads_of(cfg: dict, n_heads: int | None = None) -> int:
    nh = n_heads if n_heads is not None else heads_of(cfg)
    v = g(cfg, "num_key_value_heads", "n_kv_heads", "num_kv_heads", "n_head_kv")
    if v is None:
        v = nh
    return int(v)


def ctx_len_of(cfg: dict, default: int = 2048) -> int:
    v = g(cfg, "max_position_embeddings", "n_ctx", "n_positions", "max_length",
          "max_sequence_length", "model_max_length", "seq_length")
    return int(v) if v is not None else default


class CtxBuilder:
    """Piccolo builder per le coppie (chiave, valore, tipo) dei metadati."""

    def __init__(self, arch: str):
        self.arch = arch
        self.items: list[tuple[str, Any, str | None]] = []

    def add(self, key: str, value: Any, vtype: str | None = None) -> "CtxBuilder":
        full = key if key.startswith(("general.", "tokenizer.")) else f"{self.arch}.{key}"
        self.items.append((full, value, vtype))
        return self

    def u32(self, key: str, value: Any) -> "CtxBuilder":
        return self.add(key, int(value), "UINT32")

    def i32(self, key: str, value: Any) -> "CtxBuilder":
        return self.add(key, int(value), "INT32")

    def f32(self, key: str, value: Any) -> "CtxBuilder":
        return self.add(key, float(value), "FLOAT32")

    def bool_(self, key: str, value: Any) -> "CtxBuilder":
        return self.add(key, bool(value), "BOOL")

    def str_(self, key: str, value: Any) -> "CtxBuilder":
        return self.add(key, str(value), "STRING")

    def text(self, key: str, value: Any) -> "CtxBuilder":
        return self.add(key, value)


def add_rope_scaling(m: CtxBuilder, cfg: dict, which: str = "full_attention",
                     force_none: bool = False) -> bool:
    """Scrive i metadati rope.scaling.* (linear / yarn / longrope). Ritorna True se scritti."""
    rp = _rope_sub(cfg, which)
    rtype = rp.get("rope_type", rp.get("type"))
    if isinstance(rtype, str):
        rtype = rtype.lower()
    factor = rp.get("factor")
    if rtype == "linear" and factor is not None:
        m.str_("rope.scaling.type", "linear")
        m.f32("rope.scaling.factor", factor)
    elif rtype == "yarn" and factor is not None:
        m.str_("rope.scaling.type", "yarn")
        m.f32("rope.scaling.factor", factor)
        if rp.get("original_max_position_embeddings") is not None:
            m.u32("rope.scaling.original_context_length", rp["original_max_position_embeddings"])
        if rp.get("truncate") is not None:
            m.bool_("rope.scaling.yarn_truncate", rp["truncate"])
        if rp.get("extrapolation_factor") is not None:
            m.f32("rope.scaling.yarn_ext_factor", rp["extrapolation_factor"])
        attn_f = rp.get("attention_factor", rp.get("attn_factor"))
        if attn_f is not None:
            m.f32("rope.scaling.yarn_attn_factor", attn_f)
        if rp.get("beta_fast") is not None:
            m.f32("rope.scaling.yarn_beta_fast", rp["beta_fast"])
        if rp.get("beta_slow") is not None:
            m.f32("rope.scaling.yarn_beta_slow", rp["beta_slow"])
    elif rtype in ("su", "longrope"):
        m.str_("rope.scaling.type", "longrope")
    elif rtype == "llama3":
        return False  # gestito con il tensore rope_freqs
    elif force_none:
        m.str_("rope.scaling.type", "none")
        return True
    else:
        return False
    return True


def llama3_rope_freqs(cfg: dict, dim: int, which: str = "full_attention") -> np.ndarray | None:
    """Fattori RoPE stile Llama 3 (tensore rope_freqs.weight), se rope_type == llama3."""
    rp = _rope_sub(cfg, which)
    if str(rp.get("rope_type", rp.get("type", ""))).lower() != "llama3":
        return None
    base = float(rp.get("rope_theta", rope_theta_opt(cfg) or 10000.0))
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    factor = float(rp.get("factor", 8.0))
    low_freq_factor = float(rp.get("low_freq_factor", 1.0))
    high_freq_factor = float(rp.get("high_freq_factor", 4.0))
    old_ctx = float(rp.get("original_max_position_embeddings", 8192))

    low_freq_wavelen = old_ctx / low_freq_factor
    high_freq_wavelen = old_ctx / high_freq_factor
    factors: list[float] = []
    for freq in freqs:
        wavelen = 2 * math.pi / float(freq)
        if wavelen < high_freq_wavelen:
            factors.append(1.0)
        elif wavelen > low_freq_wavelen:
            factors.append(factor)
        else:
            smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            factors.append(1.0 / ((1.0 - smooth) / factor + smooth))
    return np.asarray(factors, dtype=np.float32)


# ----------------------------------------------------------------------------
# Trasformazioni tensori (NumPy, float32)
# ----------------------------------------------------------------------------
def x_rope_permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """Permutazione Q/K come in llama.cpp: da layout HF split-half a interleaved."""
    if n_head <= 0 or w.shape[0] % (2 * n_head) != 0:
        if n_head <= 0:
            return w
        # numero di righe non compatibile: meglio non toccare il tensore che corromperlo
        raise HFConvertError(
            f"Permutazione RoPE impossibile: forma {tuple(w.shape)} non compatibile con {n_head} teste"
        )
    return np.ascontiguousarray(
        w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)
    )


def x_reorder_qkv_interleaved(w: np.ndarray, n_head: int) -> np.ndarray:
    """Riordina un QKV fuso [head0(q,k,v), head1(q,k,v), ...] in [tutti i Q, tutti i K, tutti i V]."""
    if n_head <= 0 or w.shape[0] % (3 * n_head) != 0:
        raise HFConvertError(f"Riordino QKV impossibile: forma {tuple(w.shape)} con {n_head} teste")
    head_span = w.shape[0] // (3 * n_head)
    rest = w.shape[1:]
    x = w.reshape(n_head, 3, head_span, *rest)
    return np.ascontiguousarray(np.concatenate([x[:, 0], x[:, 1], x[:, 2]], axis=0).reshape(w.shape))


def x_reorder_falcon_qkv(w: np.ndarray, n_head: int, n_kv_head: int, head_dim: int) -> np.ndarray:
    """Riordino QKV stile Falcon (gruppi kv: [q...q, k, v])."""
    if n_kv_head <= 0 or n_head % n_kv_head != 0:
        raise HFConvertError(f"Falcon: n_head={n_head} non divisibile per n_kv_head={n_kv_head}")
    rest = w.shape[1:]
    groups = n_head // n_kv_head
    if w.shape[0] != (n_head + 2 * n_kv_head) * head_dim:
        raise HFConvertError(
            f"Falcon: forma QKV {tuple(w.shape)} incompatibile con heads={n_head}, kv={n_kv_head}, head_dim={head_dim}"
        )
    qkv = w.reshape(n_kv_head, groups + 2, head_dim, *rest)
    q = qkv[:, :-2].reshape(n_head * head_dim, *rest)
    k = qkv[:, -2:-1].reshape(n_kv_head * head_dim, *rest)
    v = qkv[:, -1:].reshape(n_kv_head * head_dim, *rest)
    return np.ascontiguousarray(np.concatenate([q, k, v], axis=0).reshape(w.shape))


# ----------------------------------------------------------------------------
# Tabelle dichiarative di tensori
# ----------------------------------------------------------------------------
# Voce: (gguf_template, hf_template, required, transform)
# transform: None | callable(arr, ctx) -> arr
TableEntry = tuple[str, str, bool, Callable[[np.ndarray, Ctx], np.ndarray] | None]


def tasks_from_table(ctx: Ctx, table: list[TableEntry], *, transform_names: dict[str, str] | None = None) -> list[Task]:
    """Costruisce i Task da una tabella (gguf, hf, required, xf)."""
    tasks: list[Task] = []
    missing: list[str] = []
    for gguf_t, hf_t, required, xf in table:
        if "{i}" in hf_t or "{i}" in gguf_t:
            for i in range(ctx.n_layers):
                gguf = gguf_t.format(i=i)
                hf = hf_t.format(i=i)
                if hf not in ctx.present:
                    if required:
                        missing.append(hf)
                    continue
                if xf is None:
                    tasks.append(Task(outputs=(gguf,), hf_names=(hf,)))
                else:
                    def fn(arrs: list[np.ndarray], c: Ctx, _xf=xf, _out=gguf) -> dict[str, np.ndarray]:
                        return {_out: _xf(arrs[0], c)}
                    tasks.append(Task(hf_names=(hf,), fn=fn))
        else:
            if hf_t not in ctx.present:
                if required:
                    missing.append(hf_t)
                continue
            if xf is None:
                tasks.append(Task(outputs=(gguf_t,), hf_names=(hf_t,)))
            else:
                def fn(arrs: list[np.ndarray], c: Ctx, _xf=xf, _out=gguf_t) -> dict[str, np.ndarray]:
                    return {_out: _xf(arrs[0], c)}
                tasks.append(Task(hf_names=(hf_t,), fn=fn))
    if missing:
        shown = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
        raise HFConvertError(f"Tensori obbligatori mancanti nel modello: {shown}")
    return tasks


def p_q(a: np.ndarray, c: Ctx) -> np.ndarray:
    return x_rope_permute(a, c.n_heads)


def p_k(a: np.ndarray, c: Ctx) -> np.ndarray:
    return x_rope_permute(a, c.n_kv_heads)


def p_transpose(a: np.ndarray, c: Ctx) -> np.ndarray:
    return np.ascontiguousarray(a.T)


def p_add1(a: np.ndarray, c: Ctx) -> np.ndarray:
    return (a + 1.0).astype(a.dtype if a.dtype.kind == "f" else np.float32, copy=False)


def p_trim_vocab(a: np.ndarray, c: Ctx) -> np.ndarray:
    if c.tok_vocab_size and a.ndim >= 1 and a.shape[0] > c.tok_vocab_size:
        return np.ascontiguousarray(a[:c.tok_vocab_size])
    return a


# ----------------------------------------------------------------------------
# Metadati standard (stile TextModel.set_gguf_parameters di llama.cpp)
# ----------------------------------------------------------------------------
def build_ctx(cfg: dict, arch: str, model_type: str, present: set[str], tok_vocab_size: int,
              *, n_layers: int | None = None, hidden: int | None = None, inter: int | None = None,
              n_heads: int | None = None, n_kv_heads: int | None = None, head_dim: int | None = None,
              vocab_size: int | None = None) -> Ctx:
    nh = int(n_heads if n_heads is not None else heads_of(cfg))
    hid = int(hidden if hidden is not None else hidden_of(cfg))
    hd = int(head_dim if head_dim is not None else (cfg.get("head_dim") or (hid // nh if nh else 0)))
    return Ctx(
        arch=arch, model_type=model_type, cfg=cfg, present=present,
        n_layers=int(n_layers if n_layers is not None else n_layers_of(cfg)),
        hidden=hid, inter=int(inter if inter is not None else inter_of(cfg)),
        n_heads=nh, n_kv_heads=int(n_kv_heads if n_kv_heads is not None else kv_heads_of(cfg, nh)),
        head_dim=hd,
        vocab_size=int(vocab_size if vocab_size is not None else (cfg.get("vocab_size") or tok_vocab_size or len(present))),
        tok_vocab_size=int(tok_vocab_size),
    )


def standard_meta(cfg: dict, ctx: Ctx, *, context: int | None = None, embedding: int | None = None,
                  ffn: int | None = None, head_count: int | None = None, kv_count: int | None = None,
                  rope_dim: int | None = None, rope_theta_value: float | None = None,
                  rms_eps: float | None = None, ln_eps: float | None = None,
                  key_length: int | None = None, value_length: int | None = None,
                  rope_scaling: bool = True, rope_scaling_which: str = "full_attention",
                  force_no_scaling: bool = False, auto_head_dim: bool = True) -> CtxBuilder:
    """Metadati comuni: context/embedding/block/ffn/heads/kv/rope/eps."""
    m = CtxBuilder(ctx.arch)
    if context is None:
        context = ctx_len_of(cfg)
    if embedding is None:
        embedding = ctx.hidden
    if ffn is None:
        ffn = ctx.inter
    if head_count is None:
        head_count = ctx.n_heads
    if kv_count is None:
        kv_count = ctx.n_kv_heads
    if rope_dim is None:
        rope_dim = ctx.head_dim
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", context)
    m.u32("embedding_length", embedding)
    m.u32("feed_forward_length", ffn)
    m.u32("attention.head_count", head_count)
    m.u32("attention.head_count_kv", kv_count)
    if rms_eps is None:
        rms_eps = g(cfg, "rms_norm_eps", "norm_eps")
    if rms_eps is not None:
        m.f32("attention.layer_norm_rms_epsilon", rms_eps)
    if ln_eps is None:
        ln_eps = g(cfg, "layer_norm_eps", "layer_norm_epsilon", "norm_epsilon")
    if ln_eps is not None:
        m.f32("attention.layer_norm_epsilon", ln_eps)
    if rope_theta_value is None:
        rope_theta_value = rope_theta_opt(cfg, rope_scaling_which)
    if rope_theta_value is not None:
        m.f32("rope.freq_base", rope_theta_value)
    if rope_dim:
        m.u32("rope.dimension_count", rope_dim)
    if auto_head_dim and key_length is None and cfg.get("head_dim") is not None:
        key_length = int(cfg["head_dim"])
    if auto_head_dim and value_length is None and cfg.get("head_dim") is not None:
        value_length = int(cfg["head_dim"])
    if key_length is not None:
        m.u32("attention.key_length", key_length)
    if value_length is not None:
        m.u32("attention.value_length", value_length)
    if rope_scaling:
        add_rope_scaling(m, cfg, rope_scaling_which, force_none=force_no_scaling)
    return m


# ----------------------------------------------------------------------------
# Famiglia Llama / Qwen (nomi "model.layers.*")
# ----------------------------------------------------------------------------
def _llama_table(*, permute_qk: bool, extra_qk_norm: bool = False,
                 gate: bool = True, ffn_norm_required: bool = True) -> list[TableEntry]:
    pq = p_q if permute_qk else None
    pk = p_k if permute_qk else None
    table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, None),
        ("output_norm.weight", "model.norm.weight", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", "model.layers.{i}.input_layernorm.weight", True, None),
        ("blk.{i}.attn_q.weight", "model.layers.{i}.self_attn.q_proj.weight", True, pq),
        ("blk.{i}.attn_q.bias", "model.layers.{i}.self_attn.q_proj.bias", False, pq),
        ("blk.{i}.attn_k.weight", "model.layers.{i}.self_attn.k_proj.weight", True, pk),
        ("blk.{i}.attn_k.bias", "model.layers.{i}.self_attn.k_proj.bias", False, pk),
        ("blk.{i}.attn_v.weight", "model.layers.{i}.self_attn.v_proj.weight", True, None),
        ("blk.{i}.attn_v.bias", "model.layers.{i}.self_attn.v_proj.bias", False, None),
    ]
    if extra_qk_norm:
        table += [
            ("blk.{i}.attn_q_norm.weight", "model.layers.{i}.self_attn.q_norm.weight", False, None),
            ("blk.{i}.attn_k_norm.weight", "model.layers.{i}.self_attn.k_norm.weight", False, None),
        ]
    table += [
        ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.o_proj.weight", True, None),
        ("blk.{i}.attn_output.bias", "model.layers.{i}.self_attn.o_proj.bias", False, None),
        ("blk.{i}.ffn_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", ffn_norm_required, None),
    ]
    if gate:
        table.append(("blk.{i}.ffn_gate.weight", "model.layers.{i}.mlp.gate_proj.weight", True, None))
    table += [
        ("blk.{i}.ffn_up.weight", "model.layers.{i}.mlp.up_proj.weight", True, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.down_proj.weight", True, None),
    ]
    return table


def build_llama(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    model_type = str(cfg.get("model_type") or "").lower()
    ctx = build_ctx(cfg, "llama", model_type, present, tok_vocab,
                    n_heads=heads_of(cfg), n_kv_heads=kv_heads_of(cfg))
    rope_dim = int(cfg.get("head_dim") or ctx.head_dim)
    m = standard_meta(cfg, ctx, rope_dim=rope_dim,
                      rope_theta_value=rope_theta(cfg, 10000.0),
                      rms_eps=g(cfg, "rms_norm_eps", "layer_norm_eps", default=1e-6))
    m.u32("vocab_size", ctx.vocab_size)
    # Llama 3.x: fattori RoPE calcolati
    extra: list[ExtraTensor] = []
    rf = llama3_rope_freqs(cfg, rope_dim)
    if rf is not None:
        extra.append(ExtraTensor("rope_freqs.weight", rf))
    tasks = tasks_from_table(ctx, _llama_table(permute_qk=True, extra_qk_norm=True))
    return Plan("llama", m.items, tasks, extra, ctx=ctx)


def build_qwen2(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    model_type = str(cfg.get("model_type") or "").lower()
    ctx = build_ctx(cfg, "qwen2", model_type, present, tok_vocab,
                    n_heads=heads_of(cfg), n_kv_heads=kv_heads_of(cfg))
    m = standard_meta(cfg, ctx, rope_theta_value=rope_theta(cfg, 10000.0, "full_attention"),
                      rms_eps=g(cfg, "rms_norm_eps", default=1e-6), rope_dim=0)
    tasks = tasks_from_table(ctx, _llama_table(permute_qk=False))
    return Plan("qwen2", m.items, tasks, ctx=ctx)


def build_qwen3(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    model_type = str(cfg.get("model_type") or "").lower()
    ctx = build_ctx(cfg, "qwen3", model_type, present, tok_vocab,
                    n_heads=heads_of(cfg), n_kv_heads=kv_heads_of(cfg))
    m = standard_meta(cfg, ctx, rope_theta_value=rope_theta(cfg, 10000.0, "full_attention"),
                      rms_eps=g(cfg, "rms_norm_eps", default=1e-6),
                      key_length=ctx.head_dim, value_length=ctx.head_dim, rope_dim=0)
    tasks = tasks_from_table(ctx, _llama_table(permute_qk=False, extra_qk_norm=True))
    return Plan("qwen3", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# GPT-2 / GPT-J / GPT-NeoX
# ----------------------------------------------------------------------------
def build_gpt2(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = int(g(cfg, "n_embd", "hidden_size", default=0))
    n_heads = int(g(cfg, "n_head", "num_attention_heads", default=0))
    ctx = build_ctx(cfg, "gpt2", "gpt2", present, tok_vocab, hidden=hidden,
                    inter=4 * hidden, n_heads=n_heads, n_kv_heads=n_heads,
                    head_dim=hidden // n_heads if n_heads else 0)
    m = CtxBuilder("gpt2")
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", int(g(cfg, "n_ctx", "n_positions", default=1024)))
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", 4 * hidden)
    m.u32("attention.head_count", n_heads)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_epsilon", "layer_norm_eps", default=1e-5)))
    tp = "transformer." if "transformer.wte.weight" in present else ""
    table: list[TableEntry] = [
        ("token_embd.weight", f"{tp}wte.weight", True, None),
        ("position_embd.weight", f"{tp}wpe.weight", True, None),
        ("output_norm.weight", f"{tp}ln_f.weight", True, None),
        ("output_norm.bias", f"{tp}ln_f.bias", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", f"{tp}h.{{i}}.ln_1.weight", True, None),
        ("blk.{i}.attn_norm.bias", f"{tp}h.{{i}}.ln_1.bias", True, None),
        ("blk.{i}.attn_qkv.weight", f"{tp}h.{{i}}.attn.c_attn.weight", True, p_transpose),
        ("blk.{i}.attn_qkv.bias", f"{tp}h.{{i}}.attn.c_attn.bias", True, None),
        ("blk.{i}.attn_output.weight", f"{tp}h.{{i}}.attn.c_proj.weight", True, p_transpose),
        ("blk.{i}.attn_output.bias", f"{tp}h.{{i}}.attn.c_proj.bias", True, None),
        ("blk.{i}.ffn_norm.weight", f"{tp}h.{{i}}.ln_2.weight", True, None),
        ("blk.{i}.ffn_norm.bias", f"{tp}h.{{i}}.ln_2.bias", True, None),
        ("blk.{i}.ffn_up.weight", f"{tp}h.{{i}}.mlp.c_fc.weight", True, p_transpose),
        ("blk.{i}.ffn_up.bias", f"{tp}h.{{i}}.mlp.c_fc.bias", True, None),
        ("blk.{i}.ffn_down.weight", f"{tp}h.{{i}}.mlp.c_proj.weight", True, p_transpose),
        ("blk.{i}.ffn_down.bias", f"{tp}h.{{i}}.mlp.c_proj.bias", True, None),
    ]
    tasks = tasks_from_table(ctx, table)
    return Plan("gpt2", m.items, tasks, ctx=ctx)


def build_gptj(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = int(g(cfg, "n_embd", "hidden_size", default=0))
    n_heads = int(g(cfg, "n_head", "num_attention_heads", default=0))
    context = int(g(cfg, "n_positions", "max_position_embeddings", default=2048))
    inter = int(g(cfg, "n_inner") or 4 * hidden)
    rotary_dim = int(g(cfg, "rotary_dim", default=hidden // n_heads if n_heads else 0))
    ctx = build_ctx(cfg, "gptj", "gptj", present, tok_vocab, hidden=hidden, inter=inter,
                    n_heads=n_heads, n_kv_heads=n_heads, head_dim=hidden // n_heads if n_heads else 0)
    m = CtxBuilder("gptj")
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", context)
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", inter)
    m.u32("attention.head_count", n_heads)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_epsilon", "layer_norm_eps", default=1e-5)))
    m.u32("rope.dimension_count", rotary_dim)
    m.f32("rope.freq_base", rope_theta(cfg, 10000.0))
    table: list[TableEntry] = [
        ("token_embd.weight", "transformer.wte.weight", True, None),
        ("output_norm.weight", "transformer.ln_f.weight", True, None),
        ("output_norm.bias", "transformer.ln_f.bias", False, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", "transformer.h.{i}.ln_1.weight", True, None),
        ("blk.{i}.attn_norm.bias", "transformer.h.{i}.ln_1.bias", False, None),
        ("blk.{i}.attn_q.weight", "transformer.h.{i}.attn.q_proj.weight", True, None),
        ("blk.{i}.attn_q.bias", "transformer.h.{i}.attn.q_proj.bias", False, None),
        ("blk.{i}.attn_k.weight", "transformer.h.{i}.attn.k_proj.weight", True, None),
        ("blk.{i}.attn_k.bias", "transformer.h.{i}.attn.k_proj.bias", False, None),
        ("blk.{i}.attn_v.weight", "transformer.h.{i}.attn.v_proj.weight", True, None),
        ("blk.{i}.attn_v.bias", "transformer.h.{i}.attn.v_proj.bias", False, None),
        ("blk.{i}.attn_output.weight", "transformer.h.{i}.attn.out_proj.weight", True, None),
        ("blk.{i}.attn_output.bias", "transformer.h.{i}.attn.out_proj.bias", False, None),
        ("blk.{i}.ffn_norm.weight", "transformer.h.{i}.ln_2.weight", True, None),
        ("blk.{i}.ffn_norm.bias", "transformer.h.{i}.ln_2.bias", False, None),
        ("blk.{i}.ffn_up.weight", "transformer.h.{i}.mlp.fc_in.weight", True, None),
        ("blk.{i}.ffn_up.bias", "transformer.h.{i}.mlp.fc_in.bias", False, None),
        ("blk.{i}.ffn_down.weight", "transformer.h.{i}.mlp.fc_out.weight", True, None),
        ("blk.{i}.ffn_down.bias", "transformer.h.{i}.mlp.fc_out.bias", False, None),
    ]
    tasks = tasks_from_table(ctx, table)
    return Plan("gptj", m.items, tasks, ctx=ctx)


def build_gptneox(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = int(g(cfg, "hidden_size", "n_embd", default=0))
    n_heads = int(g(cfg, "num_attention_heads", "n_head", default=0))
    head_dim = hidden // n_heads if n_heads else 0
    rot_pct = g(cfg, "rotary_pct")
    if rot_pct is None:
        rot_pct = _rope_params(cfg).get("partial_rotary_factor", 0.25)
    rope_dim = int(float(rot_pct) * head_dim)
    ctx = build_ctx(cfg, "gptneox", "gpt_neox", present, tok_vocab, hidden=hidden,
                    n_heads=n_heads, n_kv_heads=n_heads, head_dim=head_dim)
    m = CtxBuilder("gptneox")
    m.u32("context_length", int(g(cfg, "max_position_embeddings", default=2048)))
    m.u32("embedding_length", hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("rope.dimension_count", rope_dim)
    m.u32("attention.head_count", n_heads)
    m.bool_("use_parallel_residual", bool(g(cfg, "use_parallel_residual", default=True)))
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_eps", "layer_norm_epsilon", default=1e-5)))
    if cfg.get("hidden_act"):
        m.str_("hidden_activation", cfg["hidden_act"])
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)

    tasks: list[Task] = []
    simple: list[TableEntry] = [
        ("token_embd.weight", "gpt_neox.embed_in.weight", True, None),
        ("output_norm.weight", "gpt_neox.final_layer_norm.weight", True, None),
        ("output_norm.bias", "gpt_neox.final_layer_norm.bias", True, None),
        ("output.weight", "embed_out.weight", False, None),
        ("blk.{i}.attn_norm.weight", "gpt_neox.layers.{i}.input_layernorm.weight", True, None),
        ("blk.{i}.attn_norm.bias", "gpt_neox.layers.{i}.input_layernorm.bias", True, None),
        ("blk.{i}.attn_output.weight", "gpt_neox.layers.{i}.attention.dense.weight", True, None),
        ("blk.{i}.attn_output.bias", "gpt_neox.layers.{i}.attention.dense.bias", True, None),
        ("blk.{i}.ffn_norm.weight", "gpt_neox.layers.{i}.post_attention_layernorm.weight", True, None),
        ("blk.{i}.ffn_norm.bias", "gpt_neox.layers.{i}.post_attention_layernorm.bias", True, None),
        ("blk.{i}.ffn_up.weight", "gpt_neox.layers.{i}.mlp.dense_h_to_4h.weight", True, None),
        ("blk.{i}.ffn_up.bias", "gpt_neox.layers.{i}.mlp.dense_h_to_4h.bias", True, None),
        ("blk.{i}.ffn_down.weight", "gpt_neox.layers.{i}.mlp.dense_4h_to_h.weight", True, None),
        ("blk.{i}.ffn_down.bias", "gpt_neox.layers.{i}.mlp.dense_4h_to_h.bias", True, None),
    ]
    tasks += tasks_from_table(ctx, simple)
    for i in range(ctx.n_layers):
        for suffix in ("weight", "bias"):
            hf = f"gpt_neox.layers.{i}.attention.query_key_value.{suffix}"
            if hf not in present:
                raise HFConvertError(f"Tensore obbligatorio mancante: {hf}")
            def fn(arrs: list[np.ndarray], c: Ctx, _out=f"blk.{i}.attn_qkv.{suffix}") -> dict[str, np.ndarray]:
                return {_out: x_reorder_qkv_interleaved(arrs[0], c.n_heads)}
            tasks.append(Task(hf_names=(hf,), fn=fn))
    return Plan("gptneox", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# Falcon
# ----------------------------------------------------------------------------
def build_falcon(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = int(g(cfg, "hidden_size", default=0))
    n_heads = int(g(cfg, "num_attention_heads", "n_head", default=0))
    head_dim = hidden // n_heads if n_heads else 0
    new_dec = bool(cfg.get("new_decoder_architecture", False))
    if new_dec:
        n_kv = int(g(cfg, "num_kv_heads", "n_head_kv", default=1) or 1)
    elif cfg.get("multi_query", True):
        n_kv = 1
    else:
        n_kv = n_heads
    ctx = build_ctx(cfg, "falcon", "falcon", present, tok_vocab, hidden=hidden,
                    inter=4 * hidden, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("falcon")
    m.u32("context_length", 2048)
    m.str_("tensor_data_layout", "jploski")
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", 4 * hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_epsilon", "layer_norm_eps", default=1e-5)))
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)

    simple: list[TableEntry] = [
        ("token_embd.weight", "transformer.word_embeddings.weight", True, None),
        ("output_norm.weight", "transformer.ln_f.weight", True, None),
        ("output_norm.bias", "transformer.ln_f.bias", False, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_output.weight", "transformer.h.{i}.self_attention.dense.weight", True, None),
        ("blk.{i}.attn_output.bias", "transformer.h.{i}.self_attention.dense.bias", False, None),
        ("blk.{i}.ffn_up.weight", "transformer.h.{i}.mlp.dense_h_to_4h.weight", True, None),
        ("blk.{i}.ffn_up.bias", "transformer.h.{i}.mlp.dense_h_to_4h.bias", False, None),
        ("blk.{i}.ffn_down.weight", "transformer.h.{i}.mlp.dense_4h_to_h.weight", True, None),
        ("blk.{i}.ffn_down.bias", "transformer.h.{i}.mlp.dense_4h_to_h.bias", False, None),
    ]
    tasks = tasks_from_table(ctx, simple)
    for i in range(ctx.n_layers):
        # norme: architettura nuova -> ln_mlp/ln_attn; classica -> input_layernorm
        if f"transformer.h.{i}.ln_mlp.weight" in present:
            norm_pairs = [("attn_norm", f"transformer.h.{i}.ln_mlp"),
                          ("attn_norm_2", f"transformer.h.{i}.ln_attn")]
        else:
            norm_pairs = [("attn_norm", f"transformer.h.{i}.input_layernorm")]
        for gsuffix, base in norm_pairs:
            for suf in ("weight", "bias"):
                hf = f"{base}.{suf}"
                if hf in present:
                    tasks.append(Task(outputs=(f"blk.{i}.{gsuffix}.{suf}",), hf_names=(hf,)))
        for suf in ("weight", "bias"):
            hf = f"transformer.h.{i}.self_attention.query_key_value.{suf}"
            if hf not in present:
                continue
            def fn(arrs: list[np.ndarray], c: Ctx, _out=f"blk.{i}.attn_qkv.{suf}") -> dict[str, np.ndarray]:
                return {_out: x_reorder_falcon_qkv(arrs[0], c.n_heads, c.n_kv_heads, c.head_dim)}
            tasks.append(Task(hf_names=(hf,), fn=fn))
    return Plan("falcon", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# BLOOM
# ----------------------------------------------------------------------------
def build_bloom(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = int(g(cfg, "hidden_size", "n_embed", default=0))
    n_heads = int(g(cfg, "n_head", "num_attention_heads", default=0))
    context = int(g(cfg, "seq_length", "max_position_embeddings", default=hidden))
    ctx = build_ctx(cfg, "bloom", "bloom", present, tok_vocab, hidden=hidden, inter=4 * hidden,
                    n_heads=n_heads, n_kv_heads=n_heads, head_dim=hidden // n_heads if n_heads else 0)
    m = CtxBuilder("bloom")
    m.u32("context_length", context)
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", 4 * hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_heads)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_epsilon", "layer_norm_eps", default=1e-5)))

    tp = "transformer." if "transformer.word_embeddings.weight" in present else ""
    table: list[TableEntry] = [
        ("token_embd.weight", f"{tp}word_embeddings.weight", True, None),
        ("token_embd_norm.weight", f"{tp}word_embeddings_layernorm.weight", True, None),
        ("token_embd_norm.bias", f"{tp}word_embeddings_layernorm.bias", True, None),
        ("output_norm.weight", f"{tp}ln_f.weight", True, None),
        ("output_norm.bias", f"{tp}ln_f.bias", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", f"{tp}h.{{i}}.input_layernorm.weight", True, None),
        ("blk.{i}.attn_norm.bias", f"{tp}h.{{i}}.input_layernorm.bias", True, None),
        ("blk.{i}.attn_output.weight", f"{tp}h.{{i}}.self_attention.dense.weight", True, None),
        ("blk.{i}.attn_output.bias", f"{tp}h.{{i}}.self_attention.dense.bias", True, None),
        ("blk.{i}.ffn_norm.weight", f"{tp}h.{{i}}.post_attention_layernorm.weight", True, None),
        ("blk.{i}.ffn_norm.bias", f"{tp}h.{{i}}.post_attention_layernorm.bias", True, None),
        ("blk.{i}.ffn_up.weight", f"{tp}h.{{i}}.mlp.dense_h_to_4h.weight", True, None),
        ("blk.{i}.ffn_up.bias", f"{tp}h.{{i}}.mlp.dense_h_to_4h.bias", True, None),
        ("blk.{i}.ffn_down.weight", f"{tp}h.{{i}}.mlp.dense_4h_to_h.weight", True, None),
        ("blk.{i}.ffn_down.bias", f"{tp}h.{{i}}.mlp.dense_4h_to_h.bias", True, None),
    ]
    tasks = tasks_from_table(ctx, table)
    for i in range(ctx.n_layers):
        for suf in ("weight", "bias"):
            hf = f"{tp}h.{i}.self_attention.query_key_value.{suf}"
            if hf not in present:
                raise HFConvertError(f"Tensore obbligatorio mancante: {hf}")
            def fn(arrs: list[np.ndarray], c: Ctx, _out=f"blk.{i}.attn_qkv.{suf}") -> dict[str, np.ndarray]:
                return {_out: x_reorder_qkv_interleaved(arrs[0], c.n_heads)}
            tasks.append(Task(hf_names=(hf,), fn=fn))
    return Plan("bloom", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# MPT
# ----------------------------------------------------------------------------
def build_mpt(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = int(g(cfg, "d_model", default=0))
    n_heads = int(g(cfg, "n_heads", default=0))
    attn_cfg = cfg.get("attn_config") or {}
    kv_n = attn_cfg.get("kv_n_heads")
    n_kv = int(kv_n) if kv_n else n_heads
    ctx = build_ctx(cfg, "mpt", "mpt", present, tok_vocab, hidden=hidden, inter=4 * hidden,
                    n_heads=n_heads, n_kv_heads=n_kv, head_dim=hidden // n_heads if n_heads else 0)
    m = CtxBuilder("mpt")
    m.u32("context_length", int(g(cfg, "max_seq_len", "max_position_embeddings", default=2048)))
    m.u32("embedding_length", hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("feed_forward_length", 4 * hidden)
    m.u32("attention.head_count", n_heads)
    if kv_n:
        m.u32("attention.head_count_kv", n_kv)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_epsilon", default=1e-5)))
    if attn_cfg.get("clip_qkv") is not None:
        m.f32("attention.clamp_kqv", attn_cfg["clip_qkv"])
    if attn_cfg.get("alibi"):
        m.f32("attention.max_alibi_bias", float(attn_cfg.get("alibi_bias_max", 8)))
    else:
        m.f32("attention.max_alibi_bias", 0.0)
    table: list[TableEntry] = [
        ("token_embd.weight", "transformer.wte.weight", True, None),
        ("output_norm.weight", "transformer.norm_f.weight", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", "transformer.blocks.{i}.norm_1.weight", True, None),
        ("blk.{i}.attn_qkv.weight", "transformer.blocks.{i}.attn.Wqkv.weight", True, None),
        ("blk.{i}.attn_output.weight", "transformer.blocks.{i}.attn.out_proj.weight", True, None),
        ("blk.{i}.ffn_norm.weight", "transformer.blocks.{i}.norm_2.weight", True, None),
        ("blk.{i}.ffn_up.weight", "transformer.blocks.{i}.ffn.up_proj.weight", True, None),
        ("blk.{i}.ffn_down.weight", "transformer.blocks.{i}.ffn.down_proj.weight", True, None),
    ]
    if cfg.get("learned_pos_emb"):
        table.append(("position_embd.weight", "transformer.wpe.weight", True, None))
    # eventuali tensori "scales" (ALiBi) -> blk.i.attn_q_norm/k_norm? llama.cpp mpt: scales -> act.scales?
    tasks = tasks_from_table(ctx, table)
    for i in range(ctx.n_layers):
        hf = f"transformer.blocks.{i}.attn.Wqkv.bias"
        if hf in present:
            tasks.append(Task(outputs=(f"blk.{i}.attn_qkv.bias",), hf_names=(hf,)))
    # attn_q_norm / attn_k_norm per ALiBi (se presenti come "scales")
    for i in range(ctx.n_layers):
        for src_key, dst in (("attn.Wqkv.scales", "attn_q_norm"),):
            hf = f"transformer.blocks.{i}.{src_key}"
            if hf in present:
                tasks.append(Task(outputs=(f"blk.{i}.attn_q_norm.weight",), hf_names=(hf,)))
    return Plan("mpt", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# Phi-2 / Phi-3
# ----------------------------------------------------------------------------
def build_phi2(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = int(g(cfg, "hidden_size", "n_embd", default=0))
    n_heads = int(g(cfg, "num_attention_heads", "n_head", default=0))
    head_dim = hidden // n_heads if n_heads else 0
    rot_pct = g(cfg, "partial_rotary_factor")
    if rot_pct is None:
        rot_pct = _rope_params(cfg).get("partial_rotary_factor", 0.4)
    rope_dim = int(float(rot_pct) * hidden) // n_heads if n_heads else 0
    context = int(g(cfg, "n_positions", "max_position_embeddings", default=2048))
    ctx = build_ctx(cfg, "phi2", "phi", present, tok_vocab, hidden=hidden, inter=4 * hidden,
                    n_heads=n_heads, n_kv_heads=n_heads, head_dim=head_dim)
    m = CtxBuilder("phi2")
    m.u32("context_length", context)
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", 4 * hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_heads)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_epsilon", "layer_norm_eps", default=1e-5)))
    m.u32("rope.dimension_count", rope_dim)
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)

    fused_qkv = "model.layers.0.mixer.Wqkv.weight" in present
    table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, None),
        ("output_norm.weight", "model.final_layernorm.weight", True, None),
        ("output_norm.bias", "model.final_layernorm.bias", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("output.bias", "lm_head.bias", False, None),
        ("blk.{i}.attn_norm.weight", "model.layers.{i}.input_layernorm.weight", True, None),
        ("blk.{i}.attn_norm.bias", "model.layers.{i}.input_layernorm.bias", True, None),
    ]
    if fused_qkv:
        table += [
            ("blk.{i}.attn_qkv.weight", "model.layers.{i}.mixer.Wqkv.weight", True, None),
            ("blk.{i}.attn_qkv.bias", "model.layers.{i}.mixer.Wqkv.bias", True, None),
            ("blk.{i}.attn_output.weight", "model.layers.{i}.mixer.out_proj.weight", True, None),
            ("blk.{i}.attn_output.bias", "model.layers.{i}.mixer.out_proj.bias", True, None),
        ]
    else:
        table += [
            ("blk.{i}.attn_q.weight", "model.layers.{i}.self_attn.q_proj.weight", True, None),
            ("blk.{i}.attn_q.bias", "model.layers.{i}.self_attn.q_proj.bias", True, None),
            ("blk.{i}.attn_k.weight", "model.layers.{i}.self_attn.k_proj.weight", True, None),
            ("blk.{i}.attn_k.bias", "model.layers.{i}.self_attn.k_proj.bias", True, None),
            ("blk.{i}.attn_v.weight", "model.layers.{i}.self_attn.v_proj.weight", True, None),
            ("blk.{i}.attn_v.bias", "model.layers.{i}.self_attn.v_proj.bias", True, None),
            ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.dense.weight", True, None),
            ("blk.{i}.attn_output.bias", "model.layers.{i}.self_attn.dense.bias", True, None),
        ]
    table += [
        ("blk.{i}.ffn_up.weight", "model.layers.{i}.mlp.fc1.weight", True, None),
        ("blk.{i}.ffn_up.bias", "model.layers.{i}.mlp.fc1.bias", True, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.fc2.weight", True, None),
        ("blk.{i}.ffn_down.bias", "model.layers.{i}.mlp.fc2.bias", True, None),
    ]
    tasks = tasks_from_table(ctx, table)
    return Plan("phi2", m.items, tasks, ctx=ctx)


def build_phi3(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = int(g(cfg, "hidden_size", "n_embd", default=0))
    n_heads = int(g(cfg, "num_attention_heads", "n_head", default=0))
    n_kv = kv_heads_of(cfg, n_heads)
    head_dim = hidden // n_heads if n_heads else 0
    ctx = build_ctx(cfg, "phi3", "phi3", present, tok_vocab, hidden=hidden,
                    n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    max_pos = int(g(cfg, "max_position_embeddings", "n_positions", default=4096))
    orig_max_pos = g(cfg, "original_max_position_embeddings")
    rp = _rope_sub(cfg)
    if orig_max_pos is None:
        orig_max_pos = rp.get("original_max_position_embeddings", max_pos)
    orig_max_pos = int(orig_max_pos)
    rot_pct = partial_rotary_factor(cfg)
    rope_dims = int(rot_pct * hidden) // n_heads if n_heads else 0
    m = CtxBuilder("phi3")
    m.u32("context_length", max_pos)
    m.u32("rope.scaling.original_context_length", orig_max_pos)
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("block_count", ctx.n_layers)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.f32("attention.layer_norm_rms_epsilon", float(g(cfg, "rms_norm_eps", "layer_norm_eps", default=1e-5)))
    m.u32("rope.dimension_count", rope_dims)
    m.f32("rope.freq_base", rope_theta(cfg, 10000.0))
    sliding = cfg.get("sliding_window")
    m.u32("attention.sliding_window", sliding if sliding is not None else 0)

    extra: list[ExtraTensor] = []
    long_factors = rp.get("long_factor")
    short_factors = rp.get("short_factor")
    rtype = str(rp.get("rope_type", rp.get("type", ""))).lower()
    if rtype in ("su", "longrope"):
        m.str_("rope.scaling.type", "longrope")
        scale = max_pos / orig_max_pos if orig_max_pos else 1.0
        if rtype == "su" or rtype == "longrope":
            attn_factor = math.sqrt(1 + math.log(scale) / math.log(orig_max_pos)) if scale > 1.0 and orig_max_pos > 1 else 1.0
        else:
            attn_factor = 0.1 * math.log(scale) + 1.0 if scale > 1.0 else 1.0
        m.f32("rope.scaling.attn_factor", attn_factor)
        if long_factors is not None and short_factors is not None:
            if len(long_factors) == len(short_factors) == rope_dims // 2:
                extra.append(ExtraTensor("rope_factors_long.weight", np.asarray(long_factors, dtype=np.float32)))
                extra.append(ExtraTensor("rope_factors_short.weight", np.asarray(short_factors, dtype=np.float32)))
    elif rtype == "yarn":
        add_rope_scaling(m, cfg)

    tasks: list[Task] = []
    base_table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, None),
        ("output_norm.weight", "model.norm.weight", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", "model.layers.{i}.input_layernorm.weight", True, None),
        ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.o_proj.weight", True, None),
        ("blk.{i}.ffn_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", True, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.down_proj.weight", True, None),
    ]
    tasks += tasks_from_table(ctx, base_table)

    fused_qkv = "model.layers.0.self_attn.qkv_proj.weight" in present
    fused_gate_up = "model.layers.0.mlp.gate_up_proj.weight" in present or "model.layers.0.mlp.gate_up_proj" in present
    for i in range(ctx.n_layers):
        if fused_qkv:
            hf = f"model.layers.{i}.self_attn.qkv_proj.weight"
            if hf not in present:
                raise HFConvertError(f"Tensore obbligatorio mancante: {hf}")
            tasks.append(Task(outputs=(f"blk.{i}.attn_qkv.weight",), hf_names=(hf,)))
            hfb = f"model.layers.{i}.self_attn.qkv_proj.bias"
            if hfb in present:
                tasks.append(Task(outputs=(f"blk.{i}.attn_qkv.bias",), hf_names=(hfb,)))
        else:
            names = [f"model.layers.{i}.self_attn.{p}_proj.weight" for p in ("q", "k", "v")]
            if not all(n in present for n in names):
                raise HFConvertError("Phi-3: mancano i tensori di attenzione (q/k/v o qkv_proj)")
            def fn_qkv(arrs: list[np.ndarray], c: Ctx, _out=f"blk.{i}.attn_qkv.weight") -> dict[str, np.ndarray]:
                return {_out: np.ascontiguousarray(np.concatenate(arrs, axis=0))}
            tasks.append(Task(hf_names=tuple(names), fn=fn_qkv))
            bnames = [f"model.layers.{i}.self_attn.{p}_proj.bias" for p in ("q", "k", "v")]
            if all(n in present for n in bnames):
                def fn_qkvb(arrs: list[np.ndarray], c: Ctx, _out=f"blk.{i}.attn_qkv.bias") -> dict[str, np.ndarray]:
                    return {_out: np.ascontiguousarray(np.concatenate(arrs, axis=0))}
                tasks.append(Task(hf_names=tuple(bnames), fn=fn_qkvb))
        if fused_gate_up:
            hf = f"model.layers.{i}.mlp.gate_up_proj.weight"
            if hf in present:
                tasks.append(Task(outputs=(f"blk.{i}.ffn_up.weight",), hf_names=(hf,)))
            else:
                hf = f"model.layers.{i}.mlp.gate_up_proj"
                tasks.append(Task(outputs=(f"blk.{i}.ffn_up.weight",), hf_names=(hf,)))
        else:
            gn = f"model.layers.{i}.mlp.gate_proj.weight"
            un = f"model.layers.{i}.mlp.up_proj.weight"
            if gn in present and un in present:
                def fn_gu(arrs: list[np.ndarray], c: Ctx, _out=f"blk.{i}.ffn_up.weight") -> dict[str, np.ndarray]:
                    return {_out: np.ascontiguousarray(np.concatenate(arrs, axis=0))}
                tasks.append(Task(hf_names=(gn, un), fn=fn_gu))
            else:
                raise HFConvertError(f"Phi-3: mancano gate_proj/up_proj o gate_up_proj al layer {i}")
    return Plan("phi3", m.items, tasks, extra, ctx=ctx)


# ----------------------------------------------------------------------------
# Gemma / Gemma 2 / Gemma 3
# ----------------------------------------------------------------------------
def _gemma_table(level: int) -> list[TableEntry]:
    # level 1 = Gemma, 2 = Gemma2, 3 = Gemma3
    table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, p_trim_vocab if level >= 3 else None),
        ("output_norm.weight", "model.norm.weight", True, p_add1),
        ("blk.{i}.attn_norm.weight", "model.layers.{i}.input_layernorm.weight", True, p_add1),
        ("blk.{i}.attn_q.weight", "model.layers.{i}.self_attn.q_proj.weight", True, None),
        ("blk.{i}.attn_k.weight", "model.layers.{i}.self_attn.k_proj.weight", True, None),
        ("blk.{i}.attn_v.weight", "model.layers.{i}.self_attn.v_proj.weight", True, None),
        ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.o_proj.weight", True, None),
        ("blk.{i}.ffn_gate.weight", "model.layers.{i}.mlp.gate_proj.weight", True, None),
        ("blk.{i}.ffn_up.weight", "model.layers.{i}.mlp.up_proj.weight", True, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.down_proj.weight", True, None),
    ]
    if level == 1:
        table.append(("blk.{i}.ffn_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", True, p_add1))
    else:
        table += [
            ("blk.{i}.post_attention_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", True, p_add1),
            ("blk.{i}.ffn_norm.weight", "model.layers.{i}.pre_feedforward_layernorm.weight", True, p_add1),
            ("blk.{i}.post_ffw_norm.weight", "model.layers.{i}.post_feedforward_layernorm.weight", True, p_add1),
        ]
    if level >= 3:
        table += [
            ("blk.{i}.attn_q_norm.weight", "model.layers.{i}.self_attn.q_norm.weight", False, p_add1),
            ("blk.{i}.attn_k_norm.weight", "model.layers.{i}.self_attn.k_norm.weight", False, p_add1),
        ]
    return table


def build_gemma(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads) if cfg.get("num_key_value_heads") is not None else n_heads
    head_dim = int(cfg.get("head_dim") or (hidden // n_heads if n_heads else 0))
    ctx = build_ctx(cfg, "gemma", "gemma", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("gemma")
    m.u32("context_length", int(g(cfg, "max_position_embeddings", default=8192)))
    m.u32("embedding_length", hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.f32("attention.layer_norm_rms_epsilon", float(g(cfg, "rms_norm_eps", default=1e-6)))
    m.u32("attention.key_length", head_dim)
    m.u32("attention.value_length", head_dim)
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)
    tasks = tasks_from_table(ctx, _gemma_table(1))
    return Plan("gemma", m.items, tasks, ctx=ctx)


def build_gemma2(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads) if cfg.get("num_key_value_heads") is not None else n_heads
    head_dim = int(cfg.get("head_dim") or (hidden // n_heads if n_heads else 0))
    ctx = build_ctx(cfg, "gemma2", "gemma2", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("gemma2")
    m.u32("context_length", int(g(cfg, "max_position_embeddings", default=8192)))
    m.u32("embedding_length", hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.f32("attention.layer_norm_rms_epsilon", float(g(cfg, "rms_norm_eps", default=1e-6)))
    m.u32("attention.key_length", head_dim)
    m.u32("attention.value_length", head_dim)
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)
    if cfg.get("attn_logit_softcapping") is not None:
        m.f32("attn_logit_softcapping", cfg["attn_logit_softcapping"])
    if cfg.get("final_logit_softcapping") is not None:
        m.f32("final_logit_softcapping", cfg["final_logit_softcapping"])
    if cfg.get("sliding_window") is not None:
        m.u32("attention.sliding_window", cfg["sliding_window"])
    tasks = tasks_from_table(ctx, _gemma_table(2))
    return Plan("gemma2", m.items, tasks, ctx=ctx)


def build_gemma3(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = int(cfg.get("num_attention_heads") or 8)
    hidden = hidden_of(cfg)
    n_kv = int(cfg.get("num_key_value_heads") or 4)
    head_dim = int(cfg.get("head_dim") or 256)
    ctx = build_ctx(cfg, "gemma3", "gemma3", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("gemma3")
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", int(cfg.get("max_position_embeddings") or 131072))
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.f32("attention.layer_norm_rms_epsilon", float(cfg.get("rms_norm_eps") or 1e-6))
    m.u32("attention.key_length", head_dim)
    m.u32("attention.value_length", head_dim)
    m.f32("rope.freq_base", rope_theta(cfg, 1_000_000.0, "full_attention"))
    swa_theta = rope_theta_opt(cfg, "sliding_attention")
    if swa_theta is not None:
        m.f32("rope.freq_base_swa", swa_theta)
    if cfg.get("final_logit_softcapping"):
        m.f32("final_logit_softcapping", cfg["final_logit_softcapping"])
    if cfg.get("sliding_window_pattern") != 1 and cfg.get("sliding_window") is not None:
        m.u32("attention.sliding_window", cfg["sliding_window"])
    if cfg.get("sliding_window_pattern") is not None:
        pattern = cfg["sliding_window_pattern"]
        if isinstance(pattern, bool):
            pattern = [pattern] * ctx.n_layers
        if isinstance(pattern, list) and len(pattern) == ctx.n_layers:
            m.add("attention.sliding_window_pattern", [bool(x) for x in pattern], "BOOL")
    tasks = tasks_from_table(ctx, _gemma_table(3))
    return Plan("gemma3", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# StableLM
# ----------------------------------------------------------------------------
def build_stablelm(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads)
    head_dim = int(cfg.get("head_dim") or (hidden // n_heads if n_heads else 0))
    rot_pct = partial_rotary_factor(cfg)
    ctx = build_ctx(cfg, "stablelm", "stablelm", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    ctx.inter = inter_of(cfg)
    m = CtxBuilder("stablelm")
    m.u32("context_length", int(g(cfg, "max_position_embeddings", default=4096)))
    m.u32("embedding_length", hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("rope.dimension_count", int(rot_pct * head_dim))
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.bool_("use_parallel_residual", bool(g(cfg, "use_parallel_residual", default=True)))
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_eps", "norm_eps", "layer_norm_epsilon", default=1e-5)))
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)

    table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, None),
        ("output_norm.weight", "model.norm.weight", True, None),
        ("output_norm.bias", "model.norm.bias", False, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", "model.layers.{i}.input_layernorm.weight", True, None),
        ("blk.{i}.attn_norm.bias", "model.layers.{i}.input_layernorm.bias", False, None),
        ("blk.{i}.attn_q.weight", "model.layers.{i}.self_attn.q_proj.weight", True, None),
        ("blk.{i}.attn_q.bias", "model.layers.{i}.self_attn.q_proj.bias", False, None),
        ("blk.{i}.attn_k.weight", "model.layers.{i}.self_attn.k_proj.weight", True, None),
        ("blk.{i}.attn_k.bias", "model.layers.{i}.self_attn.k_proj.bias", False, None),
        ("blk.{i}.attn_v.weight", "model.layers.{i}.self_attn.v_proj.weight", True, None),
        ("blk.{i}.attn_v.bias", "model.layers.{i}.self_attn.v_proj.bias", False, None),
        ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.o_proj.weight", True, None),
        ("blk.{i}.ffn_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", True, None),
        ("blk.{i}.ffn_norm.bias", "model.layers.{i}.post_attention_layernorm.bias", False, None),
        ("blk.{i}.ffn_gate.weight", "model.layers.{i}.mlp.gate_proj.weight", True, None),
        ("blk.{i}.ffn_up.weight", "model.layers.{i}.mlp.up_proj.weight", True, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.down_proj.weight", True, None),
    ]
    tasks = tasks_from_table(ctx, table)
    # q/k layernorm: forma singola oppure per-testa (norms.{j}.weight)
    for i in range(ctx.n_layers):
        for dst, base, count in (("attn_q_norm", f"model.layers.{i}.self_attn.q_layernorm", n_heads),
                                 ("attn_k_norm", f"model.layers.{i}.self_attn.k_layernorm", n_kv)):
            single = f"{base}.weight"
            if single in present:
                tasks.append(Task(outputs=(f"blk.{i}.{dst}.weight",), hf_names=(single,)))
                continue
            per_head = [f"{base}.norms.{j}.weight" for j in range(count)]
            if all(p in present for p in per_head):
                def fn_stack(arrs: list[np.ndarray], c: Ctx, _out=f"blk.{i}.{dst}.weight") -> dict[str, np.ndarray]:
                    return {_out: np.ascontiguousarray(np.stack(arrs, axis=0))}
                tasks.append(Task(hf_names=tuple(per_head), fn=fn_stack))
    return Plan("stablelm", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# OLMo / OLMo 2
# ----------------------------------------------------------------------------
def build_olmo(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads)
    head_dim = hidden // n_heads if n_heads else 0
    ctx = build_ctx(cfg, "olmo", "olmo", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("olmo")
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", int(g(cfg, "max_position_embeddings", "max_sequence_length", default=2048)))
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_eps", "layer_norm_epsilon", "rms_norm_eps", default=1e-5)))
    if cfg.get("clip_qkv") is not None:
        m.f32("attention.clamp_kqv", cfg["clip_qkv"])
    table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_q.weight", "model.layers.{i}.self_attn.q_proj.weight", True, p_q),
        ("blk.{i}.attn_k.weight", "model.layers.{i}.self_attn.k_proj.weight", True, p_k),
        ("blk.{i}.attn_v.weight", "model.layers.{i}.self_attn.v_proj.weight", True, None),
        ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.o_proj.weight", True, None),
        ("blk.{i}.ffn_gate.weight", "model.layers.{i}.mlp.gate_proj.weight", True, None),
        ("blk.{i}.ffn_up.weight", "model.layers.{i}.mlp.up_proj.weight", True, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.down_proj.weight", True, None),
    ]
    tasks = tasks_from_table(ctx, table)
    return Plan("olmo", m.items, tasks, ctx=ctx)


def build_olmo2(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads)
    head_dim = hidden // n_heads if n_heads else 0
    ctx = build_ctx(cfg, "olmo2", "olmo2", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("olmo2")
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", int(g(cfg, "max_position_embeddings", default=4096)))
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)
    m.f32("attention.layer_norm_rms_epsilon", float(g(cfg, "rms_norm_eps", default=1e-6)))
    if cfg.get("sliding_window") is not None:
        m.u32("attention.sliding_window", cfg["sliding_window"])
        pattern: list[bool] = []
        if isinstance(cfg.get("layer_types"), list) and len(cfg["layer_types"]) == ctx.n_layers:
            pattern = [t == "sliding_attention" for t in cfg["layer_types"]]
        else:
            pattern = [(i + 1) % 4 != 0 for i in range(ctx.n_layers)]
        m.add("attention.sliding_window_pattern", pattern, "BOOL")
    table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, None),
        ("output_norm.weight", "model.norm.weight", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_q.weight", "model.layers.{i}.self_attn.q_proj.weight", True, None),
        ("blk.{i}.attn_k.weight", "model.layers.{i}.self_attn.k_proj.weight", True, None),
        ("blk.{i}.attn_v.weight", "model.layers.{i}.self_attn.v_proj.weight", True, None),
        ("blk.{i}.attn_q_norm.weight", "model.layers.{i}.self_attn.q_norm.weight", False, None),
        ("blk.{i}.attn_k_norm.weight", "model.layers.{i}.self_attn.k_norm.weight", False, None),
        ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.o_proj.weight", True, None),
        ("blk.{i}.post_attention_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", True, None),
        ("blk.{i}.post_ffw_norm.weight", "model.layers.{i}.post_feedforward_layernorm.weight", True, None),
        ("blk.{i}.ffn_gate.weight", "model.layers.{i}.mlp.gate_proj.weight", True, None),
        ("blk.{i}.ffn_up.weight", "model.layers.{i}.mlp.up_proj.weight", True, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.down_proj.weight", True, None),
    ]
    tasks = tasks_from_table(ctx, table)
    return Plan("olmo2", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# StarCoder / StarCoder2
# ----------------------------------------------------------------------------
def build_starcoder(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = int(g(cfg, "n_embd", "hidden_size", default=0))
    n_heads = int(g(cfg, "n_head", "num_attention_heads", default=0))
    multi_query = bool(cfg.get("multi_query", False))
    n_kv = 1 if multi_query else n_heads
    ctx = build_ctx(cfg, "starcoder", "gpt_bigcode", present, tok_vocab, hidden=hidden, inter=4 * hidden,
                    n_heads=n_heads, n_kv_heads=n_kv, head_dim=hidden // n_heads if n_heads else 0)
    m = CtxBuilder("starcoder")
    m.u32("context_length", int(g(cfg, "n_positions", "max_position_embeddings", default=8192)))
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", 4 * hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_epsilon", "layer_norm_eps", default=1e-5)))
    table: list[TableEntry] = [
        ("token_embd.weight", "transformer.wte.weight", True, None),
        ("position_embd.weight", "transformer.wpe.weight", True, None),
        ("output_norm.weight", "transformer.ln_f.weight", True, None),
        ("output_norm.bias", "transformer.ln_f.bias", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", "transformer.h.{i}.ln_1.weight", True, None),
        ("blk.{i}.attn_norm.bias", "transformer.h.{i}.ln_1.bias", True, None),
        ("blk.{i}.attn_qkv.weight", "transformer.h.{i}.attn.c_attn.weight", True, None),
        ("blk.{i}.attn_qkv.bias", "transformer.h.{i}.attn.c_attn.bias", True, None),
        ("blk.{i}.attn_output.weight", "transformer.h.{i}.attn.c_proj.weight", True, None),
        ("blk.{i}.attn_output.bias", "transformer.h.{i}.attn.c_proj.bias", True, None),
        ("blk.{i}.ffn_norm.weight", "transformer.h.{i}.ln_2.weight", True, None),
        ("blk.{i}.ffn_norm.bias", "transformer.h.{i}.ln_2.bias", True, None),
        ("blk.{i}.ffn_up.weight", "transformer.h.{i}.mlp.c_fc.weight", True, None),
        ("blk.{i}.ffn_up.bias", "transformer.h.{i}.mlp.c_fc.bias", True, None),
        ("blk.{i}.ffn_down.weight", "transformer.h.{i}.mlp.c_proj.weight", True, None),
        ("blk.{i}.ffn_down.bias", "transformer.h.{i}.mlp.c_proj.bias", True, None),
    ]
    tasks = tasks_from_table(ctx, table)
    return Plan("starcoder", m.items, tasks, ctx=ctx)


def build_starcoder2(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads)
    ctx = build_ctx(cfg, "starcoder2", "starcoder2", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv)
    m = CtxBuilder("starcoder2")
    m.u32("context_length", int(g(cfg, "max_position_embeddings", "n_positions", default=16384)))
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("block_count", ctx.n_layers)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "norm_epsilon", "layer_norm_epsilon", "layer_norm_eps", default=1e-5)))
    table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, None),
        ("output_norm.weight", "model.norm.weight", True, None),
        ("output_norm.bias", "model.norm.bias", False, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", "model.layers.{i}.input_layernorm.weight", True, None),
        ("blk.{i}.attn_norm.bias", "model.layers.{i}.input_layernorm.bias", False, None),
        ("blk.{i}.attn_q.weight", "model.layers.{i}.self_attn.q_proj.weight", True, None),
        ("blk.{i}.attn_q.bias", "model.layers.{i}.self_attn.q_proj.bias", False, None),
        ("blk.{i}.attn_k.weight", "model.layers.{i}.self_attn.k_proj.weight", True, None),
        ("blk.{i}.attn_k.bias", "model.layers.{i}.self_attn.k_proj.bias", False, None),
        ("blk.{i}.attn_v.weight", "model.layers.{i}.self_attn.v_proj.weight", True, None),
        ("blk.{i}.attn_v.bias", "model.layers.{i}.self_attn.v_proj.bias", False, None),
        ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.o_proj.weight", True, None),
        ("blk.{i}.attn_output.bias", "model.layers.{i}.self_attn.o_proj.bias", False, None),
        ("blk.{i}.ffn_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", True, None),
        ("blk.{i}.ffn_norm.bias", "model.layers.{i}.post_attention_layernorm.bias", False, None),
        ("blk.{i}.ffn_up.weight", "model.layers.{i}.mlp.c_fc.weight", True, None),
        ("blk.{i}.ffn_up.bias", "model.layers.{i}.mlp.c_fc.bias", False, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.c_proj.weight", True, None),
        ("blk.{i}.ffn_down.bias", "model.layers.{i}.mlp.c_proj.bias", False, None),
    ]
    tasks = tasks_from_table(ctx, table)
    return Plan("starcoder2", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# Cohere Command-R / Command-R7B (cohere2)
# ----------------------------------------------------------------------------
def build_cohere(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads)
    head_dim = int(cfg.get("head_dim") or (hidden // n_heads if n_heads else 0))
    context = int(g(cfg, "model_max_length", "max_position_embeddings", default=8192))
    ctx = build_ctx(cfg, "command-r", "cohere", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("command-r")
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", context)
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_eps", "layer_norm_epsilon", default=1e-5)))
    if cfg.get("head_dim") is not None:
        m.u32("attention.key_length", head_dim)
        m.u32("attention.value_length", head_dim)
    if cfg.get("logit_scale") is not None:
        m.f32("logit_scale", cfg["logit_scale"])
    if not add_rope_scaling(m, cfg):
        m.str_("rope.scaling.type", "none")
    tasks = tasks_from_table(ctx, _llama_table(permute_qk=False, ffn_norm_required=False))
    return Plan("command-r", m.items, tasks, ctx=ctx)


def build_cohere2(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads)
    head_dim = int(cfg.get("head_dim") or (hidden // n_heads if n_heads else 0))
    rot_pct = g(cfg, "rotary_pct")
    if rot_pct is None:
        rot_pct = partial_rotary_factor(cfg)
    ctx = build_ctx(cfg, "cohere2", "cohere2", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("cohere2")
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", int(g(cfg, "max_position_embeddings", default=8192)))
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.f32("rope.freq_base", rope_theta(cfg, 10000.0))
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_eps", "layer_norm_epsilon", default=1e-5)))
    m.u32("attention.key_length", head_dim)
    m.u32("attention.value_length", head_dim)
    if cfg.get("logit_scale") is not None:
        m.f32("logit_scale", cfg["logit_scale"])
    if cfg.get("sliding_window") is not None:
        m.u32("attention.sliding_window", cfg["sliding_window"])
    m.u32("vocab_size", ctx.vocab_size)
    m.u32("rope.dimension_count", int(float(rot_pct) * head_dim))
    m.str_("rope.scaling.type", "none")
    # cohere2 non usa bias (se presenti devono essere tutti zero e vengono ignorati)
    ok = ("lm_head.weight" in present) or True
    table = _llama_table(permute_qk=False, ffn_norm_required=False)
    filtered: list[TableEntry] = []
    for gguf_t, hf_t, req, xf in table:
        if hf_t.endswith(".bias"):
            continue
        filtered.append((gguf_t, hf_t, req, xf))
    tasks = tasks_from_table(ctx, filtered)
    return Plan("cohere2", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# InternLM2 / Baichuan / Xverse / MiniCPM
# ----------------------------------------------------------------------------
def build_internlm2(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads)
    ctx = build_ctx(cfg, "internlm2", "internlm2", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv)
    m = standard_meta(cfg, ctx, context=ctx_len_of(cfg, 32768), rope_theta_value=rope_theta(cfg, 10000.0),
                      rms_eps=g(cfg, "rms_norm_eps", default=1e-6))
    m.u32("vocab_size", ctx.vocab_size)
    table: list[TableEntry] = [
        ("token_embd.weight", "model.tok_embeddings.weight", True, None),
        ("output_norm.weight", "model.norm.weight", True, None),
        ("output.weight", "output.weight", False, None),
        ("blk.{i}.attn_norm.weight", "model.layers.{i}.attention_norm.weight", True, None),
        ("blk.{i}.ffn_norm.weight", "model.layers.{i}.ffn_norm.weight", True, None),
        ("blk.{i}.attn_output.weight", "model.layers.{i}.attention.wo.weight", True, None),
        ("blk.{i}.ffn_gate.weight", "model.layers.{i}.feed_forward.w1.weight", True, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.feed_forward.w2.weight", True, None),
        ("blk.{i}.ffn_up.weight", "model.layers.{i}.feed_forward.w3.weight", True, None),
    ]
    tasks = tasks_from_table(ctx, table)
    # attenzione: wqkv fuso oppure wq/wk/wv separati
    for i in range(ctx.n_layers):
        fused = f"model.layers.{i}.attention.wqkv.weight"
        if fused in present:
            def fn_split(arrs: list[np.ndarray], c: Ctx, _i=i) -> dict[str, np.ndarray]:
                qkv = arrs[0]
                hidden = c.hidden
                head_dim = c.head_dim
                q_per_kv = c.n_heads // c.n_kv_heads
                groups = c.n_kv_heads
                x = qkv.reshape(groups, q_per_kv + 2, head_dim, hidden)
                q = x[:, :q_per_kv].reshape(-1, hidden)
                k = x[:, -2].reshape(-1, hidden)
                v = x[:, -1].reshape(-1, hidden)
                return {
                    f"blk.{_i}.attn_q.weight": x_rope_permute(q, c.n_heads),
                    f"blk.{_i}.attn_k.weight": x_rope_permute(k, c.n_kv_heads),
                    f"blk.{_i}.attn_v.weight": np.ascontiguousarray(v),
                }
            tasks.append(Task(hf_names=(fused,), fn=fn_split))
        else:
            for part, hf_part, xf in (("q", "wq", p_q), ("k", "wk", p_k), ("v", "wv", None)):
                hf = f"model.layers.{i}.attention.{hf_part}.weight"
                if hf not in present:
                    raise HFConvertError(f"Tensore obbligatorio mancante: {hf}")
                if xf is None:
                    tasks.append(Task(outputs=(f"blk.{i}.attn_{part}.weight",), hf_names=(hf,)))
                else:
                    def fn_t(arrs: list[np.ndarray], c: Ctx, _out=f"blk.{i}.attn_{part}.weight", _f=xf) -> dict[str, np.ndarray]:
                        return {_out: _f(arrs[0], c)}
                    tasks.append(Task(hf_names=(hf,), fn=fn_t))
    return Plan("internlm2", m.items, tasks, ctx=ctx)


def build_baichuan(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = int(g(cfg, "num_key_value_heads", "n_kv_heads", default=n_heads) or n_heads)
    head_dim = hidden // n_heads if n_heads else 0
    context = int(g(cfg, "max_sequence_length", "max_position_embeddings", "model_max_length", default=4096))
    ctx = build_ctx(cfg, "baichuan", "baichuan", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("baichuan")
    m.str_("tensor_data_layout", "Meta AI original pth")
    m.u32("context_length", context)
    m.u32("embedding_length", hidden)
    m.u32("block_count", ctx.n_layers)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("rope.dimension_count", head_dim)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.f32("attention.layer_norm_rms_epsilon", float(g(cfg, "rms_norm_eps", default=1e-6)))
    add_rope_scaling(m, cfg)
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)
    m.u32("vocab_size", ctx.vocab_size)
    table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, None),
        ("output_norm.weight", "model.norm.weight", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", "model.layers.{i}.input_layernorm.weight", True, None),
        ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.o_proj.weight", True, None),
        ("blk.{i}.ffn_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", True, None),
        ("blk.{i}.ffn_gate.weight", "model.layers.{i}.mlp.gate_proj.weight", True, None),
        ("blk.{i}.ffn_up.weight", "model.layers.{i}.mlp.up_proj.weight", True, None),
        ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.down_proj.weight", True, None),
    ]
    tasks = tasks_from_table(ctx, table)
    for i in range(ctx.n_layers):
        wp = f"model.layers.{i}.self_attn.W_pack.weight"
        if wp in present:
            def fn_wpack(arrs: list[np.ndarray], c: Ctx, _i=i) -> dict[str, np.ndarray]:
                w = arrs[0]
                rows = w.shape[0]
                r = rows // 3
                q = w[:r]
                k = w[r:2 * r]
                v = w[2 * r:]
                return {
                    f"blk.{_i}.attn_q.weight": x_rope_permute(q, c.n_heads),
                    f"blk.{_i}.attn_k.weight": x_rope_permute(k, c.n_kv_heads),
                    f"blk.{_i}.attn_v.weight": np.ascontiguousarray(v),
                }
            tasks.append(Task(hf_names=(wp,), fn=fn_wpack))
        else:
            for part, hf_part, xf in (("q", "q_proj", p_q), ("k", "k_proj", p_k), ("v", "v_proj", None)):
                hf = f"model.layers.{i}.self_attn.{hf_part}.weight"
                if hf in present:
                    if xf is None:
                        tasks.append(Task(outputs=(f"blk.{i}.attn_{part}.weight",), hf_names=(hf,)))
                    else:
                        def fn_t(arrs: list[np.ndarray], c: Ctx, _out=f"blk.{i}.attn_{part}.weight", _f=xf) -> dict[str, np.ndarray]:
                            return {_out: _f(arrs[0], c)}
                        tasks.append(Task(hf_names=(hf,), fn=fn_t))
    return Plan("baichuan", m.items, tasks, ctx=ctx)


def build_xverse(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    hidden = hidden_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads)
    head_dim = hidden // n_heads if n_heads else 0
    ctx = build_ctx(cfg, "xverse", "xverse", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv, head_dim=head_dim)
    m = CtxBuilder("xverse")
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", ctx_len_of(cfg, 8192))
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.head_count_kv", n_kv)
    m.f32("attention.layer_norm_rms_epsilon", float(g(cfg, "rms_norm_eps", default=1e-6)))
    theta = rope_theta_opt(cfg)
    if theta is not None:
        m.f32("rope.freq_base", theta)
    m.str_("tensor_data_layout", "Meta AI original pth")
    m.u32("rope.dimension_count", head_dim)
    m.u32("vocab_size", ctx.vocab_size)
    add_rope_scaling(m, cfg)
    tasks = tasks_from_table(ctx, _llama_table(permute_qk=True))
    return Plan("xverse", m.items, tasks, ctx=ctx)


def build_minicpm(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    n_heads = heads_of(cfg)
    n_kv = kv_heads_of(cfg, n_heads)
    ctx = build_ctx(cfg, "minicpm", "minicpm", present, tok_vocab, n_heads=n_heads, n_kv_heads=n_kv)
    m = standard_meta(cfg, ctx, rope_theta_value=rope_theta(cfg, 10000.0),
                      rms_eps=g(cfg, "rms_norm_eps", default=1e-5))
    if cfg.get("scale_emb") is not None:
        m.f32("embedding_scale", float(cfg["scale_emb"]))
    if cfg.get("scale_depth") is not None and ctx.n_layers:
        m.f32("residual_scale", float(cfg["scale_depth"]) / (ctx.n_layers ** 0.5))
    if cfg.get("dim_model_base"):
        m.f32("logit_scale", ctx.hidden / float(cfg["dim_model_base"]))
    m.u32("vocab_size", ctx.vocab_size)
    rp = _rope_sub(cfg)
    rtype = str(rp.get("rope_type", rp.get("type", ""))).lower()
    if rtype == "longrope":
        m.str_("rope.scaling.type", "longrope")
    extra: list[ExtraTensor] = []
    long_f = rp.get("long_factor")
    short_f = rp.get("short_factor")
    if long_f and short_f and len(long_f) == len(short_f) == ctx.head_dim // 2:
        extra.append(ExtraTensor("rope_factors_long.weight", np.asarray(long_f, dtype=np.float32)))
        extra.append(ExtraTensor("rope_factors_short.weight", np.asarray(short_f, dtype=np.float32)))
    tasks = tasks_from_table(ctx, _llama_table(permute_qk=True))
    return Plan("minicpm", m.items, tasks, extra, ctx=ctx)




# ----------------------------------------------------------------------------
# Modelli Mixture-of-Experts (Mixtral, Qwen2-MoE, Qwen3-MoE)
# ----------------------------------------------------------------------------
def _pick_name(present: set[str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c in present:
            return c
    return None


def _llama_attn_base_table(permute_qk: bool, qk_norm: bool, with_mlp: bool = False) -> list[TableEntry]:
    """Tabella base (embedding, norme, attenzione) per i modelli MoE stile Qwen/Mixtral."""
    pq = p_q if permute_qk else None
    pk = p_k if permute_qk else None
    table: list[TableEntry] = [
        ("token_embd.weight", "model.embed_tokens.weight", True, None),
        ("output_norm.weight", "model.norm.weight", True, None),
        ("output.weight", "lm_head.weight", False, None),
        ("blk.{i}.attn_norm.weight", "model.layers.{i}.input_layernorm.weight", True, None),
        ("blk.{i}.attn_q.weight", "model.layers.{i}.self_attn.q_proj.weight", True, pq),
        ("blk.{i}.attn_q.bias", "model.layers.{i}.self_attn.q_proj.bias", False, pq),
        ("blk.{i}.attn_k.weight", "model.layers.{i}.self_attn.k_proj.weight", True, pk),
        ("blk.{i}.attn_k.bias", "model.layers.{i}.self_attn.k_proj.bias", False, pk),
        ("blk.{i}.attn_v.weight", "model.layers.{i}.self_attn.v_proj.weight", True, None),
        ("blk.{i}.attn_v.bias", "model.layers.{i}.self_attn.v_proj.bias", False, None),
    ]
    if qk_norm:
        table += [
            ("blk.{i}.attn_q_norm.weight", "model.layers.{i}.self_attn.q_norm.weight", False, None),
            ("blk.{i}.attn_k_norm.weight", "model.layers.{i}.self_attn.k_norm.weight", False, None),
        ]
    table += [
        ("blk.{i}.attn_output.weight", "model.layers.{i}.self_attn.o_proj.weight", True, None),
        ("blk.{i}.ffn_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", True, None),
    ]
    if with_mlp:
        table += [
            ("blk.{i}.ffn_gate.weight", "model.layers.{i}.mlp.gate_proj.weight", True, None),
            ("blk.{i}.ffn_up.weight", "model.layers.{i}.mlp.up_proj.weight", True, None),
            ("blk.{i}.ffn_down.weight", "model.layers.{i}.mlp.down_proj.weight", True, None),
        ]
    return table


def _add_expert_stack_tasks(tasks: list[Task], ctx: Ctx, i: int, base: str,
                            gate_key: str, up_key: str, down_key: str, n_experts: int,
                            *, required: bool = True) -> bool:
    """Aggiunge i task per gli esperti separati (uno per esperto) impilati in streaming."""
    names = {w: f"{base}.{e}.{key}.weight" for w, key in (("gate", gate_key), ("up", up_key), ("down", down_key)) for e in [0]}
    present_lists = {
        "gate": [f"{base}.{e}.{gate_key}.weight" for e in range(n_experts)],
        "up": [f"{base}.{e}.{up_key}.weight" for e in range(n_experts)],
        "down": [f"{base}.{e}.{down_key}.weight" for e in range(n_experts)],
    }
    if not all(all(n in ctx.present for n in lst) for lst in present_lists.values()):
        if required:
            raise HFConvertError(f"Layer {i}: tensori degli esperti mancanti in {base}")
        return False
    for wname, gguf_suffix in (("gate", "ffn_gate_exps"), ("up", "ffn_up_exps"), ("down", "ffn_down_exps")):
        tasks.append(Task(outputs=(f"blk.{i}.{gguf_suffix}.weight",), hf_names=tuple(present_lists[wname])))
    return True


def build_mixtral(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    ctx = build_ctx(cfg, "llama", "mixtral", present, tok_vocab,
                    n_heads=heads_of(cfg), n_kv_heads=kv_heads_of(cfg))
    rope_dim = int(cfg.get("head_dim") or ctx.head_dim)
    n_experts = int(g(cfg, "num_local_experts", "num_experts", default=8))
    n_used = int(g(cfg, "num_experts_per_tok", "num_experts_per_token", default=2))
    m = standard_meta(cfg, ctx, rope_dim=rope_dim, rope_theta_value=rope_theta(cfg, 1_000_000.0),
                      rms_eps=g(cfg, "rms_norm_eps", default=1e-5))
    m.u32("expert_count", n_experts)
    m.u32("expert_used_count", n_used)
    m.u32("vocab_size", ctx.vocab_size)
    extra: list[ExtraTensor] = []
    rf = llama3_rope_freqs(cfg, rope_dim)
    if rf is not None:
        extra.append(ExtraTensor("rope_freqs.weight", rf))
    tasks = tasks_from_table(ctx, _llama_attn_base_table(permute_qk=True, qk_norm=False))
    for i in range(ctx.n_layers):
        moe_base = f"model.layers.{i}.block_sparse_moe"
        gate_hf = _pick_name(present, [f"{moe_base}.gate.weight", f"{moe_base}.router.weight",
                                       f"model.layers.{i}.mlp.gate.weight"])
        if gate_hf is None:
            raise HFConvertError(f"Mixtral: gate degli esperti mancante al layer {i}")
        tasks.append(Task(outputs=(f"blk.{i}.ffn_gate_inp.weight",), hf_names=(gate_hf,)))
        exp_base = f"{moe_base}.experts"
        ok = _add_expert_stack_tasks(tasks, ctx, i, exp_base, "w1", "w3", "w2", n_experts, required=False)
        if not ok:
            ok = _add_expert_stack_tasks(tasks, ctx, i, exp_base, "gate_proj", "up_proj", "down_proj", n_experts, required=True)
    return Plan("llama", m.items, tasks, extra, ctx=ctx)


def _build_qwen_moe(cfg: dict, present: set[str], tok_vocab: int, arch: str, model_type: str) -> Plan:
    ctx = build_ctx(cfg, arch, model_type, present, tok_vocab,
                    n_heads=heads_of(cfg), n_kv_heads=kv_heads_of(cfg))
    n_experts = int(g(cfg, "num_experts", "num_local_experts", default=0))
    n_used = int(g(cfg, "num_experts_per_tok", "num_experts_per_token", default=0))
    moe_ff = cfg.get("moe_intermediate_size")
    shared_ff = cfg.get("shared_expert_intermediate_size")
    m = standard_meta(cfg, ctx, rope_theta_value=rope_theta(cfg, 10000.0),
                      rms_eps=g(cfg, "rms_norm_eps", default=1e-6), rope_dim=0, auto_head_dim=False)
    if n_experts:
        m.u32("expert_count", n_experts)
    if n_used:
        m.u32("expert_used_count", n_used)
    if moe_ff is not None:
        m.u32("expert_feed_forward_length", int(moe_ff))
    if shared_ff is not None:
        m.u32("expert_shared_feed_forward_length", int(shared_ff))

    qk_norm = arch == "qwen3moe"
    tasks = tasks_from_table(ctx, _llama_attn_base_table(permute_qk=False, qk_norm=qk_norm))
    for i in range(ctx.n_layers):
        mlp = f"model.layers.{i}.mlp"
        dense = f"{mlp}.gate_proj.weight" in present and f"{mlp}.up_proj.weight" in present and f"{mlp}.down_proj.weight" in present
        if dense:
            tasks.append(Task(outputs=(f"blk.{i}.ffn_gate.weight",), hf_names=(f"{mlp}.gate_proj.weight",)))
            tasks.append(Task(outputs=(f"blk.{i}.ffn_up.weight",), hf_names=(f"{mlp}.up_proj.weight",)))
            tasks.append(Task(outputs=(f"blk.{i}.ffn_down.weight",), hf_names=(f"{mlp}.down_proj.weight",)))
            continue
        gate_hf = _pick_name(present, [f"{mlp}.gate.weight", f"{mlp}.router.weight"])
        if gate_hf is None:
            raise HFConvertError(f"{arch}: gate degli esperti mancante al layer {i}")
        tasks.append(Task(outputs=(f"blk.{i}.ffn_gate_inp.weight",), hf_names=(gate_hf,)))
        # esperti aggregati in tensori 3D (transformers recente) oppure separati
        agg_gu = _pick_name(present, [f"{mlp}.experts.gate_up_proj.weight", f"{mlp}.experts.gate_up_proj"])
        agg_down = _pick_name(present, [f"{mlp}.experts.down_proj.weight", f"{mlp}.experts.down_proj"])
        if agg_gu is not None or agg_down is not None:
            if agg_gu is None or agg_down is None:
                raise HFConvertError(f"{arch}: esperti aggregati incompleti al layer {i}")
            def fn_agg(arrs: list[np.ndarray], c: Ctx, _i=i) -> dict[str, np.ndarray]:
                gate_up, down = arrs
                if gate_up.ndim != 3 or gate_up.shape[1] % 2 != 0:
                    raise HFConvertError(f"Forma gate_up_proj inattesa: {tuple(gate_up.shape)}")
                half = gate_up.shape[1] // 2
                return {
                    f"blk.{_i}.ffn_gate_exps.weight": np.ascontiguousarray(gate_up[:, :half, :]),
                    f"blk.{_i}.ffn_up_exps.weight": np.ascontiguousarray(gate_up[:, half:, :]),
                    f"blk.{_i}.ffn_down_exps.weight": np.ascontiguousarray(down),
                }
            tasks.append(Task(hf_names=(agg_gu, agg_down), fn=fn_agg))
        else:
            if n_experts <= 0:
                raise HFConvertError(f"{arch}: num_experts mancante in config.json")
            _add_expert_stack_tasks(tasks, ctx, i, f"{mlp}.experts", "gate_proj", "up_proj", "down_proj",
                                    n_experts, required=True)
        # shared expert (Qwen2-MoE)
        shared_base = None
        for cand in (f"{mlp}.shared_expert", f"{mlp}.shared_experts"):
            if any(k.startswith(cand + ".") for k in present):
                shared_base = cand
                break
        if shared_base is not None:
            for src_name, dst in (("gate_proj.weight", "ffn_gate_shexp.weight"),
                                  ("up_proj.weight", "ffn_up_shexp.weight"),
                                  ("down_proj.weight", "ffn_down_shexp.weight")):
                hf = f"{shared_base}.{src_name}"
                if hf in present:
                    tasks.append(Task(outputs=(f"blk.{i}.{dst}",), hf_names=(hf,)))
        shexp_gate = _pick_name(present, [f"{mlp}.shared_expert_gate.weight", f"{mlp}.shared_expert_gate"])
        if shexp_gate is not None:
            tasks.append(Task(outputs=(f"blk.{i}.ffn_gate_inp_shexp.weight",), hf_names=(shexp_gate,)))
    return Plan(arch, m.items, tasks, ctx=ctx)


def build_qwen2_moe(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    return _build_qwen_moe(cfg, present, tok_vocab, "qwen2moe", "qwen2_moe")


def build_qwen3_moe(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    return _build_qwen_moe(cfg, present, tok_vocab, "qwen3moe", "qwen3_moe")




# ----------------------------------------------------------------------------
# BERT (modelli encoder / embedding) e T5 (encoder-decoder)
# ----------------------------------------------------------------------------
def build_bert(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    hidden = hidden_of(cfg)
    n_heads = int(g(cfg, "num_attention_heads", "n_head", default=0))
    head_dim = hidden // n_heads if n_heads else 0
    ctx = build_ctx(cfg, "bert", "bert", present, tok_vocab, hidden=hidden,
                    inter=inter_of(cfg), n_heads=n_heads, n_kv_heads=n_heads, head_dim=head_dim)
    m = CtxBuilder("bert")
    m.u32("block_count", ctx.n_layers)
    m.u32("context_length", int(g(cfg, "max_position_embeddings", default=512)))
    m.u32("embedding_length", hidden)
    m.u32("feed_forward_length", ctx.inter)
    m.u32("attention.head_count", n_heads)
    m.f32("attention.layer_norm_epsilon", float(g(cfg, "layer_norm_eps", default=1e-12)))
    m.bool_("attention.causal", False)
    plan_extra = [("tokenizer.ggml.token_type_count", int(g(cfg, "type_vocab_size", 2)), "UINT32")]
    tp = ""
    for cand in ("bert.", "roberta.", "distilbert."):
        if f"{cand}embeddings.word_embeddings.weight" in present:
            tp = cand
            break
    if tp == "distilbert.":
        # DistilBERT: nomi leggermente diversi
        table: list[TableEntry] = [
            ("token_embd.weight", "distilbert.embeddings.word_embeddings.weight", True, None),
            ("token_embd_norm.weight", "distilbert.embeddings.LayerNorm.weight", True, None),
            ("token_embd_norm.bias", "distilbert.embeddings.LayerNorm.bias", True, None),
            ("position_embd.weight", "distilbert.embeddings.position_embeddings.weight", True, None),
            ("blk.{i}.attn_q.weight", "distilbert.transformer.layer.{i}.attention.q_lin.weight", True, None),
            ("blk.{i}.attn_q.bias", "distilbert.transformer.layer.{i}.attention.q_lin.bias", True, None),
            ("blk.{i}.attn_k.weight", "distilbert.transformer.layer.{i}.attention.k_lin.weight", True, None),
            ("blk.{i}.attn_k.bias", "distilbert.transformer.layer.{i}.attention.k_lin.bias", True, None),
            ("blk.{i}.attn_v.weight", "distilbert.transformer.layer.{i}.attention.v_lin.weight", True, None),
            ("blk.{i}.attn_v.bias", "distilbert.transformer.layer.{i}.attention.v_lin.bias", True, None),
            ("blk.{i}.attn_output.weight", "distilbert.transformer.layer.{i}.attention.out_lin.weight", True, None),
            ("blk.{i}.attn_output.bias", "distilbert.transformer.layer.{i}.attention.out_lin.bias", True, None),
            ("blk.{i}.attn_output_norm.weight", "distilbert.transformer.layer.{i}.sa_layer_norm.weight", True, None),
            ("blk.{i}.attn_output_norm.bias", "distilbert.transformer.layer.{i}.sa_layer_norm.bias", True, None),
            ("blk.{i}.ffn_up.weight", "distilbert.transformer.layer.{i}.ffn.lin1.weight", True, None),
            ("blk.{i}.ffn_up.bias", "distilbert.transformer.layer.{i}.ffn.lin1.bias", True, None),
            ("blk.{i}.ffn_down.weight", "distilbert.transformer.layer.{i}.ffn.lin2.weight", True, None),
            ("blk.{i}.ffn_down.bias", "distilbert.transformer.layer.{i}.ffn.lin2.bias", True, None),
            ("blk.{i}.layer_output_norm.weight", "distilbert.transformer.layer.{i}.output_layer_norm.weight", True, None),
            ("blk.{i}.layer_output_norm.bias", "distilbert.transformer.layer.{i}.output_layer_norm.bias", True, None),
        ]
    else:
        table = [
            ("token_embd.weight", f"{tp}embeddings.word_embeddings.weight", True, None),
            ("token_embd_norm.weight", f"{tp}embeddings.LayerNorm.weight", True, None),
            ("token_embd_norm.bias", f"{tp}embeddings.LayerNorm.bias", True, None),
            ("position_embd.weight", f"{tp}embeddings.position_embeddings.weight", True, None),
            ("token_types.weight", f"{tp}embeddings.token_type_embeddings.weight", True, None),
            ("blk.{i}.attn_q.weight", f"{tp}encoder.layer.{{i}}.attention.self.query.weight", True, None),
            ("blk.{i}.attn_q.bias", f"{tp}encoder.layer.{{i}}.attention.self.query.bias", True, None),
            ("blk.{i}.attn_k.weight", f"{tp}encoder.layer.{{i}}.attention.self.key.weight", True, None),
            ("blk.{i}.attn_k.bias", f"{tp}encoder.layer.{{i}}.attention.self.key.bias", True, None),
            ("blk.{i}.attn_v.weight", f"{tp}encoder.layer.{{i}}.attention.self.value.weight", True, None),
            ("blk.{i}.attn_v.bias", f"{tp}encoder.layer.{{i}}.attention.self.value.bias", True, None),
            ("blk.{i}.attn_output.weight", f"{tp}encoder.layer.{{i}}.attention.output.dense.weight", True, None),
            ("blk.{i}.attn_output.bias", f"{tp}encoder.layer.{{i}}.attention.output.dense.bias", True, None),
            ("blk.{i}.attn_output_norm.weight", f"{tp}encoder.layer.{{i}}.attention.output.LayerNorm.weight", True, None),
            ("blk.{i}.attn_output_norm.bias", f"{tp}encoder.layer.{{i}}.attention.output.LayerNorm.bias", True, None),
            ("blk.{i}.ffn_up.weight", f"{tp}encoder.layer.{{i}}.intermediate.dense.weight", True, None),
            ("blk.{i}.ffn_up.bias", f"{tp}encoder.layer.{{i}}.intermediate.dense.bias", True, None),
            ("blk.{i}.ffn_down.weight", f"{tp}encoder.layer.{{i}}.output.dense.weight", True, None),
            ("blk.{i}.ffn_down.bias", f"{tp}encoder.layer.{{i}}.output.dense.bias", True, None),
            ("blk.{i}.layer_output_norm.weight", f"{tp}encoder.layer.{{i}}.output.LayerNorm.weight", True, None),
            ("blk.{i}.layer_output_norm.bias", f"{tp}encoder.layer.{{i}}.output.LayerNorm.bias", True, None),
        ]
    tasks = tasks_from_table(ctx, table)
    items = m.items + plan_extra
    return Plan("bert", items, tasks, ctx=ctx)


def build_t5(cfg: dict, present: set[str], tok_vocab: int) -> Plan:
    d_model = int(g(cfg, "d_model", "hidden_size", default=0))
    d_ff = int(g(cfg, "d_ff", "intermediate_size", default=4 * d_model))
    d_kv = int(g(cfg, "d_kv", default=d_model // max(1, heads_of(cfg))))
    n_layers = int(g(cfg, "num_layers", "num_hidden_layers", default=0))
    n_dec = int(g(cfg, "num_decoder_layers", default=n_layers) or n_layers)
    n_heads = int(g(cfg, "num_heads", "num_attention_heads", default=0))
    ctx = build_ctx(cfg, "t5", "t5", present, tok_vocab, n_layers=n_layers, hidden=d_model, inter=d_ff,
                    n_heads=n_heads, n_kv_heads=n_heads, head_dim=d_kv)
    ln_eps = float(g(cfg, "layer_norm_epsilon", default=1e-6))
    m = CtxBuilder("t5")
    m.u32("context_length", int(g(cfg, "n_positions", "max_position_embeddings", default=512)))
    m.u32("embedding_length", d_model)
    m.u32("feed_forward_length", d_ff)
    m.u32("block_count", n_layers)
    m.u32("decoder_block_count", n_dec)
    m.u32("attention.head_count", n_heads)
    m.u32("attention.key_length", d_kv)
    m.u32("attention.value_length", d_kv)
    m.f32("attention.layer_norm_epsilon", ln_eps)
    m.u32("attention.relative_buckets_count", int(g(cfg, "relative_attention_num_buckets", default=32)))
    m.f32("attention.layer_norm_rms_epsilon", ln_eps)
    if cfg.get("decoder_start_token_id") is not None:
        m.u32("decoder_start_token_id", cfg["decoder_start_token_id"])

    tasks: list[Task] = []
    used_embed: list[str] = []
    for cand in ("transformer.shared.weight", "shared.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight"):
        if cand in present:
            if not used_embed:
                tasks.append(Task(outputs=("token_embd.weight",), hf_names=(cand,)))
                used_embed.append(cand)
    if not used_embed:
        raise HFConvertError("T5: tensore di embedding condiviso mancante (shared.weight / encoder.embed_tokens.weight)")

    def add_t5_block(prefix: str, out_prefix: str, count: int, is_decoder: bool) -> None:
        missing: list[str] = []
        for i in range(count):
            b = f"{prefix}.block.{i}"
            o = f"{out_prefix}{i}"
            # self-attention
            for part in ("q", "k", "v", "o"):
                hf = f"{b}.layer.0.SelfAttention.{part}.weight"
                if hf not in present:
                    missing.append(hf)
                else:
                    tasks.append(Task(outputs=(f"{o}.attn_{part}.weight",), hf_names=(hf,)))
            hf_norm = f"{b}.layer.0.layer_norm.weight"
            if hf_norm in present:
                tasks.append(Task(outputs=(f"{o}.attn_norm.weight",), hf_names=(hf_norm,)))
            else:
                missing.append(hf_norm)
            relb = f"{b}.layer.0.SelfAttention.relative_attention_bias.weight"
            if relb in present:
                tasks.append(Task(outputs=(f"{o}.attn_rel_b.weight",), hf_names=(relb,)))
            # feed-forward (T5 v1.0: wi + wo; T5 v1.1: wi_0 + wi_1 + wo)
            ffn_layer = 2 if is_decoder else 1
            wi = f"{b}.layer.{ffn_layer}.DenseReluDense.wi.weight"
            wi0 = f"{b}.layer.{ffn_layer}.DenseReluDense.wi_0.weight"
            wi1 = f"{b}.layer.{ffn_layer}.DenseReluDense.wi_1.weight"
            wo = f"{b}.layer.{ffn_layer}.DenseReluDense.wo.weight"
            if wi in present:
                tasks.append(Task(outputs=(f"{o}.ffn_up.weight",), hf_names=(wi,)))
            elif wi0 in present and wi1 in present:
                tasks.append(Task(outputs=(f"{o}.ffn_gate.weight",), hf_names=(wi0,)))
                tasks.append(Task(outputs=(f"{o}.ffn_up.weight",), hf_names=(wi1,)))
            else:
                missing.append(wi)
            if wo in present:
                tasks.append(Task(outputs=(f"{o}.ffn_down.weight",), hf_names=(wo,)))
            else:
                missing.append(wo)
            ffn_norm = f"{b}.layer.{ffn_layer}.layer_norm.weight"
            if ffn_norm in present:
                tasks.append(Task(outputs=(f"{o}.ffn_norm.weight",), hf_names=(ffn_norm,)))
            else:
                missing.append(ffn_norm)
            if is_decoder:
                # cross-attention
                for part in ("q", "k", "v", "o"):
                    hf = f"{b}.layer.1.EncDecAttention.{part}.weight"
                    if hf not in present:
                        missing.append(hf)
                    else:
                        tasks.append(Task(outputs=(f"{o}.cross_attn_{part}.weight",), hf_names=(hf,)))
                cross_norm = f"{b}.layer.1.layer_norm.weight"
                if cross_norm in present:
                    tasks.append(Task(outputs=(f"{o}.cross_attn_norm.weight",), hf_names=(cross_norm,)))
                else:
                    missing.append(cross_norm)
        if missing:
            raise HFConvertError("T5: tensori obbligatori mancanti: " + ", ".join(missing[:8]))

    add_t5_block("encoder", "enc.blk.", n_layers, False)
    add_t5_block("decoder", "dec.blk.", n_dec, True)
    for hf, out in (("encoder.final_layer_norm.weight", "enc.output_norm.weight"),
                    ("decoder.final_layer_norm.weight", "dec.output_norm.weight"),
                    ("lm_head.weight", "output.weight")):
        if hf in present:
            tasks.append(Task(outputs=(out,), hf_names=(hf,)))
    return Plan("t5", m.items, tasks, ctx=ctx)


# ----------------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------------
ARCH_SPECS: list[ArchSpec] = [
    ArchSpec("llama", ("llama", "mistral"), "Llama / Mistral", build_llama,
             ("LlamaForCausalLM", "MistralForCausalLM", "LLaMAForCausalLM")),
    ArchSpec("qwen2", ("qwen2",), "Qwen2 / Qwen2.5", build_qwen2, ("Qwen2ForCausalLM",)),
    ArchSpec("qwen3", ("qwen3",), "Qwen3", build_qwen3, ("Qwen3ForCausalLM",)),
    ArchSpec("gpt2", ("gpt2",), "GPT-2", build_gpt2, ("GPT2LMHeadModel",)),
    ArchSpec("gptj", ("gptj",), "GPT-J", build_gptj, ("GPTJForCausalLM",)),
    ArchSpec("gptneox", ("gpt_neox",), "GPT-NeoX / Pythia", build_gptneox, ("GPTNeoXForCausalLM",)),
    ArchSpec("falcon", ("falcon", "refinedweb"), "Falcon", build_falcon, ("FalconForCausalLM", "RWForCausalLM")),
    ArchSpec("bloom", ("bloom",), "BLOOM", build_bloom, ("BloomForCausalLM", "BloomModel")),
    ArchSpec("mpt", ("mpt",), "MPT / MosaicML", build_mpt, ("MptForCausalLM",)),
    ArchSpec("phi2", ("phi",), "Phi-1 / Phi-1.5 / Phi-2", build_phi2, ("PhiForCausalLM",)),
    ArchSpec("phi3", ("phi3",), "Phi-3 / Phi-3.5 / Phi-4", build_phi3, ("Phi3ForCausalLM",)),
    ArchSpec("gemma", ("gemma",), "Gemma", build_gemma, ("GemmaForCausalLM",), tokenizer="llama"),
    ArchSpec("gemma2", ("gemma2",), "Gemma 2", build_gemma2, ("Gemma2ForCausalLM",), tokenizer="llama"),
    ArchSpec("gemma3", ("gemma3_text", "gemma3"), "Gemma 3", build_gemma3,
             ("Gemma3ForCausalLM", "Gemma3TextModel"), tokenizer="llama"),
    ArchSpec("stablelm", ("stablelm", "stablelm_epoch"), "StableLM", build_stablelm, ("StableLmForCausalLM",)),
    ArchSpec("olmo", ("olmo",), "OLMo", build_olmo, ("OlmoForCausalLM", "OLMoForCausalLM")),
    ArchSpec("olmo2", ("olmo2", "olmo3"), "OLMo 2", build_olmo2, ("Olmo2ForCausalLM", "Olmo3ForCausalLM")),
    ArchSpec("starcoder", ("gpt_bigcode",), "StarCoder (GPT-BigCode)", build_starcoder, ("GPTBigCodeForCausalLM",)),
    ArchSpec("starcoder2", ("starcoder2",), "StarCoder2", build_starcoder2, ("Starcoder2ForCausalLM",)),
    ArchSpec("command-r", ("cohere",), "Cohere Command-R", build_cohere, ("CohereForCausalLM",)),
    ArchSpec("cohere2", ("cohere2",), "Cohere Command-R7B / Aya", build_cohere2, ("Cohere2ForCausalLM",)),
    ArchSpec("internlm2", ("internlm2",), "InternLM2", build_internlm2, ("InternLM2ForCausalLM",), tokenizer="llama"),
    ArchSpec("baichuan", ("baichuan",), "Baichuan / Baichuan2", build_baichuan, ("BaichuanForCausalLM", "BaiChuanForCausalLM"), tokenizer="llama"),
    ArchSpec("xverse", ("xverse",), "XVERSE", build_xverse, ("XverseForCausalLM",), tokenizer="llama"),
    ArchSpec("minicpm", ("minicpm",), "MiniCPM", build_minicpm, ("MiniCPMForCausalLM",), tokenizer="llama"),
    ArchSpec("llama", ("mixtral",), "Mixtral (MoE)", build_mixtral, ("MixtralForCausalLM",)),
    ArchSpec("qwen2moe", ("qwen2_moe",), "Qwen2-MoE", build_qwen2_moe, ("Qwen2MoeForCausalLM",)),
    ArchSpec("qwen3moe", ("qwen3_moe",), "Qwen3-MoE", build_qwen3_moe, ("Qwen3MoeForCausalLM",)),
    ArchSpec("bert", ("bert",), "BERT (encoder)", build_bert,
             ("BertForMaskedLM", "BertModel"), tokenizer="bert"),
    ArchSpec("t5", ("t5",), "T5 (encoder-decoder)", build_t5,
             ("T5ForConditionalGeneration", "T5WithLMHeadModel"), tokenizer="t5"),
]

_BY_MODEL_TYPE: dict[str, ArchSpec] = {}
_BY_HF_ARCH: dict[str, ArchSpec] = {}
for _spec in ARCH_SPECS:
    for _mt in _spec.model_types:
        _BY_MODEL_TYPE[_mt] = _spec
    for _ha in _spec.hf_archs:
        _BY_HF_ARCH[_ha.lower()] = _spec


def find_spec(cfg: dict) -> ArchSpec | None:
    """Trova la specifica dell'architettura da config.json (model_type / architectures)."""
    mt = str(cfg.get("model_type") or "").lower()
    if mt in _BY_MODEL_TYPE:
        return _BY_MODEL_TYPE[mt]
    for a in cfg.get("architectures") or []:
        a_low = str(a).lower()
        if a_low in _BY_HF_ARCH:
            return _BY_HF_ARCH[a_low]
        for key, spec in _BY_HF_ARCH.items():
            if a_low.startswith(key):
                return spec
    return None


def supported_summary() -> list[dict]:
    """Elenco leggibile delle architetture supportate (per UI / API / documentazione)."""
    return [
        {"arch": s.arch, "label": s.label, "model_types": list(s.model_types)}
        for s in ARCH_SPECS
    ]


SUPPORTED_MODEL_TYPES = tuple(mt for s in ARCH_SPECS for mt in s.model_types)
