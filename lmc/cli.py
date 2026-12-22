"""CLI di LMC: `python -m lmc <comando>`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_serve(args: argparse.Namespace) -> int:
    from . import config

    config.ensure_dirs()
    import uvicorn

    from .web.app import app

    print(f"LMC in ascolto su http://{args.host}:{args.port} — Ctrl+C per uscire")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    from . import registry

    models = registry.list_models(force=True)
    if args.json:
        print(json.dumps(models, indent=2, ensure_ascii=False))
        return 0
    if not models:
        print("Nessun modello trovato.")
        return 0
    print(f"{'ORIGINE':<10} {'NOME':<34} {'ARCH':<12} {'QUANT':<10} {'PARAM':<8} {'DIMENSIONE':<12} CHAT")
    for m in models:
        print(f"{m['source']:<10} {m['name'][:34]:<34} {(m.get('architecture') or '-')[:12]:<12} "
              f"{(m.get('quantization') or '-')[:10]:<10} {(m.get('params') or '-')[:8]:<8} "
              f"{m['size_human']:<12} {'si' if m.get('chat') else 'no'}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from .gguf import GGUFError, GGUFReader, human_size

    try:
        with GGUFReader.open(args.path) as r:
            s = r.summary()
    except (GGUFError, OSError) as e:
        print(f"Errore: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(s, indent=2, ensure_ascii=False))
        return 0
    f, g, a, t = s["file"], s["general"], s["architecture"], s["tokenizer"]
    print(f"File            : {f['path']}")
    print(f"Dimensione      : {f['size_human']} | GGUF v{f['gguf_version']} | {f['tensor_count']} tensori | {f['metadata_count']} metadati")
    print(f"Nome            : {g.get('name')}")
    print(f"Architettura    : {g.get('architecture')} | quantizzazione: {g.get('quantization')} ({g.get('file_type_label') or '-'})")
    print(f"Parametri       : {g.get('parameter_label')} ({g.get('parameter_count'):,})")
    print(f"Contesto        : {a.get('context_length')} | layer: {a.get('block_count')} | embedding: {a.get('embedding_length')} | "
          f"head: {a.get('head_count')}/{a.get('head_count_kv')} | ffn: {a.get('feed_forward_length')}")
    print(f"Tokenizer       : {t.get('model')} | {t.get('token_count')} token | {t.get('merge_count')} merge | "
          f"chat template: {'si' if t.get('has_chat_template') else 'no'}")
    print("Tipi tensori    : " + ", ".join(f"{k}×{v['count']}" for k, v in g.get("tensor_types", {}).items()))
    shown = 20 if not args.tensors else args.tensors
    print(f"\nPrimi {min(shown, len(s['tensors']))} tensori:")
    for x in s["tensors"][:shown]:
        print(f"  {x['index']:>4}  {x['name']:<44} {str(x['dims']):<22} {x['type']:<8} {human_size(x['n_bytes'])}")
    if len(s["tensors"]) > shown:
        print(f"  ... e altri {len(s['tensors']) - shown} tensori (usa --tensors N)")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    from .hf_convert import HFConvertError, convert_hf_to_gguf

    last = [-1]

    def progress(done: int, total: int, msg: str) -> None:
        pct = int(done / max(1, total) * 100)
        if pct // 10 != last[0]:
            last[0] = pct // 10
            print(f"  [{pct:>3}%] {msg}")

    try:
        res = convert_hf_to_gguf(args.hf_dir, args.output, args.quant, model_name=args.name,
                                 pre_type=args.pre_type, progress=progress, log=lambda m: print("  " + m))
    except HFConvertError as e:
        print(f"Errore di conversione: {e}", file=sys.stderr)
        return 1
    print(f"\nCreato {res['output_path']} ({res['size_bytes'] / 1024 / 1024:.2f} MB) — {res['parameter_label']} parametri, "
          f"{res['tensor_count']} tensori, {res['outtype']}")
    return 0


def _cmd_hardware(args: argparse.Namespace) -> int:
    from . import hardware

    s = hardware.hardware_summary(force=True)
    if args.json:
        print(json.dumps(s, indent=2, ensure_ascii=False))
        return 0
    t = s.get("torch") or {}
    tr = s.get("training") or {}
    print("Accelerazione GPU — NVIDIA CUDA / AMD ROCm")
    if t.get("installed"):
        build = []
        if t.get("cuda"):
            build.append(f"CUDA {t['cuda']}")
        if t.get("hip"):
            build.append(f"ROCm/HIP {t['hip']}")
        print(f"PyTorch          : {t.get('version')} ({', '.join(build) or 'solo CPU'})")
    else:
        print("PyTorch          : non installato")
    devs = s.get("devices") or []
    if devs:
        for d in devs:
            mem = ""
            if d.get("memory_total"):
                mem = f" · {d['memory_total'] / (1024 ** 3):.1f} GB"
            print(f"GPU {d.get('index')}            : {d.get('name')} "
                  f"[{str(d.get('vendor')).upper()} · {str(d.get('backend')).upper()}]{mem}")
    else:
        mps = s.get("mps") or {}
        if mps.get("available"):
            state = "attivo" if mps.get("enabled") else "disponibile ma disattivato (LMC_ALLOW_MPS=1)"
            print(f"GPU              : Apple Silicon (MPS) — {state}")
        else:
            print("GPU              : nessuna GPU NVIDIA/AMD visibile da PyTorch")
    print(f"Addestramento    : {tr.get('label') or tr.get('device')}")
    if tr.get("note"):
        print(f"                   {tr['note']}")
    l = s.get("llama_cpp") or {}
    if l.get("available"):
        offload = "sì" if l.get("gpu_offload") else "no (build solo CPU)"
        print(f"llama-cpp-python : {l.get('version') or 'installato'} — offload GPU: {offload}; "
              f"n_gpu_layers default: {l.get('n_gpu_layers_default')}")
    else:
        print("llama-cpp-python : non installato")
    hints = s.get("hints") or []
    if hints:
        print("\nSuggerimenti:")
        for h in hints:
            print(f" - {h}")
    return 0


def _cmd_modelfile(args: argparse.Namespace) -> int:
    from .modelfile import build_modelfile, sanitize_model_name

    p = Path(args.gguf).expanduser().resolve()
    if not p.is_file():
        print(f"File non trovato: {p}", file=sys.stderr)
        return 1
    name = sanitize_model_name(args.name or p.stem)
    print(build_modelfile(p.name, system_prompt=args.system or "", temperature=args.temperature))
    print(f"# Per Ollama: salva questo testo in {p.with_suffix('.Modelfile').name} accanto al GGUF, poi:")
    print(f"#   ollama create {name} -f {p.with_suffix('.Modelfile').name}")
    print(f"# Per LM Studio: lms import -y -c --user-repo lmc/{name} \"{p}\"")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lmc", description="LMC — LLM Model Creator (CLI)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="Avvia l'interfaccia web")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("models", help="Elenca i modelli scoperti (LM Studio, Ollama, locali)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_models)

    p = sub.add_parser("inspect", help="Legge e mostra i metadati di un file GGUF")
    p.add_argument("path")
    p.add_argument("--json", action="store_true", help="Output JSON completo")
    p.add_argument("--tensors", type=int, default=0, help="Numero di tensori da mostrare (default 20)")
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("convert", help="Converte una cartella Hugging Face in GGUF")
    p.add_argument("hf_dir")
    p.add_argument("output")
    p.add_argument("--quant", default="F16", choices=["F16", "F32", "BF16", "Q8_0", "Q4_0"])
    p.add_argument("--name", default=None)
    p.add_argument("--pre-type", default=None)
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser("hardware", aliases=["gpu"], help="Mostra GPU NVIDIA/AMD e stato accelerazione (CUDA/ROCm/MPS)")
    p.add_argument("--json", action="store_true", help="Output JSON completo")
    p.set_defaults(func=_cmd_hardware)

    p = sub.add_parser("modelfile", help="Genera un Modelfile Ollama per un GGUF")
    p.add_argument("gguf")
    p.add_argument("--name", default=None)
    p.add_argument("--system", default="")
    p.add_argument("--temperature", type=float, default=0.7)
    p.set_defaults(func=_cmd_modelfile)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
