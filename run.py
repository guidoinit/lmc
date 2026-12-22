#!/usr/bin/env python3
"""Avvio rapido di LMC — LLM Model Creator.

    python run.py                # avvia l'interfaccia web su http://127.0.0.1:8765
    python run.py --port 9000    # porta personalizzata
    python run.py --no-browser   # non aprire il browser
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="LMC — LLM Model Creator (interfaccia web)")
    parser.add_argument("--host", default=os.environ.get("LMC_HOST", "127.0.0.1"), help="Indirizzo di ascolto (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("LMC_PORT", "8765")), help="Porta HTTP (default 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Non aprire automaticamente il browser")
    parser.add_argument("--reload", action="store_true", help="Riavvio automatico in sviluppo")
    args = parser.parse_args()

    try:
        import uvicorn  # noqa: F401
        from fastapi import FastAPI  # noqa: F401
    except ImportError as e:
        print("Dipendenze web mancanti:", e)
        print("Installa con:  pip install -r requirements.txt")
        return 1

    from lmc import config

    config.ensure_dirs()
    url = f"http://{args.host}:{args.port}"
    print("╭──────────────────────────────────────────────────────────────╮")
    print("│  LMC — LLM Model Creator                                     │")
    print("╰──────────────────────────────────────────────────────────────╯")
    print(f"  Interfaccia web : {url}")
    print(f"  Documentazione  : {url}/api/docs")
    print(f"  Dati            : {config.DATA_DIR}")
    print(f"  Export GGUF     : {config.EXPORTS_DIR}")
    print("  Premi Ctrl+C per arrestare il server.\n")

    if args.reload:
        import uvicorn

        uvicorn.run("lmc.web.app:app", host=args.host, port=args.port, reload=True)
        return 0

    from lmc.web.app import app

    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(1.2), webbrowser.open(url)), daemon=True).start()
    try:
        import uvicorn

        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    except OSError as e:
        print(f"Impossibile avviare il server su {url}: {e}")
        print("La porta potrebbe essere già in uso: prova con --port <altra-porta>.")
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
