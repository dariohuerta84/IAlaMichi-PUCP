"""
Punto de entrada único del producto KallpaCOER 3D.

Ejecución desde la raíz del repositorio:
    python app/run.py
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="KallpaCOER 3D · Centro de Mando Dual Cordillera Blanca (3 km)")
    ap.add_argument("--host", default="127.0.0.1", help="Host de escucha (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")), help="Puerto HTTP")
    ap.add_argument("--no-browser", action="store_true", help="No abrir navegador automáticamente")
    args = ap.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 68)
    print("  KallpaCOER 3D · Centro de Mando Dual (COER Áncash / SERNANP)")
    print(f"  Interfaz 3D y API activa en: {url}")
    print("=" * 68)

    if not args.no_browser:
        def _open() -> None:
            time.sleep(1.3)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("app.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
