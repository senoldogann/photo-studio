"""`photo-studio` command: start the local server, warm models up, open the browser."""

import argparse
import logging
import threading
import webbrowser

import uvicorn

from photo_studio.engine import Engine
from photo_studio.jobs import Studio
from photo_studio.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Local AI photo studio: enhance, upscale and erase.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: localhost only)")
    parser.add_argument("--port", type=int, default=7311, help="Port (default 7311)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    engine = Engine()
    app = create_app(engine, Studio())
    threading.Thread(target=engine.warm_up, name="warm-up", daemon=True).start()
    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
