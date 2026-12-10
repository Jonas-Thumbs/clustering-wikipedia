"""Serve site/explorer/index.html on this machine and open it in the default browser."""
from __future__ import annotations

import http.server
import socketserver
import webbrowser
from pathlib import Path

PORT = 8050
WEB_DIR = Path(__file__).resolve().parents[2] / "site" / "explorer"


class Server(socketserver.TCPServer):
    allow_reuse_address = True  # restart without waiting for the old socket to expire


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, format, *args):
        pass


def main() -> None:
    if not (WEB_DIR / "index.html").exists():
        from build_explorer import main as build
        build()

    url = f"http://localhost:{PORT}/index.html"
    # this machine only: the default address would serve the page to the network
    with Server(("127.0.0.1", PORT), QuietHandler) as httpd:
        print(f"serving {url} (Ctrl+C to stop)")
        webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
