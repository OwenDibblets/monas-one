"""Command line.

  python -m monas serve              run the hub with no window (what the always-on computer does)
  python -m monas client --url URL   open the app window on a hub (every other computer)
  python -m monas app                run the hub and open its window (handy for trying it out)
"""

from __future__ import annotations

import argparse
import os
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from .server import create_app, default_data_dir


def _activate() -> None:
    """Make the window the active app so the first click is not swallowed (macOS)."""
    try:
        from AppKit import NSApplication

        app = NSApplication.sharedApplication()
        app.setActivationPolicy_(0)
        app.activateIgnoringOtherApps_(True)
    except Exception:
        pass


def open_window(url: str, storage: Path | None = None) -> None:
    """Show the app in its own window, or in the browser if pywebview is missing."""
    try:
        import webview
    except ImportError:
        print(f"Opening {url} in your browser (install pywebview for a standalone window).")
        webbrowser.open(url)
        return
    webview.create_window("monas one", url, width=1280, height=820, background_color="#0F0E12")
    # A storage folder keeps the access token and chat threads between launches.
    folder = storage or default_data_dir() / "window"
    folder.mkdir(parents=True, exist_ok=True)
    webview.start(_activate, private_mode=False, storage_path=str(folder))


def main() -> None:
    p = argparse.ArgumentParser(prog="monas")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "app"):
        s = sub.add_parser(name)
        s.add_argument("--host", default="127.0.0.1")
        s.add_argument("--port", type=int, default=1250)
    c = sub.add_parser("client")
    c.add_argument("--url", required=True, help="address of your hub, for example https://air.example.ts.net")
    args = p.parse_args()

    if args.cmd == "client":
        url = args.url if args.url.startswith(("http://", "https://")) else f"https://{args.url}"
        open_window(url, Path(os.environ.get("MONAS_WINDOW_DIR", default_data_dir() / "window")))
        return
    app = create_app(port=args.port, health_watch=True)
    if args.cmd == "serve":
        # uvloop/httptools are used when installed; keep-alive above Tailscale's 90 s idle pool avoids stale-socket races.
        uvicorn.run(app, host=args.host, port=args.port, loop="auto", http="auto", access_log=False, timeout_keep_alive=120)
        return
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", loop="auto", http="auto",
                                           access_log=False, timeout_keep_alive=120))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started and thread.is_alive():
        time.sleep(0.05)
    try:
        open_window(f"http://127.0.0.1:{args.port}/")
    finally:
        server.should_exit = True
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
