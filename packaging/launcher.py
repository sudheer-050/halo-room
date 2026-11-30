"""Halo Room desktop app (Halo Room.exe).

Runs the audio server in the background and shows the controls in the app's own window. Closing the window keeps the
sound playing and leaves Halo Room in the tray (bottom right); Quit there stops it and puts Windows' sound settings back.
Starting it again while it runs just brings the window back.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

# COM threading: the window's thread must be the process's first single-threaded apartment (it pumps messages). Other
# threads join the multithreaded apartment when comtypes loads. Otherwise Windows hosts the audio-device objects on the
# server thread, which never pumps messages, and the device list hangs forever.
sys.coinit_flags = 0
import ctypes  # noqa: E402
ctypes.windll.ole32.CoInitializeEx(None, 0x2)

APP = "Halo Room"
PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
HOME = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / APP
HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HALO_HOME", str(HOME))
BUNDLE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
ICON = BUNDLE / "app.ico" if (BUNDLE / "app.ico").exists() else Path(__file__).with_name("app.ico")


def _log_error(text: str) -> None:
    try:
        (HOME / "last_error.log").write_text(text, encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def _message(text: str) -> None:
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, text, APP, 0x10)


def _post(path: str, timeout: float = 1.5) -> dict | None:
    try:
        req = urllib.request.Request(URL + path, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except Exception:  # noqa: BLE001
        return None


def _already_running() -> bool:
    try:
        with urllib.request.urlopen(URL + "/api/ping", timeout=2.0):
            pass
    except Exception:  # noqa: BLE001
        return False
    _post("/api/app/show")
    return True


def _serve() -> None:
    import uvicorn
    from halo.server import app
    try:
        uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning", log_config=None)
    except BaseException:  # noqa: BLE001
        _log_error(traceback.format_exc())


def _wait_for_server(seconds: float = 20.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            with urllib.request.urlopen(URL + "/api/ping", timeout=2.0):
                return True
        except Exception:  # noqa: BLE001
            time.sleep(0.2)
    return False


def main() -> None:
    if _already_running():
        return
    threading.Thread(target=_serve, name="halo-server", daemon=True).start()
    if not _wait_for_server():
        _message(f"{APP} could not start its audio service.\n\nDetails: {HOME / 'last_error.log'}")
        return

    import webview
    import pystray
    from PIL import Image
    from halo import server

    win = webview.create_window(APP, URL, width=1320, height=860, min_size=(960, 640), maximized=True,
                                background_color="#0b0c0f")
    state = {"quitting": False}

    def show(*_):
        win.show()
        win.restore()
        win.on_top = True
        win.on_top = False

    def quit_app(*_):
        state["quitting"] = True
        try:
            server.shutdown()
        except Exception:  # noqa: BLE001
            pass
        tray.stop()
        win.destroy()

    def on_closing():
        if state["quitting"]:
            return True
        win.hide()                     # keep playing in the background
        return False

    win.events.closing += on_closing
    server.APP_HOOKS["show"] = show

    tray = pystray.Icon(APP, Image.open(ICON), APP, menu=pystray.Menu(
        pystray.MenuItem("Open Halo Room", show, default=True),
        pystray.MenuItem("Open in browser", lambda *_: __import__("webbrowser").open(URL)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit (stop the sound)", quit_app),
    ))
    tray.run_detached()
    webview.start(private_mode=False, storage_path=str(HOME / "webview"))
    if not state["quitting"]:          # window closed some other way (e.g. sign-out): still clean up
        try:
            server.shutdown()
        except Exception:  # noqa: BLE001
            pass
        tray.stop()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        _log_error(traceback.format_exc())
        _message(f"{APP} stopped because of an error.\n\nDetails: {HOME / 'last_error.log'}")
