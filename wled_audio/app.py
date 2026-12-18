"""RAVE's window: starts Qt, loads the QML pages and hands them the backend.

The pages are Qt Quick (wled_audio/qml), drawn on the GPU. Everything they show comes from
bridge.Backend; the pictures that are painted in Python (strip, spectrum, song map, controller)
are the items in items.py."""
from __future__ import annotations

import os
import sys

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QFont, QFontDatabase
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtWidgets import QApplication

from . import items, style
from .fonts import load_fonts
from .icons import app_icon

QML_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qml")


def icon_font() -> str:
    """Windows 11's icon font; Windows 10 has the older one with the same codes."""
    families = set(QFontDatabase.families())
    for name in ("Segoe Fluent Icons", "Segoe MDL2 Assets"):
        if name in families:
            return name
    return "Segoe Fluent Icons"


def tint_title_bar(window, dark: bool, colour: QColor):
    """The system title bar in the window's own colour (Windows 11; older ones ignore it)."""
    try:
        import ctypes
        hwnd = int(window.winId())
        dwm = ctypes.windll.dwmapi
        on = ctypes.c_int(1 if dark else 0)
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), ctypes.sizeof(on))           # dark title bar
        ref = ctypes.c_int(colour.red() | (colour.green() << 8) | (colour.blue() << 16))   # 0x00BBGGRR
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(ref), ctypes.sizeof(ref))         # caption colour
    except Exception:
        pass


def setup(app: QApplication):
    """What has to be set before the QML loads: fonts, the control style, the painted items."""
    load_fonts()
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)       # the Stage look is always dark
    f = QFont()
    f.setFamilies(style.UI_FAMILIES)
    f.setPixelSize(round(14 * style.text_scale()))        # Windows' text size
    app.setFont(f)
    app.setWindowIcon(app_icon())
    QQuickStyle.setStyle("FluentWinUI3")
    items.register()


def load(app: QApplication, backend) -> tuple:
    """Build the window around a backend. Returns (engine, window); the window is not shown yet."""
    backend.K["accent"] = style.accent().name()
    backend.K["iconFont"] = icon_font()
    engine = QQmlApplicationEngine()
    ctx = engine.rootContext()
    ctx.setContextProperty("S", backend.S)
    ctx.setContextProperty("L", backend.L)
    ctx.setContextProperty("K", backend.K)
    ctx.setContextProperty("backend", backend)
    ctx.setContextProperty("vis", backend.vis)
    ctx.setContextProperty("ctl", backend.ctl)
    ctx.setContextProperty("game", backend.game)
    ctx.setContextProperty("library", backend.library)
    engine.load(QUrl.fromLocalFile(os.path.join(QML_DIR, "Main.qml")))
    roots = engine.rootObjects()
    if not roots:
        raise RuntimeError("RAVE's window could not be loaded (see the QML errors above)")
    window = roots[0]
    window.setIcon(app_icon())
    backend.window = window

    tint_title_bar(window, True, QColor("#08080b"))
    return engine, window


# every page and every tab (Play: controller, game; Setup: devices, screen, house)
PAGES = ("home", "songs", "visualizer", "show", "controller", "game", "devices", "screen", "house", "settings")


def selftest(app: QApplication) -> int:
    """`RAVE.exe --selftest` (installer/build.ps1 runs it on the packaged app): the window and every
    page load, with an engine that is not started, so no light is touched. 0 = fine; the problems
    are written to rave-selftest.log in the TEMP folder."""
    from PySide6.QtCore import QEventLoop, QMetaObject, Q_ARG, qInstallMessageHandler
    problems = []

    def note(mode, ctx, msg):
        if ".qml" in msg or "is not installed" in msg or "QML" in msg:
            problems.append(msg)

    qInstallMessageHandler(note)

    def wait(ms):
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    backend = None
    try:
        from .downloads import tls_context
        tls_context()  # fail the packaged self-test if the certificate bundle is missing
        if getattr(sys, "frozen", False):
            import json
            import subprocess
            from . import fullsong
            ok, reason = fullsong.available()
            if not ok:
                raise RuntimeError(reason)
            worker = subprocess.run([sys.executable, "--fullsong-child"], input='{"selftest":true}\n',
                                    capture_output=True, encoding="utf-8", timeout=30, check=True,
                                    cwd=fullsong._ROOT, creationflags=subprocess.CREATE_NO_WINDOW)
            result = json.loads(worker.stdout)
            if not result["ok"]:
                raise RuntimeError(result["msg"])
        setup(app)
        from .bridge import Backend
        backend = Backend(run=False)
        engine, window = load(app, backend)
        window.setOpacity(0.0)
        window.show()
        for page in PAGES:
            QMetaObject.invokeMethod(window, "show", Q_ARG("QVariant", page))
            wait(350)
            backend._tick()
        window.close()
        del window, engine
    except Exception as e:
        problems.append(f"{type(e).__name__}: {e}")
    finally:
        if backend is not None:
            backend.shutdown()
    qInstallMessageHandler(None)
    try:
        with open(os.path.join(os.environ.get("TEMP", "."), "rave-selftest.log"), "w", encoding="utf-8") as f:
            f.write("\n".join(problems) if problems else "ok")
    except OSError:
        pass
    return 1 if problems else 0


def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("RAVE")
    try:   # own taskbar identity, so Windows shows RAVE's icon instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RAVE.LightShow")
    except Exception:
        pass
    if "--selftest" in sys.argv:
        sys.exit(selftest(app))
    # one RAVE at a time: a second start (e.g. the shortcut while RAVE runs from the tray)
    # just brings the running one to the front
    from PySide6.QtNetwork import QLocalServer, QLocalSocket
    import getpass
    name = f"RAVE-{getpass.getuser()}"
    probe = QLocalSocket()
    probe.connectToServer(name)
    if probe.waitForConnected(300):
        probe.write(b"show")
        probe.flush()
        probe.waitForBytesWritten(300)
        probe.disconnectFromServer()
        return
    QLocalServer.removeServer(name)                     # stale name from a crashed run
    server = QLocalServer()
    server.listen(name)

    app.setQuitOnLastWindowClosed(False)                # hidden in the tray is still running
    setup(app)
    from .bridge import Backend
    backend = Backend()
    engine, window = load(app, backend)
    backend.build_tray()
    server.newConnection.connect(lambda: (server.nextPendingConnection(), backend.show_from_tray()))
    app.aboutToQuit.connect(backend.shutdown)           # also when Windows signs out / shuts down
    if "--tray" in sys.argv and backend.tray is not None:
        pass                                            # started with Windows: quietly in the tray
    else:
        window.show()
    code = app.exec()
    del engine
    sys.exit(code)


if __name__ == "__main__":
    main()
