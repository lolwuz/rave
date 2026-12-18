# PyInstaller spec for RAVE.exe (one folder, no console). Build with installer/build.ps1.
# Data that the code finds next to itself (wled_audio/...) is copied to the same
# relative place, so the paths in the code work unchanged in the packaged app.
import os
import re

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas = [
    (os.path.join(ROOT, "build", "node", "node.exe"), "node"),
    (os.path.join(ROOT, "build", "node", "LICENSE"), "node"),
    (os.path.join(ROOT, "wled_audio", "shaders", "*.qsb"), os.path.join("wled_audio", "shaders")),
    (os.path.join(ROOT, "wled_audio", "fonts"), os.path.join("wled_audio", "fonts")),
    (os.path.join(ROOT, "wled_audio", "qml"), os.path.join("wled_audio", "qml")),      # the pages (Qt Quick)
]
# the Beat This! model can't be downloaded by the app, so it ships with it (MIT licence)
beat = os.path.join(ROOT, "models", "beat_this.onnx")
if os.path.exists(beat):
    datas.append((beat, "models"))

yamnet = os.path.join(ROOT, "models", "yamnet")
yamnet_files = ("yamnet.onnx", "yamnet_class_map.csv", "LICENSE", "README.md")
if all(os.path.isfile(os.path.join(yamnet, name)) for name in yamnet_files):
    datas.extend((os.path.join(yamnet, name), "models/yamnet") for name in yamnet_files)

crema = os.path.join(ROOT, "models", "crema")
crema_files = ("crema_chords.onnx", "LICENSE", "NOTICE.md", "README.md")
if all(os.path.isfile(os.path.join(crema, name)) for name in crema_files):
    datas.extend((os.path.join(crema, name), "models/crema") for name in crema_files)

binaries = []
hiddenimports = collect_submodules("wled_audio") + collect_submodules("winrt")
for pkg in ("yt_dlp", "soundfile", "pyaudiowpatch", "openrgb", "websockets"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
try:                                   # optional: Surge XT plays the pad game's notes (surge.py)
    d, b, h = collect_all("pedalboard")
    datas += d
    binaries += b
    hiddenimports += h
except Exception:
    pass
# onnxruntime: only the runtime and its DLLs (DirectML included), not its optional
# PyTorch / transformers tooling, which would drag in gigabytes
binaries += collect_dynamic_libs("onnxruntime")

# Qt parts RAVE doesn't use (keeps the download much smaller)
excludes = [
    "tkinter", "matplotlib", "IPython", "pytest", "tensorflow", "pandas", "sklearn", "numba", "llvmlite", "sympy",
    # optional tooling of onnxruntime / dxcam that RAVE never uses
    "torch", "torchvision", "torchaudio", "triton", "transformers", "timm", "tokenizers", "hf_xet",
    "huggingface_hub", "safetensors", "cv2", "onnxruntime.transformers", "onnxruntime.quantization",
    "onnxruntime.tools", "onnx",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
    "PySide6.QtQuick3D", "PySide6.QtQuickWidgets", "PySide6.Qt3DCore",
    "PySide6.Qt3DRender", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs",
    "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
    "PySide6.QtLocation", "PySide6.QtPositioning", "PySide6.QtSensors", "PySide6.QtSerialPort",
    "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner",
    "PySide6.QtHelp", "PySide6.QtUiTools", "PySide6.QtTextToSpeech", "PySide6.QtSpatialAudio",
    "PySide6.QtRemoteObjects", "PySide6.QtScxml", "PySide6.QtStateMachine", "PySide6.QtHttpServer",
    "PySide6.QtWebSockets", "PySide6.QtWebView", "PySide6.QtCanvasPainter",
]

a = Analysis(
    [os.path.join(ROOT, "RAVE.pyw")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
# Qt Quick: PyInstaller takes every QML module that PySide6 ships (3D, web engine, charts ...).
# RAVE's pages use QtQuick, its Controls (FluentWinUI3 style), Layouts and Effects (the glows) only; the rest goes.
_QML_DROP = {"Qt3D", "Qt5Compat", "QtCharts", "QtDataVisualization", "QtGraphs", "QtLocation", "QtMultimedia",
             "QtPositioning", "QtQuick3D", "QtRemoteObjects", "QtScxml", "QtSensors", "QtTest", "QtTextToSpeech",
             "QtWebChannel", "QtWebEngine", "QtWebSockets", "QtWebView"}
# (the FluentWinUI3 style falls back on Fusion, so Fusion stays)
_QML_SUB_DROP = ("QtQuick/Controls/Imagine/", "QtQuick/Controls/Material/",
                 "QtQuick/Controls/Universal/", "QtQuick/Controls/designer/", "QtQuick/VirtualKeyboard/",
                 "QtQuick/Pdf/", "QtQuick/Scene2D/", "QtQuick/Scene3D/", "QtQuick/Timeline/")
_DLL_DROP = re.compile(
    r"^(Qt6WebEngine|Qt6WebChannel|Qt6WebSockets|Qt6WebView|Qt6Quick3D|Qt63D|Qt6Charts|Qt6DataVisualization|Qt6Graphs"
    r"|Qt6Location|Qt6Positioning|Qt6Multimedia|Qt6SpatialAudio|Qt6RemoteObjects|Qt6Scxml|Qt6Sensors|Qt6TextToSpeech"
    r"|Qt6VirtualKeyboard|Qt6Pdf|Qt6Test|Qt6QuickTest|Qt6Sql|Qt6StateMachine|Qt6QuickTimeline|Qt6QmlDesignSupport"
    r"|Qt6QuickControls2(Imagine|Material|Universal)|Qt6LabsStyleKit)", re.I)


def _wanted(entry) -> bool:
    name = entry[0].replace("\\", "/")
    if "PySide6/qml/" in name:
        rest = name.split("PySide6/qml/", 1)[1]
        if rest.split("/", 1)[0] in _QML_DROP or rest.startswith(_QML_SUB_DROP):
            return False
    if "PySide6/resources/" in name or "PySide6/translations/qtwebengine" in name:
        return False
    return not _DLL_DROP.match(name.rsplit("/", 1)[-1])


a.binaries = [e for e in a.binaries if _wanted(e)]
a.datas = [e for e in a.datas if _wanted(e)]

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RAVE",
    icon=os.path.join(ROOT, "wled_audio", "RAVE.ico"),
    console=False,
    upx=False,
    version=os.path.join(SPECPATH, "version_info.txt"),
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="RAVE")
