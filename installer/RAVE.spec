# PyInstaller spec for RAVE.exe (one folder, no console). Build with installer/build.ps1.
# Data that the code finds next to itself (wled_audio/...) is copied to the same
# relative place, so the paths in the code work unchanged in the packaged app.
import os

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas = [
    (os.path.join(ROOT, "wled_audio", "shaders", "*.qsb"), os.path.join("wled_audio", "shaders")),
    (os.path.join(ROOT, "wled_audio", "fonts"), os.path.join("wled_audio", "fonts")),
]
# the Beat This! model can't be downloaded by the app, so it ships with it (MIT licence)
beat = os.path.join(ROOT, "models", "beat_this.onnx")
if os.path.exists(beat):
    datas.append((beat, "models"))

binaries = []
hiddenimports = collect_submodules("wled_audio") + collect_submodules("winrt")
for pkg in ("qfluentwidgets", "yt_dlp", "soundfile", "pyaudiowpatch", "openrgb", "websockets"):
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
    "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQuickWidgets", "PySide6.QtQml", "PySide6.Qt3DCore",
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
