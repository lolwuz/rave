"""Stage only the Windows x64 Node executable and notices for PyInstaller."""
import hashlib
import shutil
import zipfile
from pathlib import Path

from wled_audio.downloads import download

# From https://nodejs.org/dist/v24.24.0/SHASUMS256.txt
VERSION = "v24.24.0"
SHA256 = "97cde0e6f2bfc44422cdb37ea507ca06f257b8bd70852ee532d44684e46561fc"


def prepare(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"node-{VERSION}-win-x64.zip"
    if not archive.exists():
        download(f"https://nodejs.org/dist/{VERSION}/{archive.name}", archive, sha256=SHA256)
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Invalid Node.js archive. Remove {archive} and rebuild.")
        source.seek(0)
        with zipfile.ZipFile(source) as bundle:
            for name in ("node.exe", "LICENSE"):
                with bundle.open(f"{archive.stem}/{name}") as src, (folder / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parents[1] / "build" / "node")
