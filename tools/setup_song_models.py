"""Install optional local song analysis weights for source runs of RAVE."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "models"
MODELS = {
    "crema": ("thebluescreen/crema-chords-onnx", "302ae89e3ed7753fc8da9cb08274aff446d8fe47",
              ["crema_chords.onnx", "LICENSE", "NOTICE.md", "README.md"]),
    "yamnet": ("audiomagic/yamnet-onnx", "f25b741c2f0bdc6d7e6db24b5fddda23347dbafd",
               ["yamnet.onnx", "yamnet_class_map.csv", "LICENSE", "README.md"]),
    "whisper": ("openai/whisper-base", "e37978b90ca9030d5170a5c07aadb050351a65bb",
                ["*.json", "*.txt", "model.safetensors"]),
    "lyric-meaning": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                      "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
                      ["onnx/model_quint8_avx2.onnx", "tokenizer.json", "README.md"]),
}


def install_instruments():
    """Fetch Essentia's optional music models separately from the distributable app."""
    base = "https://essentia.upf.edu/models/"
    for folder, source, name, onnx, meta in (
        ("", "feature-extractors/discogs-effnet", "discogs-effnet-bsdynamic-1",
         "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c",
         "a2e85b2e7372d5f8e0f35bdd6aeae1139f101087d183d0b2fb60b0ea0f01a0ff"),
        ("heads", "classification-heads/mtg_jamendo_instrument", "mtg_jamendo_instrument-discogs-effnet-1",
         "9ae2d9e763d66bd8eed654d1ac3aa171e6539cb8a0e11f3dcd53df1428980802",
         "7d02204c6451b5615e2968ec6364bbae3b915c886e608f05f00d3a38dc5177c4"),
    ):
        for ext, digest in ((".onnx", onnx), (".json", meta)):
            path = ROOT / folder / (name + ext)
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                continue
            print(f"Installing {path.name}")
            with urlopen(f"{base}{source}/{path.name}", timeout=90) as response:
                contents = response.read()
            if hashlib.sha256(contents).hexdigest() != digest:
                raise ValueError(f"Unexpected download for {path.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(ext + ".part")
            tmp.write_bytes(contents)
            tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--music-only", action="store_true", help="Only install chord and instrument models")
    args = parser.parse_args()
    install_instruments()
    for folder, (repo, revision, files) in MODELS.items():
        if args.music_only and folder != "crema":
            continue
        if folder == "crema" and all((ROOT / folder / f).is_file() for f in files):
            continue
        print(f"Installing {repo} in {ROOT / folder}")
        snapshot_download(repo, revision=revision, allow_patterns=files, local_dir=ROOT / folder)
    if not args.music_only:
        from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS

        print("Installing HDemucs in the Torch audio cache")
        HDEMUCS_HIGH_MUSDB_PLUS.get_model()
