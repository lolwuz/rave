"""Export the LAION-CLAP music model (HTSAT-base, checkpoint licence CC0) so RAVE can use it
with onnxruntime only (no PyTorch at runtime).

Needs PyTorch and transformers (a throw-away environment is fine):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers huggingface_hub onnx
    python tools/export_clap.py [path to music_audioset_epoch_15_esc_90.14.pt]

Without a path the checkpoint (2.35 GB) is downloaded from huggingface.co/lukewys/laion_clap.
Do not use the "laion/larger_clap_music" upload: its weights are untrained.

Writes
    models/clap_music.onnx   audio encoder. input "mel" (n, 1001, 64): log-mel of 10 s at 48 kHz
                             (wled_audio/clap.py makes it), output "embedding" (n, 512), length 1
    models/clap_music.npz    text embeddings of the labels below, and the calibration numbers

CLAP compares a sound with a text. The labels are sentences; the sentence nearest to the sound wins.
The text encoder is only needed here, the app ships with the finished text embeddings.
"""
import os
import re
import sys

import numpy as np
import torch
from transformers import ClapConfig, ClapModel, ClapProcessor
from transformers.utils import logging

logging.set_verbosity_error()
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), "models")
ARCH = "laion/larger_clap_music"           # used for the architecture and the tokenizer only, not for weights

# ----------------------------------------------------------------------------- labels
T = "This audio is a {} song."

# the 400 Discogs styles ("Rock---Post-Punk"): the detailed style, used for the concert scenes
STYLES = [l.strip() for l in open(os.path.join(HERE, "clap_styles.txt"), encoding="utf-8") if l.strip()]
PARENT_WORDS = {"Folk, World, & Country": "folk, world and country", "Funk / Soul": "funk and soul",
                "Stage & Screen": "stage and screen", "Non-Music": "spoken word, not music"}

# RAVE's ten lighting styles, asked directly. A style scores as its best matching name.
MAIN = {
    "edm": ["electronic dance music", "house", "techno", "trance", "drum and bass", "dubstep"],
    "hiphop": ["hip hop", "rap", "trap", "R&B"],
    "pop": ["pop", "dance-pop", "synth-pop"],
    "rock": ["rock", "indie rock", "alternative rock", "post-punk"],
    "metal": ["heavy metal", "punk rock", "hardcore punk", "metalcore"],
    "chill": ["ambient", "chillout", "lo-fi", "downtempo"],
    "classical": ["classical", "orchestral", "film score"],
    "jazz": ["jazz", "blues", "soul", "funk"],
    "acoustic": ["acoustic folk", "country", "singer-songwriter"],
    "latin": ["latin", "reggae", "afrobeat", "salsa", "reggaeton"],
}

# moods: (the mood, its opposite). The score is how much nearer the sound is to the first text.
MOODS = {
    "danceability": ("danceable, groovy", "rhythmless, not danceable"),
    "aggressive": ("aggressive, angry", "gentle, calm"),
    "happy": ("happy, cheerful", "serious, dark"),
    "party": ("party", "quiet, intimate"),
    "relaxed": ("relaxed, calm", "intense, tense"),
    "sad": ("sad, melancholic", "cheerful, upbeat"),
    "acoustic": ("acoustic", "electronic"),
    "electronic": ("electronic", "acoustic"),
}
# The raw mood score has an offset that depends on the wording (most songs come out "serious, dark").
# These are the median and the spread of each raw score over 654 windows of 218 song previews:
# the app reports a mood as 0.5 for the median song and moves from there.
MOOD_CAL = {"danceability": (+0.148, 0.066), "aggressive": (+0.180, 0.156), "happy": (-0.135, 0.101),
            "party": (+0.107, 0.121), "relaxed": (-0.143, 0.117), "sad": (-0.003, 0.091),
            "acoustic": (-0.062, 0.125), "electronic": (+0.062, 0.125)}


def style_prompt(label: str) -> str:
    parent, style = label.split("---", 1)
    return T.format(f"{style} ({PARENT_WORDS.get(parent, parent)})")


# ----------------------------------------------------------------------------- checkpoint -> transformers model
RENAME = [("text_branch", "text_model"), ("audio_branch", "audio_model.audio_encoder"), ("attn", "attention.self"),
          ("self.proj", "output.dense"), ("attention.self_mask", "attn_mask"), ("mlp.fc1", "intermediate.dense"),
          ("mlp.fc2", "output.dense"), ("norm1", "layernorm_before"), ("norm2", "layernorm_after"), ("bn0", "batch_norm")]


def load_checkpoint(path: str) -> ClapModel:
    from numpy._core.multiarray import scalar as np_scalar
    # The file also holds a few plain numpy numbers (epoch, scores). Allow only those data types:
    # it stays a weights-only load, no code from the file is run.
    torch.serialization.add_safe_globals([(np_scalar, "numpy.core.multiarray.scalar"), (np.dtype, "numpy.dtype"), np.dtype,
                                          np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType])
    raw = torch.load(path, map_location="cpu", weights_only=True)
    sd = raw.get("state_dict", raw)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    new = {}
    for key, val in sd.items():
        audio = key.startswith("audio_branch")
        if audio:
            for a, b in RENAME:
                key = key.replace(a, b)
        else:
            key = key.replace("text_branch", "text_model")
        m = re.match(r"(audio|text)_projection\.(\d+)\.(.*)", key)
        if m:
            key = f"{m.group(1)}_projection.linear{1 if m.group(2) == '0' else 2}.{m.group(3)}"
        if audio and "qkv" in key:                                   # one matrix for query, key and value: split it
            n = val.shape[0] // 3
            for i, part in enumerate(("query", "key", "value")):
                new[key.replace("qkv", part)] = val[i * n:(i + 1) * n]
        else:
            new[key] = val
    model = ClapModel(ClapConfig.from_pretrained(ARCH))
    want = model.state_dict()
    missing = [k for k in want if k not in new]
    shape = [k for k in want if k in new and want[k].shape != new[k].shape]
    buffers = ("position_ids", "token_type_ids", "relative_position_index")
    assert not shape and all(any(b in k for b in buffers) for k in missing), f"conversion is not clean: {missing[:5]} {shape[:5]}"
    model.load_state_dict({k: v for k, v in new.items() if k in want}, strict=False)
    return model.eval()


class Audio(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mel):
        out = self.m.get_audio_features(input_features=mel[:, None])
        out = out.pooler_output if hasattr(out, "pooler_output") else out
        return torch.nn.functional.normalize(out, dim=-1)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    if not ckpt:
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download("lukewys/laion_clap", "music_audioset_epoch_15_esc_90.14.pt")
    model = load_checkpoint(ckpt)
    scale = float(model.logit_scale_a.detach().exp())
    assert scale > 5, "the weights look untrained (no usable logit scale)"
    os.makedirs(MODELS, exist_ok=True)

    # ---- text embeddings
    tok = ClapProcessor.from_pretrained(ARCH)

    def embed(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                x = tok(text=texts[i:i + 64], return_tensors="pt", padding=True)
                e = model.get_text_features(**x)
                e = e.pooler_output if hasattr(e, "pooler_output") else e
                out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
        return np.concatenate(out).astype(np.float32)

    main_names = [(g, n) for g, names in MAIN.items() for n in names]
    npz = os.path.join(MODELS, "clap_music.npz")
    np.savez(npz, scale=np.float32(scale),
             styles=np.array(STYLES), style_emb=embed([style_prompt(l) for l in STYLES]),
             main_style=np.array([g for g, _ in main_names]), main_emb=embed([T.format(n) for _, n in main_names]),
             moods=np.array(list(MOODS)), mood_pos=embed([T.format(a) for a, _ in MOODS.values()]),
             mood_neg=embed([T.format(b) for _, b in MOODS.values()]),
             mood_cal=np.array([MOOD_CAL[k] for k in MOODS], np.float32))
    print("wrote", npz, os.path.getsize(npz) // 1024, "KB; logit scale", round(scale, 2))

    # ---- audio encoder
    wrap = Audio(model).eval()
    onnx = os.path.join(MODELS, "clap_music.onnx")
    dummy = torch.randn(2, 1001, 64) * 20 - 30
    with torch.no_grad():
        torch.onnx.export(wrap, (dummy,), onnx, input_names=["mel"], output_names=["embedding"],
                          dynamic_axes={"mel": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
    print("wrote", onnx, os.path.getsize(onnx) // 2 ** 20, "MB")

    # ---- check: the ONNX file gives the same embeddings as PyTorch, for 1 and for 3 windows
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    for n in (1, 3):
        x = torch.randn(n, 1001, 64) * 20 - 30
        with torch.no_grad():
            a = wrap(x).numpy()
        b = sess.run(None, {"mel": x.numpy()})[0]
        cos = float((a * b).sum(axis=1).min())
        print(f"check, {n} window(s): lowest cosine PyTorch vs ONNX {cos:.6f}")
        assert cos > 0.9999, "the ONNX model does not match PyTorch"


if __name__ == "__main__":
    main()
