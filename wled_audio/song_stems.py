"""Offline mono stem estimates for song export. No downloads or audio storage.

Source installs can opt into torchaudio's HDemucs by caching its weights once:
python -c "from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS as b; b.get_model()"
The built-in spectral method estimates foreground pitched sounds as vocals.
It can confuse lead instruments with voices and sustained vocals with backing.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

STEMS = ("vocals", "bass", "drums", "other")
_MODEL_ORDER = ("drums", "bass", "other", "vocals")
_BLOCK_FRAMES = 768


def _weights() -> Path | None:
    # Check before importing torch. Its startup and memory costs are substantial.
    cache = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "torch"
    home = Path(os.environ.get("TORCH_HOME", cache)).expanduser()
    folder = home / "hub" / "torchaudio" / "models"
    for name in ("hdemucs_high_trained.pt", "hdemucs_high_musdbhq_only.pt"):
        path = folder / name
        if path.is_file():
            return path
    return None


def _demucs(audio, sr, weights, stems, on_leads=None):
    import torch
    from torchaudio.models import hdemucs_high

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(2, threads))
        model = hdemucs_high(sources=list(_MODEL_ORDER))
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True, mmap=True))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.eval().to(device)
        _infer(audio, sr, stems, model, device, on_leads)
    finally:
        torch.set_num_threads(threads)


def _residual(audio, stems):
    # Put the residual (including resampling error) in the backing track.
    other = stems["other"]
    np.add(stems["vocals"], stems["bass"], out=other)
    other += stems["drums"]
    np.subtract(audio, other, out=other)


def _preview(audio, sr, stems, first, committed):
    """Trace only the new interval with four seconds of pitch context on
    each side. The first and last boundaries are whole capture seconds.
    """
    from .song_leads import extract

    left = max(0, first - 4)
    last = committed // sr - 4
    window = slice(left * sr, committed)
    parts = {k: v[window] for k, v in stems.items()}
    # No model output is stored in 'other'. Rebuild just this interval.
    _residual(audio[window], parts)
    for wave in parts.values():
        wave.flags.writeable = False
    events = [dict(e, start=round(left + e["start"], 4), end=round(left + e["end"], 4))
              for e in extract(parts, sr) if first - left <= e["start"] < last - left]
    return last, events


def _infer(audio, sr, stems, model, device, on_leads=None):
    import torch

    rate = 44100
    length, overlap = 6 * sr, sr // 2
    fade = np.linspace(0, 1, overlap, dtype=np.float32)
    due, first, preview = 35 * sr, 0, []
    with torch.inference_mode():
        for start in range(0, len(audio), length - overlap):
            stop = min(start + length, len(audio))
            block = signal.resample_poly(audio[start:stop], rate, sr)
            scale = float(block.std())
            if scale < 1e-8:
                parts = np.zeros((4, stop - start), np.float32)
            else:
                block = (block - block.mean()) / scale
                if len(block) < rate:
                    block = np.pad(block, (0, rate - len(block)))
                stereo = torch.from_numpy(block).to(device).repeat(1, 2, 1)
                parts = model(stereo)[0].mean(dim=1).cpu().numpy() * scale
                parts = signal.resample_poly(parts, sr, rate, axis=-1)[:, :stop - start]
                if not np.isfinite(parts).all():
                    raise ValueError("Non-finite HDemucs output")
            for name, part in zip(_MODEL_ORDER, parts):
                if name == "other":  # reconstructed from the mix below
                    continue
                out = stems[name][start:stop]
                if start:
                    part[:overlap] *= fade
                    part[:overlap] += out[:overlap] * (1 - fade)
                out[:] = part
            if stop == len(audio):
                break
            # The next crossfade can still change this block's tail. The
            # caller publishes the full melody once separation finishes.
            committed = stop - overlap
            if on_leads is not None and due <= committed < len(audio) - 12 * sr:
                due = committed + 60 * sr
                try:
                    first, notes = _preview(audio, sr, stems, first, committed)
                    preview.extend(notes)
                    on_leads([note.copy() for note in preview])
                except Exception:
                    logging.getLogger(__name__).debug("Skipping early melody", exc_info=True)
                    on_leads = None


def _spectral(audio, sr, stems):
    # Keep the analysis window around 45 ms. Work on a common hop grid with
    # enough neighbouring frames for every filter, then discard the margins.
    window = 2 ** max(5, round(np.log2(sr * 0.045)))
    hop = window // 4
    step = _BLOCK_FRAMES * hop
    radius = round(sr * 0.8 / hop)
    margin = (radius + 4) * hop
    kw = dict(nperseg=window, noverlap=window - hop)
    freq = np.fft.rfftfreq(window, 1 / sr).astype(np.float32)[:, None]
    low = 1 / (1 + (freq / 155) ** 6)
    voice = 1 / (1 + (freq / 4600) ** 4)
    for start in range(0, len(audio), step):
        stop = min(start + step, len(audio))
        left = max(0, start - margin)
        block = audio[left:stop + margin]
        if len(block) < window:
            block = np.pad(block, (0, window - len(block)))
        _, _, spectrum = signal.stft(block, **kw)
        mag = np.abs(spectrum)
        # A broadband vertical streak indicates percussion. A narrow, sustained
        # horizontal trace is more likely pitched. Square for a soft ratio mask.
        sustained = uniform_filter1d(mag, 13, axis=1)
        broad = uniform_filter1d(mag, 13, axis=0)
        percussion = broad ** 2 / (broad ** 2 + sustained ** 2 + 1e-20)
        pitched = 1 - percussion
        # Prefer midrange harmonics that stand out from the local accompaniment.
        bed = uniform_filter1d(mag, 2 * radius + 1, axis=1)
        foreground = mag ** 2 / (mag ** 2 + 4 * bed ** 2 + 1e-20)
        masks = {"drums": percussion, "bass": pitched * low,
                 "vocals": pitched * (1 - low) * voice * foreground}
        for name, mask in masks.items():
            _, wave = signal.istft(spectrum * mask, **kw)
            stems[name][start:stop] = wave[start - left:stop - left]


def separate(audio: np.ndarray, sr: int, *, on_leads=None) -> tuple[dict[str, np.ndarray], str]:
    """Return four float32 mono waves at the original rate and the method used.

    During long HDemucs runs, on_leads receives cumulative melody previews in
    capture seconds. The caller computes the final melody from the full stems.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or sr <= 0 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono audio and a positive sample rate")
    if not audio.any():
        return {name: np.zeros_like(audio) for name in STEMS}, "spectral"
    stems = {name: np.empty_like(audio) for name in STEMS}
    method = "spectral"
    try:
        weights = _weights()
        if weights is not None:
            if on_leads is None:
                _demucs(audio, sr, weights, stems)
            else:
                _demucs(audio, sr, weights, stems, on_leads)
            method = "hdemucs_high"
    except Exception:
        # Optional runtime missing, incompatible weights or out of VRAM.
        logging.getLogger(__name__).debug("Falling back to spectral stems", exc_info=True)
    if method == "spectral":
        _spectral(audio, sr, stems)
    _residual(audio, stems)
    return stems, method
