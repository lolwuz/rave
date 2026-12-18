"""Optional, local music models for the offline Song data pass.

Model I/O lives here so neither playback nor library browsing loads ONNX.
The spectral and AudioSet observations remain available in the export.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import resample_poly

from .discogs import MODEL_DIR, SPECS, musicnn_mel
from .song_harmony import _CHORDS, _PC, _runs, _stable_path

_ROOT = Path(MODEL_DIR)
_CREMA = _ROOT / "crema" / "crema_chords.onnx"
_EFFNET = _ROOT / SPECS["effnet"]["file"]
_JAMENDO = _ROOT / "heads" / "mtg_jamendo_instrument-discogs-effnet-1.onnx"
_HOP = 4096
_RATE = 44100
_STEP = _HOP / _RATE

# CREMA uses the lexicographically sorted pumpp 3567s vocabulary, including
# sharp accidentals. The final two classes are no chord and unknown.
_QUALITIES = dict(zip(("maj", "min", "dim", "aug", "sus2", "sus4", "7", "maj7",
                       "min7", "hdim7", "dim7"), _CHORDS, strict=True))
_QUALITIES.update(maj6=("6", "major 6", (0, 4, 7, 9)),
                  min6=("m6", "minor 6", (0, 3, 7, 9)),
                  minmaj7=("mMaj7", "minor major 7", (0, 3, 7, 11)))
_TAGS = sorted((root + ":" + quality, i, info)
               for i, root in enumerate(_PC) for quality, info in _QUALITIES.items())


def available():
    return dict(crema=_CREMA.is_file(),
                jamendo=_EFFNET.is_file() and _JAMENDO.is_file() and _JAMENDO.with_suffix(".json").is_file())


def _session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _resample(audio, sr, rate):
    if sr == rate:
        return np.asarray(audio, np.float32)
    gcd = math.gcd(sr, rate)
    return resample_poly(np.asarray(audio, np.float32), rate // gcd, sr // gcd)


def _crema_frames(audio, sr):
    """Use frame-aligned context on both sides of each bounded inference batch."""
    session = _session(_CREMA)
    # Approx. 90 seconds per batch. Crop overlap after inference to avoid
    # restarting the recurrent model on a chord change at a batch edge.
    total = int(len(audio) * _RATE / sr) // _HOP
    probs = np.empty((total, 170), np.float32)
    bass = np.empty((total, 13), np.float32)
    active = np.zeros(total, bool)
    for start in range(0, total, 960):
        end = min(start + 960, total)
        left, right = max(0, start - 48), min(total, end + 48)
        chunk = audio[round(left * _STEP * sr):round(right * _STEP * sr)]
        wave = _resample(chunk, sr, _RATE)
        length = (right - left) * _HOP
        if len(wave) < length:
            wave = np.pad(wave, (0, length - len(wave)))
        wave = wave[:length]
        select = slice(start - left, end - left)
        tags, lows = session.run(["chord_tag", "chord_bass"], {"audio": wave[None]})
        probs[start:end], bass[start:end] = tags[select], lows[select]
        active[start:end] = np.mean(wave.reshape(-1, _HOP) ** 2, axis=1)[select] > 1e-8
    return probs, bass, active


def _inversions(bass, root, intervals):
    """Change bass only with sustained, independent support for another chord tone."""
    low = bass.argmax(axis=1)
    reliable = (bass.max(axis=1) >= .65) & np.isin((low - root) % 12, intervals) & (low < 12)
    path = np.where(reliable, low, root)
    for i, j, note in _runs(path):
        if j - i < 5 and note != root:
            path[i:j] = root
    # Ignore brief losses of tracking inside an inversion.
    for i, j, note in _runs(path):
        if note == root and j - i < 4 and i and j < len(path) and path[i-1] == path[j]:
            path[i:j] = path[j]
    return _runs(path)


def _decode(probs, bass, active, duration):
    if not len(probs):
        return []
    if not np.isfinite(probs).all() or not np.isfinite(bass).all():
        raise ValueError("Non-finite CREMA scores")
    # Smooth likelihoods, then penalize rapid changes of harmony. Silence
    # and the explicit unknown classes must be allowed to break the path.
    scores = uniform_filter1d(probs, 3, axis=0, mode="nearest")
    scores[~active] = 0
    scores[~active, -2] = 1
    path = _stable_path(np.log(np.maximum(scores, 1e-7)), 2.5)
    lows = uniform_filter1d(bass, 5, axis=0, mode="nearest")
    events = []

    def boundary(index):
        if index == len(path):
            return duration
        return round(max(0, index - .5) * _STEP, 4)

    for i, j, idx in _runs(path):
        if idx >= len(_TAGS) or j - i < 3 or scores[i:j, idx].mean() < .30:
            continue
        _, root, (suffix, quality, intervals) = _TAGS[idx]
        tones = [_PC[(root + n) % 12] for n in intervals]
        for a, b, low in _inversions(lows[i:j], root, intervals):
            label = _PC[root] + suffix + ("/" + _PC[low] if low != root else "")
            events.append(dict(start=boundary(i+a), end=boundary(i+b), label=label,
                               root=_PC[root], quality=quality, tones=tones, bass=_PC[low],
                               inversion=tones.index(_PC[low]),
                               confidence=round(float(scores[i+a:i+b, idx].mean()), 3),
                               bass_confidence=round(float(lows[i+a:i+b, low].mean()), 3)))
    return events


def _tonal_frames(notes, length):
    """Reject stretches without at least two distinct sustained pitch classes nearby."""
    heard = np.zeros((length, 12), bool)
    for note in notes:
        i = max(0, math.floor(note["start"] / _STEP) - 5)
        j = math.ceil(note["end"] / _STEP) + 5
        heard[i:j, note["midi"] % 12] = True
    return heard.sum(axis=1) >= 2


def chords(audio, sr, spectral, notes):
    duration = len(audio) / sr
    if duration < 1 or not np.any(audio):
        return []
    # Clean, sustained voicings are resolved better by spectral templates,
    # particularly when the lowest pitch is a third or fifth.
    clear = sum(e["end"] - e["start"] for e in spectral if e["confidence"] >= .95)
    if clear >= .8 * duration:
        return spectral
    probs, bass, active = _crema_frames(audio, sr)
    if notes is not None:
        active &= _tonal_frames(notes, len(active))
    return _decode(probs, bass, active, duration)


def _instrument_frames(audio, sr):
    """Centered 2.048 s EffNet patches, spaced to match the AudioSet timeline."""
    labels = json.loads(_JAMENDO.with_suffix(".json").read_text(encoding="utf-8"))["classes"]
    backbone, head = _session(_EFFNET), _session(_JAMENDO)
    wave = _resample(audio, sr, 16000)
    # Each mel frame is 16 ms. Read just the surrounding waveform for a
    # batch, including half the FFT window, so long songs stay bounded.
    result = []
    step, half = 30, 64
    count = (len(audio) * 100 + 48 * sr - 1) // (48 * sr)
    pad = (half + 1) * 256
    wave = np.pad(wave, pad, mode="reflect")
    for first in range(0, count, 48):
        n = min(count - first, 48)
        start = (first * step + step // 2) * 256
        stop = start + ((n - 1) * step + 2 * half + 2) * 256
        segment = wave[start:stop]
        if len(segment) < stop - start:
            segment = np.pad(segment, (0, stop - start - len(segment)), mode="reflect")
        mel = musicnn_mel(segment)[1:]
        patches = np.stack([mel[i * step:i * step + 2 * half] for i in range(n)])
        emb, = backbone.run(["embeddings"], {"melspectrogram": patches})
        scores, = head.run(["activations"], {"embeddings": emb})
        if scores.shape != (n, len(labels)) or not np.all((0 <= scores) & (scores <= 1)):
            raise ValueError("Invalid MTG-Jamendo scores")
        result.append(scores)
    return labels, np.concatenate(result)


# Positive tag strengths vary considerably by family. These are conservative
# display thresholds, not probabilities. Leave ambiguous subtypes in the raw
# scores instead of guessing individual members of an ensemble.
_FAMILIES = (
    ("Piano", .38, ("piano", "electricpiano", "rhodes")),
    ("Guitar", .34, ("guitar", "acousticguitar", "electricguitar", "classicalguitar")),
    ("Strings", .17, ("strings", "cello", "violin", "viola")),
    ("Synthesizer", .37, ("synthesizer", "pad")),
    ("Organ", .32, ("organ", "pipeorgan")),
    ("Brass", .27, ("brass", "horn", "trumpet", "trombone")),
    ("Saxophone", .28, ("saxophone",)),
    ("Flute", .44, ("flute",)),
    ("Accordion", .35, ("accordion",)),
    ("Drums", .35, ("drums", "drummachine", "percussion")),
    ("Bass", .38, ("bass", "doublebass", "acousticbassguitar")),
)


def _families(scores, levels):
    instruments = {}
    for family, threshold, tags in _FAMILIES:
        score = max(scores.get(name, 0.) for name in tags)
        if family == "Strings":
            # A lone violin tag is common on synth pads. Require another
            # orchestral cue unless the string evidence stands on its own.
            support = sorted([scores.get(k, 0.) for k in (*tags, "orchestra")], reverse=True)
            if support[1] < .09:
                threshold = .38
        if family == "Guitar" and max(scores.get(k, 0.) for k in tags[1:]) < .22:
            threshold = .5
        if family == "Synthesizer" and "Strings" in instruments:
            threshold = .65
        if levels and family in ("Drums", "Bass"):
            # A bass stem can include bowed strings and the left hand of a
            # piano. Require model support too before assigning a bass label.
            level = levels[family.lower()]
            if level < max(-58, max(levels.values()) - 20):
                continue
            threshold = .08 if family == "Drums" else .22
        if score < threshold:
            continue
        if family == "Guitar":
            if scores.get("electricguitar", 0.) >= .45:
                family = "Electric guitar"
            elif scores.get("acousticguitar", 0.) >= .42:
                family = "Acoustic guitar"
        if family == "Piano" and max(scores.get("electricpiano", 0.), scores.get("rhodes", 0.)) >= .4:
            family = "Electric piano"
        instruments[family] = score
    return instruments


def _has_timbre(chunk, sr):
    """Avoid assigning a timbre to broadband noise or a lone sinusoid."""
    # Average short spectra before checking flatness. Restrict the check
    # to the same bandwidth as the classifier, even at high source rates.
    width = max(64, round(sr * .08))
    count = len(chunk) // width
    if not count:
        return False
    x = chunk[:count * width].reshape(count, width)
    power = np.abs(np.fft.rfft(x * np.hanning(width))) ** 2
    energy = power.mean(axis=0)[1:round(width * 7500 / sr)]
    if not len(energy) or energy.mean() <= 1e-12:
        return False
    flat = np.exp(np.mean(np.log(energy + 1e-12))) / energy.mean()
    peak = energy.argmax()
    concentration = energy[max(0, peak-2):peak+3].sum() / energy.sum()
    return flat < .8 and concentration < .999


def _tag_events(audio, sr, labels, frames, levels):
    duration = len(audio) / sr
    # Keep the short-window measurements for export. Require sustained
    # evidence over approximately one patch length for the displayed tags.
    stable = median_filter(frames, size=(3, 1), mode="nearest")
    context = uniform_filter1d(stable, 5, axis=0, mode="nearest")
    events = []
    for i, frame in enumerate(stable):
        start, end = round(.48 * i, 4), min(duration, round(.48 * (i+1), 4))
        chunk = audio[round(start * sr):round(end * sr)]
        quiet = not len(chunk) or np.std(chunk) < 1e-4
        scores = dict(zip(labels, map(float, context[i]), strict=True))
        level = levels[min(int((start + end) / 2), len(levels)-1)]["dbfs"] if levels else None
        found = _families(scores, level) if not quiet and _has_timbre(chunk, sr) else {}
        names = sorted(found, key=found.get, reverse=True)
        label = "Silence" if quiet else " + ".join(names) or "Unknown"
        events.append(dict(start=start, end=end, label=label, instruments=names,
                           confidence=round(max(found.values(), default=float(quiet)), 3),
                           scores={k: round(float(v), 6) for k, v in zip(labels, frame)},
                           evidence={k: round(v, 4) for k, v in found.items()}))
    return events


def instruments(audio, sr, levels):
    if not len(audio):
        return []
    return _tag_events(audio, sr, *_instrument_frames(audio, sr), levels)


def refine(data, audio, sr):
    """Run each installed model independently, preserving the previous estimates."""
    installed = available()
    for model, field in (("crema", "chords"), ("jamendo", "instruments")):
        if not installed[model]:
            continue
        previous = data.get(field, [])
        try:
            if model == "crema":
                result = chords(audio, sr, previous, data.get("notes"))
                if result is previous:
                    continue
                method = "CREMA"
            else:
                levels = data.get("stem_levels") if data.get("stem_method") == "hdemucs_high" else None
                result = instruments(audio, sr, levels)
                method = "MTG-Jamendo + HDemucs" if levels else "MTG-Jamendo"
        except Exception as exc:
            logging.warning("Song data %s unavailable: %s", model, exc)
            data.setdefault("model_warnings", {})[model] = str(exc)[:240]
            continue
        data["previous_" + field] = previous
        if field + "_method" in data:
            data["previous_" + field + "_method"] = data[field + "_method"]
        data[field] = result
        data[field + "_method"] = method
