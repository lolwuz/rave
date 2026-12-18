"""Offline AudioSet estimates, in seconds since capture began.

Scores are independent tag strengths. Vocal absence and a prominent moving
melody are indirect evidence, so instrumental and solo confidence is capped.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .analysis import HOP_RATE
from .genre import ASTModel, MODEL_DIR

_RATE = 16000
_YAMNET = Path(MODEL_DIR) / "yamnet"
_HOP = 7680             # YAMNet's 0.96 s patches overlap by half
_BATCH = 32
_WINDOW = 8             # AST fallback runs once per eight seconds
_VOCAL = ("Singing", "Male singing", "Female singing", "Child singing", "Synthetic singing",
          "Choir", "Rapping", "Chant", "Humming", "Yodeling", "A capella", "Speech")
_GUITAR = ("Guitar", "Acoustic guitar", "Electric guitar", "Steel guitar, slide guitar")
_PIANO = ("Piano", "Electric piano")


def _spectral(wave):
    """Broad cues only. Midrange energy alone cannot establish a voice."""
    width = 1024
    frames = np.pad(wave, (0, -len(wave) % width)).reshape(-1, width)
    power = np.abs(np.fft.rfft(frames * np.hanning(width))) ** 2
    energy = power.sum(axis=1)
    active = energy > energy.max() * .01
    if not active.any():
        return {"Bass": 0., "Pitched": 0., "Percussion": 0.}
    share = power[active] / (energy[active, None] + 1e-12)
    bass = share[:, 2:10].sum(axis=1).mean()
    pitched = share[:, 10:100].max(axis=1).mean()
    # Broadband attacks are more suggestive of percussion than steady noise.
    attacks = energy > 4 * np.r_[energy[0], energy[:-1]]
    percussion = min(1., attacks.sum() * 8 / len(frames)) * (1 - share.max(axis=1).mean())
    return {"Bass": float(bass), "Pitched": float(pitched), "Percussion": float(percussion)}


def _melody(arrays, start, end):
    """Fraction of hops with a clear lead and number of sustained pitches."""
    span = slice(round(start * HOP_RATE), round(end * HOP_RATE))
    notes = np.asarray(arrays.get("tone", ())[span])
    clarity = np.asarray(arrays.get("tclr", ())[span])
    if not len(notes) or len(notes) != len(clarity):
        return 0., 0
    clear = np.where((clarity >= 100) & (notes > 0), notes, 0)
    edges = np.flatnonzero(np.diff(clear, prepend=-1, append=-1))
    pitches = clear[edges[:-1]]
    keep = (pitches > 0) & (np.diff(edges) >= .08 * HOP_RATE)
    return float(np.diff(edges)[keep].sum() / len(notes)), len(np.unique(pitches[keep]))


def _section(track, start, end, label, confidence):
    """Join consecutive equal decisions, weighting confidence by duration."""
    if track and track[-1]["label"] == label and track[-1]["end"] == start:
        prev = track[-1]
        weight = (end - start) / (end - prev["start"])
        prev["confidence"] += weight * (confidence - prev["confidence"])
        prev["end"] = end
    else:
        track.append(dict(start=start, end=end, label=label, confidence=confidence))


def _audioset(labels, prediction):
    tags = dict(zip(labels, map(float, prediction), strict=True))
    if not all(0 <= x <= 1 for x in tags.values()):
        raise ValueError("Invalid AudioSet output")
    # YAMNet and AST have different indices but the same instrument subtree.
    names = labels[labels.index("Plucked string instrument"):labels.index("Singing bowl") + 1]
    scores = {key: tags[key] for key in names}
    name = max(scores, key=scores.get)
    if scores[name] < .06:
        name = "Unknown"
    vocal = max(tags.get(key, 0.) for key in _VOCAL)
    music = max(tags.get("Music", 0.), tags.get("Musical instrument", 0.))
    return name, scores.get(name, 0.), scores, vocal, music


def _activity(wave, start, level):
    cues = _spectral(wave)
    return dict(start=start, dbfs=round(20 * math.log10(level), 1),
                **{k: round(v, 3) for k, v in cues.items()})


def _yamnet(audio, sr):
    """Center each model patch on its reported 480 ms interval, across batches."""
    import onnxruntime as ort

    with (_YAMNET / "yamnet_class_map.csv").open(encoding="utf-8", newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["index"]))
        labels = [row["display_name"] for row in rows]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(_YAMNET / "yamnet.onnx"), opts, providers=["CPUExecutionProvider"])
    gcd = math.gcd(sr, _RATE)
    wave = resample_poly(audio, _RATE // gcd, sr // gcd).astype(np.float32, copy=False)
    for offset in range(0, len(wave), _HOP * _BATCH):
        count = min(_BATCH, math.ceil((len(wave) - offset) / _HOP))
        # 96 mel frames at 10 ms stride, with a 25 ms FFT window. Include
        # the extra 15 ms so the last patch never sees an artificial seam.
        left = offset - _HOP // 2
        right = left + (count + 1) * _HOP + 240
        batch = np.pad(wave[max(left, 0):right], (max(-left, 0), max(right - len(wave), 0)))
        scores, = session.run(["output_0"], {"waveform": batch})
        # Some lengths produce an additional zero-padded tail prediction.
        if scores.shape not in ((count, len(labels)), (count + 1, len(labels))):
            raise ValueError("Unexpected YAMNet output shape")
        for j, prediction in enumerate(scores[:count]):
            i = offset + j * _HOP
            start, end = i / _RATE, min(len(audio) / sr, (i + _HOP) / _RATE)
            samples = wave[i:i + _HOP]
            level = float(np.std(samples))
            if level < 1e-4:
                yield start, end, "Silence", None, []
            else:
                tags = _audioset(labels, prediction)
                yield start, end, tags[0], tags, [_activity(samples, start, level)]


def accompaniment(mix, backing, sr):
    """Look for masked instruments on the identical frame grid without the rhythm section or voice."""
    output = []
    for row, (_, _, name, tags, _) in zip(mix, _yamnet(backing, sr), strict=True):
        if row["label"] == "Unknown" and tags and name != "Unknown":
            _, strength, scores, _, _ = tags
            row = dict(row, label=name, confidence=strength, source="HDemucs other",
                       scores={k: round(v, 6) for k, v in scores.items()})
        output.append(row)
    return output


def _windows(audio, sr, model):
    """Keep tag resolution explicit. Split at quiet seconds within a window."""
    gcd = math.gcd(sr, _RATE)
    for i in range(0, len(audio), sr * _WINDOW):
        chunk = audio[i:i + sr * _WINDOW]
        levels = np.array([np.std(chunk[j:j + sr]) for j in range(0, len(chunk), sr)])
        active = levels >= 1e-4
        tags = None
        if active.any():
            samples = resample_poly(chunk, _RATE // gcd, sr // gcd)
        bounds = [0, *(np.flatnonzero(np.diff(active)) + 1).tolist(), len(active)]
        for a, b in zip(bounds, bounds[1:]):
            start, end = (i + a * sr) / sr, (i + min(len(chunk), b * sr)) / sr
            if not active[a]:
                yield start, end, "Silence", None, []
            elif end - start < .25:
                yield start, end, "Unknown", None, []
            else:
                if model is None:
                    scores = _spectral(samples[a * _RATE:b * _RATE])
                    name = max(scores, key=scores.get)
                    if scores[name] < .25:
                        name = "Unknown"
                    tags = name, .5 * scores.get(name, 0.), scores, 0., 0.
                elif tags is None:
                    tags = _audioset(model.labels, model.predict(samples))
                activity = [_activity(samples[j * _RATE:(j + 1) * _RATE], i / sr + j, levels[j])
                            for j in range(a, b)]
                yield start, end, tags[0], tags, activity


def _analyze(windows, arrays, method):
    instruments, voices, candidates = [], [], []
    for start, end, name, tags, activity in windows:
        if tags is None:
            confidence = float(name == "Silence")
            instruments.append(dict(start=start, end=end, label=name, confidence=confidence, scores={}))
            _section(voices, start, end, name, confidence)
            continue
        _, strength, scores, vocal, music = tags
        lead, pitches = _melody(arrays, start, end)
        row = dict(start=start, end=end, label=name, confidence=strength,
                   scores={k: round(v, 6) for k, v in scores.items()},
                   lead_fraction=round(lead, 3), lead_pitches=pitches, activity=activity)
        instruments.append(row)
        if method != "Spectral estimates":
            row.update(vocal_score=vocal, music_score=music)
        if vocal >= .10:
            _section(voices, start, end, "Vocal", vocal)
        elif vocal <= .04 and music >= .4:
            _section(voices, start, end, "Instrumental", .75 * music * (1 - vocal))
            guitar = max(scores.get(k, 0.) for k in _GUITAR)
            piano = max(scores.get(k, 0.) for k in _PIANO)
            best, other = max(guitar, piano), min(guitar, piano)
            if best >= .1 and best >= 2 * other and best >= .7 * strength:
                label = "Guitar solo" if guitar > piano else "Piano solo"
                _section(candidates, start, end, label, best)
        else:
            _section(voices, start, end, "Unknown", 0.)
    # A single YAMNet frame rarely contains a whole phrase. Check the lead
    # across each run of instrument evidence, including across batch edges.
    solos = []
    for row in candidates:
        if row["end"] - row["start"] < 2 or row["confidence"] < .15:
            continue
        lead, pitches = _melody(arrays, row["start"], row["end"])
        if lead >= .25 and pitches >= 3:
            row.update(lead_fraction=round(lead, 3), lead_pitches=pitches,
                       confidence=min(.75, row["confidence"] * (.5 + .5 * lead)))
            solos.append(row)
    return dict(instruments=instruments, voices=voices, solos=solos,
                instrument_method=method)


def analyze(audio, sr, meta, arrays):
    """Use only the local model. Keep scores consistent if inference fails."""
    audio = audio[:int(sr) * 60 * 15]
    if len(audio) and (audio.max() >= 1e-4 or audio.min() <= -1e-4):
        if (_YAMNET / "yamnet.onnx").is_file() and (_YAMNET / "yamnet_class_map.csv").is_file():
            try:
                return _analyze(_yamnet(audio, sr), arrays, "YAMNet")
            except Exception:
                pass
        model = ASTModel()
        if model.load():
            try:
                return _analyze(_windows(audio, sr, model), arrays, "AudioSet AST")
            except Exception:
                pass
    return _analyze(_windows(audio, sr, None), arrays, "Spectral estimates")
