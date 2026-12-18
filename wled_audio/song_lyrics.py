"""Offline vocal transcription, lyric import and evidence-based keyword summaries."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import threading

import numpy as np


_WHISPER = Path(__file__).resolve().parents[1] / "models" / "whisper"
_LOCK = threading.Lock()


def model_path() -> str | None:
    """Resolve to a local directory before loading anything from Transformers."""
    override = os.getenv("RAVE_WHISPER_MODEL")
    directory = Path(override).expanduser() if override else _WHISPER
    if (directory / "model.safetensors").is_file():
        return str(directory)
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    names = [override] if override else ["openai/whisper-" + s for s in ("base", "small", "tiny")]
    for name in names:
        cached = try_to_load_from_cache(name, "model.safetensors")
        if isinstance(cached, str):
            return str(Path(cached).parent)
    return None


@lru_cache(maxsize=1)
def _load(path):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from transformers.utils import logging

    # RAVE runs under pythonw.exe with no stderr for tqdm.
    restore = logging.is_progress_bar_enabled()
    logging.disable_progress_bar()
    try:
        processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(path, local_files_only=True, use_safetensors=True)
    finally:
        if restore:
            logging.enable_progress_bar()
    if os.environ.get("RAVE_ANALYSIS_DEVICE") == "cuda":
        model = model.to("cuda")
    return processor, model.eval()


def _transcribe(path, audio, sr):
    import torch
    from scipy.signal import resample_poly

    if sr != 16000:
        audio = resample_poly(audio, 16000, sr)
    with _LOCK, torch.inference_mode():
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(min(2, threads))
            processor, model = _load(path)
            # Keep Whisper's 30 s minimum padding for language detection. Long recordings
            # use its own timestamp-based seek, so words can cross a window boundary.
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt",
                               truncation=False, return_attention_mask=True)
            if os.environ.get("RAVE_ANALYSIS_DEVICE") == "cuda":
                inputs = inputs.to(model.device)
            result = model.generate(**inputs, return_segments=True, return_timestamps=True,
                                    no_speech_threshold=0.6, logprob_threshold=-1.0, temperature=0.0,
                                    condition_on_prev_tokens=False)
            return [(float(s["start"]), float(s["end"]), processor.decode(s["tokens"], skip_special_tokens=True))
                    for s in result["segments"][0]]
        finally:
            torch.set_num_threads(threads)


def _repetition_loop(text, seconds):
    """Whisper can repeat the same token sequence until a timestamp limit."""
    words = re.findall(r"\w+", text.casefold())
    if len(words) < 16:
        return False
    for period in range(1, min(8, len(words) // 6) + 1):
        matches = sum(a == b for a, b in zip(words, words[period:]))
        if matches >= .85 * (len(words) - period):
            return True
    return len(words) > 8 * seconds and len(set(words)) < len(words) / 4


def analyze(audio, sr, meta, arrays, *, voices=None) -> dict:
    """Run on a worker. Segment times start at the beginning of the captured audio."""
    data = dict(vocals_text=[], lyrics=[], meaning=[], lyrics_status="")
    if sr <= 0 or not len(audio) or np.max(np.abs(audio)) < 1e-5:
        data["lyrics_status"] = "No audible recording. Import LRC or TXT lyrics."
        return data
    try:
        path = model_path()
        if not path:
            data["lyrics_status"] = "Install Whisper in models/whisper or import LRC or TXT lyrics."
            return data
        segments = _transcribe(path, audio, sr)
    except Exception as exc:
        reason = str(exc).splitlines()[0][:150] if str(exc) else type(exc).__name__
        data["lyrics_status"] = f"Local Whisper failed ({reason}). Import LRC or TXT lyrics."
        return data

    duration = len(audio) / float(sr)
    for start, end, text in segments:
        start, end = max(0., start), min(duration, end)
        text = text.strip()
        if start >= end or not any(c.isalnum() for c in text):
            continue
        if re.fullmatch(r"[\[(] *(?:music|applause|silence|instrumental) *[\])]", text, re.I):
            continue
        if _repetition_loop(text, end - start):
            continue
        if voices is not None and not any(v["label"] == "Vocal" and
                                          v["start"] < end and v["end"] > start for v in voices):
            continue
        data["vocals_text"].append(dict(start=start, end=end, label=text, source="Whisper", timing="estimated"))
        line = text.strip(" ♪♫")
        if line:
            data["lyrics"].append(dict(start=start, end=end, label=line, source="Whisper", timing="estimated"))
    data["meaning"] = _meaning(data["lyrics"])
    data["lyrics_status"] = ("Local Whisper estimates may include speech or misheard lyrics."
                             if data["lyrics"] else "Whisper found no words. Import LRC or TXT lyrics.")
    return data


_STAMP = re.compile(r"\[(\d{1,4}):([0-5]?\d)(?:[.:](\d{1,3}))?\]")


def from_text(text: str, duration: float, pos0: float = 0.) -> dict:
    """Import LRC line starts, or distribute untimed lyrics across the recording."""
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        return dict(lyrics=[], meaning=[], lyrics_status="A positive recording length is required.")
    offset = re.search(r"\[offset:\s*([+-]?\d{1,9})\]", text, re.I)
    shift = (int(offset[1]) / 1000 if offset else 0) - float(pos0)
    timed, plain = {}, []
    for raw in text.lstrip("\ufeff").splitlines():
        stamps = _STAMP.findall(raw)
        line = re.sub(r"\[[^]]*\]|<\d+:\d+(?:\.\d+)?>", "", raw).strip()
        if not stamps and line:
            plain.append(line)
        for minutes, seconds, fraction in stamps:
            t = int(minutes) * 60 + int(seconds) + float("0." + fraction) + shift
            # A blank timed line clears the preceding lyric during a break.
            if t < duration:
                timed.setdefault(t, [])
                if line and line not in timed[t]:
                    timed[t].append(line)
    lyrics = []
    if timed or _STAMP.search(text):
        times = sorted(timed)
        for t, end in zip(times, times[1:] + [duration]):
            if timed[t] and end > 0:
                lyrics.append(dict(start=max(0., t), end=end, label=" / ".join(timed[t]), source="LRC",
                                   timing="line timestamps"))
        status = "Imported LRC with line timestamps."
    else:
        for i, line in enumerate(plain):
            lyrics.append(dict(start=i * duration / len(plain), end=(i + 1) * duration / len(plain),
                               label=line, source="TXT", timing="estimated"))
        status = "Imported TXT. Line times are evenly spaced estimates."
    return dict(lyrics=lyrics, meaning=_meaning(lyrics),
                lyrics_status=status if lyrics else "No lyric lines within this recording.")


_THEMES = {
    "love and connection": "love loving loved lover heart kiss kisses embrace together liefde lief hart kus samen",
    "loss and separation": "lost loss gone miss missing goodbye heartbreak alone lonely tears afscheid alleen mis tranen",
    "hope and renewal": "hope dream dreams rise heal healing sunrise tomorrow reborn hoop droom dromen morgen opnieuw",
    "celebration": "dance dancing party celebrate rhythm music disco dans dansen feest muziek",
    "conflict": "war fight fighting anger enemy rage battle oorlog strijd vechten woede",
    "escape and freedom": "free freedom escape flee runaway chains vrij vrijheid vluchten ontsnappen",
    "memory": "remember memories yesterday childhood past nostalgia herinner vroeger gisteren verleden",
    "fear and pain": "afraid fear hurt pain broken cry crying scared anxiety bang angst pijn verdriet huilen",
    "home and belonging": "family home mother father sister brother thuis familie moeder vader zus broer",
}
_POSITIVE = set(("love loved joy happy smile beautiful hope free peace glad sunshine win happiness "
                 "liefde blij gelukkig hoop lach vrij mooi vrede").split())
_NEGATIVE = set(("lost hate pain sad angry hurt fear afraid broken lonely cry tears heartbreak dark grief "
                 "haat pijn angst verdriet boos eenzaam huilen tranen donker").split())
_NEGATE = set("not never no don't can't won't isn't didn't niet nooit geen".split())
_IGNORE = set(("the and you for with was were are from but that this they our your all just she her his when "
               "what how who have had has can will now then out into i'm it's een het van dat dit voor met mijn "
               "jij zij zijn heb als was dan maar ook nog wat hij ons wij die").split()) | _NEGATE


def _meaning(lyrics):
    """Compare successive groups of lines. Unmatched text has no inferred theme or polarity."""
    if not lyrics:
        return []
    stages = ("Opening", "Middle", "Closing")
    if len(lyrics) < 3:
        stages = ("Opening", "Closing") if len(lyrics) == 2 else ("Lyrics",)
    events = []
    for i, stage in enumerate(stages):
        lines = lyrics[i * len(lyrics) // len(stages):(i + 1) * len(lyrics) // len(stages)]
        counts = Counter()
        scores = []
        for line in lines:
            words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", line["label"].casefold().replace("’", "'"))
            counts.update(w for w in words if len(w) > 2 and w not in _IGNORE)
            for j, word in enumerate(words):
                sign = int(word in _POSITIVE) - int(word in _NEGATIVE)
                if sign:
                    scores.append(-sign if j and words[j - 1] in _NEGATE else sign)
        sentiment = "unclear"
        if scores:
            sentiment = "mixed" if min(scores) != max(scores) else "positive" if scores[0] > 0 else "negative"
        hits = {theme: sum(counts[w] for w in terms.split()) for theme, terms in _THEMES.items()}
        themes = [t for t in sorted(hits, key=hits.get, reverse=True) if hits[t]][:2]
        terms = [w for w, _ in counts.most_common(6)]
        matches = {w for theme in themes for w in _THEMES[theme].split()}
        evidence = [w for w, _ in counts.most_common() if w in matches][:6]
        topic = " alongside ".join(themes)
        interpretation = "No clear theme in the English or Dutch keyword list."
        if themes:
            interpretation = f"Words like “{'”, “'.join(evidence[:3])}” suggest {topic}."
            if events and events[-1]["themes"] and events[-1]["themes"][0] != themes[0]:
                interpretation += f" The focus may have shifted from {events[-1]['themes'][0]}."
        events.append(dict(start=lines[0]["start"], end=lines[-1]["end"], stage=stage,
                           label=f"{stage} · {topic or 'unclear theme'} · {sentiment}",
                           interpretation=interpretation, themes=themes, key_terms=terms, sentiment=sentiment,
                           evidence=evidence, method="English and Dutch keyword heuristic"))
    try:
        from .song_meaning import enrich
        enrich(events, lyrics)
    except Exception:
        # A missing optional runtime or incompatible checkpoint leaves the
        # original keyword evidence available in every section.
        pass
    return events
