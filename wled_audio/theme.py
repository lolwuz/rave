"""Song themes: every song gets its own 'show'.

A theme fixes, for the whole song:
  * one colour palette, chosen to fit the style and mood
  * a cue list: which effect plays in each part of the song
    (intro, verse, chorus, breakdown, build-up, drop)

So a chorus always looks like that song's chorus, and the colours stay the
same until the song ends, like a lighting designer programming a show per
song. Themes are remembered per song (artist + title), so a song looks the
same every time it plays. Pressing Next look / New colours / New theme edits
the stored theme, so the show learns your taste per song.
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
import time
import zlib
from dataclasses import asdict, dataclass, field

from .effects import EFFECTS
from .palettes import PALETTE_MOOD, PALETTES, brightness, cover_variants, hue_dist, is_cover, valid

STORE_FILE = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "themes.json")

ROLES = ["intro", "verse", "chorus", "breakdown", "build", "drop"]
ROLE_NAMES = {"intro": "Intro", "verse": "Verse", "chorus": "Chorus", "breakdown": "Breakdown",
              "build": "Build-up", "drop": "Drop", "idle": "Silence"}
# overall level per part: verses sit lower so choruses and drops hit harder
ROLE_LEVEL = {"intro": 0.65, "verse": 0.8, "chorus": 1.0, "breakdown": 0.6, "build": 0.9, "drop": 1.0,
              "idle": 1.0}


@dataclass
class SongTheme:
    key: str
    genre: str
    palette: str
    roles: dict
    seed: int
    title: str = ""
    energy: float = 0.0
    valence: float = 0.0
    confirmed: bool = False     # style known (or long enough into the song); now fixed
    stored: bool = False        # came from memory
    edited: bool = False        # user changed something
    plays: int = 1
    scene: str = ""             # concert scene key (scenes.py)
    group_palettes: dict = field(default_factory=dict)   # learned song: colour per movement group
    recoloured: bool = False    # the user picked the colours (New colours / New theme): they stay

    def to_json(self) -> dict:
        d = asdict(self)
        for k in ("key", "confirmed", "stored"):
            d.pop(k)
        d["updated"] = time.time()
        return d


def song_seed(key: str) -> int:
    return zlib.crc32(key.encode("utf-8")) if key else random.getrandbits(31)


def _weighted(rng: random.Random, items: dict):
    tot = sum(items.values())
    if tot <= 0:
        return next(iter(items))
    r = rng.random() * tot
    for k, w in items.items():
        r -= w
        if r <= 0:
            return k
    return k


def pick_effects(rng, pool, target, n, exclude=(), strobe_ok=True):
    if isinstance(pool, (list, tuple)):
        pool = {p: 1.0 for p in pool}
    out = []
    for _ in range(n):
        cand = {}
        for name, w in pool.items():
            if name not in EFFECTS or name in out:
                continue
            if EFFECTS[name].strobe and not strobe_ok:
                continue
            w = w * math.exp(-((EFFECTS[name].energy - target) / 0.3) ** 2)
            if name in exclude:
                w *= 0.03
            cand[name] = w
        if not cand:
            break
        out.append(_weighted(rng, cand))
    return out or [next(iter(pool))]


def pick_palette(rng, prof, valence, avoid=()):
    cand = {}
    for p in prof.palettes:
        w = math.exp(-((PALETTE_MOOD.get(p, 0.0) - valence) / 0.8) ** 2)
        if p in avoid:
            w *= 0.1
        cand[p] = w
    return _weighted(rng, cand)


def make_theme(key, genre, profile, energy=0.0, valence=0.0, seed=None, avoid_palette=(),
               strobe_ok=True, title="") -> SongTheme:
    seed = song_seed(key) if seed is None else seed
    rng = random.Random(seed ^ zlib.crc32(genre.encode()))
    palette = pick_palette(rng, profile, valence, avoid_palette)
    vt = 0.42 + 0.12 * energy
    ct = 0.74 + 0.1 * energy
    verse = pick_effects(rng, profile.effects, vt, 2, strobe_ok=strobe_ok)
    chorus = pick_effects(rng, profile.effects, ct, 2, exclude=verse, strobe_ok=strobe_ok)
    used = verse + chorus
    roles = {
        "intro": pick_effects(rng, profile.intro, 0.2, 1, exclude=used, strobe_ok=strobe_ok),
        "verse": verse,
        "chorus": chorus,
        "breakdown": pick_effects(rng, profile.breakdown, 0.3, 1, exclude=used, strobe_ok=strobe_ok),
        "build": pick_effects(rng, profile.build, 0.7, 1, strobe_ok=strobe_ok),
        # two drop cues: the second is used if strobe gets switched off
        "drop": pick_effects(rng, profile.drop, 0.9, 2, exclude=verse, strobe_ok=True),
    }
    return SongTheme(key=key, genre=genre, palette=palette, roles=roles, seed=seed, title=title,
                     energy=energy, valence=valence)


def group_palettes(groups: dict, primary: str, profile, valence: float, seed: int) -> dict:
    """Colours for a learned song's movement groups, all from the theme's family:
    the most-played part keeps the main palette, quieter parts get darker/cooler
    palettes, louder parts brighter ones, and colour journeys blend step by step
    from where they start towards the loud colour."""
    base = {g: i for g, i in groups.items() if not i.get("ramp")}
    ramps = {g: i for g, i in groups.items() if i.get("ramp")}
    if len(base) + len(ramps) < 2 or not base:
        return {}
    rng = random.Random(seed)
    dom = max(base, key=lambda g: base[g].get("bars", 1))
    near = sorted(PALETTES, key=lambda p: (abs(PALETTE_MOOD.get(p, 0.0) - valence), rng.random()))[:8]
    pool = [p for p in dict.fromkeys(list(profile.palettes) + near) if p != primary and p != "rainbow"]
    pool.sort(key=brightness)
    # a song in its cover's colours keeps to the cover: the other movements each get the
    # family of another cover colour, and stock palettes only when the cover runs out
    own = cover_variants(primary) if is_cover(primary) else []
    out = {dom: primary}
    used = {primary}
    loud_dom = base[dom]["loud"]
    for g in sorted((g for g in base if g != dom), key=lambda g: base[g]["loud"]):
        rel = 0.5 + (base[g]["loud"] - loud_dom)          # quieter than the main part -> darker end
        target = min(1.0, max(0.0, rel)) * (len(pool) - 1)
        mine = [p for p in own if p not in used]
        if mine:
            best = max(mine, key=lambda p: min(hue_dist(p, u) for u in used))
            out[g] = best
            used.add(best)
            continue
        free = [p for p in pool if p not in used] or pool

        def score(p):   # clearly different hue from the colours already used + brightness that fits
            contrast = min(hue_dist(p, u) for u in used)
            fit = 1.0 - abs(pool.index(p) - target) / max(1, len(pool) - 1)
            return 0.6 * contrast + 0.4 * fit
        best = max(free, key=score)
        out[g] = best
        used.add(best)
    loudest = max(base, key=lambda g: base[g]["loud"])
    for g, i in ramps.items():
        a = out.get(i["base"], primary)
        b = out[loudest] if out.get(loudest) != a else (pool[-1] if pool[-1] != a else primary)
        t = min(0.9, (i["stage"] + 1) / (i.get("stages", 3) + 0.5))
        out[g] = f"blend:{a}:{b}:{t:.2f}"
    return {str(k): v for k, v in out.items()}


class ThemeStore:
    MAX = 3000

    def __init__(self, path: str = STORE_FILE):
        self.path = path
        self.data: dict = {}
        self.lock = threading.Lock()
        self.wlock = threading.Lock()
        try:
            with open(path, encoding="utf-8") as fh:
                self.data = json.load(fh)
        except Exception:
            self.data = {}

    def get(self, key: str) -> SongTheme | None:
        d = self.data.get(key) if key else None
        if not d:
            return None
        try:
            roles = {r: [e for e in d["roles"].get(r, []) if e in EFFECTS] for r in ROLES}
            if not all(roles.values()) or not valid(d.get("palette") or ""):
                return None
            return SongTheme(key=key, genre=d["genre"], palette=d["palette"], roles=roles, seed=d["seed"],
                             title=d.get("title", ""), energy=d.get("energy", 0.0), valence=d.get("valence", 0.0),
                             confirmed=True, stored=True, edited=d.get("edited", False),
                             plays=d.get("plays", 1) + 1, scene=d.get("scene", ""),
                             group_palettes={k: v for k, v in d.get("group_palettes", {}).items() if valid(v)},
                             recoloured=d.get("recoloured", d.get("edited", False)))
        except Exception:
            return None

    def put(self, theme: SongTheme):
        if not theme.key:
            return
        with self.lock:
            self.data[theme.key] = theme.to_json()
            if len(self.data) > self.MAX:   # drop the oldest
                old = sorted(self.data, key=lambda k: self.data[k].get("updated", 0))
                for k in old[: len(self.data) - self.MAX]:
                    self.data.pop(k, None)
            snapshot = json.dumps(self.data, indent=1)
        threading.Thread(target=self._write, args=(snapshot,), daemon=True).start()

    def forget(self, key: str):
        with self.lock:
            self.data.pop(key, None)
            snapshot = json.dumps(self.data, indent=1)
        threading.Thread(target=self._write, args=(snapshot,), daemon=True).start()

    def _write(self, text: str):
        with self.wlock:
            self._write_now(text)

    def _write_now(self, text: str):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp, self.path)
        except Exception:
            pass

    def __len__(self):
        return len(self.data)
