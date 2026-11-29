"""The director runs the show.

Each song gets a SongTheme (see theme.py): one palette for the whole song and
a cue list mapping song parts to effects. The director follows the song
structure from the analyzer (intro / verse / chorus / breakdown / build-up /
drop) and fires the matching cue, with a crossfade that suits the style,
like a lighting operator who programmed a show for every song.
"""
from __future__ import annotations

import random
import time
import zlib
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .analysis import Features
from .effects import EFFECTS, Effect
from .genre import GenreResult
from .palettes import PALETTES, Palette, resolve
from .theme import ROLE_LEVEL, SongTheme, ThemeStore, group_palettes, make_theme, pick_effects, pick_palette


@dataclass
class Profile:
    effects: dict                 # effect name -> weight (verse and chorus cues come from here)
    palettes: list
    bars: int = 8                 # bars before a long verse/chorus alternates its two cues
    fade: float = 0.6             # crossfade seconds
    drop: list = field(default_factory=list)
    breakdown: list = field(default_factory=list)
    build: list = field(default_factory=lambda: ["Riser"])
    intro: list = field(default_factory=lambda: ["Stage Wash", "Aurora", "Twinkle"])
    speed: float = 1.0
    fire_native: bool = True
    hits: bool = True             # big moments (chorus in, drop) get a warm blinder hit


PROFILES: dict[str, Profile] = {
    "edm": Profile({"Ripples": 3, "Blocks": 3, "Spectrum": 2, "Comets": 2, "Plasma": 1, "Beat Pulse": 2,
                    "Scanner": 1, "Waterfall": 1, "Chase": 1, "Lasers": 3, "Tunnel": 2, "Converge": 2,
                    "Kaleidoscope": 2, "Strobe Bars": 2, "Glitch": 1, "Meteor Shower": 1, "Spotlights": 1,
                    "Duo": 1, "Moving Heads": 2, "Truss Chase": 1, "Beam Fan": 1},
                   ["neon", "cyber", "acid", "laser", "aurora", "uv", "electric_lime", "toxic"], bars=8, fade=0.4,
                   drop=["Strobe", "Pyro", "Lasers", "Strobe Bars", "Beat Pulse", "CO2 Jets"],
                   breakdown=["Plasma", "Aurora", "Waves", "Spotlights", "Twinkle"],
                   build=["Riser", "Converge"], intro=["Stage Wash", "Plasma", "Spotlights"]),
    "hiphop": Profile({"Bass Bloom": 3, "Ripples": 2, "VU Meter": 2, "Scanner": 1, "Waterfall": 2,
                       "Beat Pulse": 1, "Spectrum": 1, "Heartbeat": 3, "Duo": 2, "LED Bars": 2,
                       "Spotlights": 2, "Glitch": 1, "Stage Wash": 1},
                      ["gold_purple", "amber_night", "royal", "sunset", "noir", "magma", "stage_red_blue"],
                      bars=8, fade=0.6, drop=["Pyro", "Beat Pulse", "Bass Bloom", "Ripples"],
                      breakdown=["Waves", "Stage Wash", "Spotlights"], build=["Riser", "Converge"],
                      intro=["Stage Wash", "Spotlights", "Heartbeat"]),
    "pop": Profile({"Spectrum": 2, "Comets": 2, "Blocks": 2, "Sparkle": 2, "Waves": 1, "Chase": 1,
                    "Bounce": 2, "VU Meter": 1, "Spectrum Flow": 1, "Confetti": 3, "Fireworks": 2,
                    "Spotlights": 2, "Duo": 2, "Tunnel": 1, "Kaleidoscope": 1, "Stage Wash": 1},
                   ["candy", "sunset", "rainbow", "carnival", "lavender", "mint_rose", "sakura", "golden_hour"],
                   bars=8, fade=0.6, drop=["Fireworks", "Confetti", "Beat Pulse", "Pyro"],
                   breakdown=["Waves", "Sparkle", "Twinkle", "Stage Wash"],
                   intro=["Stage Wash", "Twinkle", "Spotlights"]),
    "rock": Profile({"Scanner": 2, "VU Meter": 2, "Beat Pulse": 2, "Spectrum": 2, "Fire": 1, "Comets": 1,
                     "Bounce": 1, "Spectrum Flow": 1, "Spotlights": 3, "LED Bars": 2, "Strobe Bars": 1,
                     "Duo": 2, "Stage Wash": 2, "Meteor Shower": 1},
                    ["rockstar", "amber_night", "ice_steel", "fire", "stage_red_blue", "golden_hour", "noir"],
                    bars=8, fade=0.4, drop=["Pyro", "Beat Pulse", "Fire", "Strobe Bars"],
                    breakdown=["Spotlights", "Stage Wash", "Waves"],
                    intro=["Spotlights", "Stage Wash", "Candlelight"]),
    "metal": Profile({"Fire": 3, "Lightning": 3, "Beat Pulse": 2, "VU Meter": 1, "Scanner": 1,
                      "Strobe Bars": 2, "Pyro": 1, "Glitch": 1, "LED Bars": 1, "Spotlights": 1},
                     ["blood", "fire", "ice_steel", "magma", "noir"], bars=8, fade=0.25,
                     drop=["Strobe", "Pyro", "Lightning", "Fire"], breakdown=["Fire", "Spotlights", "Lightning"],
                     intro=["Fire", "Spotlights"]),
    "chill": Profile({"Aurora": 3, "Rain": 2, "Waves": 2, "Harmony": 1, "Plasma": 1, "Twinkle": 2,
                      "Stage Wash": 2, "Code Rain": 1, "Spotlights": 1},
                     ["ocean", "lavender", "aurora", "midnight", "deep_sea", "sakura", "mint_rose"], bars=16,
                     fade=3.0, drop=["Waves", "Plasma", "Spotlights"], breakdown=["Aurora", "Rain", "Twinkle"],
                     build=["Waves"], intro=["Twinkle", "Aurora"], speed=0.7),
    "classical": Profile({"Harmony": 3, "Aurora": 2, "Notes": 3, "Waves": 1, "Twinkle": 2, "Stage Wash": 2,
                          "Candlelight": 1, "Spotlights": 1},
                         ["ivory_gold", "midnight", "candle", "wine", "golden_hour", "deep_sea"], bars=16,
                         fade=3.5, drop=["Notes", "Harmony", "Stage Wash"], breakdown=["Aurora", "Twinkle"],
                         build=["Waves"], intro=["Candlelight", "Twinkle"], speed=0.6),
    "jazz": Profile({"Notes": 3, "Harmony": 2, "Sparkle": 1, "VU Meter": 1, "Waves": 1, "Spotlights": 2,
                     "Candlelight": 2, "Stage Wash": 1, "Heartbeat": 1},
                    ["jazz_club", "smoky_blue", "wine", "candle", "golden_hour"], bars=12, fade=2.0,
                    drop=["Sparkle", "Notes", "Spotlights"], breakdown=["Harmony", "Candlelight"], build=["Waves"],
                    intro=["Candlelight", "Spotlights"], speed=0.8),
    "acoustic": Profile({"Notes": 2, "Waves": 2, "Aurora": 2, "Harmony": 1, "Sparkle": 1, "Lighters": 2,
                         "Candlelight": 2, "Twinkle": 1, "Stage Wash": 1},
                        ["woodland", "candle", "sunset", "forest", "golden_hour"], bars=12, fade=2.0,
                        drop=["Sparkle", "Waves", "Lighters"], breakdown=["Lighters", "Candlelight"],
                        build=["Waves"], intro=["Candlelight", "Lighters"], speed=0.8),
    "latin": Profile({"Blocks": 2, "Comets": 2, "Waves": 2, "Ripples": 2, "Chase": 2, "Bounce": 1,
                      "Confetti": 2, "Duo": 2, "Fireworks": 1, "Spotlights": 1, "Heartbeat": 1},
                     ["tropical", "carnival", "sunset", "candy", "golden_hour", "electric_lime"], bars=8,
                     fade=0.5, drop=["Fireworks", "Confetti", "Beat Pulse", "Blocks"],
                     breakdown=["Waves", "Aurora", "Stage Wash"], intro=["Stage Wash", "Waves"]),
    "none": Profile({"Aurora": 2, "VU Meter": 1, "Harmony": 1, "Stage Wash": 1}, ["aurora", "ocean", "lavender"],
                    bars=32, fade=2.5, drop=["Aurora"], breakdown=["Aurora"], build=["Aurora"],
                    intro=["Aurora", "Stage Wash"], speed=0.6),
}

# the concert rig is available in the broad profiles too (scenes refine this per style)
for _g, _extra in {"rock": {"Moving Heads": 2, "Blinders": 1, "Silhouette": 1},
                   "metal": {"Blinders": 2, "CO2 Jets": 1, "Moving Heads": 1},
                   "pop": {"Moving Heads": 2, "Mirror Ball": 1, "Truss Chase": 1},
                   "hiphop": {"Silhouette": 1, "Moving Heads": 1},
                   "jazz": {"Follow Spot": 2}, "acoustic": {"Follow Spot": 1, "Sunrise": 1},
                   "classical": {"Sunrise": 1, "Haze Beams": 1}, "chill": {"Haze Beams": 2},
                   "latin": {"Mirror Ball": 1, "Moving Heads": 1}}.items():
    PROFILES[_g].effects.update(_extra)
for _g in ("chill", "classical", "none"):
    PROFILES[_g].hits = False

LOCK_SECONDS = 25.0     # after this the song's theme is fixed (unless you press a button)

# The top strip is the "truss" above the stage floor: beams, heads, sparkle, blinders.
TRUSS = {
    "intro": ["Haze Beams", "Twinkle", "Spotlights"],
    "verse": ["Spotlights", "Moving Heads", "Haze Beams", "Mirror Ball"],
    "chorus": ["Moving Heads", "Lasers", "Beam Fan", "Mirror Ball"],
    "breakdown": ["Twinkle", "Haze Beams", "Spotlights"],
    "build": ["Beam Fan", "Riser", "Converge"],
    "drop": ["Blinders", "CO2 Jets", "Strobe Bars", "Lasers"],
}
TRUSS_CALM = {                     # ambient, ballads, jazz, classical: no blinders / lasers
    "intro": ["Haze Beams", "Twinkle"],
    "verse": ["Follow Spot", "Haze Beams", "Twinkle"],
    "chorus": ["Haze Beams", "Spotlights", "Follow Spot"],
    "breakdown": ["Twinkle", "Haze Beams"],
    "build": ["Sunrise", "Haze Beams"],
    "drop": ["Spotlights", "Sunrise"],
}
TOP_LEVEL = {"intro": 0.45, "verse": 0.6, "chorus": 1.0, "breakdown": 0.5, "build": 0.6, "drop": 1.0, "idle": 1.0}


class Director:
    def __init__(self, n: int, store: ThemeStore | None = None):
        self.n = n
        self.instances: dict[str, Effect] = {}
        self.top_instances: dict[str, Effect] = {}
        self.has_top = False            # a strip is mounted above (the truss)
        self.top_name = "Haze Beams"
        self.top_prev: str | None = None
        self.top_fade_t = 1.0
        self.top_fade_len = 1.0
        self.top_role = ""
        self.top_level = 0.5
        self.top_frame = None
        self._top_hist = deque(maxlen=12)
        self._clock = 0.0
        self.store = store or ThemeStore()
        self.mode = "auto"           # auto | genre | effect
        self.lock_genre = "edm"
        self.lock_effect = "Spectrum"
        self.lock_palette: str | None = None
        self.strobe_ok = True
        self.genre = "none"
        self.last_genre = "none"
        self.cur_name = "Aurora"
        self.prev_name: str | None = None
        self.fade_t = 1.0
        self.fade_len = 1.0
        self.pal_name = "aurora"
        self.pal = PALETTES[self.pal_name]
        self.pal_from = self.pal
        self.pal_mix = 1.0
        self._pal_fade = 1.0
        self.shift = 0.0
        self.reason = "start"
        self.theme: SongTheme | None = None
        self.song_key = ""
        self.song_title = ""
        self.song_start = time.time()
        self.role = "idle"
        self.role_idx: dict[str, int] = {}
        self.role_beats = 0
        self.level = 0.8
        self.mood = (0.0, 0.0)
        self.scene: str | None = None   # concert scene (scenes.py) for this song
        self.song_groups: dict = {}     # learned song: movement colour groups
        self.cur_group = -1
        self.hit = 0.0                  # blinder overlay
        self.new_song("", "")

    def set_n(self, n: int):
        if n != self.n:
            self.n = n
            self.instances.clear()
            self.top_instances.clear()

    def top_effect(self, name: str) -> Effect:
        e = self.top_instances.get(name)
        if e is None:
            e = EFFECTS[name](self.n)
            self.top_instances[name] = e
        return e

    def _top_cue(self, role: str) -> str:
        """The truss cue for a song part: chosen per song (same seed = same show every play)."""
        if role in ("idle", ""):
            return "Idle Glow" if role == "idle" else self.top_name
        if self.mode == "effect":
            return self.cur_name
        prof = self.profile()
        table = getattr(prof, "truss", None) or (TRUSS if prof.hits else TRUSS_CALM)
        opts = [e for e in table.get(role, table["verse"]) if e in EFFECTS and (self.strobe_ok or not EFFECTS[e].strobe)]
        opts = [e for e in opts if e != self.cur_name] or opts or ["Haze Beams"]
        seed = (self.theme.seed if self.theme else 0) ^ zlib.crc32(role.encode())
        return random.Random(seed).choice(opts)

    def _render_top(self, f: Features, dt: float, pal, ctx: dict) -> np.ndarray:
        # kicks / beats reach the truss a moment later: the light rises from floor to truss
        self._top_hist.append((self._clock, f))
        delay = min(0.12, 60.0 / max(60.0, f.bpm) / 8)
        ft = f
        for t, old in self._top_hist:
            if self._clock - t <= delay:
                ft = old
                break
        role = self.role or "verse"
        if role != self.top_role:
            new = self._top_cue(role)
            if new != self.top_name:
                self.top_prev, self.top_name = self.top_name, new
                self.top_fade_t = 0.0
                self.top_fade_len = 0.05 if role == "drop" else max(0.3, self.profile().fade)
            self.top_role = role
        tctx = dict(ctx, shift=(ctx["shift"] + 0.33) % 1.0)      # complementary part of the palette
        img = self.top_effect(self.top_name).render(ft, dt, pal, tctx)
        if self.top_prev and self.top_fade_t < 1.0:
            self.top_fade_t = min(1.0, self.top_fade_t + dt / self.top_fade_len)
            old = self.top_effect(self.top_prev).render(ft, dt, pal, tctx)
            a = self.top_fade_t * self.top_fade_t * (3 - 2 * self.top_fade_t)
            img = old * (1 - a) + img * a
        target = TOP_LEVEL.get(role, 0.7) if self.mode != "effect" else 1.0
        if role == "build":                                     # the truss joins in as the build climbs
            target = min(1.0, 0.25 + f.section_age / 8.0)
        if 0.0 < f.drop_in < min(0.6, 60.0 / max(60.0, f.bpm)) and self.mode != "effect":
            target = 0.05
        if f.drop:
            self.top_level = 1.0
        self.top_level += (target - self.top_level) * min(1.0, dt * (8 if target > self.top_level else 1.5))
        return img * self.top_level

    def effect(self, name: str) -> Effect:
        e = self.instances.get(name)
        if e is None:
            e = EFFECTS[name](self.n)
            self.instances[name] = e
        return e

    def profile(self, genre: str | None = None) -> Profile:
        from .scenes import SCENES
        if self.scene in SCENES and (genre is None or SCENES[self.scene].genre == genre or self.mode != "genre"):
            return SCENES[self.scene]
        g = genre or (self.theme.genre if self.theme else self.genre)
        return PROFILES.get(g, PROFILES["none"])

    def scene_title(self) -> str:
        from .scenes import SCENES
        return SCENES[self.scene].title if self.scene in SCENES else ""

    def set_scene(self, key: str):
        """The detailed style picked a concert scene: re-rig the show (early in a song only)."""
        if key == self.scene or self.mode == "effect":
            return
        age = time.time() - self.song_start
        if self.scene is not None and age > LOCK_SECONDS:
            return                                       # keep the show stable once it is running
        self.scene = key
        t = self.theme
        if t is None or t.edited:
            return
        self._rebuild(t.genre, *self.mood, reason=f"scene: {self.scene_title()}", fade=1.0)
        self.theme.scene = key
        if t.confirmed or t.stored:
            self.theme.confirmed = True
            self.store.put(self.theme)

    # ------------------------------------------------------------- transitions
    def _switch(self, name: str, fade: float, reason: str):
        self.reason = reason
        if name == self.cur_name:
            return
        self.prev_name = self.cur_name
        self.cur_name = name
        self.fade_t = 0.0
        self.fade_len = max(0.03, fade)

    def _set_palette(self, name: str, fade: float):
        if name == self.pal_name:
            return
        try:
            pal = resolve(name)
        except KeyError:
            return
        self.pal_from = self._current_palette()
        self.pal_name = name
        self.pal = pal
        self.pal_mix = 0.0 if fade > 0.05 else 1.0
        self._pal_fade = max(0.05, fade)

    def _current_palette(self) -> Palette:
        if self.pal_mix >= 1.0:
            return self.pal
        return self.pal_from.blend(self.pal, self.pal_mix)

    # ------------------------------------------------------------- themes
    def _theme_genre(self, detected: str) -> str:
        return self.lock_genre if self.mode == "genre" else detected

    def new_song(self, key: str, title: str):
        """Called when a new song starts (now-playing change or silence gap)."""
        self.song_key, self.song_title = key, title
        self.song_start = time.time()
        self.song_groups = {}
        self.cur_group = -1
        self.role_idx = {}
        self.role = ""
        stored = self.store.get(key) if (key and self.mode != "genre") else None
        self.scene = (stored.scene or None) if stored else None
        if stored:
            self.theme = stored
            self.genre = stored.genre
            self.store.put(stored)             # bump play count
            self.reason = "remembered theme"
        else:
            genre = self._theme_genre(self.last_genre)
            self.theme = make_theme(key, genre, self.profile(genre), *self.mood,
                                    avoid_palette=(self.pal_name,), strobe_ok=self.strobe_ok, title=title)
            self.genre = genre
            self.reason = "new song"
        if not self.lock_palette:
            self._set_palette(self.theme.palette, 1.5)

    def _rebuild(self, genre: str, energy: float, valence: float, reason: str, fade: float = 1.2):
        t = self.theme
        self.theme = make_theme(self.song_key, genre, self.profile(genre), energy, valence,
                                seed=t.seed if t else None, avoid_palette=(),
                                strobe_ok=self.strobe_ok, title=self.song_title)
        self.theme.scene = self.scene or ""
        self.theme.group_palettes = {}
        self._ensure_group_palettes()
        self.genre = genre
        self.role = ""                     # re-cue the current part
        self.reason = reason
        if not self.lock_palette:
            self._set_palette(self.theme.palette, fade)

    def set_song_groups(self, groups: dict):
        """A learned song's movement groups: give each its colour (kept with the theme)."""
        self.song_groups = dict(groups or {})
        self._ensure_group_palettes()

    def _ensure_group_palettes(self):
        t = self.theme
        if t is None or not self.song_groups:
            return
        want = {str(g) for g in self.song_groups}
        if set(t.group_palettes) != want:
            t.group_palettes = group_palettes(self.song_groups, t.palette, self.profile(), t.valence, t.seed)
            if t.key and t.confirmed:
                self.store.put(t)

    def _wanted_palette(self) -> str:
        t = self.theme
        if t is None:
            return self.pal_name
        if self.cur_group >= 0 and str(self.cur_group) in t.group_palettes:
            return t.group_palettes[str(self.cur_group)]
        return t.palette

    def apply_learned(self, genre: str, energy: float, valence: float):
        """A learned song knows its real style (from the whole song, not the first
        seconds): fix the theme if it was designed for a wrong first guess."""
        if self.mode == "genre":
            return
        self.last_genre = genre
        self.mood = (energy, valence)
        t = self.theme
        if t is None:
            return
        if t.genre != genre and not t.edited:
            self._rebuild(genre, energy, valence, reason=f"learned style: {genre}", fade=0.8)
        self.theme.confirmed = True
        self.store.put(self.theme)

    def _follow_genre(self, g: GenreResult):
        t = self.theme
        if t is None:
            return
        if self.mode == "genre":
            if t.genre != self.lock_genre:
                self._rebuild(self.lock_genre, *self.mood, reason=f"style → {self.lock_genre}")
            return
        fresh = g.updated > self.song_start + 0.5
        if not fresh:
            return
        self.mood = (g.energy, g.valence)
        if g.genre and g.genre != "none":
            self.last_genre = g.genre
        age = time.time() - self.song_start
        if t.stored or t.edited:
            return
        if age < LOCK_SECONDS and g.genre != t.genre:
            self._rebuild(g.genre, g.energy, g.valence, reason=f"style → {g.genre}")
            t = self.theme
        if not t.confirmed and (g.genre != "none" or age > LOCK_SECONDS) and age > 8:
            t.confirmed = True
            t.energy, t.valence = g.energy, g.valence
            self.store.put(t)

    def _role_for(self, f: Features, silent_look: bool) -> str:
        if silent_look:
            return "idle"
        if f.role:                       # learned song: the exact cue for this moment
            return f.role
        if f.section == "drop":
            return "drop"
        if f.section == "breakdown":
            return "breakdown"
        if f.section == "build":
            return "build"
        if f.part == "chorus":
            return "chorus"
        # the opening seconds of a song get the intro cue, until the first real change
        if f.song_age < 12 and self.role in ("", "idle", "intro"):
            return "intro"
        return "verse"

    def _cue(self, role: str) -> str:
        if role == "idle":
            return "Idle Glow"
        cues = self.theme.roles.get(role) or ["Aurora"]
        usable = [c for c in cues if self.strobe_ok or not EFFECTS[c].strobe] or cues
        return usable[self.role_idx.get(role, 0) % len(usable)]

    # ------------------------------------------------------------- manual controls
    def next_look(self):
        """Replace the cue of the current part (remembered for this song)."""
        if self.mode == "effect" or not self.theme:
            return
        role = self.role if self.role in self.theme.roles else "verse"
        prof = self.profile()
        pool = {"drop": prof.drop, "breakdown": prof.breakdown, "build": prof.build,
                "intro": prof.intro}.get(role, prof.effects)
        if len(pool) < 3:
            pool = dict(prof.effects, **{p: 1 for p in pool})
        used = [e for lst in self.theme.roles.values() for e in lst]
        new = pick_effects(random.Random(), pool, EFFECTS[self.cur_name].energy, 1, exclude=used,
                           strobe_ok=self.strobe_ok)[0]
        cues = self.theme.roles[role]
        cues[self.role_idx.get(role, 0) % len(cues)] = new
        self.theme.edited = True
        self.store.put(self.theme)
        self._switch(new, 0.4, "you changed this part")

    def new_colours(self):
        if not self.theme:
            return
        prof = self.profile()
        cur = self._wanted_palette()
        name = pick_palette(random.Random(), prof, self.mood[1], avoid=(cur,))
        if name == cur:
            name = random.choice([p for p in PALETTES if p != name])
        if self.cur_group >= 0 and str(self.cur_group) in self.theme.group_palettes:
            self.theme.group_palettes[str(self.cur_group)] = name      # just this movement's colour
            self.theme.edited = True
            self.store.put(self.theme)
            self._set_palette(name, 0.6)
            return
        self.theme.palette = name
        self.theme.edited = True
        self.store.put(self.theme)
        if not self.lock_palette:
            self._set_palette(name, 0.6)

    def new_theme(self):
        if not self.theme:
            return
        genre = self.theme.genre
        self.theme = make_theme(self.song_key, genre, self.profile(genre), *self.mood,
                                seed=random.getrandbits(31), avoid_palette=(self.theme.palette,),
                                strobe_ok=self.strobe_ok, title=self.song_title)
        self.theme.scene = self.scene or ""
        self.theme.confirmed = self.theme.edited = True
        self.store.put(self.theme)
        self.role = ""
        if not self.lock_palette:
            self._set_palette(self.theme.palette, 0.8)
        self.reason = "new theme"

    # ------------------------------------------------------------- main
    def update(self, f: Features, dt: float, g: GenreResult, silent_look: bool):
        if self.lock_palette and self.lock_palette != self.pal_name:
            self._set_palette(self.lock_palette, 0.6)
        elif not self.lock_palette and self.theme:
            # learned songs: each movement has its own colour; sudden changes switch fast
            if f.movement >= 0 and f.movement != self.cur_group and self.mode != "effect":
                prev_g, self.cur_group = self.cur_group, f.movement
                info = self.song_groups.get(f.movement, {})
                # sudden changes snap (0.25 s), journey steps glide (2.5 s)
                fade = 2.5 if (info.get("ramp") and f.movement_sharp <= 0.2) else 0.25 + 0.75 * (1 - f.movement_sharp)
                self._set_palette(self._wanted_palette(), fade)
                if prev_g >= 0 and f.movement_sharp > 0.4 and self.role in ("verse", "chorus"):
                    self.role_idx[self.role] = self.role_idx.get(self.role, 0) + 1   # re-cue too
                    self._switch(self._cue(self.role), 0.15, "new movement")
            elif self._wanted_palette() != self.pal_name and self.pal_mix >= 1.0:
                self._set_palette(self._wanted_palette(), 0.8)

        if self.mode == "effect":
            if self.cur_name != self.lock_effect:
                self._switch(self.lock_effect, 0.5, "locked")
            self.role = "verse"
            return

        self._follow_genre(g)
        prof = self.profile()
        role = self._role_for(f, silent_look)
        if role != self.role:
            fade = {"drop": 0.04, "build": 0.5, "idle": 2.0}.get(role, prof.fade)
            if self.role == "drop" and role != "drop":
                fade = max(0.6, prof.fade)
            prev, self.role = self.role, role
            self.role_beats = 0
            if prof.hits and prev in ("verse", "intro", "breakdown", "build") and role in ("chorus", "drop"):
                self.hit = 1.0 if role == "drop" else 0.75
            self._switch(self._cue(role), fade, {"": self.reason}.get(prev, f"{role}"))
            return
        if f.accent and prof.hits and self.mode != "effect":
            self.hit = max(self.hit, 0.6)          # learned accent: blinder hit

        # a long verse/chorus alternates between its two cues on a phrase boundary
        if f.beat:
            self.role_beats += 1
        cues = self.theme.roles.get(role, []) if self.theme else []
        if role in ("verse", "chorus") and len(cues) > 1 and self.role_beats >= prof.bars * 4 \
                and f.beat and f.beat_count % 4 == 0:
            self.role_idx[role] = self.role_idx.get(role, 0) + 1
            self.role_beats = 0
            self._switch(self._cue(role), prof.fade, f"{role} · phrase")

    def render(self, f: Features, dt: float, ctx: dict) -> np.ndarray:
        prof = self.profile()
        self.shift = (self.shift + dt * 0.002 * (1 + f.intensity)) % 1.0
        ctx = dict(ctx, shift=self.shift, speed=prof.speed * ctx.get("speed", 1.0),
                   fire_native=prof.fire_native)
        if self.pal_mix < 1.0:
            self.pal_mix = min(1.0, self.pal_mix + dt / self._pal_fade)
        pal = self._current_palette()
        cur = self.effect(self.cur_name).render(f, dt, pal, ctx)
        if self.prev_name and self.fade_t < 1.0:
            self.fade_t = min(1.0, self.fade_t + dt / self.fade_len)
            old = self.effect(self.prev_name).render(f, dt, pal, ctx)
            a = self.fade_t * self.fade_t * (3 - 2 * self.fade_t)
            cur = old * (1 - a) + cur * a
        # verses sit a little lower so choruses and drops hit harder
        target = ROLE_LEVEL.get(self.role, 0.85) if self.mode != "effect" else 1.0
        # learned song: hold your breath for the last beat before a drop, then hit it at full power
        if 0.0 < f.drop_in < min(0.6, 60.0 / max(60.0, f.bpm)) and self.mode != "effect":
            target = 0.1
        if f.drop:
            self.level = 1.0
        self.level += (target - self.level) * min(1.0, dt * (8 if target > self.level else 1.5))
        out = cur * self.level
        self._clock += dt
        top = self._render_top(f, dt, pal, ctx) if self.has_top else None
        if self.hit > 0.01:                     # warm white blinder hit fading like hot lamps
            warm = np.array([1.0, 0.86, 0.66], np.float32)[None, :] * (0.85 * self.hit ** 1.4)
            if top is not None:                 # blinders hang on the truss; the floor gets the spill
                top = top + warm
                out = out + warm * 0.45
            else:
                out = out + warm
            self.hit *= float(np.exp(-dt / 0.45))
        self.top_frame = np.clip(top, 0, 1) if top is not None else None
        return np.clip(out, 0, 1)
