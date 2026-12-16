"""The director runs the show.

Each song gets a SongTheme (see theme.py): one palette for the whole song and
a cue list mapping song parts to effects. The director follows the song
structure from the analyzer (intro / verse / chorus / breakdown / build-up /
drop) and fires the matching cue, with a crossfade that suits the style,
like a lighting operator who programmed a show for every song.
"""
from __future__ import annotations

import math
import random
import time
import zlib
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from .analysis import Features
from .effects import EFFECTS, RNG, Effect, build_progress, fbm, gauss
from .genre import GenreResult
from .palettes import PALETTES, Palette, is_cover, resolve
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
    soft: float = 1.0             # lamp response: >1 = slower lamps (calm styles), <1 = snappier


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
for _g, _soft in {"edm": 0.75, "metal": 0.7, "rock": 0.9, "jazz": 1.5, "acoustic": 1.6, "chill": 2.0,
                  "classical": 2.2, "none": 2.0}.items():
    PROFILES[_g].soft = _soft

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
# how much energy each part has: up = hard cut on the 1, down = dip through dark, same = wipe
ROLE_ENERGY = {"": 0.2, "idle": 0.0, "intro": 0.2, "breakdown": 0.3, "verse": 0.5, "build": 0.7, "chorus": 0.8,
               "drop": 1.0}
# extra brightness on the kick, per part (verses breathe, choruses and drops punch)
# how much light a part should have at least (2 s average): a sparse look (lasers, strobe bars...)
# gets a stage wash underneath that pumps with the kick, like the wash that's always on at a concert
PRESENCE = {"intro": 0.08, "verse": 0.16, "chorus": 0.27, "build": 0.16, "drop": 0.30, "breakdown": 0.06}
# Dense washes in quiet parts can outshine a sparser chorus. Ease off the dimmer
# above this average, leaving individual kick peaks intact.
WASH_LIMIT = {"intro": 0.20, "breakdown": 0.24, "verse": 0.34}
KICK_ACCENT = {"verse": 0.08, "build": 0.12, "chorus": 0.18, "drop": 0.25}
TOP_LEVEL = {"intro": 0.45, "verse": 0.6, "chorus": 1.0, "breakdown": 0.5, "build": 0.6, "drop": 1.0, "idle": 1.0}
# The song's arc. Every chorus / drop gets a lift: 0 = the first one holds back, 1 = the ones in
# between, 2 = the last one gets everything (a learned song knows which is which; live, the
# third high point counts as the big one).
PEAKS = ("chorus", "drop")
LIFT_LEVEL = (0.88, 0.95, 1.0)            # dimmer
LIFT_TOP = (0.75, 0.9, 1.0)               # truss
LIFT_HIT = {"chorus": (0.45, 0.75, 1.0), "drop": (0.8, 1.0, 1.0)}     # blinder hit on the way in
LIFT_ACCENT = (0.6, 0.85, 1.0)
# Lamp response at Smoothness 50 % in a style with soft = 1, at 120 BPM: how fast light comes up
# and how slowly it falls (time constants, seconds). A LED switches within a frame; a stage lamp
# doesn't, and a hit that is at full power one frame after darkness reads as a twitch.
LAMP_ATTACK, LAMP_RELEASE = 0.018, 0.07
# hi-hat glitter and snare pops laid over washes and beams, per part (0 = none)
ACCENTS = {"verse": 0.35, "build": 0.5, "chorus": 0.8, "drop": 1.0}
# These accents follow the beat grid but leave the subdivisions to the director.
BEAT_CUES = ("Blocks", "Lasers")


def _mix(a: np.ndarray, b: np.ndarray, t) -> np.ndarray:
    """Crossfade in linear light. Frames are in perceptual brightness; mixing those directly
    makes the strip dip darker halfway through a fade."""
    return (np.maximum(a, 0) ** 2.2 * (1 - t) + np.maximum(b, 0) ** 2.2 * t) ** (1 / 2.2)


def _ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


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
        self.store = store if store is not None else ThemeStore()
        self.mode = "auto"           # auto | genre | effect
        self.lock_genre = "edm"
        self.lock_effect = "Spectrum"
        self.lock_palette: str | None = None
        self.hold = False                  # the look that plays stays (a pad on the controller)
        self.picked = False                # a look picked by hand plays until the song's next part
        self.pick: str | None = None       # the look waiting for the next bar line
        self._pick_t = 0.0
        self._held_back = False
        self.use_cover = True              # a song takes the colours of its album cover
        self.cover: str | None = None      # this song's cover palette, once the cover is in
        self.strobe_ok = True
        self.calm = False                  # a calm / sad song (mood models): no strobes in its show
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
        self.trans = "fade"             # current transition: cut | dip | wipe | fade
        self.pending_role: str | None = None
        self.drop_handed = False          # a long drop handed over from its hit cue to the full show
        self.presence, self.wash, self.wash_k = 0.2, 0.0, 0.0
        self.pending_beats = 0
        self.pending_t = 0.0
        self.committed = False          # the song's theme is decided (once, maybe one correction)
        self.commits = 0
        self._last_ai = None
        self.relook = False             # re-cue the current part with the (new) theme on the next 1
        self.bars_in_role = 0
        self.var_target = 0.0           # colour step on long parts (no new effect)
        self.var_cur = 0.0
        self.kenv = 0.0
        self.was_silent = False
        self.song_groups: dict = {}     # learned song: movement colour groups
        self.cur_group = -1
        self.hit = 0.0                  # blinder overlay
        self.layers = True              # looks are layered: wash + cue + accents
        self.peaks = 0                  # choruses / drops so far in this song
        self.verses = 0                 # verses that came back after a chorus
        self.lift = 1                   # 0..2: how big the current chorus / drop is (the song's arc)
        self.bass_env = 0.0
        self._spark = self._pop = None  # accent layer: hi-hat glitter, snare pops
        self.has_back = False           # a strip behind the stage wants the soft backlight
        self.back_frame = None
        self.smooth = 0.5               # Smoothness setting: 0 = raw frames .. 1 = slow lamps
        self._lamp: dict = {}           # lamp response: the light each layer gave last frame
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
        table = TRUSS_CALM if self.calm or not prof.hits else (getattr(prof, "truss", None) or TRUSS)
        opts = [e for e in table.get(role, table["verse"]) if e in EFFECTS and self._permitted(e)]
        opts = [e for e in opts if e != self.cur_name] or opts or ["Haze Beams"]
        seed = (self.theme.seed if self.theme else 0) ^ zlib.crc32(role.encode())
        return random.Random(seed).choice(opts)

    def _truss_sample(self, f: Features) -> Features:
        """A beat reaches the truss an eighth of a beat after the floor. Consume each
        edge once, even if a tempo change makes two frames fall due together."""
        if self._top_sample is None:
            self._top_sample = f
            self._top_bar = self.bars_in_role
        self._top_hist.append((self._clock + min(0.12, f.beat_period / 8), f, self.bars_in_role))
        due = []
        while self._top_hist and self._top_hist[0][0] <= self._clock:
            _, old, self._top_bar = self._top_hist.popleft()
            due.append(old)
        if due:
            self._top_sample = due[-1]
            if len(due) == 1:
                return due[0]
        events = ("beat", "downbeat", "kick", "snare", "hihat", "onset", "drop", "accent")
        flags = {name: any(getattr(x, name) for x in due) for name in events}
        return replace(self._top_sample, **flags,
                       kick_strength=max((x.kick_strength for x in due), default=0.0),
                       onset_strength=max((x.onset_strength for x in due), default=0.0))

    def _render_top(self, f: Features, dt: float, pal, ctx: dict) -> np.ndarray:
        ft = self._truss_sample(f)
        role = self.role or "verse"
        if (role != self.top_role or (self.mode == "effect" and self.top_name != self.cur_name)
                or not self._permitted(self.top_name)):
            new = self._top_cue(role)
            if new != self.top_name:
                self.top_prev, self.top_name = self.top_name, new
                self.top_fade_t = 0.0
                self.top_fade_len = 0.05 if role == "drop" else max(0.3, self.profile().fade)
            self.top_role = role
        tctx = dict(ctx, shift=(ctx["shift"] + 0.33) % 1.0)      # complementary part of the palette
        if "bar" in tctx:
            tctx["bar"] = self._top_bar                       # same delay as the beat within it
        img = self.top_effect(self.top_name).render(ft, dt, pal, tctx)
        if self.top_prev and not self._permitted(self.top_prev):
            self.top_prev = None
        if self.top_prev and self.top_fade_t < 1.0:
            self.top_fade_t = min(1.0, self.top_fade_t + dt / self.top_fade_len)
            old = self.top_effect(self.top_prev).render(ft, dt, pal, tctx)
            a = self.top_fade_t * self.top_fade_t * (3 - 2 * self.top_fade_t)
            img = _mix(old, img, a)
        target = TOP_LEVEL.get(role, 0.7) if self.mode != "effect" else 1.0
        if role in PEAKS and self.mode != "effect":
            target *= LIFT_TOP[self.lift] * (0.78 + 0.22 * max(self._open, self.impact))
        elif role == "verse" and self.mode != "effect":
            target *= 0.7 + 0.3 * self._open
        if role == "build":                            # the truss joins in as the build climbs
            target = 0.25 + 0.75 * self.build
        elif self.build:
            target = min(1.0, target + 0.35 * self.build)
        target *= 1.0 - 0.45 * self._release
        if f.drop:
            self.top_level = 1.0
        if f.silent and role != "idle" and self.mode != "effect":
            target = 0.03
        self.top_level += (target - self.top_level) * min(1.0, dt * (8 if target > self.top_level or f.silent else 2))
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
        if t is None or t.edited or t.stored:
            return
        if self.committed and self.commits >= 2:
            return                                       # the show already had its one correction
        if self.committed:
            self._commit(t.genre, *self.mood, reason=f"scene: {self.scene_title()}")

    # ------------------------------------------------------------- transitions
    def _switch(self, name: str, fade: float, reason: str, kind: str = "fade", manual: bool = False):
        if (self.hold or self.picked) and not manual:
            self._held_back = True          # the show wanted another look: it comes when the hold ends
            return
        self.reason = reason
        if name == self.cur_name:
            return
        self.prev_name = self.cur_name
        self.cur_name = name
        self.fade_t = 0.0
        self.fade_len = max(0.03, fade)
        self.trans = kind

    @staticmethod
    def _beats(n: float, bpm: float) -> float:
        return n * 60.0 / max(60.0, min(200.0, bpm or 120.0))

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
        self.cover = None
        self.calm = False
        self.cur_group = -1
        self.role_idx = {}
        self.peaks, self.verses, self.lift = 0, 0, 1
        self.role = ""
        self.pending_role, self.relook = None, False
        self.committed, self.commits, self._last_ai = False, 0, None
        self.bars_in_role, self.var_target, self.var_cur = 0, 0.0, 0.0
        self.drop_handed = self.was_silent = False
        self.hit = self.kenv = self.wash_k = 0.0
        self.presence, self.wash = 0.2, 0.0
        self._spark = self._pop = None
        self._intro_drums: dict[int, bool] = {}
        self._pickup, self._pickup_age = 0.0, 1.0
        self.top_role = ""
        self._top_hist.clear()
        self._top_sample = None
        self._downbeat = None
        self._meter = 4
        self._open = self._release = 0.0
        self.build = self.breath = self.impact = 0.0
        self._impact_age = 1.0
        self._impact_gain = 0.0
        stored = self.store.get(key) if (key and self.mode != "genre") else None
        self.scene = (stored.scene or None) if stored else None
        if stored and is_cover(stored.palette) and not self.use_cover:
            # cover colours were switched off: back to a palette of the song's style
            stored.palette = pick_palette(random.Random(stored.seed), self.profile(stored.genre), stored.valence)
            stored.group_palettes = {}
        if stored:
            self.theme = stored
            self.genre = stored.genre
            self.calm = stored.energy < -0.35
            self.store.put(stored)             # bump play count
            self.reason = "remembered theme"
            self.committed = True
        else:
            genre = self._theme_genre(self.last_genre)
            self.theme = make_theme(key, genre, self.profile(genre), *self.mood,
                                    avoid_palette=(self.pal_name,), strobe_ok=self._strobe, title=title)
            self.genre = genre
            self.reason = "new song"
        if not self.lock_palette:
            self._set_palette(self.theme.palette, 1.5)

    @property
    def _strobe(self) -> bool:
        return self.strobe_ok and not self.calm

    def _permitted(self, cue: str) -> bool:
        """A calmer profile or a disabled strobe can supersede an old saved cue."""
        if self.mode == "effect":
            return True
        if EFFECTS[cue].strobe:
            return self._strobe and self.profile().hits
        return cue != "Blinders" or (not self.calm and self.profile().hits)

    def _rebuild(self, genre: str, energy: float, valence: float, reason: str, fade: float = 1.2):
        self.calm = energy < -0.35
        t = self.theme
        self.theme = make_theme(self.song_key, genre, self.profile(genre), energy, valence,
                                seed=t.seed if t else None, avoid_palette=(),
                                strobe_ok=self._strobe, title=self.song_title)
        self.theme.scene = self.scene or ""
        if self.cover and self.use_cover:
            self.theme.palette = self.cover
        self.theme.group_palettes = {}
        self._ensure_group_palettes()
        self.genre = genre
        self.reason = reason
        self.relook = self.role not in ("", "idle")   # swap the look on the next downbeat
        if not self.lock_palette and not self.relook:
            self._set_palette(self.theme.palette, fade)

    def _commit(self, genre: str, energy: float, valence: float, reason: str):
        """Decide the song's theme (the first time, or its one correction)."""
        t = self.theme
        if t is None or t.edited or t.stored:
            self.committed = True
            return
        if genre != t.genre or self.scene != (t.scene or None) or not self.committed:
            self._rebuild(genre, energy, valence, reason=reason)
        self.committed = True
        self.commits += 1

    def set_cover(self, spec: str | None):
        """The song's album cover is in: its colours become the song's palette (and stay with
        the song), unless the user picked colours for this song."""
        self.cover = spec or None
        t = self.theme
        if not self.cover or not self.use_cover or t is None or t.recoloured or t.palette == self.cover:
            return
        t.palette = self.cover
        t.group_palettes = {}
        self._ensure_group_palettes()
        if t.key and t.confirmed:
            self.store.put(t)
        if not self.lock_palette and not self.relook:
            self._set_palette(self._wanted_palette(), 1.0)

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
        self.calm = energy < -0.35
        t = self.theme
        if t is None:
            return
        if not t.edited and not t.stored and (t.genre != genre or not self.committed) and self.commits < 2:
            self._commit(genre, energy, valence, reason=f"learned style: {genre}")
        else:
            self.committed = True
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
            self.committed = True
            return
        strong = g.source in ("learned", "online", "preview")
        if g.updated != getattr(self, "_seen_upd", None):
            self._seen_upd = g.updated
            if not self.committed:
                # commit when the evidence is good: preview / online / learned, two AI checks that
                # agree, or after 12 s with whatever we have
                if g.genre and g.genre != "none" and (strong or g.genre == self._last_ai or age > 12):
                    self._commit(g.genre, g.energy, g.valence, reason=f"style: {g.genre}")
                elif g.genre == "none" and age > 12:
                    self._commit("none", g.energy, g.valence, reason="no clear music")
                self._last_ai = g.genre
            elif (strong and self.commits < 2 and age < LOCK_SECONDS and g.genre not in ("none", t.genre)):
                self._commit(g.genre, g.energy, g.valence, reason=f"style corrected: {g.genre}")
            t = self.theme
        if not t.confirmed and self.committed and age > 8:
            t.confirmed = True
            t.energy, t.valence = g.energy, g.valence
            self.store.put(t)

    def _role_for(self, f: Features, silent_look: bool) -> str:
        if silent_look:
            return "idle"
        if f.drop:
            self.drop_handed = False
            return "drop"
        # A preview can end while the live tracker still remembers a drop
        # from several bars ago. Only enter its live cue on the actual hit.
        live_drop = f.section == "drop" and (self.role == "drop" or self.drop_handed)
        r = f.role or ("drop" if live_drop else "")
        if r == "drop":
            # the drop cue is a hit (strobe bars, blinders, lasers...): it owns the first 4 bars,
            # then the full high-energy show takes over on a "1", like a real drop
            bar = self._meter * f.beat_period
            if self.role == "chorus" and self.drop_handed:
                return "chorus"
            if (self.role == "drop" and f.section_age > 4 * bar - 0.15
                    and (f.downbeat or f.section_age > 5 * bar)
                    and (f.part_left < 0 or f.part_left > bar * 0.5)):
                self.drop_handed = True
                return "chorus"
            if self.role != "drop":
                self.drop_handed = False
            return "drop"
        self.drop_handed = False
        if f.role:                       # learned song: the exact cue for this moment
            return f.role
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
        usable = [c for c in cues if self._permitted(c)]
        if not usable:                            # even if a stored theme only has strobe cues
            return "Haze Beams" if self.calm or not self.profile().hits else "Moving Heads"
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
                           strobe_ok=self._strobe)[0]
        cues = self.theme.roles[role]
        cues[self.role_idx.get(role, 0) % len(cues)] = new
        self.theme.edited = True
        self.store.put(self.theme)
        self._switch(new, 0.4, "you changed this part", manual=True)

    def set_hold(self, on: bool):
        """Hold the look that is playing (the song's parts go by without changing it)."""
        self.hold = bool(on)
        if self.hold:
            self.reason = "look held"
        elif self._held_back and not self.picked:
            self._held_back = False
            self.relook = self.role not in ("", "idle")     # back to the part's own look on the next 1
            self.reason = "look released"

    def pick_look(self, name: str):
        """Play this effect from the next bar line until the song's next part."""
        if name in EFFECTS and self.mode != "effect":
            self.pick, self._pick_t = name, self._clock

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
            self.theme.edited = self.theme.recoloured = True
            self.store.put(self.theme)
            self._set_palette(name, 0.6)
            return
        self.theme.palette = name
        self.theme.edited = self.theme.recoloured = True
        self.store.put(self.theme)
        if not self.lock_palette:
            self._set_palette(name, 0.6)

    def new_theme(self):
        if not self.theme:
            return
        genre = self.theme.genre
        self.theme = make_theme(self.song_key, genre, self.profile(genre), *self.mood,
                                seed=random.getrandbits(31), avoid_palette=(self.theme.palette,),
                                strobe_ok=self._strobe, title=self.song_title)
        self.theme.scene = self.scene or ""
        self.theme.confirmed = self.theme.edited = self.theme.recoloured = True
        self.store.put(self.theme)
        self.role = ""
        if not self.lock_palette:
            self._set_palette(self.theme.palette, 0.8)
        self.reason = "new theme"

    # ------------------------------------------------------------- main
    def _active_rig(self, prof) -> bool:
        """Leave slow arrangements and the operator's own choices alone."""
        return (prof.hits and prof.speed >= 1.0 and prof.fade < 1.5 and not self.calm
                and not (self.hold or self.picked or self.pick))

    @staticmethod
    def _clear_attack(f: Features) -> bool:
        # Auto-gain can lift a very quiet passage to full scale. Standalone
        # renderers only supply relative levels and leave level_db unset.
        return f.volume >= 0.3 and f.intensity >= 0.32 and (f.level_db == -100.0 or f.level_db >= -48)

    def _intro_groove(self, f: Features, prof) -> bool:
        """Leave a live intro on a bar line once the drummer is already playing."""
        if f.learned or f.silent or not f.beat_locked:
            self._intro_drums.clear()
            return False
        # A kick can arrive just before or after a predicted beat. Count that
        # beat once even when the snare lands on the same stroke.
        nearest = round(f.beat_phase)
        beat = f.beat_count + nearest
        kick = f.kick and f.kick_strength >= 0.6
        if (kick or f.snare) and self._clear_attack(f) and abs(f.beat_phase - nearest) <= 0.2:
            self._intro_drums[beat] = kick or self._intro_drums.get(beat, False)
        if not (f.downbeat and self._active_rig(prof) and f.intensity >= 0.35
                and f.song_age >= max(2.5, self._meter * f.beat_period - 0.1)):
            return False
        hits = [k for b, k in self._intro_drums.items() if 0 <= beat - b <= self._meter]
        return len(hits) >= 3 and sum(hits) >= 2

    def update(self, f: Features, dt: float, g: GenreResult, silent_look: bool):
        if f.downbeat and f.beat_locked and not f.silent:
            if self._downbeat is not None and 2 <= f.beat_count - self._downbeat <= 8:
                self._meter = f.beat_count - self._downbeat
            self._downbeat = f.beat_count
        if self.lock_palette and self.lock_palette != self.pal_name:
            self._set_palette(self.lock_palette, 0.6)
        elif not self.lock_palette and self.theme:
            # learned songs: each movement has its own colour; sudden changes switch fast
            if f.movement >= 0 and f.movement != self.cur_group and self.mode != "effect":
                prev_g, self.cur_group = self.cur_group, f.movement
                info = self.song_groups.get(f.movement, {})
                # sudden changes snap (0.25 s), journey steps glide (2.5 s)
                fade = 2.5 if (info.get("ramp") and f.movement_sharp <= 0.2) else 0.25 + 0.75 * (1 - f.movement_sharp)
                self._set_palette(self._wanted_palette(), fade)   # a new movement recolours, same look
            elif self._wanted_palette() != self.pal_name and self.pal_mix >= 1.0 and not self.relook:
                self._set_palette(self._wanted_palette(), 0.8)

        if self.mode == "effect":
            if self.cur_name != self.lock_effect:
                self._switch(self.lock_effect, 0.5, "locked")
            self.role = "verse"
            self.hit = 0.0
            return

        if self.pick and (f.downbeat or f.beat_conf < 0.2 or self._clock - self._pick_t > 2.5):
            self.picked, name, self.pick = True, self.pick, None
            self._switch(name, 0.08, "you picked this look", "cut", manual=True)

        self._follow_genre(g)
        prof = self.profile()
        if self.role and not self._permitted(self.cur_name):
            self._switch(self._cue(self.role), 0.05, "softer cue", "cut", manual=True)
            self.prev_name = None
        want = self._role_for(f, silent_look)
        groove = want == "intro" and self._intro_groove(f, prof)
        if groove:
            want = "verse"
        bar = self._beats(self._meter, f.bpm)
        # A bar-line accent often arrives on the very frame that changes cue.
        if f.accent and prof.hits and not self.calm and want in ("verse", "chorus", "drop"):
            self.hit = max(self.hit, 0.6)

        if want != self.role:
            # a learned song changes part exactly on its bar line; drops land now; live changes must
            # hold for a beat and then wait for the next "1" (or ~2 bars without a clear downbeat)
            if want != self.pending_role:
                self.pending_role, self.pending_beats, self.pending_t = want, 0, self._clock
            if f.beat:
                self.pending_beats += 1
            # A live build has already passed the analyzer's sustained-rise test. Waiting
            # two more bars can miss it entirely. Catch the next beat, or ease straight
            # into it when the beat is unclear. Other changes can wait for the phrase.
            phrase_soon = f.beat_conf >= 0.35 and getattr(f, "phrase_bar", 0) >= 6
            now = (self.role == "" or want in ("drop", "idle") or f.learned or groove
                   or (want == "build" and (f.beat or not f.beat_locked or self._clock - self.pending_t > f.beat_period))
                   or (self.role == "build" and not f.silent)
                   or (f.downbeat and self.pending_beats >= 1 and not phrase_soon)
                   or self.pending_beats >= 13 or self._clock - self.pending_t > 3.2 * bar)
            if now:
                self._apply_role(want, prof, f)
                return
        else:
            self.pending_role = None
            if f.drop and want == "drop" and prof.hits and not self.calm:
                # Another bass return inside one long mapped peak.
                self._start_impact(want)

        if self.relook and (f.downbeat or f.beat_conf < 0.2):      # new theme: swap on the 1
            self.relook = False
            self._switch(self._cue(self.role), bar, self.reason, "wipe")
            if not self.lock_palette:
                self._set_palette(self._wanted_palette(), bar)

        # long parts don't change effect: every 16 bars the colours take a step instead
        if f.downbeat and f.beat_locked and not f.silent:
            self.bars_in_role += 1
            if self.role in ("verse", "chorus", "drop") and self.bars_in_role % 16 == 0:
                self.var_target += 0.18

    def _start_impact(self, role: str):
        self._impact_age = 0.0
        self._impact_gain = LIFT_HIT[role][self.lift] * (0.8 if role == "chorus" else 1.0)
        self.hit = max(self.hit, self._impact_gain)

    def _apply_role(self, role: str, prof, f: Features):
        prev, self.role = self.role, role
        self._pickup_age = 1.0
        if role != "intro":
            self._intro_drums.clear()
        self.picked = False                 # a new part of the song: the show takes over again
        self.pending_role = None
        self.bars_in_role = 0
        self.relook = False
        # the song's arc: count the high points, and give the verse after a chorus its second cue
        if role in PEAKS:
            if prev not in PEAKS:
                self.peaks += 1
            if f.part_of > 0 and f.part_n > 0:           # learned song: first / in between / last
                self.lift = 2 if f.part_n >= f.part_of else (0 if f.part_n == 1 else 1)
            else:
                self.lift = min(2, self.peaks - 1)
        elif role == "verse" and prev in PEAKS:
            self.verses += 1
            self.role_idx["verse"] = self.verses
        # A map can lock (or be scrubbed) halfway through a chorus. Only light the
        # entrance when we actually cross it. A drop handing over to its chorus is
        # a single high point, with no second hit.
        if f.learned:
            at_start = f.section_age < min(0.18, f.beat_period / 3)
        else:
            at_start = f.pulse and prev != "build"
        enters = prev not in ("", "idle") and prev not in PEAKS and at_start
        arrives = role in PEAKS and (f.drop or enters)
        if arrives and prof.hits and not self.calm:
            self._start_impact(role)
        de = ROLE_ENERGY.get(role, 0.5) - ROLE_ENERGY.get(prev, 0.5)
        if prev == "" and not f.drop:
            kind, beats = "fade", 6                    # the song starts: fade the look up
        elif role == "idle":
            kind, beats = "fade", 8
        elif prev == "build" and not arrives:
            kind, beats = "fade", 1                    # the rise subsided without a release
        elif prev == "drop" and role == "chorus":
            kind, beats = "cut", 0                     # after the drop hit: the full show, on the 1
        elif arrives or de > 0.15:
            kind, beats = "cut", 0                     # energy up: hard cut on the 1
        elif de < -0.15 and role == "breakdown" and prof.hits and not self.calm:
            kind, beats = "dip", 2                     # save darkness for an actual break
        elif de < -0.15:
            kind, beats = "fade", (2 if prof.hits else 4)
        else:
            kind, beats = "wipe", 2                    # same energy: wipe from centre stage
        fade = max(0.05, self._beats(beats, f.bpm))
        self._switch(self._cue(role), fade, {"": self.reason}.get(prev, role), kind)
        if not self.lock_palette and self._wanted_palette() != self.pal_name:
            self._set_palette(self._wanted_palette(), max(0.3, fade))

    def _dynamics(self, f: Features, dt: float, prof):
        """One musical clock for the floor, truss and GPU visualizer. A build draws the
        lights inward, a known drop gets a short intake of breath, and the arrival
        opens the stage back out. No predicted blackout when listening live."""
        self.build = self.breath = self.impact = 0.0
        self._open = self._release = 0.0
        if self.mode == "effect" or self.role in ("", "idle") or f.silent:
            self._impact_age = 1.0
            self._pickup_age = 1.0
            return
        gentle = self.calm or not prof.hits
        # Stage a second answer across the first phrase. In a short mapped part it
        # arrives earlier. Withdraw it just before a quieter part takes over.
        bar = self._meter * f.beat_period
        if f.learned and f.part_len > 0 and f.part_left >= 0:
            age = f.part_len - f.part_left
            self._open = _ease(age / min(4 * bar, 0.7 * f.part_len))
            if f.next_role in ("verse", "breakdown", "intro") and self.role in PEAKS:
                self._release = _ease(1 - f.part_left / min(bar, 0.3 * f.part_len))
        elif f.beat_locked:
            self._open = _ease((self.bars_in_role + (f.bar_beat + f.beat_phase) / self._meter) / 4)
        else:
            self._open = _ease(f.part_age / 8.0)
        self.build = build_progress(f)
        if f.learned and self.role not in PEAKS:
            if self.role != "build" and f.next_role in PEAKS and f.part_left > 0:
                # Bring in the first glints of the next look over the last four beats.
                # A short interjection doesn't warrant a full wind-up.
                window = min(4 * f.beat_period, f.part_len) if f.part_len > 0 else 4 * f.beat_period
                size = 0.75 if f.next_role == "drop" else 0.4
                if 0 < f.next_len < 4 * f.beat_period:
                    size *= 0.5
                self.build = max(self.build, size * (1.0 - f.part_left / window))
            if f.drop_in > 0 and not f.drop:
                self.breath = _ease(1.0 - f.drop_in / (0.85 * f.beat_period))
        if gentle:
            self.build *= 0.65
            self.breath *= 0.25
        if self.role not in PEAKS or gentle:
            self._impact_age = 1.0
        elif self._impact_age < 1:
            self.impact = self._impact_gain * (1.0 - self._impact_age)
            self._impact_age = min(1.0, self._impact_age + dt / (1.5 * f.beat_period))

    def _layers(self, cur: np.ndarray, f: Features, dt: float, pal: Palette, ctx: dict, prof) -> np.ndarray:
        """A look is more than its cue: beams and hits stand in a wash of the palette's fill
        colour that breathes with the bass, and washes and beams get hi-hat glitter and snare
        pops in the accent colour. Each layer follows its own instrument."""
        n = len(cur)
        rot = ctx.get("rot", 0)
        role = self.role
        kind = EFFECTS[self.cur_name].kind if self.cur_name in EFFECTS else "wash"
        ts = float(np.clip(f.beat_period / 0.5, 0.6, 1.6)) if f.beat_conf >= 0.2 else 1.0
        u = np.linspace(0.0, 1.0, n, dtype=np.float32)
        # --- wash: as much as the look is missing for this part, never quite absent under beams
        lum = float(cur.max(axis=1).mean())
        self.presence += (lum - self.presence) * min(1.0, dt / 1.5)
        floor = PRESENCE.get(role, 0.0) if not f.silent else 0.0
        need = float(np.clip((floor - self.presence) / max(floor, 1e-3), 0.0, 1.0))
        want = min(1.0, 2.0 * need)
        if kind != "wash" and self.layers:
            want = max(want, 0.3)
        self.wash += (want - self.wash) * min(1.0, dt / 0.8)
        self.bass_env += (f.bass - self.bass_env) * min(1.0, dt / 0.1)
        self.wash_k *= math.exp(-dt / (0.18 * ts))
        if f.kick:                                       # a soft (or misheard) kick pumps less
            self.wash_k = max(self.wash_k, self._kick_amp(f))
        if self.wash > 0.02 and floor > 0:
            key, fill = pal.roles[rot % 3], pal.roles[(rot + 1) % 3]
            if fill.max() - fill.min() < 0.25:           # a white fill would grey the stage: use the key
                fill = key
            g = 0.4 * (1.0 - fbm(u * 1.5 + self._clock * 0.05, self._clock * 0.08))[:, None]
            col = fill[None, :] * (1 - g) + key[None, :] * g       # the key drifts through the fill
            lvl = floor * 1.6 * self.wash * (0.3 + 0.25 * self.bass_env + 0.45 * self.wash_k)
            cur = np.maximum(cur, col * lvl)
        # --- accents
        if self._spark is None or len(self._spark) != n:
            self._spark, self._pop = np.zeros(n, np.float32), np.zeros(n, np.float32)
        active = self.layers and self._active_rig(prof) and not f.silent and n >= 12
        support = kind != "accent" or (active and self.cur_name in BEAT_CUES)
        dens = ACCENTS.get(role, 0.0) if (self.layers and prof.hits and not self.calm and support) else 0.0
        if role in PEAKS:
            dens *= LIFT_ACCENT[self.lift] * (0.75 + 0.25 * self._open) * (1 - 0.8 * self._release)
        elif role == "build":
            dens *= 0.4 + self.build
        if dens > 0 and not f.silent and (kind != "accent" or self._clear_attack(f)):
            if f.hihat:                                   # glitter, on the side the sound is on
                k = 1 + int(2 * dens * (0.5 + f.treble))
                pos = RNG.random(k)
                pan = ctx.get("pan", 0.0)
                if abs(pan) > 0.15:
                    lean = RNG.random(k) < 0.8 * abs(pan)
                    pos = np.where(lean, (0.5 if pan > 0 else 0.0) + 0.5 * RNG.random(k), pos)
                i = np.minimum(n - 1, (pos * n).astype(int))
                self._spark[i] = np.maximum(self._spark[i], 0.35 + 0.5 * dens)
            if f.snare:                                  # a mirrored pair of pops, softer in early parts
                seed = (self.theme.seed if self.theme else 0, self.bars_in_role % 4, f.bar_beat)
                r = 0.12 + 0.3 * float(np.random.default_rng(seed).random())
                w = max(1.5 / n, 0.02)
                blob = np.exp(-0.5 * ((u - 0.5 + r) / w) ** 2) + np.exp(-0.5 * ((u - 0.5 - r) / w) ** 2)
                self._pop = np.maximum(self._pop, blob * (0.35 * min(1., 2 * dens) + 0.45 * dens))
        self._spark *= math.exp(-dt / (0.12 * ts))
        self._pop *= math.exp(-dt / (0.16 * ts))
        amp = np.maximum(self._spark, self._pop)
        if amp.max() > 0.01:
            acc = pal.roles[(rot + 2) % 3] * 0.75 + 0.25
            cur = cur + (1.0 - cur) * (acc[None, :] * amp[:, None])     # screen: adds without clipping
        # Keep the main figure on the beat. A syncopated kick sends a pair
        # of coloured tips outwards, a strong melodic attack answers inwards.
        # Leave space for cues that already play their own kick or fill.
        if (active and dens and role in ("verse", "chorus", "drop")
                and not (self.build or self.impact)
                and self.cur_name not in ("Ripples", "Converge", "Bass Bloom", "Bounce", "Mirror Ball")):
            if f.beat_locked and 0.18 < f.beat_phase < 0.82 and self._clear_attack(f):
                if f.kick and f.kick_strength >= 0.65:
                    self._pickup, self._pickup_age = f.kick_strength, 0.0
                elif (f.onset and f.onset_strength >= 0.8 and self._pickup_age > 0.35
                      and not (f.kick or f.snare or f.hihat)):
                    self._pickup, self._pickup_age = -f.onset_strength, 0.0
            if self._pickup_age < 1:
                age = self._pickup_age
                pos = 0.09 + 0.62 * age * (2 - age)
                if self._pickup < 0:
                    pos = 1 - pos
                wave = gauss(self.effect(self.cur_name).d, pos, max(1.7 / n, 0.05))
                gain = (0.25 + 0.46 * dens) * abs(self._pickup) * (1 - age)
                colour = pal.roles[(rot + (1 if self._pickup > 0 else 2)) % 3]
                cur = cur + (1.0 - cur) * colour * (wave * gain)[:, None]
                self._pickup_age += dt / (0.29 * ts)
        else:
            self._pickup_age = 1.0
        # A pair of narrow beams gather from the wings. At the arrival a broader wave
        # in the same colour sweeps all the way back out, leaving the new cue behind.
        if self.layers and (self.build or self.impact):
            d = self.effect(self.cur_name).d
            if self.impact:
                pos = self._impact_age * (1.7 - 0.7 * self._impact_age)
                wave = gauss(d, pos, max(2 / n, 0.085 + 0.11 * pos)) * self.impact
            else:
                pos = 1.0 - self.build
                wave = gauss(d, pos, max(2 / n, 0.07)) * self.build * (0.25 + 0.4 * f.treble)
            acc = pal.roles[(rot + 2) % 3]
            cur = cur + (1.0 - cur) * (acc * wave[:, None])
        return cur

    def render(self, f: Features, dt: float, ctx: dict) -> np.ndarray:
        prof = self.profile()
        self._dynamics(f, dt, prof)
        self.shift = (self.shift + dt * 0.002 * (1 + f.intensity)) % 1.0
        bar = self._beats(self._meter, f.bpm)
        self.var_cur += (self.var_target - self.var_cur) * min(1.0, dt * 3.0 / bar)   # colour step glides over a bar
        # long parts also rotate the colour roles (key -> fill -> accent) with every colour step
        ctx = dict(ctx, shift=(self.shift + self.var_cur) % 1.0, speed=prof.speed * ctx.get("speed", 1.0),
                   fire_native=prof.fire_native, rot=int(round(self.var_target / 0.18)))
        if self.mode != "effect":
            ctx["build"] = self.build
            ctx["seed"] = self.theme.seed if self.theme else 0
            ctx["bar"] = self.bars_in_role
            ctx["meter"] = self._meter
            ctx["open"] = self._open * (1.0 - self._release)
        if self.pal_mix < 1.0:
            self.pal_mix = min(1.0, self.pal_mix + dt / self._pal_fade)
        pal = self._current_palette()
        cur = np.asarray(self.effect(self.cur_name).render(f, dt, pal, ctx), np.float32)
        if self.prev_name and (self.fade_t >= 1 or not self._permitted(self.prev_name)):
            self.prev_name = None
        if self.prev_name and self.fade_t < 1.0:
            self.fade_t = min(1.0, self.fade_t + dt / self.fade_len)
            old = self.effect(self.prev_name).render(f, dt, pal, ctx)
            a = self.fade_t
            sm = lambda x: x * x * (3 - 2 * x)
            if self.trans == "dip":                      # old look down to dark, new look up
                cur = old * (1 - sm(min(1.0, 2 * a))) if a < 0.5 else cur * sm(2 * a - 1)
            elif self.trans == "wipe":                   # new look spreads out from centre stage
                dc = np.abs(np.linspace(-1.0, 1.0, len(cur), dtype=np.float32))
                cur = _mix(old, cur, np.clip((a * 1.25 - dc) / 0.25, 0, 1)[:, None])
            else:
                cur = _mix(old, cur, sm(a))
        show = self.mode != "effect" and self.theme is not None
        # the drop hit: its cue (strobes, blinders, lasers, CO2...) fires on top of the full rig
        # (the chorus look), not instead of it, so the biggest moment is also the brightest
        if self.role == "drop" and show and not (self.hold or self.picked):
            rig = self._cue("chorus")
            if rig != self.cur_name and rig != self.prev_name:
                base = self.effect(rig).render(f, dt, pal, ctx)
                cur = np.maximum(cur, base * 0.8)
        # Answer the returning chorus from the wings. Leave the first chorus clear.
        # The second look spreads across the rig with the phrase, then recedes before
        # the verse. A hard strobe is never a supporting layer.
        if self.role == "chorus" and self.lift > 0 and show and self.layers and not (self.hold or self.picked):
            cues = [c for c in self.theme.roles.get("chorus", []) if self._permitted(c)]
            if len(cues) > 1 and cues[1] not in (self.cur_name, self.prev_name) and not EFFECTS[cues[1]].strobe:
                second = self.effect(cues[1])
                answer = second.render(f, dt, pal, ctx)
                wings = np.clip(2 * second.d + 2.5 * self._open - 1.8, 0, 1)
                gain = (0.32 if self.lift == 1 else 0.56) * ctx["open"]
                if self.calm or not prof.hits:
                    gain *= 0.65
                cur = np.maximum(cur, answer * (gain * wings[:, None]))
        if show and self.role not in ("", "idle"):
            cur = self._layers(cur, f, dt, pal, ctx, prof)
        # verses sit a little lower so choruses and drops hit harder, and the first chorus holds
        # back a little for the last one
        target = ROLE_LEVEL.get(self.role, 0.85) if self.mode != "effect" else 1.0
        if show and self.role in WASH_LIMIT and self.presence > WASH_LIMIT[self.role]:
            target *= max(0.55, (WASH_LIMIT[self.role] / self.presence) ** 0.75)
        if self.role in PEAKS and self.mode != "effect":
            target *= LIFT_LEVEL[self.lift] * (1.0 - 0.18 * self._release)
        if self.role == "verse" and show:
            target *= 0.88 + 0.12 * self._open
        if self.role == "build":
            target *= 0.72 + 0.36 * self.build
        if f.drop:
            self.level = 1.0
        # a stop in the music: blackout; when the band comes back in: hit it
        if f.silent and self.role != "idle" and self.mode != "effect":
            target = 0.03
            self.hit = 0.0
            self.was_silent = True
        elif self.was_silent:
            self.was_silent = False
            self.level = target
            if (show and prof.hits and not self.calm and self.role in ("verse", "chorus", "drop")
                    and (f.kick or f.drop or (f.downbeat and f.onset_strength > 0.6))):
                self.hit = max(self.hit, 0.8)
        self.level += (target - self.level) * min(1.0, dt * (8 if target > self.level or f.silent else 2.5))
        # the kick drives the dimmer a little (more in choruses and drops)
        self.kenv *= float(np.exp(-dt / 0.12))
        if f.kick:
            self.kenv = max(self.kenv, self._kick_amp(f))
        acc = KICK_ACCENT.get(self.role, 0.0) * (1.0 if prof.hits else 0.4) if self.mode != "effect" else 0.0
        # one kick, one pump: where the wash under the look already pumps with the kick, the
        # dimmer leaves it to the wash instead of pumping the same light a second time
        if show and self.role not in ("", "idle"):
            acc *= 1.0 - float(np.clip(self.wash, 0.0, 1.0))
        out = cur * self.level * (1.0 - 0.4 * acc + acc * self.kenv)
        self._clock += dt
        top = self._render_top(f, dt, pal, ctx) if self.has_top else None
        # stereo: the side the sound is on gets a little more light
        pan = float(ctx.get("pan", 0.0))
        if abs(pan) > 0.02 and self.mode != "effect":
            tilt = np.linspace(-1.0, 1.0, len(out), dtype=np.float32)[:, None] * 0.3
            out = out * (1.0 + tilt * pan)
            if top is not None:
                top = top * (1.0 + tilt * float(ctx.get("pan_top", pan)))
        if self.hit > 0.01:                     # warm white blinder hit fading like hot lamps
            warm = np.array([1.0, 0.86, 0.66], np.float32)[None, :] * (0.78 * self.hit ** 1.4)
            if top is not None:                 # blinders hang on the truss; the floor gets the spill
                top = top + warm * (1.0 - top)
                warm *= 0.45
            out = out + warm * (1.0 - out)      # preserve the hue of beams already at full power
            self.hit *= math.exp(-dt / (0.8 * min(0.80, max(0.35, f.beat_period))))
        if self.breath:
            out *= 1.0 - 0.80 * self.breath
            if top is not None:
                top *= 1.0 - 0.90 * self.breath
        self.top_frame = self._lamps("top", np.clip(top, 0, 1), f, dt, prof) if top is not None else None
        out = self._lamps("main", np.clip(out, 0, 1), f, dt, prof)
        self.back_frame = self.backlight(out) if self.has_back else None
        return out

    @staticmethod
    def _kick_amp(f: Features) -> float:
        """How hard a kick pumps the light: its strength (0.5 = just over the detection
        threshold .. 1 = a clear kick) mapped to 0.35 .. 1."""
        return float(np.clip(0.35 + 1.3 * (f.kick_strength - 0.5), 0.35, 1.0))

    def _lamps(self, key: str, x: np.ndarray, f: Features, dt: float, prof) -> np.ndarray:
        """Lamp response, the last step of every frame: each LED comes up over a frame or two
        and falls off with a short afterglow instead of jumping, whatever the effects, layers
        and hits above asked for. How much is the Smoothness setting times the style (calm
        styles get slow lamps, EDM and metal stay tight), and it follows the tempo so a flash
        still fits in its beat. A strobe keeps its hard edge: no attack, hardly any afterglow."""
        prev, last = self._lamp.get(key), self._lamp.get(key + "_in")
        self._lamp[key + "_in"] = x
        if self.smooth <= 0.005 or prev is None or prev.shape != x.shape:
            self._lamp[key] = x
            return x
        ts = float(np.clip(f.beat_period / 0.5, 0.6, 1.6)) if f.beat_conf >= 0.2 else 1.0
        k = 2.0 * self.smooth * prof.soft * (1.4 if self.calm else 1.0) * ts
        strobe = (self.top_name if key == "top" else self.cur_name) == "Strobe"
        up = 0.0 if strobe else LAMP_ATTACK * k * (1 - 0.65 * self.impact)
        down = LAMP_RELEASE * k * (0.3 if strobe else 1.0)
        a_up = 1.0 - math.exp(-dt / up) if up > 1e-4 else 1.0
        a_down = 1.0 - math.exp(-dt / down) if down > 1e-4 else 1.0
        if not strobe and last is not None and last.shape == x.shape:
            x = np.maximum(x, last)       # a one-frame flash is asked for twice: the lamp gets there
        x = (prev + (x - prev) * np.where(x > prev, a_up, a_down)).astype(np.float32)
        self._lamp[key] = x
        return x

    @staticmethod
    def backlight(img: np.ndarray) -> np.ndarray:
        """The show as a soft backlight (for a strip behind the stage or the screen): its
        colours and energy without the detail, about as bright as the show's brightest part."""
        n = len(img)
        k = max(3, n // 3) | 1
        ker = np.hanning(k + 2)[1:-1]
        ker /= ker.sum()
        pad = np.pad(img, ((k // 2, k // 2), (0, 0)), mode="edge")
        soft = np.stack([np.convolve(pad[:, c], ker, mode="valid") for c in range(3)], axis=1)
        gain = min(2.5, max(1.0, 0.75 * float(img.max()) / (float(soft.max()) + 1e-3)))
        return np.clip(soft * gain, 0, 1).astype(np.float32)
