"""Engine: capture -> analysis -> director -> post-processing -> WLED, at 60 fps."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque

import numpy as np

from .analysis import Analyzer, Features
from .audio import AudioCapture, AudioDevice
from .director import Director
from .genre import GenreWorker, GenreResult
from .nowplaying import NowPlaying, song_identity
from .output import WLEDTarget, resample
from .screen import ScreenWorker
from .learn import SongLearner
from .online import GenreLookup
from .scenes import pick_scene

SETTINGS_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio")
SETTINGS_FILE = os.path.join(SETTINGS_DIR, "settings.json")

DEFAULTS = dict(
    device="",                    # audio device name ("" = default speakers loopback)
    hosts="",                     # comma separated WLED hosts ("Find WLEDs" fills this in)
    # host -> "bottom" (stage floor) | "top" (truss above) | "mirror" | "left" / "right" (that
    # half of the floor) | "behind" (soft backlight)
    positions={},
    edges={},                     # host -> edge of the screen the strip sits at (Screen mode):
                                  # "bottom" | "top" | "left" | "right" ("" = from its place in the show)
    mirrors={},                   # host -> True: the strip runs the other way (LED 1 at the far end)
    spans={},                     # host -> [start, end]: the stretch of its screen edge the strip covers (0..1)
    layers=True,                  # layered looks: a wash under beams, hi-hat / snare accents on top
    stereo=True,                  # the side the sound is on gets more light
    rgbw_white=False,             # RGBW strips: drive the white LEDs from RAVE (WLED auto-white: None)
    brightness=0.85,
    pc_lights="follow",          # PC RGB through OpenRGB: follow | off | leave
    pc_lights_autostart=True,     # start OpenRGB (hidden, SDK server) when it isn't running
    pc_lights_brightness=1.0,
    ha_lights="follow",           # Home Assistant lights around the house: follow | off | leave
    ha_url="",                    # Home Assistant address ("" = http://homeassistant.local:8123)
    ha_token="",                  # long-lived access token (Home Assistant profile -> Security)
    ha_entities=None,             # the lights that join, in strip order (None = not chosen yet)
    ha_pace="smooth",             # smooth (Zigbee, Hue: ~10 commands/s) | fast (Wi-Fi bulbs)
    ha_brightness=1.0,
    close_to_tray=True,           # the window's X hides RAVE to the tray; Quit is in the tray menu
    sensitivity=1.0,
    speed=1.0,
    smoothness=0.5,               # lamp response in music mode: 0 = raw, 1 = slow lamps
    saturation=1.0,
    mode="auto",                  # auto | genre | effect
    lock_genre="edm",
    lock_effect="Spectrum",
    lock_palette="",
    strobe=True,
    silence="handback",           # handback | idle | off
    sync_ms=0,                    # light timing offset: + later, - earlier (0 = automatic only)
    learn_songs=True,             # learn each song on first play, predict it on the next
    keep_stems=False,             # opt in to retaining separated live/imported audio
    genre_model="effnet",          # effnet (Discogs, default) | maest (30 s, GPU) | clap (free licence) | ast (legacy)
    online_genres=True,
    midi=True,                    # a MIDI controller (pads, knobs, keys) plays along with the show
    game_diff="normal",           # pad game: easy / normal / hard
    game_mode="pads",             # one of game.MODES
    game_part="auto",             # what is played: auto / tune / drums
    game_click=False,             # (before game_sound: a soft click on every pad hit)
    game_sound="",                # what the pads play: off / auto / keys / pluck / lead / bass / drums / click ("" = not chosen yet)
    game_sound_vol=60,            # how loud (0..100)
    game_autoplay=False,          # RAVE plays the notes itself (a demo of the song, no best score)
    game_teach=True,              # Play Along introduces each returning riff, then hands it to the player
    game_surge=True,              # Surge XT plays the notes when it is installed (and the pedalboard package)
    game_surge_patches={},        # sound (pluck / keys / lead / bass / kick / snare / hat / tom) -> Surge XT patch (.fxp)
    game_duck=True,               # the music player's volume dips when notes are missed
    game_offset_ms=0.0,           # pad game: how much later you hear the song than RAVE's song clock (found while playing)
    game_auto_offset=False,
    midi_map=None,                # which pad / knob does what (None = the MPK mini Plus as it comes)
    cover_colours=True,           # a song's palette comes from its album cover (Windows now-playing art)
    prelisten=True,               # analyse the song's 30 s preview (Deezer) when a new song starts
    prelearn_full=False,          # opt-in: fetch the whole song (YouTube Music, yt-dlp) and learn it right away
    use_ai=True,
    streaming=True,
    # light source: music (audio show) | screen (ambient light) | both (screen colours, music dynamics)
    # | midi (a dark stage that only the MIDI controller lights)
    source="screen",
    screen_monitor="",            # "" = main screen, else e.g. "\\.\DISPLAY2"
    screen_depth=0.12,            # height of the bottom band that is sampled
    screen_hstart=0.0,            # horizontal part of the screen the strip covers
    screen_hend=1.0,
    screen_reverse=False,         # LED 1 on the right instead of the left
    screen_reverse_top=False,     # same for a strip mounted above
    screen_blackbars=True,        # skip letterbox bars in films
    screen_taskbar=True,          # ignore the Windows taskbar while it is visible
    screen_tame_white=True,       # white text / UI barely lights the strip; bright scenes still do
    screen_smooth_ms=150,
    screen_calm=0.8,              # steady light: small changes (grain, noise) glide in slowly; 0 = off
    screen_dark=0.7,              # dim dark scenes: shadows fall away faster than the picture; 0 = off
    screen_sat=1.15,
    screen_gamma=1.5,             # like HyperHDR's gamma (your HyperHDR uses 1.5)
)


def load_settings() -> dict:
    s = dict(DEFAULTS)
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as fh:
            s.update(json.load(fh))
    except Exception:
        pass
    return s


def save_settings(s: dict):
    try:
        os.makedirs(SETTINGS_DIR, exist_ok=True)
        with open(SETTINGS_FILE, "w", encoding="utf-8") as fh:
            json.dump(s, fh, indent=2)
    except Exception:
        pass


class Engine(threading.Thread):
    FPS = 60

    def __init__(self, settings: dict):
        super().__init__(daemon=True)
        self.s = settings
        self.capture: AudioCapture | None = None
        self.analyzer: Analyzer | None = None
        self.targets: list[WLEDTarget] = []
        self.n = 60
        self.director = Director(self.n)
        self.genre = GenreWorker(self, interval=4.5)
        self.genre.use_ai = settings.get("use_ai", True)
        self.nowplaying = NowPlaying(on_change=self._on_song, on_cover=self._on_cover)
        self._cover_event = None
        self._cover_last = ("", None)
        self.screen = ScreenWorker(self)
        from .pcrgb import PCLights
        self.pclights = PCLights(self.s)
        from .homeassistant import HomeLights
        self.homelights = HomeLights(self.s)
        self.learner = SongLearner()
        from .musical_timeline import TimelineLoader
        self.timeline_loader = TimelineLoader()
        from .midi import Controller
        self.midi = Controller(self)
        from .game import Game
        self.game = Game(self)        # the pad game (drawn by the visualizer)
        self.online = GenreLookup()
        self._online_event = None
        self._song_key = ""
        self._scene_upd = 0.0
        self._preview_event = None
        self._full_event = None
        self._lead_events = deque(maxlen=1)
        self._pending_hooks = None
        self.auto_lead = 0.0
        self.lead = 0.0
        self._pulse = self._pulse_to = 0.0
        self._pan = self._pan_slow = 0.0
        self.strip_preview: dict = {}     # host -> the frame it was last sent (for the layout editor)
        self.running = True
        self.lock = threading.Lock()
        self.frame = np.zeros((self.n, 3), np.uint8)
        self.frame_top = None
        # every rendered frame (t, frame, top, features, hit, show) for the visualizer, which takes
        # them in order at the display's refresh instead of sampling the latest one on a UI timer.
        # The frames are the show before the brightness slider; `show` is what the director is
        # doing (song part, lift, colours) plus the newest audio for waveform looks.
        self.vis_frames: deque = deque(maxlen=32)
        self.features = Features()
        self.fps = 0.0
        self.status = "starting"
        self.sending = False
        self._counter = 0
        self._last_data = time.perf_counter()
        self._silent_since: float | None = time.perf_counter()
        self._delay = deque()
        self._commands = deque()
        self.apply_settings()

    # ---------------------------------------------------------------- control
    def apply_settings(self):
        d, s = self.director, self.s
        d.mode = s["mode"]
        d.lock_genre = s["lock_genre"]
        d.lock_effect = s["lock_effect"]
        d.lock_palette = s["lock_palette"] or None
        d.use_cover = bool(s.get("cover_colours", True))
        d.strobe_ok = s["strobe"]
        d.layers = bool(s.get("layers", True))
        d.smooth = float(s.get("smoothness", 0.5))
        for t in self.targets:
            t.use_white = bool(s.get("rgbw_white", False))
        if self.analyzer:
            self.analyzer.sensitivity = s["sensitivity"]
        self.genre.use_ai = s["use_ai"]
        self.learner.keep_stems = bool(s.get("keep_stems", False))

    def start_audio(self, device: AudioDevice):
        if self.capture is None:
            self.capture = AudioCapture()
        self.capture.start(device)
        old = self.analyzer
        current = Analyzer(self.capture.rate)
        current.sensitivity = self.s["sensitivity"]
        self._counter = self.capture.ring.written
        tr = self.genre.tracker
        if old is not None:
            self.learner.finish_song(old, tr.song_results, old.bass_idx, old.treble_idx, tr.online)
            self.learner.rebind(current)
        self.analyzer = current
        tr.song_changed()
        if self.learner.song is not None:
            self._use_learned()
        self.status = f"Listening to {device.name.replace(' [Loopback]', '')}"

    def set_hosts(self, hosts: str, cb=None):
        self.targets = [WLEDTarget(h) for h in hosts.split(",") if h.strip()]
        pos = self.s.get("positions", {})
        for i, t in enumerate(self.targets):
            t.position = pos.get(t.host, "bottom" if i == 0 else "mirror")
            t.edge = self.s.get("edges", {}).get(t.host, "")
            t.mirror = bool(self.s.get("mirrors", {}).get(t.host, False))
            sp = self.s.get("spans", {}).get(t.host)
            t.span = (float(sp[0]), float(sp[1])) if sp and len(sp) == 2 and sp[1] > sp[0] else None
            t.use_white = bool(self.s.get("rgbw_white", False))

        def done(t):
            if self.targets and t is self.targets[0] and t.n:
                self._pending_n = t.n        # applied on the engine thread
            if cb:
                cb(t)
        for t in self.targets:
            t.fetch_async(done)

    @staticmethod
    def edge_of(t) -> str:
        """The screen edge a strip follows in Screen mode: the one picked for it, else the top
        edge for a truss strip and the bottom edge for every other."""
        return t.edge or ("top" if t.position == "top" else "bottom")

    def span_of(self, t) -> tuple:
        """The stretch of its screen edge a strip covers: where it was dragged to, else the
        Screen page's start / end for a strip under or above the screen and all of a side."""
        if t.span:
            return t.span
        if self.edge_of(t) in ("bottom", "top"):
            return (self.s.get("screen_hstart", 0.0), self.s.get("screen_hend", 1.0))
        return (0.0, 1.0)

    @property
    def screen_strips(self) -> list:
        """(host, edge, start, end, LEDs) of every strip, for the screen capture."""
        return [(t.host, self.edge_of(t), *self.span_of(t), t.n) for t in self.targets if t.n]

    def do(self, fn):
        """Run fn on the engine thread (UI buttons), avoiding races with rendering."""
        self._commands.append(fn)

    def _on_song(self, np_: NowPlaying):
        # called from the now-playing thread: hand over to the engine thread.
        # The key and the shown title stay what the player says; the lookups (preview, genres,
        # whole song) get the song's own artist and title (a YouTube page reports its channel
        # and a title like "Artist - Song (Official Video)").
        artist, song, video = song_identity(np_.artist, np_.title, np_.album)
        self._song_event = (np_.text.lower().strip(), np_.text, artist, song,
                            (np_.artist, np_.title) if video else None)

    def _on_cover(self, np_: NowPlaying, data: bytes):
        # now-playing thread: work out the cover's palette here, hand it to the engine thread
        if not self.s.get("cover_colours", True):
            return
        from .palettes import cover_palette
        self._cover_event = (np_.text.lower().strip(), cover_palette(data))

    def _start_song(self, key: str, title: str, artist: str = "", song_title: str = "", video=None):
        a = self.analyzer
        tr = self.genre.tracker
        if a:
            self.learner.finish_song(a, tr.song_results, a.bass_idx, a.treble_idx, tr.online)
            a.new_song()
        self._song_key = key
        self._pending_hooks = None
        self._lead_events.clear()
        self._delay.clear()
        self.genre.tracker.song_changed()
        self.director.new_song(key, title)
        if key and self._cover_last[0] == key:          # the same song again: its cover is known
            self.director.set_cover(self._cover_last[1])
        if a:
            np_ = self.nowplaying
            pos = np_.position()
            if pos is not None and time.time() - np_._pos_wall > 1.5:
                pos = None                      # stale report from the previous track
            self.learner.start_song(key, title, pos, a, self.s.get("learn_songs", True), np_.duration,
                                    play_along=self.game.on and self.game.mode == "along")
            self._use_learned()
        # pre-listen: analyse the official 30 s preview of a song we have not learned yet
        if a and key and artist and self.learner.song is None and self.s.get("prelisten", True):
            from .preview import PreviewWorker
            PreviewWorker(key, artist, song_title or title, self.genre.classifier,
                          lambda k, res: setattr(self, "_preview_event", (k, res))).start()
        # pre-learn: fetch the whole song and learn it now, instead of after the first play.
        # Everything (even the checks: yt-dlp is slow to import) happens off the engine thread.
        if a and key and artist and self.learner.learning and self.s.get("prelearn_full", False):
            from . import fullsong
            tr = self.genre.tracker
            fullsong.FullSongWorker(
                key, artist, song_title or title, title, self.nowplaying.duration, self.genre.classifier,
                lambda: tr.online,
                lambda k, ok, msg: setattr(self, "_full_event", (k, ok, msg)),
                lambda k, s: k == self._song_key and setattr(self.learner, "full_status", s + "…"),
                video=video, leads_cb=self._on_leads).start()
        elif a and key and self.learner.song is not None and not self.learner.learning:
            # Play Along can also be started after the player changes song.
            self._pending_hooks = self.learner.song, artist, song_title or title, video
            self._prepare_hooks()
        # what the music world says this artist is (cached after the first lookup)
        if key and artist and self.s.get("online_genres", True):
            self.online.lookup(artist, song_title or title, lambda info, k=key: self._on_online(k, info))
        if self._online_event:            # cached answers arrive synchronously
            self._apply_online()

    def _prepare_hooks(self):
        """Only request a missing lead once, and only for an opted-in player."""
        if not (self._pending_hooks and self.game.on and self.game.mode == "along"
                and self.s.get("learn_songs", True) and self.s.get("prelearn_full", False)):
            return
        from . import fullsong, song_data
        song, artist, title, video = self._pending_hooks
        self._pending_hooks = None
        meta = song.meta
        if (song is not self.learner.song or meta.get("key") != self._song_key
                or meta.get("source") == "file" or not (artist or meta.get("yt"))
                or not song_data.needs_melody(meta)):
            return
        # Never adopt the song again. Only the remaining Play Along targets
        # change, and the live recording stays available if the lookup fails.
        def finished(key, ok, message):
            if self.learner.song is song:
                self.learner.full_status = "" if ok else message

        fullsong.FullSongWorker(
            self._song_key, artist, title, meta["title"], self.nowplaying.duration or meta.get("duration"),
            None, None, finished, video=video, hooks_at=meta["learned_at"], leads_cb=self._on_leads).start()

    def _on_leads(self, key, learned_at, notes):
        if key == self._song_key:
            self._lead_events.append((key, learned_at, notes))

    def _apply_leads(self):
        from .musical_timeline import Track, _events
        key, learned_at, notes = self._lead_events.popleft()
        song = self.learner.song
        if (song is not None and key == self._song_key == song.meta.get("key")
                and learned_at is not None and learned_at == song.meta.get("learned_at")):
            song.hook_track = Track(_events(notes, song.pos0, song.end))

    def _use_learned(self):
        """The current song is learned: its colour groups and genre from second 0."""
        sg = self.learner.song
        if sg is not None and sg.groups:
            self.director.set_song_groups(sg.groups)
        if sg is not None and sg.genre and self.director.mode != "genre":
            m = sg.meta
            self.genre.tracker.preset(sg.genre, m.get("genre_scores", {}), m.get("energy", 0.0),
                                      m.get("valence", 0.0))
            self.director.apply_learned(sg.genre, m.get("energy", 0.0), m.get("valence", 0.0))

    def _apply_full(self):
        """The whole song was pre-learned in the background: switch to the learned show."""
        key, ok, msg = self._full_event
        self._full_event = None
        if key != self._song_key:
            return
        self.learner.full_status = "" if ok else msg
        if ok and self.learner.adopt(key, self.analyzer):
            self._use_learned()

    def _apply_preview(self):
        key, res = self._preview_event
        self._preview_event = None
        if not res or key != self._song_key or self.learner.song is not None:
            return
        tr = self.genre.tracker
        if res.get("genre") is not None and self.director.mode != "genre":
            res["genre"].source = "preview"          # clean full-quality audio: strong early evidence
            tr.update(res["genre"])
        if self.analyzer is not None:
            self.analyzer.seed_tempo(res.get("bpm", 0))
        self.learner.set_preview(res["song"])

    def _on_online(self, key, info):
        if info:
            self._online_event = (key, info)

    def _apply_online(self):
        key, info = self._online_event
        self._online_event = None
        if key != self._song_key or self.director.mode == "genre":
            return
        tr = self.genre.tracker
        tr.set_online(info)
        r = tr.result
        self.director.apply_learned(r.genre, r.energy, r.valence)

    def compute_lead(self) -> float:
        """How far ahead the learned show (and predicted beats) should run.
        analysis lag + light path (engine tick, network, WLED frame) - audio output lag,
        minus the user's timing offset."""
        t = self.targets[0] if self.targets and self.targets[0].online else None
        wled_fps = t.fps if t else 40.0
        analysis = 0.030                         # FFT window centre + onset detection
        light = 0.5 / self.FPS + 0.004 + 0.5 / max(10.0, wled_fps)
        audio = 0.030                            # Windows audio buffer + speaker/headset
        self.auto_lead = analysis + light - audio
        self.lead = self.auto_lead - self.s.get("sync_ms", 0) / 1000.0
        return self.lead

    # ---------------------------------------------------------------- loop
    def run(self):
        self.genre.start()
        self.nowplaying.start()
        self.screen.start()
        self.pclights.start()
        self.homelights.start()
        self.midi.start()
        period = 1.0 / self.FPS
        last = time.perf_counter()
        next_t = last
        frames, fps_t = 0, last
        while self.running:
            now = time.perf_counter()
            dt = min(0.1, now - last)
            last = now
            try:
                self._tick(now, dt)
            except Exception as e:
                self.status = f"Error: {e}"
            frames += 1
            if now - fps_t >= 1.0:
                self.fps = frames / (now - fps_t)
                frames, fps_t = 0, now
            next_t += period
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()

    def _tick(self, now: float, dt: float):
        pn = getattr(self, "_pending_n", None)
        if pn:
            self._pending_n = None
            self.n = pn
            self.director.set_n(pn)
        a = self.analyzer
        if a is None or self.capture is None:
            return
        x, self._counter = self.capture.ring.read_since(self._counter)
        if len(x):
            self._last_data = now
        elif now - self._last_data > 0.15:
            # loopback delivers nothing while Windows plays nothing: feed silence
            x = np.zeros(int(self.capture.rate * dt), np.float32)
        while self._commands:
            self._commands.popleft()()
        ev = getattr(self, "_song_event", None)
        if ev:
            self._song_event = None
            self._start_song(*ev)
        if self._cover_event and self._cover_event[0] == self._song_key:
            self._cover_last = self._cover_event
            self._cover_event = None
            self.director.set_cover(self._cover_last[1])      # None: a cover without colour
        if self._online_event:
            self._apply_online()
        if self._preview_event:
            self._apply_preview()
        if self._full_event:
            self._apply_full()
        if self._lead_events:
            self._apply_leads()
        if self._pending_hooks:
            self._prepare_hooks()
        # concert scene from the detailed style (Discogs styles + online tags)
        tr = self.genre.tracker
        if tr.result.updated != self._scene_upd:
            self._scene_upd = tr.result.updated
            tags = (tr.online_info or {}).get("tags", [])
            sc = pick_scene(tr.last_styles, tags, tr.result.genre)
            if sc:
                self.director.set_scene(sc)
        a.feed(x)
        f = a.snapshot()
        # stereo: where the sound is right now, against the mix's own average balance (a mix
        # that leans left all song doesn't keep one side dim)
        raw = self.capture.pan if self.s.get("stereo", True) and not f.silent else 0.0
        self._pan_slow += (raw - self._pan_slow) * min(1.0, dt / 6.0)
        self._pan += (float(np.clip((raw - self._pan_slow) * 2.5, -1.0, 1.0)) - self._pan) * min(1.0, dt / 0.08)
        f.pan = self._pan

        # Song learning supplies timing and structure alongside the live audio.
        np_ = self.nowplaying
        same = bool(np_.text) and not self.learner.recognized_title and np_.text.lower().strip() == self.learner.key
        media_pos = np_.position() if same else None
        playing = np_.playing if same else not f.silent
        self.learner.check_recording(media_pos, playing)
        # A player can stop at the end of its queue without changing the title.
        rec = self.learner.rec
        if (rec is not None and rec.duration >= 40 and rec.song_time() >= rec.duration
                and media_pos is not None and media_pos >= rec.duration - .25):
            self.learner.finish_song(a, tr.song_results, a.bass_idx, a.treble_idx, tr.online)
        self.learner.tick(now, a.oenv, media_pos, playing, a.raw_ring, a.silent_count)
        if self.s.get("learn_songs", True) and self.s.get("source", "music") in ("music", "both"):
            matched = self.learner.recognize(now, a.oenv, a.raw_ring, np_.text, not f.silent, a)
            if matched is not None:
                # The learner has already anchored its clock to the audio. Starting the
                # song again here would discard that lock and the live rhythm estimate.
                self._song_key, title = matched
                self.genre.tracker.song_changed()
                self.director.new_song(self._song_key, title)
                self._use_learned()
                media_pos = None
        lead = self.compute_lead()
        a.lead_s = max(0.0, lead)
        if self.s.get("source", "music") != "screen":
            f = self.learner.features(f, now, dt, a.lead_s)
            if f.mapped_grid and f.downbeat:
                a.align_downbeat()          # the live tracker keeps the map's "1" after it ends

        # silence bookkeeping and song-change detection by gaps
        if f.silent:
            if self._silent_since is None:
                self._silent_since = now
        else:
            # without now-playing info, a gap of silence is the best song boundary we have
            if self._silent_since is not None and now - self._silent_since > 2.0 and not self.nowplaying.text:
                self._start_song("", "")
            self._silent_since = None
        silent_for = (now - self._silent_since) if self._silent_since else 0.0
        mode = self.s["silence"]
        idle_look = silent_for > 3.0               # shorter stops: blackout + hit (director)

        # the MIDI controller: what was played since the last frame, and recorded hits at their
        # place in the song (a learned song's own clock, else the position the player reports)
        sy = self.learner.sync
        song_t = sy.time(now) if (sy is not None and sy.locked and sy.playing) else (media_pos if playing else None)
        self.midi.tick(now, dt, self._song_key, song_t)
        locked = sy is not None and sy.locked and sy.playing
        current = sy.song if sy is not None else None
        self.timeline_loader.update(current, now)
        self.game.tick(now, dt, self._song_key, current, song_t if locked else None)
        if self.game.seek_to is not None:     # practice: back to the start of the part
            self.nowplaying.seek(self.game.seek_to)
            self.game.seek_to = None

        g: GenreResult = self.genre.tracker.result
        self.director.update(f, dt, g, silent_look=idle_look)
        # LED 1 on the right: left and right swap on that strip
        ctx = dict(speed=self.s["speed"], pan=-f.pan if self.s.get("screen_reverse") else f.pan,
                   pan_top=-f.pan if self.s.get("screen_reverse_top") else f.pan)
        self.director.has_top = any(t.position == "top" for t in self.targets)
        self.director.has_back = any(t.position == "behind" for t in self.targets)
        img = self.director.render(f, dt, ctx)
        top = self.director.top_frame                 # truss layer (None without a top strip)
        back = self.director.back_frame               # soft backlight (None without a strip behind)

        # screen capture as the light source (ambient light), optionally driven by the music
        source = self.s.get("source", "music")
        scr = scr_top = None
        sides = {}                            # Screen mode: every strip's own frame, read where it hangs
        if source in ("screen", "both"):
            with self.screen.lock:
                scr, scr_top, sides = self.screen.frame, self.screen.frame_top, dict(self.screen.strip_frames)
            if scr is not None and len(scr) != len(img):
                scr = resample(scr, len(img))
            if scr_top is not None and len(scr_top) != len(img):
                scr_top = resample(scr_top, len(img))
        if scr is not None:
            if scr_top is None:
                scr_top = scr
            if source == "both":
                self._pulse_to *= float(np.exp(-dt / 0.18))
                if f.kick:                    # a soft kick pumps less
                    self._pulse_to = max(self._pulse_to, self.director._kick_amp(f))
                # the light comes up over two or three frames and falls with the pulse
                self._pulse += (self._pulse_to - self._pulse) * (0.6 if self._pulse_to > self._pulse else 1.0)
                dyn = 0.4 + 0.6 * min(1.0, f.volume * 1.2) if not f.silent else 0.55
                sides = {h: np.clip(x * dyn * (1.0 + 0.4 * self._pulse), 0, 1) for h, x in sides.items()}
                img = np.clip(scr * dyn * (1.0 + 0.4 * self._pulse), 0, 1)
                top = np.clip(scr_top * dyn * (1.0 + 0.25 * self._pulse), 0, 1)
            else:
                img, top = scr, scr_top
            idle_look = False                 # the screen decides; no silence handling
            back = None
        else:
            sides = {}
        if source == "midi":                  # MIDI mode: a dark stage; the controller is the only light
            img, back, idle_look = np.zeros_like(img), None, False
            top = np.zeros_like(img) if self.director.has_top else None
        # pads, keys, wheels and knobs of the controller, on top of whatever is showing
        has_top = top is not None and self.director.has_top
        # Freeze the gradient mid-fade for MIDI, the game and the frame
        # queue. The desktop preview may be several frames ahead.
        palette = self.director._current_palette()
        img, live_top = self.midi.render(img, top if has_top else None, f, dt, palette,
                                         strobe_ok=bool(self.s["strobe"]), solo=source == "midi")
        if self.game.on:                      # the pad game: every hit flashes its lane's quarter of the strip
            img = self.game.render(img, palette.lut)
        top = live_top if has_top else img
        if self.midi.active or source == "midi":
            idle_look = False                 # someone is playing the lights: don't hand back or fade

        vis = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        vis_top = (np.clip(top, 0, 1) * 255).astype(np.uint8) if self.director.has_top else None

        def post(x):
            sat = self.s["saturation"] if scr is None else 1.0
            if abs(sat - 1.0) > 0.01:
                grey = x.mean(axis=1, keepdims=True)
                x = np.clip(grey + (x - grey) * sat, 0, 1)
            x = x * self.s["brightness"]
            if idle_look and mode == "off":
                x = x * max(0.0, 1.0 - (silent_for - 3.0))
            return x

        img, top = post(img), post(top)
        out = {"rgb": img, "rgb_top": top,
               "main": self._quantize(img, 0), "top": self._quantize(top, 1),
               "back": self._quantize(post(back), 2) if back is not None else None}
        for h, x in sides.items():
            out["s:" + h] = self._quantize(post(x), "s:" + h)
        if scr is not None:
            out["screen"] = True

        d = self.director
        music = (scr is None or source == "both") and source != "midi"
        # A soft lighting scene can accompany a rhythmically busy track.
        # Keep its no-flash policy separate from the speed of the picture.
        show = dict(role=d.role if music else "", lift=d.lift, calm=d.calm or not d.profile().hits,
                    song_calm=d.calm, speed=self.s["speed"],
                    # In Screen + Music the screen owns brightness, but the
                    # sound still sets the pace of the visualizer.
                    music_motion=source in ("music", "both") and not self.midi.active and not self.game.on,
                    timeline=getattr(current, "timeline", None) if locked and music and f.learned else None,
                    song_position=song_t + a.lead_s if locked and song_t is not None else None,
                    meter=sy.song.meta.get("beats_per_bar") if f.mapped_grid and locked else None,
                    audio_driven=source == "music" and not self.midi.active and not self.game.on
                                 and not (idle_look and mode == "idle"),
                    seed=d.theme.seed if d.theme else 0, title=d.song_title, scene=d.scene_title(),
                    genre=d.genre, music=music, strobe=d.strobe_ok, build=d.build if music else 0.0,
                    breath=d.breath if music else 0.0, impact=d.impact if music else 0.0,
                    roles=palette.roles, lut=palette.lut, wave=self.capture.ring.latest(1536))
        picture = (vis, vis_top, f, max(d.hit, self.midi.blind, self.game.blind), show)
        # With slow speakers, delay the whole frame once. Keep the waveform,
        # live drums, lights and preview together as the song goes in/out of sync.
        delay = 0.0 if source in ("screen", "midi") else max(0.0, -lead)
        if delay <= 0:
            frame = out
            self._delay.clear()
            self.vis_frames.append((now, *picture))
        else:
            self._delay.append((now, out, picture))
            frame = None
            while self._delay and now - self._delay[0][0] >= delay:
                stamp, frame, delayed = self._delay.popleft()
                self.vis_frames.append((stamp + delay, *delayed))
            if frame is None:
                frame = getattr(self, "_last_frame", None)
            if frame is None:  # no previous light to hold during the initial delay
                frame = {k: np.zeros_like(v) if isinstance(v, np.ndarray) else v for k, v in out.items()}
        self._last_frame = frame
        img, top = frame["rgb"], frame["rgb_top"]

        handback = idle_look and mode == "handback" and silent_for > 3.0
        self.sending = bool(self.s["streaming"]) and not handback
        self.pclights.push(img, self.sending)       # PC RGB plays along (or goes dark)
        self.homelights.push(img, self.sending)     # so do the lights around the house
        if self.sending:
            for t in self.targets:
                fr, half = frame["main"], len(frame["main"]) // 2
                if frame.get("screen"):                  # Screen mode: the part of the screen it hangs at
                    fr = frame.get("s:" + t.host)
                    if fr is None:                       # not captured yet (its length is still unknown)
                        fr = frame["top"] if self.edge_of(t) == "top" else frame["main"]
                elif t.position == "top":
                    fr = frame["top"]
                elif t.position == "behind" and frame["back"] is not None:
                    fr = frame["back"]
                elif t.position == "left" and half:      # two strips side by side form one stage:
                    fr = fr[:half]                       # sweeps travel from one onto the other
                elif t.position == "right" and half:
                    fr = fr[half:]
                self.strip_preview[t.host] = fr
                if t.mirror:                             # mounted the other way round
                    fr = fr[::-1]
                t.send(fr if t.n in (None, len(fr)) else resample(fr.astype(np.float32), t.n).astype(np.uint8))
        with self.lock:
            self.frame = (img * 255).astype(np.uint8)   # preview: perceptual, before gamma
            self.frame_top = (top * 255).astype(np.uint8) if self.director.has_top else None
            self.features = f

    def _quantize(self, x: np.ndarray, key: int) -> np.ndarray:
        """Perceptual 0..1 -> 8-bit LED values (gamma 2.2) with temporal dithering: dim
        levels and slow fades fall between the few lowest LED codes, so each pixel carries
        its rounding error to the next frame. Fades glide instead of stepping, and dim
        glows keep their colour. Below the first LED step there is nothing to dither with:
        blinking between off and step 1 is a flicker you can see (an idle glow, a dark
        screen). There a LED is simply on or off, and it only changes when the level has
        clearly moved (on above 0.6 of a step, off below 0.35)."""
        v = np.power(np.clip(x, 0, 1), 2.2) * 255.0
        errs = getattr(self, "_dither_err", None)
        if errs is None:
            errs = self._dither_err = {}
            self._low_on = {}
        err = errs.get(key)
        on = self._low_on.get(key)
        if err is None or err.shape != v.shape:
            err, on = np.zeros_like(v), np.zeros(v.shape, bool)
        acc = v + err
        q = np.floor(acc + 0.5)
        low = v < 1.0
        on = np.where(v > 0.6, True, np.where(v < 0.35, False, on))
        q[low] = on[low]
        err = np.clip(acc - q, -0.5, 0.5)
        err[low] = 0.0
        errs[key], self._low_on[key] = err, on
        return np.clip(q, 0, 255).astype(np.uint8)

    def stop(self):
        self.running = False
        self.genre.running = False
        self.nowplaying.running = False
        self.screen.stop()
        self.pclights.stop()
        self.homelights.stop()
        self.midi.stop()
        from . import fullsong
        fullsong.stop_all()
        a = self.analyzer
        if a is not None and self.learner.rec is not None:
            tr = self.genre.tracker
            self.learner.finish_song(a, tr.song_results, a.bass_idx, a.treble_idx, tr.online)
        self.learner.save_tones()
        self.learner.wait_saved()            # songs still being analysed: let them finish saving
        if self.capture:
            self.capture.close()
