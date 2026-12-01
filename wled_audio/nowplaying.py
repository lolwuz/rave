"""Now-playing info from Windows (Spotify, browsers, media players) via the
System Media Transport Controls: title, artist, playing state and, where the
player reports it (Spotify does), the position in the song.
Optional: needs the winrt packages."""
from __future__ import annotations

import asyncio
import re
import threading
import time

try:
    from winrt.windows.media.control import \
        GlobalSystemMediaTransportControlsSessionManager as _Manager
except Exception:  # pragma: no cover
    _Manager = None

PLAYING = 4

# what a video page adds to a song's name: "(Official Music Video)", "[4K]", "(Lyrics)"...
_DECOR = re.compile(r"\s*[\(\[【][^\)\]】]*?\b(official|video|videoclip|clip|audio|lyrics?|visuali[sz]er|hd|hq|4k|"
                    r"mv|m/v|full album|premiere|explicit|color coded)\b[^\)\]】]*[\)\]】]", re.I)
_SEP = re.compile(r"\s+[-–—]\s+")


def _alnum(s: str) -> str:
    return re.sub(r"[\W_]+", "", (s or "").lower().replace("&", "and"))


def _clean_channel(ch: str) -> str:
    """'Artist - Topic' / 'ArtistVEVO' / 'Artist Official' -> 'Artist'."""
    c = re.sub(r"\s+-\s+topic$", "", ch.strip(), flags=re.I)
    bare = re.sub(r"\s*(vevo|official)$", "", c, flags=re.I)
    if bare and bare != c and " " not in bare:
        bare = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", bare)       # KingGizzardVEVO -> King Gizzard
    return bare or c


def song_identity(artist: str, title: str, album: str = "") -> tuple[str, str, bool]:
    """(artist, song title, video) the way a music service names the song.
    Music players report artist, title and album. A video page (YouTube in a browser) reports
    no album, the channel as the artist and a title like 'Artist - Song (Official Video) | Label';
    searching for that as is finds nothing. video: True for such a report (no album)."""
    artist, title = (artist or "").strip(), (title or "").strip()
    if album or not title:
        return artist, title, False
    t = _DECOR.sub("", title)
    t = re.split(r"\s+[|｜]\s+", t)[0].strip() or t        # "Song | Label" / "Song | Artist"
    ch = _clean_channel(artist)
    parts = _SEP.split(t, maxsplit=1)
    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        a, s = parts[0].strip(), parts[1].strip()
        c = _alnum(ch)
        if c and c == _alnum(s) and c != _alnum(a):            # "Song - Artist"
            a, s = s, a
        return a, s, True
    return ch, t.strip() or title, True


class NowPlaying(threading.Thread):
    def __init__(self, on_change=None, interval: float = 0.5):
        super().__init__(daemon=True)
        self.on_change = on_change
        self.interval = interval
        self.title = ""
        self.artist = ""
        self.album = ""
        self.app = ""
        self.playing = False
        self.duration = 0.0
        self._pos = None            # position (s) reported by the player
        self._pos_wall = 0.0        # wall time (time.time()) of that report
        self.available = _Manager is not None
        self.running = True

    @property
    def text(self) -> str:
        if not self.title:
            return ""
        return f"{self.artist} – {self.title}" if self.artist else self.title

    def position(self):
        """Current song position in seconds (extrapolated), or None if unknown."""
        if self._pos is None:
            return None
        if not self.playing:
            return self._pos
        return self._pos + (time.time() - self._pos_wall)

    async def _pick(self, mgr):
        """Prefer a session that is playing; otherwise the system's current one."""
        best = None
        try:
            for s in mgr.get_sessions():
                if int(s.get_playback_info().playback_status) == PLAYING:
                    best = s
                    if "spotify" in (s.source_app_user_model_id or "").lower():
                        break
        except Exception:
            pass
        return best or mgr.get_current_session()

    async def _poll(self):
        mgr = await _Manager.request_async()
        while self.running:
            try:
                s = await self._pick(mgr)
                if s is not None:
                    p = await s.try_get_media_properties_async()
                    status = int(s.get_playback_info().playback_status)
                    title, artist, album = (p.title or ""), (p.artist or ""), (p.album_title or "")
                    playing = status == PLAYING
                    app = (s.source_app_user_model_id or "").replace(".exe", "")
                    tl = s.get_timeline_properties()
                    end = tl.end_time.total_seconds() if tl.end_time else 0.0
                    if end > 0:
                        self._pos = tl.position.total_seconds()
                        self._pos_wall = tl.last_updated_time.timestamp()
                        self.duration = end
                    else:
                        self._pos, self.duration = None, 0.0
                else:
                    title = artist = album = app = ""
                    playing = False
                    self._pos = None
                changed = (title, artist) != (self.title, self.artist)
                self.title, self.artist, self.album, self.app, self.playing = title, artist, album, app, playing
                if changed and title and self.on_change:
                    self.on_change(self)
            except Exception:
                pass
            await asyncio.sleep(self.interval)

    def run(self):
        if not self.available:
            return
        while self.running:
            try:
                asyncio.run(self._poll())
            except Exception:
                time.sleep(5)
