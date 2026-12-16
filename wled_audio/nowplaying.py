"""Now-playing info from Windows (Spotify, browsers, media players) via the
System Media Transport Controls: title, artist, playing state, the position in the
song where the player reports it (Spotify does) and the cover art.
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
try:
    from winrt.windows.storage.streams import Buffer as _Buffer, InputStreamOptions as _ReadOptions
except Exception:  # pragma: no cover
    _Buffer = None

PLAYING = 4

# what a video page adds to a song's name: "(Official Music Video)", "[4K]", "(Lyrics)"...
_DECOR = re.compile(r"\s*[\(\[【][^\)\]】]*?\b(official|video|videoclip|clip|audio|lyrics?|visuali[sz]er|hd|hq|4k|"
                    r"mv|m/v|full album|premiere|explicit|color coded)\b[^\)\]】]*[\)\]】]", re.I)
_SEP = re.compile(r"\s+[-–—]\s+")
_VERSION = re.compile(r"^(?:(?:19|20)\d{2}\s+)?(?:remaster(?:ed)?(?: \d{4})?|radio edit|extended mix|"
                      r"acoustic(?: version)?|live(?: (?:at|from|in) .+)?|instrumental|demo|mono|stereo|remix)$", re.I)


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
        if c and c != _alnum(a) and _VERSION.match(s):        # "Song - 2025 Remaster"
            return ch, t, True
        if c and c == _alnum(s) and c != _alnum(a):            # "Song - Artist"
            a, s = s, a
        return a, s, True
    return ch, t.strip() or title, True


class NowPlaying(threading.Thread):
    COVER_WAIT = 8.0        # how long after a song starts its cover may still arrive (s)
    COVER_STALE = 1.5       # a cover equal to the last song's is trusted after this long (s)

    def __init__(self, on_change=None, interval: float = 0.5, on_cover=None):
        super().__init__(daemon=True)
        self.on_change = on_change
        self.on_cover = on_cover    # on_cover(self, image bytes): the song's cover art arrived
        self._cover = b""           # the cover last reported
        self._cover_prev = b""      # the cover of the song before this one
        self._song_t = 0.0
        self.interval = interval
        self.title = ""
        self.artist = ""
        self.album = ""
        self.app = ""
        self.playing = False
        self.duration = 0.0
        self._pos = None            # position (s) reported by the player
        self._pos_wall = 0.0        # wall time (time.time()) of that report
        self._stale_wall = None
        self.available = _Manager is not None
        self.running = True
        self._seek: float | None = None     # a jump the pad game asked for (s)
        self.seek_ok: bool | None = None    # whether the player took the last one

    def seek(self, seconds: float):
        """Ask the player to jump to this place in the song (players that allow it: Spotify does)."""
        self._seek = max(0.0, float(seconds))

    @property
    def text(self) -> str:
        if not self.title:
            return ""
        return f"{self.artist} – {self.title}" if self.artist else self.title

    def position(self):
        """Current song position in seconds (extrapolated), or None if unknown."""
        if self._pos is None or self._pos_wall == self._stale_wall:
            return None
        pos = self._pos + (time.time() - self._pos_wall if self.playing else 0.0)
        if pos < -0.5 or (self.duration > 0 and pos > self.duration + 2.0):
            return None
        return max(0.0, pos)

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

    async def _read_cover(self, props) -> bytes:
        ref = props.thumbnail
        if ref is None or _Buffer is None:
            return b""
        stream = await ref.open_read_async()
        try:
            size = int(stream.size)
            if not 0 < size <= 8_000_000:
                return b""
            buf = _Buffer(size)
            await stream.read_async(buf, size, _ReadOptions.READ_AHEAD)
            return bytes(memoryview(buf)[:buf.length])
        finally:
            stream.close()

    async def _check_cover(self, props):
        """Players set the cover a moment after the title, and until then the thumbnail is
        still the last song's. So look for a few seconds, report each new picture, and trust
        one that equals the last song's (same album) only when it is still there after a while."""
        age = time.time() - self._song_t
        if age > self.COVER_WAIT:
            return
        data = await self._read_cover(props)
        if not data or data == self._cover:
            return
        if data == self._cover_prev and age < self.COVER_STALE:
            return
        self._cover = data
        self.on_cover(self, data)

    async def _poll(self):
        mgr = await _Manager.request_async()
        while self.running:
            try:
                s = await self._pick(mgr)
                if s is not None and self._seek is not None:
                    to, self._seek = self._seek, None
                    try:
                        self.seek_ok = bool(await s.try_change_playback_position_async(int(to * 1e7)))
                    except Exception:
                        self.seek_ok = False
                if s is not None:
                    p = await s.try_get_media_properties_async()
                    status = int(s.get_playback_info().playback_status)
                    title, artist, album = (p.title or ""), (p.artist or ""), (p.album_title or "")
                    playing = status == PLAYING
                    app = (s.source_app_user_model_id or "").replace(".exe", "")
                    tl = s.get_timeline_properties()
                    end = tl.end_time.total_seconds() if tl.end_time else 0.0
                    if end > 0:
                        # Some players publish the new title before updating
                        # the playhead. Keep the old track out of the new map.
                        if self.title and (title, artist) != (self.title, self.artist) and app == self.app:
                            self._stale_wall = self._pos_wall
                        self._pos = tl.position.total_seconds()
                        self._pos_wall = tl.last_updated_time.timestamp()
                        self.duration = 0.0 if self._pos_wall == self._stale_wall else end
                    else:
                        self._pos, self.duration = None, 0.0
                else:
                    title = artist = album = app = ""
                    playing = False
                    self._pos, self.duration = None, 0.0
                changed = (title, artist) != (self.title, self.artist)
                self.title, self.artist, self.album, self.app, self.playing = title, artist, album, app, playing
                if changed:
                    self._cover_prev, self._cover, self._song_t = self._cover or self._cover_prev, b"", time.time()
                if changed and title and self.on_change:
                    self.on_change(self)
                if s is not None and title and self.on_cover:
                    try:
                        await self._check_cover(p)
                    except Exception:
                        pass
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
