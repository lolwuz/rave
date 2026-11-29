"""Now-playing info from Windows (Spotify, browsers, media players) via the
System Media Transport Controls: title, artist, playing state and, where the
player reports it (Spotify does), the position in the song.
Optional: needs the winrt packages."""
from __future__ import annotations

import asyncio
import threading
import time

try:
    from winrt.windows.media.control import \
        GlobalSystemMediaTransportControlsSessionManager as _Manager
except Exception:  # pragma: no cover
    _Manager = None

PLAYING = 4


class NowPlaying(threading.Thread):
    def __init__(self, on_change=None, interval: float = 0.5):
        super().__init__(daemon=True)
        self.on_change = on_change
        self.interval = interval
        self.title = ""
        self.artist = ""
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
                    title, artist = (p.title or ""), (p.artist or "")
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
                    title = artist = app = ""
                    playing = False
                    self._pos = None
                changed = (title, artist) != (self.title, self.artist)
                self.title, self.artist, self.app, self.playing = title, artist, app, playing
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
