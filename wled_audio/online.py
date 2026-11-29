"""Online genre lookup: what the music world says a song/artist is.

MusicBrainz (open, free, no account) has community-voted genre tags per
artist; Deezer's album genre is the fallback. Only the artist name and song
title are sent, and every answer is cached locally so each artist is looked
up once. The tags are mapped onto RAVE's ten lighting styles and blended with
what the AI hears (see GenreTracker.set_online).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .genre import GENRES

CACHE_FILE = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "online_genres.json")
UA = {"User-Agent": "RAVE-LightShow/1.1 (WLED music light show)", "Accept": "application/json"}

# tag keyword -> style weights; checked in order, first match wins (specific before general)
TAG_RULES: list[tuple[str, dict]] = [
    ("post-punk", {"rock": 0.7, "metal": 0.3}),
    ("dance-punk", {"rock": 0.5, "metal": 0.3, "edm": 0.2}),
    ("cowpunk", {"metal": 0.5, "rock": 0.3, "acoustic": 0.2}),
    ("pop punk", {"rock": 0.5, "metal": 0.3, "pop": 0.2}),
    ("hardcore punk", {"metal": 0.9, "rock": 0.1}),
    ("punk", {"metal": 0.55, "rock": 0.45}),
    ("metal", {"metal": 1.0}), ("grindcore", {"metal": 1.0}), ("thrash", {"metal": 1.0}),
    ("djent", {"metal": 1.0}), ("screamo", {"metal": 0.8, "rock": 0.2}), ("doom", {"metal": 0.9}),
    ("uk garage", {"edm": 1.0}), ("synthwave", {"edm": 0.7, "pop": 0.3}), ("synth-pop", {"pop": 0.6, "edm": 0.4}),
    ("synthpop", {"pop": 0.6, "edm": 0.4}), ("electropop", {"pop": 0.6, "edm": 0.4}),
    ("indietronica", {"edm": 0.5, "rock": 0.3, "pop": 0.2}), ("trip hop", {"chill": 0.6, "hiphop": 0.4}),
    ("drum and bass", {"edm": 1.0}), ("dubstep", {"edm": 1.0}), ("house", {"edm": 1.0}), ("techno", {"edm": 1.0}),
    ("trance", {"edm": 1.0}), ("edm", {"edm": 1.0}), ("electro", {"edm": 0.9, "pop": 0.1}),
    ("hardstyle", {"edm": 1.0}), ("breakbeat", {"edm": 1.0}), ("idm", {"edm": 0.6, "chill": 0.4}),
    ("eurodance", {"edm": 0.6, "pop": 0.4}), ("downtempo", {"chill": 1.0}), ("electronica", {"edm": 0.6, "chill": 0.4}),
    ("electronic", {"edm": 0.8, "chill": 0.2}),
    ("hip hop", {"hiphop": 1.0}), ("hip-hop", {"hiphop": 1.0}), ("rap", {"hiphop": 1.0}), ("trap", {"hiphop": 1.0}),
    ("drill", {"hiphop": 1.0}), ("grime", {"hiphop": 1.0}),
    ("r&b", {"hiphop": 0.6, "jazz": 0.4}), ("rhythm and blues", {"hiphop": 0.5, "jazz": 0.5}),
    ("neo soul", {"jazz": 0.6, "hiphop": 0.4}), ("soul", {"jazz": 0.8, "hiphop": 0.2}),
    ("funk", {"jazz": 0.6, "pop": 0.2, "hiphop": 0.2}), ("jazz", {"jazz": 1.0}), ("blues", {"jazz": 0.8, "rock": 0.2}),
    ("gospel", {"jazz": 0.9}), ("swing", {"jazz": 1.0}),
    ("ambient", {"chill": 1.0}), ("lo-fi", {"chill": 1.0}), ("lofi", {"chill": 1.0}), ("chill", {"chill": 1.0}),
    ("new age", {"chill": 1.0}), ("shoegaze", {"rock": 0.7, "chill": 0.3}), ("dream pop", {"pop": 0.5, "chill": 0.5}),
    ("classical", {"classical": 1.0}), ("orchestral", {"classical": 1.0}), ("opera", {"classical": 1.0}),
    ("soundtrack", {"classical": 0.7, "chill": 0.3}), ("score", {"classical": 0.8}), ("baroque", {"classical": 1.0}),
    ("folk", {"acoustic": 1.0}), ("country", {"acoustic": 1.0}), ("bluegrass", {"acoustic": 1.0}),
    ("singer-songwriter", {"acoustic": 0.8, "pop": 0.2}), ("americana", {"acoustic": 1.0}), ("acoustic", {"acoustic": 1.0}),
    ("reggaeton", {"latin": 0.8, "hiphop": 0.2}), ("reggae", {"latin": 1.0}), ("dancehall", {"latin": 1.0}),
    ("ska", {"latin": 0.6, "rock": 0.4}), ("salsa", {"latin": 1.0}), ("bossa", {"latin": 0.6, "jazz": 0.4}),
    ("samba", {"latin": 1.0}), ("afrobeat", {"latin": 1.0}), ("cumbia", {"latin": 1.0}), ("latin", {"latin": 1.0}),
    ("flamenco", {"latin": 1.0}), ("world", {"latin": 0.8}),
    ("k-pop", {"pop": 1.0}), ("disco", {"pop": 0.6, "edm": 0.4}), ("dance-pop", {"pop": 0.7, "edm": 0.3}),
    ("art pop", {"pop": 0.7, "rock": 0.3}), ("indie pop", {"pop": 0.7, "rock": 0.3}), ("pop", {"pop": 1.0}),
    ("new wave", {"rock": 0.6, "pop": 0.4}), ("noise", {"rock": 0.5, "metal": 0.5}), ("grunge", {"rock": 0.7, "metal": 0.3}),
    ("garage", {"rock": 1.0}), ("britpop", {"rock": 0.7, "pop": 0.3}), ("psychedelic", {"rock": 1.0}),
    ("alternative", {"rock": 1.0}), ("indie", {"rock": 0.8, "pop": 0.2}), ("rock", {"rock": 1.0}),
    ("dance", {"pop": 0.5, "edm": 0.5}),
]


def style_weights(text: str) -> dict:
    """Style weights for one genre/style name (first matching rule), {} if none."""
    t = text.lower()
    for kw, w in TAG_RULES:
        if kw in t:
            return dict(w)
    return {}


def map_tags(tags: list[tuple[str, float]]) -> dict:
    """[(tag, votes)] -> {style: share}."""
    acc = {}
    for tag, votes in tags:
        t = tag.lower()
        for kw, w in TAG_RULES:
            if kw in t:
                for g, v in w.items():
                    acc[g] = acc.get(g, 0.0) + v * max(1.0, votes)
                break
    tot = sum(acc.values())
    return {g: acc.get(g, 0.0) / tot for g in GENRES} if tot > 0 else {}


def _clean_artist(artist: str) -> str:
    # "A, B & C" / "A feat. B" -> main artist
    a = re.split(r"\s+(feat\.?|ft\.?|featuring|x|&|and)\s+|,", artist, maxsplit=1, flags=re.I)[0]
    return a.strip()


class GenreLookup:
    def __init__(self):
        self.cache: dict = {}
        self.lock = threading.Lock()
        self._mb_last = 0.0
        self._inflight: set = set()
        try:
            with open(CACHE_FILE, encoding="utf-8") as fh:
                self.cache = json.load(fh)
        except Exception:
            self.cache = {}

    # ---- http
    def _get(self, url: str):
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=8) as r:
            return json.load(r)

    def _mb(self, path: str):
        for attempt in range(3):
            wait = 1.1 - (time.time() - self._mb_last)      # MusicBrainz: max 1 request per second
            if wait > 0:
                time.sleep(wait)
            self._mb_last = time.time()
            try:
                return self._get("https://musicbrainz.org/ws/2/" + path)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 503) or attempt == 2:   # rate-limited: back off and retry
                    raise
                time.sleep(1.5 * (attempt + 1))

    # ---- sources
    def _musicbrainz_artist(self, artist: str):
        q = urllib.parse.quote(f'artist:"{artist}"')
        res = self._mb(f"artist?query={q}&fmt=json&limit=3")
        cands = [a for a in res.get("artists", []) if a.get("score", 0) >= 90]
        if not cands:
            return None
        a = cands[0]
        d = self._mb(f"artist/{a['id']}?inc=genres+tags&fmt=json")
        tags = [(g["name"], g.get("count", 1)) for g in d.get("genres", [])]
        if not tags:
            tags = [(g["name"], g.get("count", 1)) for g in d.get("tags", []) if g.get("count", 0) > 0]
        return dict(name=a["name"], tags=tags) if tags else None

    def _deezer(self, artist: str, title: str):
        q = urllib.parse.quote(f'artist:"{artist}" track:"{title}"')
        res = self._get(f"https://api.deezer.com/search?q={q}")
        data = res.get("data") or []
        if not data:
            return None
        al = self._get(f"https://api.deezer.com/album/{data[0]['album']['id']}")
        names = [g["name"] for g in (al.get("genres") or {}).get("data", [])]
        return dict(tags=[(n, 3) for n in names]) if names else None

    # ---- public
    def cached(self, artist: str, title: str):
        a = _clean_artist(artist).lower()
        with self.lock:
            return self.cache.get(f"artist:{a}") or self.cache.get(f"track:{a}|{title.lower()}")

    def lookup(self, artist: str, title: str, callback):
        """Calls callback(result) from a background thread (result may be None).
        result = {"scores": {style: share}, "tags": [...], "source": "MusicBrainz"|"Deezer"}"""
        if not artist:
            callback(None)
            return
        hit = self.cached(artist, title)
        if hit is not None:
            callback(hit if hit.get("scores") else None)
            return
        a = _clean_artist(artist)
        key = a.lower()
        if key in self._inflight:
            return

        def work():
            self._inflight.add(key)
            result, ckey = None, f"artist:{key}"
            try:
                mb = self._musicbrainz_artist(artist.strip())          # full name first
                if not mb and a != artist.strip():
                    mb = self._musicbrainz_artist(a)                   # then the main artist
                if mb:
                    tags = sorted(mb["tags"], key=lambda t: -t[1])[:12]
                    result = dict(scores=map_tags(tags), tags=[t for t, _ in tags[:6]], source="MusicBrainz")
                if not result or not result["scores"]:
                    dz = self._deezer(a, title)
                    if dz:
                        result = dict(scores=map_tags(dz["tags"]), tags=[t for t, _ in dz["tags"]], source="Deezer")
                        ckey = f"track:{key}|{title.lower()}"
            except Exception:
                result = None
                ckey = None                       # network trouble: try again next time
            finally:
                self._inflight.discard(key)
            if ckey:
                with self.lock:
                    self.cache[ckey] = result or {"scores": {}}
                    snap = json.dumps(self.cache)
                try:
                    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
                    with open(CACHE_FILE, "w", encoding="utf-8") as fh:
                        fh.write(snap)
                except Exception:
                    pass
            callback(result if result and result.get("scores") else None)

        threading.Thread(target=work, daemon=True).start()
