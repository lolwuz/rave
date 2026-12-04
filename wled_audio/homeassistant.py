"""Home Assistant: the lights around the house join the show (Hue, IKEA, WiZ, LIFX... any light
Home Assistant can colour), through its WebSocket API with a long-lived access token
(your profile in Home Assistant -> Security -> Long-lived access tokens).

Modes (setting "ha_lights"):
  * "follow": every chosen light gets the colour of its own stretch of the strip and follows
    the energy of the song. Room lights are slow (Zigbee and bridges take a few commands a
    second, with a delay that varies), so they play a wash, not the beats: colours glide
    with a transition as long as the gap between two updates, and brightness swells with
    the song's parts (dim in a breakdown, full on the drop). Lights in one room sit next to
    each other on the strip, so a room holds one colour family and the next room another.
  * "off":    the chosen lights go dark while RAVE runs (a cinema / stage-black house).
  * "leave":  RAVE doesn't touch them.
When RAVE stops streaming (title bar Off, handing back to WLED in silence, quitting) every light
gets back what it was doing before: RAVE takes a snapshot first (a Home Assistant scene,
scene.rave_before_show) and turns it on again afterwards.

Pace (setting "ha_pace"): "smooth" suits Zigbee, Z-Wave and Hue bridges (about 10 commands a
second for the house, one every 0.6 s per light); "fast" suits Wi-Fi bulbs (30 a second, one
every 0.25 s per light).

Lights that RAVE already drives over WLED are offered but not ticked, and light groups too
(their members would get every command twice).
"""
from __future__ import annotations

import itertools
import json
import threading
import time
import urllib.parse

import numpy as np

from .pcrgb import _dominant

DEFAULT_URL = "http://homeassistant.local:8123"
SCENE = "rave_before_show"                     # the snapshot of the lights before the show
COLOR_MODES = {"hs", "xy", "rgb", "rgbw", "rgbww"}
FLOOR = 0.1                                    # quietest part of a song: lights at 10 %, not off
PACES = {   # per-light gap (s), house budget (commands/s), colour glide (s), level rise / fall (s)
    "smooth": dict(gap=0.6, rate=10.0, tau_col=0.8, tau_up=0.3, tau_down=1.2),
    "fast": dict(gap=0.25, rate=30.0, tau_col=0.3, tau_up=0.12, tau_down=0.6),
}


class AuthError(Exception):
    pass


def http_url(url: str) -> str:
    """What the user typed ('192.168.1.10', 'homeassistant.local:8123', 'https://ha.example.com')
    as a base URL. Without a port Home Assistant's own 8123 is used, except for https."""
    u = (url or "").strip() or DEFAULT_URL
    if "://" not in u:
        u = "http://" + u
    p = urllib.parse.urlsplit(u)
    secure = p.scheme in ("https", "wss")
    host = p.hostname or "homeassistant.local"
    if ":" in host:
        host = f"[{host}]"
    port = p.port or (None if secure else 8123)
    return f"{'https' if secure else 'http'}://{host}{f':{port}' if port else ''}{p.path.rstrip('/')}"


def ws_url(url: str) -> str:
    h = http_url(url)
    return ("wss" + h[5:] if h.startswith("https") else "ws" + h[4:]) + "/api/websocket"


class HAClient:
    """A small client for Home Assistant's WebSocket API. Calls either wait for their answer
    (call) or don't (send: the light commands; their answers are read by drain)."""

    def __init__(self, url: str, token: str, timeout: float = 5.0):
        from websockets.sync.client import connect
        self.ws = connect(ws_url(url), open_timeout=timeout, close_timeout=1, max_size=None)
        self._ids = itertools.count(1)
        self.errors: list[str] = []
        try:
            first = json.loads(self.ws.recv(timeout=timeout))
            if first.get("type") == "auth_required":
                self.ws.send(json.dumps({"type": "auth", "access_token": token}))
                first = json.loads(self.ws.recv(timeout=timeout))
            if first.get("type") != "auth_ok":
                raise AuthError(first.get("message") or "access token rejected")
            self.version = first.get("ha_version", "")
        except BaseException:
            self.close()
            raise

    def send(self, msg: dict) -> int:
        msg = dict(msg, id=next(self._ids))
        self.ws.send(json.dumps(msg))
        return msg["id"]

    def call(self, msg: dict, timeout: float = 5.0):
        """Send and wait for the answer; returns its result (raises if Home Assistant refused)."""
        mid = self.send(msg)
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError(msg.get("type"))
            m = json.loads(self.ws.recv(timeout=left))
            if m.get("id") != mid:
                self._note(m)
                continue
            if not m.get("success", True):
                raise RuntimeError((m.get("error") or {}).get("message", "failed"))
            return m.get("result")

    def drain(self):
        """Read the answers that came in (Home Assistant drops a client that leaves them unread)."""
        while True:
            try:
                self._note(json.loads(self.ws.recv(timeout=0)))
            except TimeoutError:
                return

    def _note(self, m: dict):
        if m.get("type") == "result" and not m.get("success", True):
            self.errors.append((m.get("error") or {}).get("message", "failed"))
            del self.errors[:-5]

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


def list_lights(c: HAClient) -> list[dict]:
    """Every light in Home Assistant, sorted by room: entity_id, name, area, color (can take a
    colour, else brightness only), wled (already one of RAVE's strips), group, state."""
    states = c.call({"type": "get_states"}, timeout=10)
    reg, dev_area, areas = {}, {}, {}
    try:                                              # rooms and integrations (needs an admin token)
        reg = {e["entity_id"]: e for e in c.call({"type": "config/entity_registry/list"}, timeout=10)}
        dev_area = {d["id"]: d.get("area_id") for d in c.call({"type": "config/device_registry/list"}, timeout=10)}
        areas = {a["area_id"]: a["name"] for a in c.call({"type": "config/area_registry/list"}, timeout=10)}
    except Exception:
        pass
    out = []
    for st in states:
        eid = st.get("entity_id", "")
        if not eid.startswith("light."):
            continue
        a = st.get("attributes", {})
        r = reg.get(eid, {})
        if r.get("disabled_by") or r.get("hidden_by"):
            continue
        area_id = r.get("area_id") or dev_area.get(r.get("device_id"))
        out.append(dict(
            entity_id=eid, name=a.get("friendly_name") or eid, area=areas.get(area_id, ""),
            color=bool(COLOR_MODES & set(a.get("supported_color_modes") or [])),
            wled=r.get("platform") == "wled",
            group=isinstance(a.get("entity_id"), list) or r.get("platform") == "group",
            state=st.get("state", "")))
    out.sort(key=lambda x: (x["area"] == "", x["area"].lower(), x["name"].lower()))
    return out


def default_pick(lights: list[dict]) -> list[str]:
    """Ticked when you first choose: every colour light that isn't a WLED strip or a group."""
    return [x["entity_id"] for x in lights if x["color"] and not x["wled"] and not x["group"]]


class HomeLights(threading.Thread):
    def __init__(self, settings: dict):
        super().__init__(daemon=True)
        self.s = settings
        self.running = True
        self._frame = None
        self._active = False
        self._last_push = 0.0
        self._lock = threading.Lock()
        self.client: HAClient | None = None
        self._cfg = None                  # (url, token) of the connection
        self._next_try = 0.0
        self.status = "Home Assistant: not set up"
        self.lights: list[dict] | None = None   # what Home Assistant has (for the light picker)
        self.lights_seq = 0               # +1 every time `lights` is refreshed
        self._want_lights = False
        self._taken: tuple = ()           # the lights in RAVE's hands (snapshot taken)
        self._fallback: dict = {}         # their states, when the snapshot scene couldn't be made
        self._dark = False
        self._st: dict = {}               # entity -> smoothing and last-sent state
        self._tokens = 0.0
        self._peak = 0.3
        self._t = time.time()

    # ---- called by the engine every frame
    def push(self, img: np.ndarray, active: bool):
        with self._lock:
            self._frame = img
            self._active = active
            self._last_push = time.time()

    # ---- called by the UI
    @property
    def connected(self) -> bool:
        return self.client is not None

    def refresh_lights(self):
        self._want_lights = True
        self._next_try = 0.0

    def retry(self):
        self._next_try = 0.0

    # ---- worker
    def run(self):
        while self.running:
            mode = self.s.get("ha_lights", "follow")
            try:
                cfg = (http_url(self.s.get("ha_url", "")), self.s.get("ha_token", "").strip())
                if cfg != self._cfg:                     # new server or token: start over
                    self._release()
                    self._drop()
                    self._cfg, self._next_try, self.lights = cfg, 0.0, None
                if not cfg[1]:
                    self.status = "Home Assistant: add its address and an access token"
                    time.sleep(0.5)
                    continue
                if mode == "leave" and not self._want_lights:
                    self._release()
                    self.status = "Home Assistant: lights left alone"
                    time.sleep(0.5)
                    continue
                if not self._connected():
                    time.sleep(0.5)
                    continue
                c = self.client
                if self._want_lights or self.lights is None:
                    self._want_lights = False
                    self.lights = list_lights(c)
                    self.lights_seq += 1
                c.drain()
                if mode == "leave":
                    self._release()
                    self.status = "Home Assistant: lights left alone"
                    time.sleep(0.5)
                    continue
                known = {x["entity_id"] for x in self.lights or []}
                chosen = self.s.get("ha_entities")
                ents = tuple(e for e in (chosen or []) if e in known)
                if not ents:
                    self._release()
                    self.status = ("Home Assistant: connected, choose the lights that join" if chosen is None else
                                   "Home Assistant: connected, no lights chosen")
                    time.sleep(0.3)
                    continue
                with self._lock:
                    img, active, age = self._frame, self._active, time.time() - self._last_push
                if img is None or not active or age > 1.0:
                    self._release()                      # RAVE is off / handing back
                    self.status = f"Home Assistant: {len(ents)} light(s), handed back"
                    time.sleep(0.2)
                    continue
                if self._taken and set(self._taken) != set(ents):
                    self._release()                      # other lights chosen: give the old ones back
                self._take(ents)
                if mode == "off":
                    self._go_dark(ents)
                    self.status = f"Home Assistant: {len(ents)} light(s) dark"
                else:
                    self._dark = False
                    self._send(img, ents)
                    self.status = f"Home Assistant: {len(ents)} light(s) following the show"
                if c.errors:
                    self.status += f" · {c.errors[-1]}"
                time.sleep(0.05)
            except AuthError:
                self.status = "Home Assistant: the access token was rejected"
                self._drop()
                self._next_try = time.time() + 30.0
            except Exception as e:                       # Home Assistant restarted, network gone...
                self.status = f"Home Assistant: lost the connection ({type(e).__name__})"
                self._drop()
                time.sleep(1.0)
        self._release()
        self._drop()

    def stop(self):
        """Stop and give the lights back what they were doing before RAVE exits."""
        self.running = False
        if self.is_alive():
            self.join(timeout=4.0)

    # ---- connection
    def _connected(self) -> bool:
        if self.client is not None:
            return True
        if time.time() < self._next_try:
            return False
        self._next_try = time.time() + 10.0
        url, token = self._cfg
        self.status = f"Home Assistant: connecting to {url}…"
        try:
            self.client = HAClient(url, token)
        except ImportError:
            self.status = "Home Assistant: pip install websockets"
            return False
        except AuthError:
            raise
        except Exception:
            self.status = f"Home Assistant: can't reach {url}"
            return False
        self._taken, self._st = (), {}
        return True

    def _drop(self):
        if self.client is not None:
            self.client.close()
        # the snapshot can't be restored any more; the next connection takes a new one
        self.client, self._taken, self._dark = None, (), False

    # ---- taking the lights and giving them back
    def _take(self, ents: tuple):
        if self._taken:
            return
        c = self.client
        self._fallback = {}
        try:
            c.call({"type": "call_service", "domain": "scene", "service": "create",
                    "service_data": {"scene_id": SCENE, "snapshot_entities": list(ents)}}, timeout=5)
        except Exception:                                # no scene integration: remember them ourselves
            states = {st["entity_id"]: st for st in c.call({"type": "get_states"}, timeout=10)}
            self._fallback = {e: states[e] for e in ents if e in states}
        self._taken, self._st, self._dark = ents, {}, False

    def _release(self):
        if not self._taken or self.client is None:
            self._taken = ()
            return
        c = self.client
        try:
            if not self._fallback:
                c.call({"type": "call_service", "domain": "scene", "service": "turn_on",
                        "target": {"entity_id": f"scene.{SCENE}"}, "service_data": {"transition": 1}}, timeout=5)
            else:
                for e, st in self._fallback.items():
                    c.send(_restore_msg(e, st))
                c.drain()
        except Exception:
            pass
        self._taken, self._fallback, self._dark = (), {}, False

    def _go_dark(self, ents: tuple):
        if self._dark:
            return
        for e in ents:
            self.client.send({"type": "call_service", "domain": "light", "service": "turn_off",
                              "target": {"entity_id": e}, "service_data": {"transition": 1}})
        self._dark = True

    # ---- the show
    def _send(self, img: np.ndarray, ents: tuple):
        pace = PACES.get(self.s.get("ha_pace", "smooth"), PACES["smooth"])
        now = time.time()
        dt, self._t = min(0.5, now - self._t), now
        img = np.clip(np.asarray(img, np.float32), 0, 1)
        # auto level, like the PC RGB: the strip keeps a lot of dark space between its hits
        self._peak = max(float(img.max()), self._peak * float(np.exp(-dt / 4.0)), 0.05)
        img = np.clip(img * min(3.0, 0.95 / self._peak), 0, 1)
        gain = float(self.s.get("ha_brightness", 1.0))
        info = {x["entity_id"]: x for x in self.lights or []}
        self._tokens = min(pace["rate"] * 0.5, self._tokens + pace["rate"] * dt)
        n, k_all = len(img), len(ents)
        a_col = float(np.exp(-dt / pace["tau_col"]))
        want = []
        for k, e in enumerate(ents):
            # each light reads the strip around its own spot, a bit wider than its share
            mid, half = (k + 0.5) / k_all * n, max(n / k_all, n / 5) / 2
            seg = img[max(0, int(mid - half)):min(n, int(mid + half) + 1)]
            col = _dominant(seg)
            lvl = float(col.max())
            st = self._st.setdefault(e, dict(c=np.zeros(3, np.float32), lvl=0.0, sent=None, t=0.0))
            st["c"] = st["c"] * a_col + col * (1 - a_col)            # brighter frames weigh more
            tau = pace["tau_up"] if lvl > st["lvl"] else pace["tau_down"]
            st["lvl"] += (lvl - st["lvl"]) * (1 - float(np.exp(-dt / tau)))
            hue = st["c"] / st["c"].max() if st["c"].max() > 1e-3 else None
            bri = gain * (FLOOR + (1 - FLOOR) * st["lvl"])
            color = info.get(e, {}).get("color", True)
            target = (hue if color else None, bri)
            if now - st["t"] < pace["gap"]:
                continue
            if st["sent"] is None:
                change = 1.0
            else:
                h0, b0 = st["sent"]
                change = abs(bri - b0) / 0.04
                if hue is not None and h0 is not None:
                    change = max(change, float(np.abs(hue - h0).max()) / 0.06)
            if change >= 1.0:
                want.append((change * (now - st["t"] if st["t"] else 10.0), e, target))
        want.sort(key=lambda w: -w[0])                   # the most out-of-date lights first
        for _, e, (hue, bri) in want:
            if self._tokens < 1.0:
                break
            self._tokens -= 1.0
            data = {"brightness": int(np.clip(round(bri * 255), 1, 255)), "transition": round(pace["gap"], 1)}
            if hue is not None:
                data["rgb_color"] = [int(round(v)) for v in np.clip(hue * 255, 0, 255)]
            self.client.send({"type": "call_service", "domain": "light", "service": "turn_on",
                              "target": {"entity_id": e}, "service_data": data})
            st = self._st[e]
            st["sent"], st["t"] = (hue, bri), now


def _restore_msg(e: str, st: dict) -> dict:
    """Turn a light back to a state read from Home Assistant (when no snapshot scene could be made)."""
    if st.get("state") != "on":
        return {"type": "call_service", "domain": "light", "service": "turn_off", "target": {"entity_id": e}}
    a, data = st.get("attributes", {}), {}
    if a.get("brightness") is not None:
        data["brightness"] = a["brightness"]
    mode = a.get("color_mode")
    if mode == "color_temp" and a.get("color_temp_kelvin"):
        data["color_temp_kelvin"] = a["color_temp_kelvin"]
    elif mode in COLOR_MODES and a.get("hs_color"):
        data["hs_color"] = a["hs_color"]
    return {"type": "call_service", "domain": "light", "service": "turn_on", "target": {"entity_id": e},
            "service_data": data}
