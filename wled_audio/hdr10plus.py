"""Optional NVIDIA HDR10+ Gaming output for one fullscreen Windows display.

The renderer still presents linear scRGB. The driver handles HDMI signalling
while RAVE does source-side tone mapping in the final pass.
"""
from __future__ import annotations

import ctypes as c
import logging
import sys

HDR10, GAMING = 1, 2
_U32 = c.c_uint32
_PTR = c.POINTER(_U32)


class _NvDisplay:
    """Small binding to NVIDIA/nvapi's nvapi_interface.h and nvapi.h."""

    def __init__(self, name):
        # Load the system driver only, never a DLL from the working directory.
        dll = "nvapi64.dll" if c.sizeof(c.c_void_p) == 8 else "nvapi.dll"
        self.lib = c.CDLL(dll, winmode=0x800)
        query = self.lib.nvapi_QueryInterface
        query.argtypes, query.restype = [_U32], c.c_void_p

        def bind(number, *args):
            address = query(number)
            if not address:
                raise OSError("NVAPI function unavailable")
            return c.CFUNCTYPE(c.c_int, *args)(address)

        self.close = bind(0xd22bdd7e)                              # NvAPI_Unload
        self._check(bind(0x0150e828)())                            # NvAPI_Initialize
        try:
            lookup = bind(0xae457190, c.c_char_p, _PTR)            # GetDisplayIdByDisplayName
            self.id = _U32()
            self._check(lookup(name.encode("ascii"), c.byref(self.id)))
            self._get = bind(0x81fed88d, _U32, _PTR)               # Disp_GetOutputMode
            self._set = bind(0x98e7661a, _U32, _PTR)               # Disp_SetOutputMode
            self._tone = bind(0xfbd36e71, _U32, _PTR)              # Disp_GetHdrToneMapping
            # NV_HDR_CAPABILITIES_V3 is 64 bytes. Bit 7 is source-side
            # Gaming support. Bit 6 alone only indicates sink-side HDR10+.
            caps = (_U32 * 16)()
            caps[0] = (3 << 16) | c.sizeof(caps)
            self._check(bind(0x84f2a8df, _U32, _PTR)(self.id, caps))
            self.supported = bool(caps[1] & (1 << 7))
        except Exception:
            self.close()
            raise

    @staticmethod
    def _check(status):
        if status:
            raise OSError(f"NVAPI status {status}")

    def _read(self, getter):
        value = _U32()
        self._check(getter(self.id, c.byref(value)))
        return value.value

    def mode(self):
        return self._read(self._get)

    def app_tonemapping(self):
        return self._read(self._tone) == 0  # NV_HDR_TONEMAPPING_APP

    def set_mode(self, mode):
        value = _U32(mode)
        self._check(self._set(self.id, c.byref(value)))
        return value.value  # in/out parameter returns the previous OS mode


class GamingOutput:
    """Balance each successful override, including failed readback and device loss."""

    def __init__(self):
        self.active = False
        self._display = None
        self._previous = None

    def start(self, name):
        self.stop()
        if sys.platform != "win32":
            return
        try:
            d = self._display = _NvDisplay(name)
            if not d.supported or not d.app_tonemapping():
                self.stop()
                return
            if d.mode() == HDR10:
                self._previous = d.set_mode(GAMING)
            self.verify()
        except (OSError, AttributeError):
            # Missing/older drivers, non-NVIDIA outputs and busy displays
            # all keep using the normal Windows HDR path.
            logging.debug("HDR10+ Gaming unavailable on %s", name, exc_info=True)
            self.stop()

    def verify(self):
        d = self._display
        if d is None:
            return
        try:
            self.active = d.mode() == GAMING and d.app_tonemapping()
        except OSError:
            self.active = False
        if not self.active:
            self.stop()

    def stop(self):
        d, self._display = self._display, None
        previous, self._previous = self._previous, None
        self.active = False
        if d is None:
            return
        try:
            if previous is not None:
                try:
                    current = d.mode()
                except OSError:
                    current = GAMING  # still attempt rollback if readback failed
                if current == GAMING:
                    try:
                        d.set_mode(previous)
                    except OSError:
                        # The display may still be transitioning after a fast exit.
                        if d.mode() == GAMING:
                            d.set_mode(previous)
        except OSError:
            logging.warning("Could not restore the previous HDR mode", exc_info=True)
        finally:
            d.close()
