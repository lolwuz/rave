"""Verified HTTPS downloads for models and RAVE releases."""
from __future__ import annotations

import hashlib
import ssl
import urllib.request
from functools import lru_cache
from pathlib import Path

import certifi

from . import __version__


class _HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise OSError("Refused an insecure download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@lru_cache(maxsize=1)
def tls_context():
    # Keep Windows' trusted roots, including local ones. A fresh Windows profile
    # may not have fetched all the public roots used by the model hosts yet.
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context


def open_https(url: str, timeout=30):
    if not url.startswith("https://"):
        raise ValueError("Downloads require HTTPS")
    opener = urllib.request.build_opener(_HTTPSOnly(), urllib.request.HTTPSHandler(context=tls_context()))
    req = urllib.request.Request(url, headers={"User-Agent": f"RAVE/{__version__}"})
    try:
        return opener.open(req, timeout=timeout)
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise OSError("Can't verify the server certificate. Check the PC clock and network.") from exc
        raise


def download(url, destination, progress=None, *, size=None, sha256=None):
    """Only replace the destination once the entire file has arrived and passed validation."""
    path = Path(destination)
    part = path.with_name(path.name + ".part")
    digest = hashlib.sha256() if sha256 else None
    try:
        with open_https(url) as response, part.open("wb") as out:
            if response.status != 200:
                raise OSError("Expected a complete download")
            total = size or int(response.headers.get("Content-Length", 0))
            received = 0
            while chunk := response.read(256 * 1024):
                received += len(chunk)
                if total and received > total:
                    raise OSError("Download larger than expected")
                out.write(chunk)
                if digest:
                    digest.update(chunk)
                if progress and total:
                    progress(received / total)
            if not received or (total and received != total):
                raise OSError("Incomplete download. Please retry.")
            if digest and digest.hexdigest() != sha256:
                raise OSError("Installer checksum mismatch. Please retry.")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
