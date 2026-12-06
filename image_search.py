"""
Picture search for the app ("show me a picture of the human brain")
====================================================================
Plain module, same split as web_search.py. backend main.py adds two lines:

    import image_search
    image_search.register(app, _check_app_secret, _usage_identity, _image_prompt_blocked)

How it works
------------
POST /image-search  {"query": "the human brain"}

  1. refuses sexual / graphic queries (the same keyword filter /image uses),
  2. rate-limits per user,
  3. asks Serper (google.serper.dev/images) for Google Image results, using
     the SAME key pool as web_search.py (SERPER_API_KEY / SERPER_API_KEYS),
  4. downloads the best result that really is a picture: public hosts only,
     size-capped, content sniffed (not just trusting the Content-Type),
     falling back to Google's own thumbnail if the original site blocks us,
  5. shrinks it (max 1024 px, JPEG) so chats stay small, and
  6. returns the image bytes, with the page it came from in headers:
        X-Image-Source   page URL (percent-encoded)
        X-Image-Domain   site name, e.g. "en.wikipedia.org"
        X-Image-Title    result title (percent-encoded)

Errors (JSON {"detail": {"error": ..., "request_id": ...}}):
  451 content_policy · 429 image_rate_limited · 404 no_image_found
  503 image_search_not_configured · 502 image_search_unavailable

Optional Render environment variables
-------------------------------------
  IMGSEARCH_CANDIDATES     how many results to try downloading, default 6
  IMGSEARCH_MAX_DOWNLOAD   max bytes downloaded per picture, default 6000000
  IMGSEARCH_MAX_EDGE       longest side after shrinking, default 1024
  IMGSEARCH_RATE_MAX       pictures per user per window, default 20
  IMGSEARCH_RATE_WINDOW_SECS  window length, default 600
Pillow is used for shrinking when it is installed (add `Pillow` to
requirements.txt). Without it only pictures up to ~1.5 MB are returned, as-is.
"""

import asyncio
import io
import ipaddress
import logging
import os
import socket
import time
from typing import Optional
from urllib.parse import urljoin, urlparse, quote

import httpx
from fastapi import Header, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

import web_search          # re-uses its Serper key pool + cool-downs

log = logging.getLogger("wren-backend")

SERPER_IMAGES_URL = "https://google.serper.dev/images"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


CANDIDATES = max(1, min(10, _env_int("IMGSEARCH_CANDIDATES", 6)))
MAX_DOWNLOAD = max(200_000, _env_int("IMGSEARCH_MAX_DOWNLOAD", 6_000_000))
MAX_EDGE = max(256, _env_int("IMGSEARCH_MAX_EDGE", 1024))
RATE_MAX = _env_int("IMGSEARCH_RATE_MAX", 20)
RATE_WINDOW = _env_int("IMGSEARCH_RATE_WINDOW_SECS", 600)
MAX_QUERY_CHARS = 120
MIN_BYTES = 4000                 # smaller than this is an icon / tracking pixel
RAW_FALLBACK_MAX = 1_500_000     # largest picture returned unshrunk (no Pillow)

try:
    from PIL import Image as _PIL
    _PIL.MAX_IMAGE_PIXELS = 40_000_000       # refuse decompression bombs
    HAVE_PIL = True
except Exception:                            # Pillow not installed
    _PIL = None
    HAVE_PIL = False

log.info(f"[startup] /image-search: serper={'on' if web_search.enabled() else 'OFF'}, "
         f"pillow={'yes' if HAVE_PIL else 'NO (large pictures will be skipped)'}, "
         f"candidates={CANDIDATES}, max_edge={MAX_EDGE}")

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; WrenAI/1.0; +https://wrenaiofficial.netlify.app)",
    "Accept": "image/avif,image/webp,image/png,image/jpeg,image/*;q=0.8",
}

_RATE: dict = {}                 # user_key -> recent request timestamps


def _rate_check(user_key: str) -> int:
    """0 if allowed (and recorded), else seconds to wait."""
    now = time.time()
    hits = [t for t in _RATE.get(user_key, []) if now - t < RATE_WINDOW]
    if len(hits) >= RATE_MAX:
        _RATE[user_key] = hits
        return max(1, int(RATE_WINDOW - (now - hits[0])))
    hits.append(now)
    _RATE[user_key] = hits
    if len(_RATE) > 5000:
        for k in [k for k, v in _RATE.items() if not v or now - v[-1] > RATE_WINDOW]:
            _RATE.pop(k, None)
    return 0


# ── Serper ───────────────────────────────────────────────────────────────
async def _serper_images(query: str, rid: str) -> Optional[list]:
    """Google Image results as a list of dicts, [] if none, None if Serper
    failed. Key rotation mirrors web_search.search()."""
    if not web_search.enabled():
        return None
    payload = {"q": query, "num": 10}
    if web_search.SERPER_GL:
        payload["gl"] = web_search.SERPER_GL
    tried: set = set()
    resp = None
    while True:
        key = web_search._next_key(tried)
        if key is None:
            log.error(f"[{rid}] /image-search: no usable Serper key left")
            return None
        tried.add(key)
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8, read=10)) as client:
                resp = await client.post(
                    SERPER_IMAGES_URL,
                    headers={"X-API-KEY": key, "Content-Type": "application/json"},
                    json=payload)
        except httpx.RequestError as e:
            log.error(f"[{rid}] /image-search: serper unreachable: {type(e).__name__}")
            return None
        if resp.status_code == 200:
            break
        body = (resp.text or "")[:200]
        low = body.lower()
        if resp.status_code in (400, 402) and "credit" in low:
            web_search._mark_bad(key, web_search._COOL_CREDITS)
        elif resp.status_code == 429:
            web_search._mark_bad(key, web_search._COOL_RATE)
        elif resp.status_code in (401, 403):
            web_search._mark_bad(key, web_search._COOL_AUTH)
        else:
            log.error(f"[{rid}] /image-search: serper HTTP {resp.status_code}: {body}")
            return None
        log.warning(f"[{rid}] /image-search: serper key HTTP {resp.status_code}, "
                    f"cooling it down and trying the next key: {body}")
    try:
        data = resp.json()
    except ValueError:
        log.error(f"[{rid}] /image-search: serper returned non-JSON")
        return None
    return [r for r in (data.get("images") or []) if isinstance(r, dict)]


# ── Downloading (public hosts only) ──────────────────────────────────────
def _ip_is_public(ip) -> bool:
    return not (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_multicast or ip.is_reserved or ip.is_unspecified)


async def _host_is_public(host: str) -> bool:
    """Never fetch localhost / private-network addresses on a user's behalf."""
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            host, None, type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not infos:
        return False
    for info in infos:
        try:
            if not _ip_is_public(ipaddress.ip_address(info[4][0].split("%")[0])):
                return False
        except ValueError:
            return False
    return True


def _sniff(data: bytes) -> Optional[str]:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"\x89PNG":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] == b"GIF8":
        return "image/gif"
    return None


async def _fetch(client: httpx.AsyncClient, url: str) -> Optional[bytes]:
    """GET an image. Redirects are followed by hand so every hop is checked."""
    cur = url
    for _ in range(4):
        p = urlparse(cur)
        if p.scheme not in ("http", "https") or not p.hostname:
            return None
        if not await _host_is_public(p.hostname):
            return None
        try:
            async with client.stream("GET", cur, headers=_HEADERS) as r:
                if r.status_code in (301, 302, 303, 307, 308):
                    loc = r.headers.get("location")
                    if not loc:
                        return None
                    cur = urljoin(cur, loc)
                    continue
                if r.status_code != 200:
                    return None
                ctype = (r.headers.get("content-type") or "").split(";")[0].strip().lower()
                if ctype and not ctype.startswith("image/"):
                    return None
                if "svg" in ctype:
                    return None
                cl = r.headers.get("content-length", "")
                if cl.isdigit() and int(cl) > MAX_DOWNLOAD:
                    return None
                buf = bytearray()
                async for chunk in r.aiter_bytes():
                    buf += chunk
                    if len(buf) > MAX_DOWNLOAD:
                        return None
                return bytes(buf)
        except (httpx.HTTPError, ValueError):
            return None
    return None


def _shrink(data: bytes):
    """-> (bytes, mime) ready to send, or None if unusable. Runs in a thread."""
    mime = _sniff(data)
    if mime is None or len(data) < MIN_BYTES:
        return None
    if not HAVE_PIL:
        return (data, mime) if len(data) <= RAW_FALLBACK_MAX else None
    try:
        im = _PIL.open(io.BytesIO(data))
        im.seek(0)                                   # first frame of a GIF
        if min(im.size) < 120:
            return None                              # icon / thumbnail strip
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = _PIL.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        im.thumbnail((MAX_EDGE, MAX_EDGE))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=82, optimize=True)
        return out.getvalue(), "image/jpeg"
    except Exception:
        return None


async def _best_picture(results: list, prompt_blocked, rid: str):
    """Walk the results in order and return (bytes, mime, result_dict) for the
    first one that downloads as a real picture, else None."""
    usable = []
    for r in results:
        title = str(r.get("title") or "")
        if title and prompt_blocked(title):          # skip risky-looking results
            continue
        usable.append(r)
    # Prefer reasonably large pictures, but keep Google's order within a group.
    def _big(r):
        try:
            return int(r.get("imageWidth") or 0) >= 300 and int(r.get("imageHeight") or 0) >= 200
        except (TypeError, ValueError):
            return False
    ordered = [r for r in usable if _big(r)] + [r for r in usable if not _big(r)]

    async with httpx.AsyncClient(timeout=httpx.Timeout(6, read=8),
                                 follow_redirects=False) as client:
        for r in ordered[:CANDIDATES]:
            url = r.get("imageUrl")
            if not url:
                continue
            raw = await _fetch(client, str(url))
            out = await asyncio.to_thread(_shrink, raw) if raw else None
            if out:
                return out[0], out[1], r
        # Original sites often block hot-linking: Google's own thumbnail of the
        # same picture is smaller but reliably downloadable.
        for r in ordered[:3]:
            url = r.get("thumbnailUrl")
            if not url:
                continue
            raw = await _fetch(client, str(url))
            out = await asyncio.to_thread(_shrink, raw) if raw else None
            if out:
                log.info(f"[{rid}] /image-search: used thumbnail fallback")
                return out[0], out[1], r
    return None


# ── Route ────────────────────────────────────────────────────────────────
class ImageSearchRequest(BaseModel):
    query: str


def register(app, check_app_secret, usage_identity, prompt_blocked):
    """Adds POST /image-search to the FastAPI app. The three callables are
    backend main.py's own helpers, passed in so this module never has to
    import main.py."""

    @app.post("/image-search")
    async def image_search_route(
        body: ImageSearchRequest,
        req: Request,
        x_app_secret: str = Header(default=""),
        x_auth_token: str = Header(default=""),
        x_user_email: str = Header(default=""),
        x_device_id: str = Header(default=""),
    ):
        rid = req.state.rid
        check_app_secret(x_app_secret, rid)

        query = " ".join((body.query or "").split())[:MAX_QUERY_CHARS].strip()
        if not query:
            raise HTTPException(status_code=400,
                                detail={"error": "empty_query", "request_id": rid})
        if prompt_blocked(query):
            log.info(f"[{rid}] /image-search: refused by keyword filter (len={len(query)})")
            raise HTTPException(status_code=451,
                                detail={"error": "content_policy", "request_id": rid})
        if not web_search.enabled():
            log.error(f"[{rid}] /image-search: no Serper key configured")
            raise HTTPException(status_code=503,
                                detail={"error": "image_search_not_configured",
                                        "request_id": rid})

        user_key, _email, _prem = await usage_identity(
            x_user_email, x_auth_token, x_device_id, rid)
        wait = _rate_check(user_key)
        if wait:
            log.info(f"[{rid}] /image-search: {user_key} rate limited, retry in {wait}s")
            raise HTTPException(status_code=429,
                                detail={"error": "image_rate_limited", "retry_after": wait,
                                        "request_id": rid},
                                headers={"Retry-After": str(wait)})

        results = await _serper_images(query, rid)
        if results is None:
            raise HTTPException(status_code=502,
                                detail={"error": "image_search_unavailable",
                                        "request_id": rid})
        found = await _best_picture(results, prompt_blocked, rid) if results else None
        log.info(f"[{rid}] /image-search: q_len={len(query)} results={len(results)} "
                 f"picture={'yes' if found else 'no'}")
        if not found:
            raise HTTPException(status_code=404,
                                detail={"error": "no_image_found", "request_id": rid})

        data, mime, r = found
        link = str(r.get("link") or "")
        domain = str(r.get("domain") or r.get("source") or urlparse(link).hostname or "")
        headers = {
            "Cache-Control": "no-store",
            "X-Image-Source": quote(link, safe=":/?&=#%@+~-._") if link.startswith("http") else "",
            "X-Image-Domain": quote(domain[:80], safe=".-"),
            "X-Image-Title": quote(str(r.get("title") or "")[:120]),
        }
        return Response(content=data, media_type=mime, headers=headers)
