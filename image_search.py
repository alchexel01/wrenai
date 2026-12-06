"""
Picture search for the app ("show me a picture of the human brain")
====================================================================
Plain module, same split as web_search.py. backend main.py adds two lines:

    import image_search
    image_search.register(app, _check_app_secret, _usage_identity, _image_prompt_blocked)

How it works
------------
POST /image-search  {"query": "the human brain"}

  1. refuses sexual / graphic queries (the same keyword filter /image uses,
     plus a stricter server-side one in this file),
  1b. (optional, OFF by default) EDUCATIONAL-QUERIES-ONLY: set
     IMGSEARCH_EDU_ONLY=1 to refuse every query that is not clearly a school
     topic. Costs no Serper credit,
  2. rate-limits per user,
  3. asks Serper (google.serper.dev/images) for Google Image results, using
     the SAME key pool as web_search.py (SERPER_API_KEY / SERPER_API_KEYS),
  4. keeps only results whose page is on a short, hand-picked list of study
     sites (Khan Academy, OpenStax, LibreTexts, CK-12, NASA ...). Open-upload
     sites (Wikimedia Commons, Wikipedia) and broad .edu / .gov rules are NOT
     used. Drops any result whose title / URL looks adult, then downloads the
     best one that really is a picture: public hosts only,
     size-capped, content sniffed (not just trusting the Content-Type),
     falling back to Google's own thumbnail if the original site blocks us,
  5. shrinks it (max 1024 px, JPEG) so chats stay small, and
  6. returns the image bytes, with the page it came from in headers:
        X-Image-Source   page URL (percent-encoded)
        X-Image-Domain   site name, e.g. "en.wikipedia.org"
        X-Image-Title    result title (percent-encoded)

Errors (JSON {"detail": {"error": ..., "request_id": ...}}):
  451 content_policy · 451 not_educational · 429 image_rate_limited
  404 no_image_found
  503 image_search_not_configured · 502 image_search_unavailable

Optional Render environment variables
-------------------------------------
  IMGSEARCH_CANDIDATES     how many results to try downloading, default 6
  IMGSEARCH_MAX_DOWNLOAD   max bytes downloaded per picture, default 6000000
  IMGSEARCH_MAX_EDGE       longest side after shrinking, default 1024
  IMGSEARCH_RATE_MAX       pictures per user per window, default 20
  IMGSEARCH_RATE_WINDOW_SECS  window length, default 600
Educational lock-down variables
  IMGSEARCH_EDU_ONLY          default 0 (off): set 1 to refuse non-educational queries
  IMGSEARCH_EDU_DOMAINS_ONLY  default 1: only return pictures from educational sites
  IMGSEARCH_SITE_BIAS         default 1: ask Google for educational sites first
                              (falls back to a plain search if that finds nothing)
  IMGSEARCH_MAX_WORDS         longest allowed query, default 8 words
  IMGSEARCH_EXTRA_TERMS       comma-separated extra educational words to allow
  IMGSEARCH_EXTRA_DOMAINS     comma-separated extra domains to allow (vet them first:
                              no user uploads, no image-sharing sites)
Pillow is used for shrinking when it is installed (add `Pillow` to
requirements.txt). Without it only pictures up to ~1.5 MB are returned, as-is.
"""

import asyncio
import io
import ipaddress
import logging
import os
import re
import socket
import time
import unicodedata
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

# ── Educational lock-down layer ──────────────────────────────────────────
def _env_list(name: str) -> list:
    return [x.strip().lower() for x in os.environ.get(name, "").split(",") if x.strip()]


EDU_ONLY = os.environ.get("IMGSEARCH_EDU_ONLY", "0").strip() == "1"
EDU_DOMAINS_ONLY = os.environ.get("IMGSEARCH_EDU_DOMAINS_ONLY", "1").strip() != "0"
SITE_BIAS = os.environ.get("IMGSEARCH_SITE_BIAS", "1").strip() != "0"
MAX_WORDS = max(2, min(20, _env_int("IMGSEARCH_MAX_WORDS", 8)))
EXTRA_TERMS = _env_list("IMGSEARCH_EXTRA_TERMS")
EXTRA_DOMAINS = _env_list("IMGSEARCH_EXTRA_DOMAINS")

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
                       "7": "t", "@": "a", "$": "s", "!": "i"})


def _plain(text: str) -> str:
    """Lower-case, no accents, "newton's" -> "newton"."""
    t = (text or "").lower()
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    return re.sub(r"[\u2019']s\b", "", t)


def _norm(text: str) -> str:
    """Also undoes l33t / spaced / stretched spelling ("n.u.d.e", "s3xy")."""
    t = _plain(text).translate(_LEET)
    t = re.sub(r"\b(?:[a-z][\s._\-*]){2,}[a-z]\b",
               lambda m: re.sub(r"[\s._\-*]", "", m.group(0)), t)
    return re.sub(r"([a-z])\1{2,}", r"\1", t)


# 1) Things that are never acceptable (checked on query, title, site, URLs).
_STRICT = re.compile(
    r"\b(?:bikini(?!\s+atoll)\w*|swimsuit\w*|swimwear|lingerie|underwear|panties|"
    r"cleavage|sexy|sexting|seductive|busty|booty|twerk\w*|strip\s*club|"
    r"bras?(?![\s-]*ket)|brassieres?|fishnets?|garters?|thigh[\s-]*highs?|"
    r"prostitut\w*|playboy|milf|dildo\w*|vibrator\w*|blowjob|handjob|bondage|"
    r"incest\w*|pedo\w*|nudes?|nudity|naked|topless|nsfw|porn\w*|xxx|hentai|rule34|"
    r"onlyfans|fap\w*|"
    r"sex\s*(?:video|tape|chat|cam|story|stories|pic|pics|photo|photos|image|images|picture|pictures|scene|act|toy)s?|"
    r"hot\s+(?:girls?|women|babes?)|adult\s+(?:content|video|film)s?|"
    r"gore|gory|beheading|dismember\w*|mutilat\w*|bloodbath|snuff)\b")

_ADULT_TOKENS = (
    "porn", "xxx", "hentai", "onlyfans", "fansly", "xvideos", "xnxx", "xhamster",
    "redtube", "youporn", "chaturbate", "stripchat", "livejasmin", "camsoda",
    "spankbang", "eporner", "tnaflix", "brazzers", "erome", "rule34", "e621",
    "nhentai", "fapello", "thothub", "motherless", "nsfw", "playboy",
)

# 2) People / poses / lifestyle words: refused even next to a school word, so
#    "a woman sitting" or "a hungry man" can never sneak through as "biology".
_PEOPLE = re.compile(
    r"\b(?:man|men|woman|women|girls?|boys?|lady|ladies|guys?|gentlem[ae]n|bride|"
    r"groom|couples?|selfies?|sitting|standing|posing|lying|kneeling|hungry|"
    r"starving|drunk|dancing|kissing|hugging|smoking)\b")

# 3) The allow-list: a query must name a school topic or ask for a diagram.
_EDU_PARTS = [
    # -- general "this is a study picture" words
    r"diagrams?", r"labell?ed", r"cross[\s-]*section", r"infographics?",
    r"(?:structure|parts|anatomy|stages|process|classification|components|functions?)\s+of",
    r"flow\s*charts?", r"parts\s+of\s+speech", r"figures?\s+of\s+speech", r"first\s+aid",
    r"technical\s+drawing", r"orthographic", r"isometric\s+drawing",
    # -- biology
    r"biolog\w*", r"cells?", r"nucle(?:us|i|ar)", r"mitochondri\w*", r"chloroplasts?",
    r"ribosomes?", r"organelles?", r"cell\s+membrane", r"photosynthesis", r"respiration",
    r"osmosis", r"diffusion", r"mitosis", r"meiosis", r"dna", r"rna", r"genes?",
    r"genetic\w*", r"chromosomes?", r"enzymes?", r"proteins?", r"tissues?", r"anatom\w*",
    r"physiology", r"skeleton", r"skeletal", r"bones?", r"muscles?", r"heart", r"lungs?",
    r"kidneys?", r"liver", r"brain", r"neurons?", r"nervous\s+system", r"digestive",
    r"digestion", r"circulatory", r"respiratory", r"excretory", r"endocrine",
    r"immune\s+system", r"human\s+(?:body|eye|ear|skin|heart|brain)",
    r"reproductive\s+system", r"bacteria", r"viruses", r"virus", r"fungi", r"fungus",
    r"protozoa\w*", r"amoeba", r"algae", r"plants?", r"leaf", r"leaves",
    r"roots?\s+(?:system|structure)", r"flowers?", r"seeds?", r"germination",
    r"pollination", r"fertili[sz]ation", r"ecosystems?", r"food\s+(?:chain|web|pyramid|groups?)",
    r"habitats?", r"biodiversity", r"evolution", r"natural\s+selection", r"taxonomy",
    r"vertebrates?", r"invertebrates?", r"mammals?", r"reptiles?", r"amphibians?",
    r"insects?", r"life\s*cycles?", r"metamorphosis",
    r"blood\s+(?:cells?|vessels?|circulation|groups?)", r"balanced\s+diet", r"vitamins?",
    r"carbohydrates?", r"lipids?", r"malaria", r"plasmodium", r"anopheles", r"vaccin\w*",
    r"antibod\w*",
    # -- chemistry
    r"chemi\w*", r"atoms?", r"atomic", r"molecul\w*", r"elements?", r"periodic\s+table",
    r"compounds?", r"mixtures?", r"ions?", r"ionic", r"covalent", r"reactions?", r"acids?",
    r"alkalis?", r"alkaline", r"titration", r"electrolysis", r"oxidation", r"redox",
    r"catalysts?", r"electrons?", r"protons?", r"neutrons?", r"isotopes?", r"orbitals?",
    r"valen\w*", r"hydrocarbons?", r"alkan\w*", r"alkene\w*", r"alkyne\w*", r"polymers?",
    r"functional\s+groups?", r"laborator\w*", r"lab\s+apparatus", r"beakers?", r"burette",
    r"pipette", r"bunsen", r"test\s+tubes?", r"distillation", r"filtration",
    r"chromatography", r"states?\s+of\s+matter", r"gas\s+laws?", r"h2o", r"co2",
    r"ph\s+scale", r"crystal\s+(?:structure|lattice)",
    # -- physics / space
    r"physics", r"forces?", r"motion", r"velocity", r"acceleration", r"gravity",
    r"gravitational", r"newton", r"energy", r"momentum", r"circuits?", r"resistors?",
    r"capacitors?", r"electric\w*", r"voltage", r"ohm", r"magnet\w*",
    r"(?:sound|light|water|transverse|longitudinal|electromagnetic)\s+waves?", r"optics",
    r"lens(?:es)?", r"(?:concave|convex|plane)\s+mirrors?", r"refraction", r"reflection",
    r"diffraction", r"prisms?", r"spectrum", r"thermodynamic\w*", r"heat\s+transfer",
    r"pressure", r"density", r"levers?", r"pulleys?", r"simple\s+machines?", r"pendulum",
    r"projectile", r"nuclear\s+(?:fission|fusion|energy|reactor)", r"radioactiv\w*",
    r"solar\s+system", r"planets?", r"moon\s+phases?", r"phases\s+of\s+the\s+moon",
    r"eclipses?", r"galax\w*", r"big\s+bang", r"telescopes?",
    r"step[\s-]*(?:up|down)\s+transformers?",
    # -- mathematics
    r"mathematic\w*", r"maths?", r"geometr\w*", r"graphs?", r"number\s+line", r"fractions?",
    r"triangles?", r"circles?", r"quadratic", r"polynomials?", r"trigonometr\w*", r"sine",
    r"cosine", r"tangents?", r"pythagor\w*", r"algebra\w*", r"calculus", r"venn",
    r"(?:bar|pie|line)\s+(?:chart|graph)s?", r"histograms?", r"probability", r"statistics",
    r"matrix", r"matrices", r"vectors?", r"angles?", r"polygons?", r"parallelograms?",
    r"rhombus", r"trapezi\w*", r"cuboids?", r"cylinders?", r"spheres?", r"cones?",
    r"equations?", r"formulas?", r"formulae",
    # -- geography / earth science
    r"geograph\w*", r"maps?\s+of", r"(?:world|political|physical|relief|climate|vegetation|historical)\s+maps?",
    r"continents?", r"latitudes?", r"longitudes?", r"climate", r"rainfall",
    r"weather\s+(?:map|chart|symbols|instruments?)", r"water\s+cycle", r"rock\s+cycle",
    r"igneous", r"sedimentary", r"metamorphic", r"volcano(?:es)?", r"earthquakes?",
    r"tectonic\w*", r"layers\s+of\s+the\s+earth", r"erosion",
    r"river\s+(?:basin|system|profile|course)", r"atmosphere", r"greenhouse\s+effect",
    r"ozone", r"soil\s+(?:profile|types?|horizons?|erosion)",
    r"population\s+(?:pyramid|density|distribution)", r"contour\s+lines?", r"flag\s+of",
    r"coat\s+of\s+arms",
    # -- history / government
    r"history\s+of", r"historical", r"ancient", r"empires?", r"civili[sz]ations?",
    r"timeline", r"treat(?:y|ies)", r"colonial\w*", r"constitution\w*", r"parliament",
    r"(?:arms|branches)\s+of\s+government", r"separation\s+of\s+powers",
    # -- economics / commerce / accounting
    r"econom\w*", r"supply\s+and\s+demand", r"demand\s+(?:and\s+supply|curve)", r"supply\s+curve",
    r"circular\s+flow", r"production\s+possibility", r"inflation", r"gdp",
    r"balance\s+sheet", r"trial\s+balance", r"ledger", r"income\s+statement",
    r"double\s+entry", r"accounting", r"market\s+structures?",
    # -- computer science / ICT
    r"computer\s+(?:hardware|software|network\w*|architecture|components?|parts|science|memory)",
    r"motherboard", r"cpu", r"input\s+devices?", r"output\s+devices?", r"algorithms?",
    r"network\s+topolog\w*", r"binary", r"logic\s+gates?", r"databases?",
    r"operating\s+systems?", r"programming",
    # -- agricultural science
    r"agricultur\w*", r"crops?", r"livestock", r"(?:farm|garden)\s+(?:tools?|implements?)",
    r"irrigation", r"aquaculture", r"fish\s+farming", r"poultry",
]
_EDU = re.compile(r"\b(?:" + "|".join(_EDU_PARTS) + r")\b")
_EDU_EXTRA = (re.compile(r"\b(?:" + "|".join(re.escape(x) for x in EXTRA_TERMS) + r")\b")
              if EXTRA_TERMS else None)


def _strict_blocked(text: str) -> bool:
    return bool(text) and bool(_STRICT.search(_norm(text)))


def _is_educational(query: str) -> bool:
    """True only for a short query that names a school topic / asks for a
    diagram, and mentions no person / pose / lifestyle word."""
    if not EDU_ONLY:
        return True
    t = _plain(query)
    if len(t.split()) > MAX_WORDS:
        return False
    if _PEOPLE.search(t):
        return False
    return bool(_EDU.search(t) or (_EDU_EXTRA and _EDU_EXTRA.search(t)))


# 4) Results must come from educational sites.
# Hand-picked publishers of curated study material. NOT included on purpose:
# Wikimedia Commons / Wikipedia (anyone can upload), Britannica (art-history
# nudes), oercommons / geogebra (user content), and any .edu / .ac / .gov
# wildcard (student and staff pages, galleries).
_EDU_HOSTS = (
    "khanacademy.org", "openstax.org", "libretexts.org", "ck12.org",
    "mathsisfun.com", "physicsclassroom.com", "biologyonline.com",
    "geeksforgeeks.org", "byjus.com", "vedantu.com", "toppr.com", "teachoo.com",
    "embibe.com", "nasa.gov", "noaa.gov", "usgs.gov", "ptable.com", "rcsb.org",
    "myschool.ng", "classnotes.ng", "nigerianscholars.com",
) + tuple(EXTRA_DOMAINS)
# Sites named in the "ask Google for these first" query (kept short).
_BIAS_SITES = _EDU_HOSTS[:12]


def _edu_host(host: str) -> bool:
    h = (host or "").lower().strip(".")
    if not h:
        return False
    return any(h == d or h.endswith("." + d) for d in _EDU_HOSTS)


def _result_domain_ok(r: dict) -> bool:
    if not EDU_DOMAINS_ONLY:
        return True
    host = urlparse(str(r.get("link") or "")).hostname or str(r.get("domain") or "")
    return _edu_host(host)


def _url_blocked(url: str) -> bool:
    low = (url or "").lower()
    if any(tok in low for tok in _ADULT_TOKENS):
        return True
    return _strict_blocked(re.sub(r"[/_\-.?=&%+]", " ", low))


def _result_blocked(r: dict, prompt_blocked) -> bool:
    """True if a Google result looks unsuitable from its text alone."""
    title = str(r.get("title") or "")
    if title and (prompt_blocked(title) or _strict_blocked(title)):
        return True
    for f in ("source", "domain"):
        v = str(r.get(f) or "")
        if v and (_strict_blocked(v) or _url_blocked(v)):
            return True
    for f in ("link", "imageUrl", "thumbnailUrl"):
        v = str(r.get(f) or "")
        if v and _url_blocked(v):
            return True
    return False


def _biased_query(q: str) -> str:
    return f"{q} (" + " OR ".join(f"site:{d}" for d in _BIAS_SITES) + ")"


log.info(f"[startup] /image-search: serper={'on' if web_search.enabled() else 'OFF'}, "
         f"pillow={'yes' if HAVE_PIL else 'NO (large pictures will be skipped)'}, "
         f"candidates={CANDIDATES}, max_edge={MAX_EDGE}, "
         f"edu_only={EDU_ONLY}, edu_domains_only={EDU_DOMAINS_ONLY}, site_bias={SITE_BIAS}")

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


async def _best_picture(results: list, prompt_blocked, rid: str, stats: Optional[dict] = None):
    """Walk the results in order and return (bytes, mime, result_dict) for the
    first one that downloads as a real picture, else None."""
    usable = []
    stats = stats if stats is not None else {}
    stats["text_blocked"] = stats["off_domain"] = 0
    for r in results:
        if _result_blocked(r, prompt_blocked):       # risky-looking title / site / URL
            stats["text_blocked"] += 1
            continue
        if not _result_domain_ok(r):                 # not an educational site
            stats["off_domain"] += 1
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
        if prompt_blocked(query) or _strict_blocked(query):
            log.info(f"[{rid}] /image-search: refused by keyword filter (len={len(query)})")
            raise HTTPException(status_code=451,
                                detail={"error": "content_policy", "request_id": rid})
        if not _is_educational(query):
            log.info(f"[{rid}] /image-search: refused, not educational (len={len(query)})")
            raise HTTPException(status_code=451,
                                detail={"error": "not_educational", "request_id": rid})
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

        results = await _serper_images(_biased_query(query) if SITE_BIAS else query, rid)
        if SITE_BIAS and results == []:
            results = await _serper_images(query, rid)   # site-biased search found nothing
        if results is None:
            raise HTTPException(status_code=502,
                                detail={"error": "image_search_unavailable",
                                        "request_id": rid})
        stats: dict = {}
        found = await _best_picture(results, prompt_blocked, rid, stats) if results else None
        log.info(f"[{rid}] /image-search: q_len={len(query)} results={len(results)} "
                 f"text_blocked={stats.get('text_blocked', 0)} "
                 f"off_domain={stats.get('off_domain', 0)} "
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
