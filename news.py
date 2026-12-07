"""
Wren News and Updates - the folder IS the catalog
==============================================
No admin page, no database. To post a news item: create a text file in
the news/ folder of the GitHub repo and commit it. Render
auto-deploys the commit (same as syllabus_data/ and textbooks/), and the
app shows the new item the next time the News and Updates screen opens.

    news/
      Undergraduate/
        2026-10-16 - Exam Timetable Released.txt
      Postgraduate/
        JAMB Registration Update.txt
      Anything.txt                      <- no folder is fine too

HOW A FILE IS READ
------------------
  * Title     = the file name (minus .txt/.md and an optional date prefix).
  * Category  = the folder it sits in ('' if directly in news/).
  * Body      = the file's text, exactly as you wrote it (links are tidied,
                see LINKS below).
  * Date      = used to sort newest-first and shown in the app as "Posted
                16 Oct 2026, 2:30 PM". Taken from, in order:
                a "Date:" line at the top of the file, a
                "YYYY-MM-DD - " prefix in the file name, else the time the
                file was last committed in git (when the server has the
                git history), else the file's modified time (which on
                Render is the deploy time - so add a Date line).

                The Date line can carry a time (24-hour, Nigeria time):
                    Date: 2026-10-16 14:30
                With only a day (Date: 2026-10-16) the app shows the date
                and no time. Two items posted on the same day are ordered
                by their times, so add the time when you post several in
                one day.

OPTIONAL HEADER LINES (at the very top of the file, before the text):
    Title: Custom title that overrides the file name
    Link: https://where-to-apply.example
    Date: 2026-10-16 14:30
(then a blank line, then the news text)

LINKS (so they are clickable in the app)
----------------------------------------
The app turns every full http(s):// address in the body into a tappable
link, and shows a "Full story" button when the item has a link. To make
sure that always works, this module cleans links before sending them:
  * "Link:" may be https://..., www.site.com, site.com/page, <https://...>
    or [text](https://...) - it is always sent as a full https:// address.
  * In the body, [text](https://...) becomes "text: https://...",
    <https://...> becomes https://..., and bare www.site.com becomes
    https://www.site.com.
  * With no "Link:" line, the first address found in the body is used.
  * If the link is not already written in the body, a
    "Read more: <link>" line is added at the end so it can be tapped
    there too (set APPEND_LINK_TO_BODY = False to turn this off).

SKIPPED: empty files, files whose name starts with "_" or "." (use
"_draft.txt" to keep a draft in the repo without publishing it), and
README files.

This module is plain Python - main.py owns the routes, request logging
(rid) and the shared _check_app_secret() gate, same split as
textbooks_api.py / rag_engine.py.
"""

import os
import re
import hashlib
import logging
import subprocess
import datetime as dt
from pathlib import Path
from typing import Optional, List

from fastapi import HTTPException
from pydantic import BaseModel

log = logging.getLogger("wren-backend")

NEWS_DIR = Path(os.environ.get(
    "NEWS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "news"),
)).resolve()
NEWS_DIR.mkdir(parents=True, exist_ok=True)

# Add "Read more: <link>" to the end of the body when the link isn't
# already written somewhere in the text.
APPEND_LINK_TO_BODY = True

# Times typed in a "Date:" line are read as this timezone (Nigeria = UTC+1,
# no daylight saving). Override with the NEWS_TZ_OFFSET_HOURS env var.
try:
    _TZ = dt.timezone(dt.timedelta(hours=float(os.environ.get("NEWS_TZ_OFFSET_HOURS", "1"))))
except Exception:
    _TZ = dt.timezone(dt.timedelta(hours=1))

_EXTS = {".txt", ".md"}
_HEADER_RE = re.compile(r"^\s*(title|link|date)\s*:\s*(.*?)\s*$", re.I)
_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\s*[-_ ]\s*(.+)$")
# 2026-10-16   |   2026-10-16 14:30   |   2026-10-16T14:30
_WHEN_RE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})(?:[T ]+(\d{1,2}):(\d{2}))?")

# ── link helpers ─────────────────────────────────────────────────────────
_MD_LINK_RE = re.compile(r"\[([^\]\n]*)\]\(\s*(https?://[^)\s]+)\s*\)", re.I)
_ANGLE_URL_RE = re.compile(r"<\s*(https?://[^>\s]+)\s*>", re.I)
_BARE_WWW_RE = re.compile(r"(?<![\w/@.:=-])(www\.[^\s<>\"'\[\]]+)", re.I)
_URL_RE = re.compile(r"https?://[^\s<>\"'\[\]]+", re.I)
_BARE_DOMAIN_RE = re.compile(r"^[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+(/\S*)?$")
_TRAIL_PUNCT = ".,;:!?)"


def _md_link_sub(m):
    label, url = m.group(1).strip(), m.group(2)
    if not label or label.lower().startswith(("http://", "https://", "www.")):
        return url
    return f"{label}: {url}"


def _tidy_body_links(text: str) -> str:
    """Rewrites link styles the app can't tap into plain full addresses."""
    text = _MD_LINK_RE.sub(_md_link_sub, text)
    text = _ANGLE_URL_RE.sub(lambda m: m.group(1), text)
    text = _BARE_WWW_RE.sub(lambda m: "https://" + m.group(1), text)
    return text


def _normalize_link(raw: str) -> Optional[str]:
    """Turns whatever was typed after 'Link:' into a full https address,
    or None if it doesn't look like a link at all."""
    s = (raw or "").strip()
    if not s:
        return None
    m = _MD_LINK_RE.search(s)
    if m:
        s = m.group(2)
    s = s.strip("<> \t")
    s = s.split()[0] if s.split() else ""
    if not s:
        return None
    low = s.lower()
    if low.startswith(("http://", "https://")):
        pass
    elif low.startswith("www.") or _BARE_DOMAIN_RE.match(s):
        s = "https://" + s
    else:
        return None
    return s.rstrip(_TRAIL_PUNCT) or None


class NewsItem(BaseModel):
    id: str
    title: str
    body: str
    link: Optional[str] = None
    category: str = ""
    created_at: str
    # True when created_at carries a real time of day (a "Date: ... 14:30"
    # line or a git commit time), so the app knows whether to show a time.
    time_known: bool = False


class NewsListResponse(BaseModel):
    news: List[NewsItem]


def _item_id(rel_path: Path) -> str:
    return hashlib.sha1(rel_path.as_posix().encode("utf-8")).hexdigest()[:16]


def _parse_when(s):
    """'2026-10-16' or '2026-10-16 14:30' -> (aware datetime, has_time),
    or (None, False) when it isn't a date."""
    m = _WHEN_RE.match(s or "")
    if not m:
        return None, False
    try:
        d = dt.datetime.strptime(m.group(1), "%Y-%m-%d")
        if m.group(2) is not None:
            d = d.replace(hour=int(m.group(2)), minute=int(m.group(3)))
            return d.replace(tzinfo=_TZ), True
        # Day only: noon, so the shown date can't slip a day in another timezone.
        return d.replace(hour=12, tzinfo=_TZ), False
    except ValueError:
        return None, False


# ── git commit time (the real "posted" moment when no Date line is given) ──
_GIT_CACHE = {}
_GIT_OK = {}


def _git_usable(folder: Path) -> bool:
    """True when `folder` is inside a git checkout with full history. A
    shallow clone (Render's default) gives every file the same commit
    time, which would be no better than the deploy time."""
    key = str(folder)
    if key not in _GIT_OK:
        ok = False
        try:
            r = subprocess.run(
                ["git", "rev-parse", "--is-shallow-repository"],
                cwd=key, capture_output=True, text=True, timeout=3)
            ok = (r.returncode == 0 and r.stdout.strip() == "false")
        except Exception:
            ok = False
        _GIT_OK[key] = ok
    return _GIT_OK[key]


def _git_time(path: Path):
    try:
        key = (str(path), path.stat().st_mtime_ns)
        if key in _GIT_CACHE:
            return _GIT_CACHE[key]
        val = None
        if _git_usable(path.parent):
            r = subprocess.run(
                ["git", "log", "-1", "--format=%cI", "--", path.name],
                cwd=str(path.parent), capture_output=True, text=True, timeout=3)
            out = (r.stdout or "").strip()
            if r.returncode == 0 and out:
                val = dt.datetime.fromisoformat(out)
        _GIT_CACHE[key] = val
        return val
    except Exception:
        return None


def _read_item(path: Path):
    """Returns a NewsItem for one file, or None to skip it."""
    rel = path.relative_to(NEWS_DIR)
    name = path.name
    if (path.suffix.lower() not in _EXTS or name.startswith(("_", "."))
            or path.stem.lower().startswith("readme")):
        return None
    try:
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
    except Exception as e:
        log.warning(f"[news] could not read {rel}: {e}")
        return None

    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    meta = {}
    while i < len(lines):
        m = _HEADER_RE.match(lines[i])
        if not m:
            break
        meta[m.group(1).lower()] = m.group(2)
        i += 1
    body = "\n".join(lines[i:]).strip()
    if not body:
        return None
    body = _tidy_body_links(body)

    stem = path.stem
    prefix_date = None
    pm = _DATE_PREFIX_RE.match(stem)
    if pm and _parse_when(pm.group(1))[0]:
        prefix_date, stem = pm.group(1), pm.group(2)
    title = (meta.get("title") or "").strip() or stem.replace("_", " ").strip() or "News"

    # Date: header, else file-name prefix, else git commit time, else mtime.
    when, has_time = _parse_when(meta.get("date"))
    if when is None:
        when, has_time = _parse_when(prefix_date)
    if when is None:
        when = _git_time(path)
        has_time = when is not None
    if when is None:
        try:
            when = dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.timezone.utc)
        except Exception:
            when = dt.datetime.now(dt.timezone.utc)
        has_time = False

    # Link: header first, else the first address written in the body.
    link = _normalize_link(meta.get("link"))
    if link is None:
        um = _URL_RE.search(body)
        if um:
            link = um.group(0).rstrip(_TRAIL_PUNCT) or None

    # Make sure the link is also tappable inside the text itself.
    if APPEND_LINK_TO_BODY and link and link not in body:
        body = f"{body}\n\nRead more: {link}"

    return NewsItem(
        id=_item_id(rel), title=title, body=body, link=link,
        category=rel.parent.name if rel.parent != Path(".") else "",
        created_at=when.astimezone(dt.timezone.utc).isoformat(),
        time_known=has_time,
    )


def _scan():
    items = []
    for p in NEWS_DIR.rglob("*"):
        if p.is_file():
            it = _read_item(p)
            if it:
                items.append(it)
    # Newest first. created_at is always UTC ISO, so it sorts as text; the
    # title only breaks exact ties.
    items.sort(key=lambda x: (x.created_at, x.title.casefold()), reverse=True)
    return items


def list_news(limit: int = 50) -> NewsListResponse:
    limit = max(1, min(int(limit), 100))
    return NewsListResponse(news=_scan()[:limit])


def get_news_item(item_id: str, rid: str) -> NewsItem:
    for it in _scan():
        if it.id == item_id:
            return it
    raise HTTPException(status_code=404,
                         detail={"error": "news item not found", "request_id": rid})
