"""
Wren Syllabus Backend
=======================
Small FastAPI service that serves JAMB syllabus grounding over HTTP,
so subject content can be updated/added without shipping a new APK.

Run locally:
    pip install fastapi uvicorn
    uvicorn main:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health                     — liveness check
    GET  /subjects                   — list loaded subjects
    GET  /exam-bodies                — list exam bodies with data loaded, each with its subjects
    POST /rag/context                — get grounding text for a query
    POST /admin/reload               — re-scan syllabus_data/ (needs API key)
    POST /premium/initialize         — start a Paystack transaction, get checkout URL
    GET  /premium/verify/{reference} — confirm payment, activate premium for 365 days
    GET  /premium/status/{device_id} — is this email premium (on any device), until when
    POST /premium/restore            — re-link an email's premium to a new device_id (no limit)
    POST /premium/google/verify      — verify a Google Play subscription token, activate premium
    DELETE /premium/reset/{email}    — TESTING ONLY: wipe an email's premium record
    GET  /auth/google/start          — get a Google sign-in URL + session_id
    GET  /auth/google/callback       — Google redirects here after sign-in
    POST /auth/google/confirm        — browser page submits the code shown in the app
    POST /auth/email/request         — email a 6-digit sign-in code
    POST /auth/email/verify          — enter the code: returns email + token
    GET  /auth/google/status/{id}    — poll: has this session's sign-in completed?
    POST /chats/save                 — upsert one chat for an email
    GET  /chats/{email}              — fetch every chat saved for an email
    DELETE /chats/{email}/{chat_id}  — delete one chat
    DELETE /chats/{email}            — delete every chat for an email
    POST /feedback                   — thumbs up/down on an AI reply
    GET  /admin/feedback             — read feedback (needs admin key)
    GET  /models                     — the AI models the app lists (names, free/pro) from models.json
    POST /chat                       — proxies to OpenAI chat completions (GPT-6 Luna);
                                       body {"web_search": true} makes that one request
                                       answer from the web: with Serper key(s) set, the
                                       top Google results (web_search.py) are added as
                                       context for the normal model; without it, OpenAI's
                                       hosted web search is used instead
    POST /transcribe                 — proxies to Groq Whisper transcription
    POST /image                      — safe image generation (filters the prompt, proxies to Pollinations)
    POST /image-search               — "show me a picture of X": finds a real picture on the
                                       web (Google Images via Serper), see image_search.py
    GET  /model/{key}                — streams an offline model file from HF
    GET  /scholarships               — scholarships from the repo's scholarships/ folder
    GET  /scholarships/{id}          — one scholarship
    GET  /news                       — news and updates from the repo's news/ folder
    GET  /news/{id}                  — one news item
    GET  /past-questions/papers      — which subjects/years have past questions loaded
    GET  /past-questions             — questions for one paper (?subject=&year=&limit=&offset=&shuffle=)
    GET  /past-questions/images/{subject}/{file} — one diagram picture (PNG)
    POST /past-questions/flag        — the app reports a question that looks wrong
    GET  /past-questions/flags       — (admin) flagged questions, most-reported first, with fix templates
    DELETE /past-questions/flags/{id} — (admin) clear a question's reports after fixing it

See README.md for deployment and how AI.py should call this.
"""

import os
import sys
import json
import time
import uuid
import asyncio
import logging
import traceback
from fastapi import FastAPI, Header, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import StreamingResponse, PlainTextResponse, JSONResponse, FileResponse, Response
from pydantic import BaseModel
from typing import Optional
import httpx

import rag_engine
import premium
import premium_google
import auth
import auth_email
import auth_review
import chat_history
import textbooks_api
import scholarships
import news
import past_questions
import usage
import feedback
import web_search
import models_registry
import search_limits
import image_search

app = FastAPI(title="Wren Syllabus Backend", version="1.0")


@app.on_event("startup")
async def _startup():
    await premium.init_db()
    await feedback.init_db()          # re-uses premium's DB pool
    await chat_history.init_db()
    await auth.init_db()
    await auth_email.init_tables()
    await usage.init_db()
    await search_limits.init_db()


@app.on_event("shutdown")
async def _shutdown():
    await premium.close_db()
    await chat_history.close_db()
    await auth.close_db()
    await usage.close_db()
    await search_limits.close_db()

# ── Error / crash logging ────────────────────────────────────────────────
# Every request gets a short request_id. It's included in:
#   - every log line for that request (so you can grep one request's
#     whole story out of Render's log stream),
#   - every HTTPException/error JSON body sent back to the app, and
#   - AI.py's record_error() calls already tag entries with a 'source'
#     string (e.g. 'Chat/http-error') — pair that with the request_id
#     printed here and you can match a client-side log line to the
#     exact backend request that produced it.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,  # Render captures stdout as the service log
)
log = logging.getLogger("wren-backend")


def _rid() -> str:
    return uuid.uuid4().hex[:8]


@app.middleware("http")
async def _log_requests(request: Request, call_next):
    """Wraps every request: logs entry/exit/timing, and — critically —
    catches any exception that escapes a route handler. Without this,
    an unhandled exception in a route (bug, upstream surprise, etc.)
    just becomes an opaque 500 with an empty body and nothing in the
    logs pointing at where it happened. This guarantees every failure
    is logged with a traceback, a request_id, and which route it came
    from, before FastAPI has any chance to swallow it."""
    rid = _rid()
    request.state.rid = rid
    start = time.time()
    log.info(f"[{rid}] --> {request.method} {request.url.path}")
    try:
        response = await call_next(request)
    except Exception:
        dur_ms = int((time.time() - start) * 1000)
        tb = traceback.format_exc()
        log.error(
            f"[{rid}] !! UNHANDLED EXCEPTION in {request.method} "
            f"{request.url.path} after {dur_ms}ms\n{tb}"
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "internal server error",
                "request_id": rid,
                "route": request.url.path,
            },
        )
    dur_ms = int((time.time() - start) * 1000)
    response.headers["X-Request-ID"] = rid
    # Browsers/viewers must never guess a different type for a response.
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    log.info(
        f"[{rid}] <-- {request.method} {request.url.path} "
        f"{response.status_code} ({dur_ms}ms)"
    )
    return response

# Simple shared-secret admin key for the reload endpoint, so random
# internet traffic can't trigger reloads. Set this as an environment
# variable on whatever host you deploy to — never hardcode a real
# secret in the file itself.
ADMIN_KEY = os.environ.get("WREN_ADMIN_KEY", "")

# Shared password between the phone app and this backend. NOT a real
# provider key — just stops random internet traffic from riding on
# your OpenAI/Groq/HF credentials for free. Rotate this any time by
# changing the env var on Render; the app needs the same value set on its
# side (see WREN_APP_SECRET in AI.py).
#
# .strip() guards against the single most common cause of "the values
# look identical but auth still fails": Render's dashboard textbox (or
# a copy-paste) silently including a trailing space or newline in the
# saved env var. Without stripping, "secret" and "secret\n" compare as
# different strings even though they render identically on screen.
APP_SECRET = os.environ.get("WREN_APP_SECRET", "").strip()

# Real provider credentials. These never leave the server.
#
# Preferred: set GROQ_API_KEYS on Render to a comma-separated list of
# every key you have — "key_one,key_two,key_three". To add an 11th
# key later, just add it to this list and restart the Render service;
# no code change needed.
#
# Also supported for backwards compatibility: individually numbered
# GROQ_API_KEY_1, GROQ_API_KEY_2, ... vars (gaps are fine). Any keys
# found this way are merged in with GROQ_API_KEYS, de-duplicated.
#
# NOTE: Groq keys are now only used by /transcribe (Whisper) and the
# /image safety check. Chat uses OpenAI (see below).
GROQ_API_KEYS_ENV_NAME = "GROQ_API_KEYS"
GROQ_API_KEY_NUMBERED_ENV_NAMES = [f"GROQ_API_KEY_{i}" for i in range(1, 11)]
HF_ACCESS_TOKEN = os.environ.get("HF_ACCESS_TOKEN", "")

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


class GroqKeyPool:
    """Sticky round-robin pool over any number of API keys (used for both
    Groq and OpenAI keys).

    "Sticky" means we keep using the same key across requests until it
    actually fails — we don't shuffle keys on every request for no
    reason. When a key comes back 429 (rate limited) or 401/403 (bad/
    revoked key), that key is put on a cooldown timer and we instantly
    advance to the next live key, so a single exhausted key never
    stalls the app — it just quietly keeps going on the next one.
    """

    # How long to skip a key that just got rate-limited, if the provider
    # didn't tell us via Retry-After. Long enough to matter, short enough
    # that a key that recovers isn't left idle for the rest of the day.
    DEFAULT_COOLDOWN_SECS = 60.0
    # 401/403 usually means the key itself is bad (revoked/typo'd), not
    # a transient limit — cool it down much longer so we don't keep
    # hammering a dead key every rotation.
    AUTH_FAILURE_COOLDOWN_SECS = 3600.0

    def __init__(self, list_env_name: str, numbered_env_names: list[str]):
        self.keys: list[str] = []
        seen: set[str] = set()

        # Primary source: one comma-separated env var. Adding a new
        # key later is just "edit this env var, restart" — no touching
        # this file.
        raw = os.environ.get(list_env_name, "")
        for part in raw.split(","):
            val = part.strip()
            if val and val not in seen:
                self.keys.append(val)
                seen.add(val)

        # Back-compat source: individually numbered vars, merged in on
        # top of anything already found above.
        for name in numbered_env_names:
            val = os.environ.get(name, "").strip()
            if val and val not in seen:
                self.keys.append(val)
                seen.add(val)

        self._idx = 0
        self._cooldown_until: dict[str, float] = {}
        self._lock = asyncio.Lock()

    def __len__(self):
        return len(self.keys)

    async def current(self) -> Optional[str]:
        """Return a currently-usable key without advancing the pool."""
        async with self._lock:
            return self._pick_locked()

    def _pick_locked(self) -> Optional[str]:
        if not self.keys:
            return None
        now = time.time()
        n = len(self.keys)
        # Prefer the key at self._idx if it's live; otherwise scan
        # forward for the next one that's off cooldown.
        for offset in range(n):
            idx = (self._idx + offset) % n
            key = self.keys[idx]
            if self._cooldown_until.get(key, 0.0) <= now:
                self._idx = idx
                return key
        # Every key is cooling down (e.g. all 10 rate-limited at once)
        # — fall back to whichever one recovers soonest rather than
        # failing outright.
        soonest = min(self.keys, key=lambda k: self._cooldown_until.get(k, 0.0))
        self._idx = self.keys.index(soonest)
        return soonest

    async def advance(self, bad_key: Optional[str] = None, cooldown_secs: Optional[float] = None):
        """Mark `bad_key` as cooling down and move on to the next key."""
        async with self._lock:
            if bad_key is not None and cooldown_secs is not None:
                self._cooldown_until[bad_key] = time.time() + cooldown_secs
            if self.keys:
                self._idx = (self._idx + 1) % len(self.keys)


groq_pool = GroqKeyPool(GROQ_API_KEYS_ENV_NAME, GROQ_API_KEY_NUMBERED_ENV_NAMES)
log.info(f"[startup] Groq key pool: {len(groq_pool)} key(s) loaded")

# ── OpenAI (used by /chat) ───────────────────────────────────────────────
# On Render set:
#   OPENAI_API_KEY        your OpenAI key (starts with sk-proj- or sk-)
#                         (several keys: OPENAI_API_KEYS = "key1,key2")
# Optional:
#   OPENAI_MODEL              default "gpt-6-luna"
#   OPENAI_SEARCH_MODEL       default "gpt-5-search-api". Used instead of
#                             OPENAI_MODEL for requests that carry
#                             {"web_search": true} (the app's Web Search
#                             switch). It always searches before answering.
#   OPENAI_REASONING_EFFORT   "none" / "low" / "medium" / "high"  (default "low")
#                             none = fastest + cheapest, high = best at hard maths
#   OPENAI_REASONING_HEADROOM extra tokens allowed for hidden thinking (default 1500)
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-6-luna").strip() or "gpt-6-luna"
OPENAI_SEARCH_MODEL = (os.environ.get("OPENAI_SEARCH_MODEL", "gpt-5-search-api").strip()
                       or "gpt-5-search-api")

# How web search runs. If SERPER_API_KEY (or SERPER_API_KEYS) is set on Render, web_search.py
# (Serper) is used and everything below is ignored. Otherwise: "responses"
# (default) uses OpenAI's Responses API with
# the hosted web_search tool: it honours search_context_size / max_tool_calls
# and gets only the last few messages, so it costs far fewer tokens. "chat" is
# the old path (Chat Completions + OPENAI_SEARCH_MODEL), kept as a fallback.
#   OPENAI_SEARCH_API          "responses" or "chat"           (default responses)
#   OPENAI_SEARCH_RESP_MODEL   model for the Responses path    (default = OPENAI_MODEL)
#   OPENAI_SEARCH_CONTEXT      "low" / "medium" / "high"       (default low)
#   OPENAI_SEARCH_REASONING    "none" / "low" / "medium" / "high" (default low)
#   OPENAI_SEARCH_MAX_CALLS    max web searches per message    (default 2)
#   OPENAI_SEARCH_MAX_OUT      max visible reply tokens        (default 900)
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
OPENAI_SEARCH_API = os.environ.get("OPENAI_SEARCH_API", "responses").strip().lower()
OPENAI_SEARCH_RESP_MODEL = os.environ.get("OPENAI_SEARCH_RESP_MODEL", "").strip() or OPENAI_MODEL
_sc = os.environ.get("OPENAI_SEARCH_CONTEXT", "low").strip().lower()
OPENAI_SEARCH_CONTEXT = _sc if _sc in ("low", "medium", "high") else "low"
_sr = os.environ.get("OPENAI_SEARCH_REASONING", "low").strip().lower()
OPENAI_SEARCH_REASONING = _sr if _sr in ("none", "low", "medium", "high") else "low"
try:
    OPENAI_SEARCH_MAX_CALLS = max(1, int(os.environ.get("OPENAI_SEARCH_MAX_CALLS", "2").strip() or 2))
except ValueError:
    OPENAI_SEARCH_MAX_CALLS = 2
try:
    OPENAI_SEARCH_MAX_OUT = max(200, int(os.environ.get("OPENAI_SEARCH_MAX_OUT", "900").strip() or 900))
except ValueError:
    OPENAI_SEARCH_MAX_OUT = 900
_eff = os.environ.get("OPENAI_REASONING_EFFORT", "low").strip().lower()
OPENAI_REASONING_EFFORT = _eff if _eff in ("none", "low", "medium", "high") else "low"
try:
    OPENAI_REASONING_HEADROOM = int(os.environ.get("OPENAI_REASONING_HEADROOM", "1500").strip() or 1500)
except ValueError:
    OPENAI_REASONING_HEADROOM = 1500
OPENAI_API_KEYS_ENV_NAME = "OPENAI_API_KEYS"
OPENAI_API_KEY_NUMBERED_ENV_NAMES = ["OPENAI_API_KEY"] + [f"OPENAI_API_KEY_{i}" for i in range(1, 11)]

# Same sticky round-robin + cooldown pool class, just fed OpenAI keys.
openai_pool = GroqKeyPool(OPENAI_API_KEYS_ENV_NAME, OPENAI_API_KEY_NUMBERED_ENV_NAMES)
log.info(f"[startup] OpenAI key pool: {len(openai_pool)} key(s) loaded, "
         f"model={OPENAI_MODEL!r}, search_api={OPENAI_SEARCH_API!r}, "
         f"search_model={(OPENAI_SEARCH_RESP_MODEL if OPENAI_SEARCH_API == 'responses' else OPENAI_SEARCH_MODEL)!r}, "
         f"reasoning={OPENAI_REASONING_EFFORT!r}")

# Shown to students when every OpenAI key is rate limited (429), out of
# credit, or rejected. Change the wording here any time.
WREN_UNAVAILABLE_MSG = "Wren AI is temporarily unavailable at the moment, please try again later."

# Registry of offline model files the app can download. Mirrors
# OFFLINE_MODELS in AI.py — add entries here if you add them there.
OFFLINE_MODELS = {
    "gemma3_1b": {
        "url": "https://huggingface.co/litert-community/Gemma3-1B-IT/"
               "resolve/main/gemma3-1b-it-int4.litertlm",
    },
}


import hashlib


def _fingerprint(s: str) -> str:
    """Never logs the actual secret — just enough to compare two
    values without ever printing either one: length + a short hash
    prefix. Two equal secrets always produce an identical fingerprint;
    two secrets that merely *look* the same (e.g. one has a trailing
    space, or was truncated on paste) will show either a different
    length or a different hash, which is the tell."""
    if not s:
        return "EMPTY"
    return f"len={len(s)} sha256={hashlib.sha256(s.encode()).hexdigest()[:10]}"


log.info(f"[startup] WREN_APP_SECRET fingerprint: {_fingerprint(APP_SECRET)}")


def _check_app_secret(x_app_secret: str, rid: str = "-"):
    """Every proxy route requires the shared app secret. Without this,
    anyone who finds this URL could spend your OpenAI/Groq/HF quota
    for free. Logged explicitly so a rotated/mismatched WREN_APP_SECRET
    shows up as a clear 401 in the logs instead of looking like a generic
    network failure on the client."""
    incoming = (x_app_secret or "").strip()
    if not APP_SECRET or incoming != APP_SECRET:
        log.warning(
            f"[{rid}] auth failed: X-App-Secret mismatch. "
            f"server={_fingerprint(APP_SECRET)} "
            f"received={_fingerprint(incoming)}"
        )
        raise HTTPException(status_code=401,
                             detail={"error": "invalid or missing app secret", "request_id": rid})


class ContextRequest(BaseModel):
    query: str
    subject: Optional[str] = None   # e.g. "Biology" — omit to search all subjects


class ContextResponse(BaseModel):
    context: str
    matched: bool


@app.get("/health")
def health():
    return {"status": "ok", "chunks_loaded": len(rag_engine.syllabus_rag.chunks)}


@app.get("/subjects")
def subjects():
    return {"subjects": rag_engine.list_subjects()}


@app.get("/exam-bodies")
def exam_bodies():
    """One entry per exam body that actually has syllabus data loaded
    (e.g. JAMB), each with the subjects available for it. An exam body
    with no chunks loaded simply doesn't appear — the client renders
    whatever comes back as-is, no "coming soon" placeholder needed."""
    return {"exam_bodies": rag_engine.list_exam_bodies()}


@app.post("/rag/context", response_model=ContextResponse)
def rag_context(req: ContextRequest):
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")
    context = rag_engine.get_context_for(req.query, subject=req.subject)
    matched = "NO MATCH" not in context
    return ContextResponse(context=context, matched=matched)


@app.post("/admin/reload")
def admin_reload(x_admin_key: str = Header(default="")):
    if not ADMIN_KEY or x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing admin key")
    n = rag_engine.reload_all()
    return {"reloaded": True, "chunks_loaded": n}


# ── Premium (Paystack) ───────────────────────────────────────────────────
# One-time N3,000 / 365-day purchase. Not a subscription — see
# premium.py for the full design notes and why Postgres (not this
# service's own disk) is the store of record.

@app.post("/premium/initialize", response_model=premium.InitializeResponse)
async def premium_initialize_route(
    payload: premium.InitializeRequest,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    # The purchase gets attached to this email, so the caller must be signed
    # in as it - otherwise anyone could start (and lock in) a purchase for
    # somebody else's address.
    auth.require_user(payload.email, x_auth_token, rid)
    return await premium.premium_initialize(payload, rid)


@app.get("/premium/verify/{reference}", response_model=premium.StatusResponse)
async def premium_verify_route(
    reference: str,
    req: Request,
    email: str = "",
    device_id: str = "",
    x_app_secret: str = Header(default=""),
):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return await premium.premium_verify(reference, rid, caller_email=email,
                                        caller_device_id=device_id)


@app.get("/premium/status/{device_id}", response_model=premium.StatusResponse)
async def premium_status_route(
    device_id: str,
    req: Request,
    email: str = "",
    x_app_secret: str = Header(default=""),
):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    # Google Play subscriptions renew, lapse and get refunded without the app
    # telling us: re-read this user's subscription from Google when it is due
    # (cheap no-op otherwise), then answer from the up-to-date row.
    if email:
        await premium_google.refresh_if_due(email, rid)
    res = await premium.premium_status(device_id, rid, email=email)
    if email and res.is_premium:
        res.auto_renewing = await premium_google.auto_renewing_for(email)
    return res


@app.post("/premium/restore", response_model=premium.StatusResponse)
async def premium_restore_route(
    payload: premium.RestoreRequest,
    req: Request,
    x_app_secret: str = Header(default=""),
):
    """Re-links an email's existing premium purchase to whatever device_id
    is asking, with no limit. Premium follows the signed-in email, so this
    is no longer needed to unlock a new device; see premium.py."""
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return await premium.premium_restore(payload, rid)


@app.post("/premium/google/verify")
async def premium_google_verify_route(
    payload: premium_google.GoogleVerifyRequest,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
):
    """Google Play Billing: the app sends the purchase token Google gave it;
    we verify it with the Google Play Developer API and activate premium.
    See premium_google.py for the full contract (200/202/400/409/503)."""
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    # Premium is granted to this email, so the caller must be signed in as it.
    auth.require_user(payload.email, x_auth_token, rid)
    res = await premium_google.google_verify(payload, rid)
    if isinstance(res, premium.StatusResponse) and res.is_premium:
        res.auto_renewing = await premium_google.auto_renewing_for(payload.email)
    return res


@app.post("/premium/google/cancel")
async def premium_google_cancel_route(
    payload: premium_google.GoogleCancelRequest,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
):
    """In-app cancel: stops auto-renewal via the Google Play Developer API.
    Premium stays active until the paid period ends. Needs the service
    account to have 'Manage orders and subscriptions' in Play Console."""
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    auth.require_user(payload.email, x_auth_token, rid)
    return await premium_google.google_cancel(payload, rid)


@app.delete("/premium/reset/{email}", response_model=premium.StatusResponse)
async def premium_reset_route(
    email: str,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
):
    """TESTING ONLY — wipes any premium record for an email so the
    purchase flow can be re-run from scratch. Same X-App-Secret gate as
    every other route here; nothing extra-locked-down about it, so
    don't rely on this being hidden from anyone who has the app
    secret — it's meant for you during development, not as a
    production admin feature."""
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    auth.require_user(email, x_auth_token, rid)   # only your own record, even when enabled
    return await premium.premium_reset(email, rid)


# ── Google Sign-In ────────────────────────────────────────────────────
# App opens a browser to /auth/google/start's authorization_url, Google
# redirects back to /auth/google/callback on this backend, and the app
# polls /auth/google/status/{session_id} until the verified email shows
# up — same shape as the Paystack initialize/verify polling above. The
# user also types the code shown in the app into the browser page
# (/auth/google/confirm) before the session is released.
# See auth.py for the full design notes.

@app.get("/auth/google/start", response_model=auth.AuthStartResponse)
async def auth_google_start_route(req: Request, x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return await auth.auth_google_start(rid)


@app.get("/auth/google/callback")
async def auth_google_callback_route(req: Request, code: str = "", state: str = "",
                                     error: str = ""):
    # No X-App-Secret here on purpose — Google itself calls this URL
    # via browser redirect, not the app, so it can't attach that
    # header. Security instead comes from (a) the session having been
    # created by /start, (b) verifying the ID token's signature
    # server-side in auth.py, and (c) the confirmation code step.
    # `code`/`error` are optional because Google sends ?error=access_denied
    # (no code) when the user taps Cancel.
    rid = req.state.rid
    return await auth.auth_google_callback(code, state, rid, error=error)


@app.post("/auth/google/confirm")
async def auth_google_confirm_route(req: Request, state: str = Form(default=""),
                                    code: str = Form(default="")):
    # Submitted by the HTML page the callback returns, from the user's
    # browser — so also no X-App-Secret. The session_id (state) is an
    # unguessable 32-char token and wrong codes burn the session.
    rid = req.state.rid
    return await auth.auth_google_confirm(state, code, rid)


@app.get("/auth/google/status/{session_id}", response_model=auth.AuthStatusResponse)
async def auth_google_status_route(session_id: str, req: Request, x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return await auth.auth_google_status(session_id, rid)


# ── Email sign-in with a 6-digit code ────────────────────────────────
# Alternative to Google. /request emails a code, /verify swaps the right code
# for the same signed token Google sign-in returns. No passwords. See
# auth_email.py.

@app.post("/auth/email/request", response_model=auth_email.EmailOkResponse)
async def auth_email_request_route(payload: auth_email.EmailRequest, req: Request,
                                   x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return await auth_email.email_request(payload, rid)


@app.post("/auth/email/verify", response_model=auth_email.EmailTokenResponse)
async def auth_email_verify_route(payload: auth_email.EmailVerifyRequest, req: Request,
                                  x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return await auth_email.email_verify(payload, rid)


# ── Google Play review login (fixed account + password kept on Render) ───
# See auth_review.py. Off unless REVIEW_PASSWORD is set on Render.

@app.post("/auth/review/login", response_model=auth_review.ReviewLoginResponse)
async def auth_review_login_route(payload: auth_review.ReviewLoginRequest, req: Request,
                                  x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    res = await auth_review.review_login(payload, rid)
    _PREMIUM_CACHE.pop(res.email, None)     # usage gate must see Pro at once
    return res


# ── Chat history (email-scoped sync) ─────────────────────────────────────
# Ties every saved conversation to the signed-in email, same identity
# model as premium above. See chat_history.py for the full design
# notes and why Postgres (not this service's own disk) is the store
# of record.

@app.post("/chats/save", response_model=chat_history.OkResponse)
async def chats_save_route(
    payload: chat_history.ChatSaveRequest,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    # X-App-Secret ships inside every APK, so it only proves "this is the
    # Wren app". The sign-in token proves WHICH USER, and must match the
    # email whose chats are being written.
    auth.require_user(getattr(payload, "email", ""), x_auth_token, rid)
    return await chat_history.chats_save(payload, rid)


@app.get("/chats/{email}", response_model=chat_history.ChatListResponse)
async def chats_list_route(
    email: str,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    auth.require_user(email, x_auth_token, rid)
    return await chat_history.chats_list(email, rid)


@app.delete("/chats/{email}/{chat_id}", response_model=chat_history.OkResponse)
async def chat_delete_route(
    email: str,
    chat_id: str,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    auth.require_user(email, x_auth_token, rid)
    return await chat_history.chat_delete(email, chat_id, rid)


@app.delete("/chats/{email}", response_model=chat_history.OkResponse)
async def chats_delete_all_route(
    email: str,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    auth.require_user(email, x_auth_token, rid)
    return await chat_history.chats_delete_all(email, rid)


# ── Feedback on AI replies (thumbs up / down) ────────────────────────────
@app.post("/feedback", response_model=feedback.FeedbackOk)
async def feedback_route(
    payload: feedback.FeedbackRequest,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
    x_user_email: str = Header(default=""),
    x_device_id: str = Header(default=""),
):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    email = (x_user_email or "").strip().lower()
    if email and x_auth_token:
        auth.require_user(email, x_auth_token, rid)   # 401s if token != email
        user_key = f"u:{email}"
    else:
        email = ""
        user_key = f"d:{(x_device_id or '').strip()[:64] or 'unknown'}"
    return await feedback.feedback_save(payload, user_key, email, rid)


@app.get("/admin/feedback")
async def admin_feedback(
    rating: str = "",
    reason: str = "",
    limit: int = 50,
    x_admin_key: str = Header(default=""),
):
    """Read what users sent. e.g. /admin/feedback?rating=down&limit=20"""
    if not ADMIN_KEY or x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing admin key")
    return await feedback.feedback_list(rating, reason, limit)


# ── Server-side token budgets (see usage.py) ─────────────────────────────
# The app's own counter is only a display copy. The real balance lives in
# usage.py, is charged from the provider's real usage numbers as each reply
# streams through /chat, and is enforced here before anything is forwarded.
_PREMIUM_CACHE: dict = {}          # email -> (expires_at, is_premium)
_PREMIUM_CACHE_TTL = 60.0


async def _is_premium_cached(email: str, device_id: str, rid: str) -> bool:
    now = time.time()
    hit = _PREMIUM_CACHE.get(email)
    if hit and hit[0] > now:
        return hit[1]
    try:
        res = await premium.premium_status(device_id, rid, email=email)
        val = bool(res.is_premium)
    except Exception as e:
        # Never cut off a paying customer because a status lookup hiccuped:
        # reuse the last known answer, otherwise let the request through.
        log.error(f"[{rid}] premium lookup failed for usage gate: {e!r}")
        return bool(hit[1]) if hit else True
    _PREMIUM_CACHE[email] = (now + _PREMIUM_CACHE_TTL, val)
    return val


async def _usage_identity(email: str, token: str, device_id: str, rid: str):
    """-> (user_key, email_or_empty, is_premium). Signed-in users are keyed by
    their verified email, so reinstalling or clearing app data can't reset
    their allowance."""
    email = (email or "").strip().lower()
    if email and token:
        auth.require_user(email, token, rid)          # 401s if token doesn't match
        return f"u:{email}", email, await _is_premium_cached(email, device_id, rid)
    if usage.require_signin():
        raise HTTPException(status_code=401,
                            detail={"error": "sign in required", "request_id": rid})
    dev = (device_id or "").strip()[:64] or "unknown"
    return f"d:{dev}", "", False


def _usage_headers(snap: dict) -> dict:
    if snap.get("unlimited"):
        return {"X-Usage-Unlimited": "1"}
    return {
        "X-Usage-Pool": snap["pool"],
        "X-Usage-Shown-Used": str(snap["shown_used"]),
        "X-Usage-Shown-Limit": str(snap["shown_limit"]),
        "X-Usage-Reset-In": str(snap["reset_in"]),
    }


# ── Hidden daily ceilings for PREMIUM users (anti-abuse) ─────────────────
# Premium looks "unlimited" in the app, but each feature has a hard daily
# ceiling so one account can't drain your OpenAI / Serper / Pollinations
# credits. Free users are NOT affected (they have their own limits above).
# When a premium user hits one, the request fails with a generic error:
# PREMIUM_CAP_MSG. Tune any number in Render > Environment (0 = no ceiling).
#   PREMIUM_CAP_CHAT_PER_DAY        every /chat message (web-search ones included)
#   PREMIUM_CAP_SEARCH_PER_DAY      chats that use web search
#   PREMIUM_CAP_IMAGE_IN_PER_DAY    photos sent to the AI (gallery uploads + camera photos)
#   PREMIUM_CAP_IMAGE_GEN_PER_DAY   images generated via /image
# Counted per signed-in email per UTC day, in memory (resets on a restart).
PREMIUM_CAP_MSG = "We encountered an error on our end, please try again later."


def _cap_env(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


PREMIUM_CAPS = {
    "chat":      _cap_env("PREMIUM_CAP_CHAT_PER_DAY", 300),
    "search":    _cap_env("PREMIUM_CAP_SEARCH_PER_DAY", 100),
    "image_in":  _cap_env("PREMIUM_CAP_IMAGE_IN_PER_DAY", 60),
    "image_gen": _cap_env("PREMIUM_CAP_IMAGE_GEN_PER_DAY", 40),
}
_PREMIUM_COUNTS: dict = {}          # (user_key, kind) -> [utc_day, count]


def _premium_cap_peek(user_key: str, kind: str) -> int:
    day = time.strftime("%Y-%m-%d", time.gmtime())
    rec = _PREMIUM_COUNTS.get((user_key, kind))
    return rec[1] if rec and rec[0] == day else 0


def _premium_cap_take(user_key: str, kind: str, n: int = 1) -> bool:
    """True = allowed (and counted). False = over today's ceiling, nothing
    counted. No await inside, so concurrent requests can't slip past it."""
    cap = PREMIUM_CAPS.get(kind, 0)
    if cap <= 0 or n <= 0:
        return True
    day = time.strftime("%Y-%m-%d", time.gmtime())
    rec = _PREMIUM_COUNTS.get((user_key, kind))
    if not rec or rec[0] != day:
        rec = [day, 0]
        _PREMIUM_COUNTS[(user_key, kind)] = rec
        if len(_PREMIUM_COUNTS) > 20000:          # keep memory bounded
            for k in [k for k, v in _PREMIUM_COUNTS.items() if v[0] != day]:
                _PREMIUM_COUNTS.pop(k, None)
    if rec[1] + n > cap:
        return False
    rec[1] += n
    return True


def _premium_cap_refund(user_key: str, kind: str, n: int = 1):
    rec = _PREMIUM_COUNTS.get((user_key, kind))
    if rec:
        rec[1] = max(0, rec[1] - n)


def _count_images_in_messages(messages) -> int:
    """How many NEW photos this request carries. Only the last message counts:
    the app keeps re-sending an earlier photo on later text-only turns, and
    that must not be charged again."""
    last = (messages or [None])[-1]
    c = last.get("content") if isinstance(last, dict) else None
    if isinstance(c, list):
        return sum(1 for p in c if isinstance(p, dict) and p.get("type") == "image_url")
    return 0


def _premium_cap_error(rid: str, kind: str, user_key: str) -> HTTPException:
    log.warning(f"[{rid}] premium ceiling hit: {user_key} kind={kind} "
                f"(cap {PREMIUM_CAPS.get(kind)}/day)")
    # 402 + pool "chat_premium" is the path the app already treats as a hidden
    # premium cap: no upgrade prompt, no "tokens used up" text.
    return HTTPException(
        status_code=402,
        detail={"error": "usage_limit_reached", "pool": "chat_premium",
                "message": PREMIUM_CAP_MSG, "request_id": rid})


@app.get("/usage/me")
async def usage_me(
    req: Request,
    pool: str = "chat",
    device_id: str = "",
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
    x_user_email: str = Header(default=""),
):
    """The app calls this after every reply and on start-up to refresh its
    display. Returns only SCALED numbers; real limits never leave the server."""
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    user_key, _email, is_prem = await _usage_identity(x_user_email, x_auth_token, device_id, rid)
    snap = await usage.snapshot(user_key, pool, is_prem)
    return {**usage.public(snap), "is_premium": is_prem}


@app.get("/config")
def app_config(req: Request, x_app_secret: str = Header(default="")):
    """Limits the app displays. Set them in Render > Environment."""
    _check_app_secret(x_app_secret, req.state.rid)
    return {"free_search_per_day": search_limits.FREE_PER_DAY,
            "premium_search_per_day": search_limits.PREMIUM_PER_DAY}


@app.get("/models")
def models_list(req: Request, x_app_secret: str = Header(default="")):
    """The AI models the app shows in Settings > AI Model: names, descriptions
    and which are free. Edited in models.json (see models_registry.py). The
    real provider model each one runs on never leaves the server."""
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return models_registry.public_list()



# ── Web search via the Responses API ─────────────────────────────────────
# (Only used when no Serper key is set. With Serper, see web_search.py.)
# The app speaks Chat Completions SSE, so the search answer is fetched in one
# call and re-emitted as the same kind of SSE stream (text chunks, then a
# finish chunk carrying the real token usage, then [DONE]).
def _msg_text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c
                        if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _build_search_input(messages: list):
    """-> (instructions, convo). Only the system prompt and the last few
    messages are sent: a web question rarely needs the whole chat, and every
    extra message is paid for as input tokens."""
    system = ""
    convo = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        txt = _msg_text(m).strip()
        if not txt:
            continue
        role = m.get("role")
        if role == "system":
            system = txt
        elif role in ("user", "assistant"):
            convo.append({"role": role, "content": txt})
    convo = convo[-3:]
    while convo and convo[0]["role"] != "user":
        convo.pop(0)
    for m in convo:
        cap = 2000 if m["role"] == "user" else 1200
        if len(m["content"]) > cap:
            m["content"] = m["content"][:cap] + "…"
    instructions = (system[:1500] or
                    "You are Wren AI, a helpful study assistant. Answer using the web "
                    "results. Be accurate and concise, and link your sources.")
    return instructions, convo


def _parse_search_output(data: dict):
    """-> (text_with_sources, usage_dict, number_of_searches)."""
    parts, cites, n_search = [], [], 0
    for item in data.get("output") or []:
        kind = item.get("type")
        if kind == "web_search_call":
            n_search += 1
        elif kind == "message":
            for part in item.get("content") or []:
                if part.get("type") != "output_text":
                    continue
                parts.append(part.get("text") or "")
                for a in part.get("annotations") or []:
                    if a.get("type") == "url_citation" and a.get("url"):
                        cites.append((a.get("title") or a["url"], a["url"]))
    text = "".join(parts).strip()
    seen, sources = set(), []
    for title, url in cites:
        if url not in seen:
            seen.add(url)
            sources.append((title, url))
    if text and sources:
        lines = []
        for title, url in sources[:5]:
            clean = title.replace("[", "(").replace("]", ")").replace("\n", " ")[:80]
            lines.append(f"- [{clean}]({url})")
        text += "\n\n**Sources**\n" + "\n".join(lines)
    return text, (data.get("usage") or {}), n_search


def _sse(obj: dict) -> bytes:
    return ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")


def _search_sse_chunks(text: str, usage_obj: dict, model: str, rid: str):
    base = {"id": f"chatcmpl-{rid}", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model}
    yield _sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                     "finish_reason": None}]})
    step = 48
    for i in range(0, len(text), step):
        yield _sse({**base, "choices": [{"index": 0, "delta": {"content": text[i:i + step]},
                                         "finish_reason": None}]})
    pt = int(usage_obj.get("input_tokens") or 0)
    ct = int(usage_obj.get("output_tokens") or 0)
    tt = int(usage_obj.get("total_tokens") or (pt + ct))
    # usage rides on the finish chunk (it always has a choices entry, which
    # the app's stream parser expects)
    yield _sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}})
    yield b"data: [DONE]\n\n"


async def _search_via_responses(messages: list, max_tokens, request: dict,
                                user_key: str, pool_req: str, is_prem: bool,
                                snap: dict, rid: str):
    instructions, convo = _build_search_input(messages)
    if not convo:
        raise HTTPException(status_code=400,
                            detail={"error": "empty search request", "request_id": rid})
    max_out = OPENAI_SEARCH_MAX_OUT
    if max_tokens:
        max_out = min(int(max_tokens), OPENAI_SEARCH_MAX_OUT)
    body = {
        "model": OPENAI_SEARCH_RESP_MODEL,
        "instructions": instructions,
        "input": convo,
        "tools": [{"type": "web_search", "search_context_size": OPENAI_SEARCH_CONTEXT}],
        "max_tool_calls": OPENAI_SEARCH_MAX_CALLS,
        "reasoning": {"effort": OPENAI_SEARCH_REASONING},
        # hidden reasoning shares this budget with the visible answer
        "max_output_tokens": max_out + (0 if OPENAI_SEARCH_REASONING == "none"
                                        else OPENAI_REASONING_HEADROOM),
        "store": False,
    }
    log.info(f"[{rid}] /chat: web search via Responses API model={OPENAI_SEARCH_RESP_MODEL} "
             f"context={OPENAI_SEARCH_CONTEXT} max_calls={OPENAI_SEARCH_MAX_CALLS} "
             f"msgs_sent={len(convo)} instr_chars={len(instructions)}")

    attempts = len(openai_pool)
    last_status = 502
    last_body_text = "all OpenAI API keys exhausted"
    data = None
    for attempt in range(1, attempts + 1):
        key = await openai_pool.current()
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=120)) as client:
                resp = await client.post(
                    OPENAI_RESPONSES_URL,
                    headers={"Authorization": f"Bearer {key}",
                             "Content-Type": "application/json"},
                    json=body)
        except httpx.RequestError as e:
            log.error(f"[{rid}] /chat(search): key #{attempt}/{attempts} network error: {e!r}")
            last_status, last_body_text = 502, f"upstream request failed: {e}"
            await openai_pool.advance()
            continue

        if resp.status_code in (429, 401, 402, 403):
            body_text = resp.text[:1000]
            cooldown = GroqKeyPool.DEFAULT_COOLDOWN_SECS
            if resp.status_code == 429:
                ra = resp.headers.get("retry-after")
                if ra and ra.strip().isdigit():
                    cooldown = float(ra)
            elif resp.status_code == 402:
                cooldown = 300.0
            else:
                cooldown = GroqKeyPool.AUTH_FAILURE_COOLDOWN_SECS
            log.warning(f"[{rid}] /chat(search): key #{attempt}/{attempts} hit HTTP "
                        f"{resp.status_code} — cooling {cooldown:.0f}s: {body_text}")
            last_status, last_body_text = resp.status_code, body_text
            await openai_pool.advance(bad_key=key, cooldown_secs=cooldown)
            continue

        if resp.status_code != 200:
            body_text = resp.text[:1000]
            log.error(f"[{rid}] /chat(search): OpenAI returned HTTP {resp.status_code}: {body_text}")
            raise HTTPException(
                status_code=resp.status_code,
                detail={"error": body_text, "source": "openai-responses", "request_id": rid})
        data = resp.json()
        break

    if data is None:
        log.error(f"[{rid}] /chat(search): exhausted all {attempts} OpenAI keys — {last_body_text}")
        if last_status in (429, 401, 402, 403):
            dbg = (last_body_text or "")[:250].replace("_", " ")
            raise HTTPException(
                status_code=429,
                detail={"upstream_status": last_status, "keys_tried": attempts,
                        "upstream_error": dbg, "error": "wren_unavailable",
                        "message": WREN_UNAVAILABLE_MSG, "source": "openai",
                        "request_id": rid},
                headers={"Retry-After": "60"})
        raise HTTPException(
            status_code=last_status,
            detail={"error": last_body_text, "source": "openai", "request_id": rid})

    text, usage_obj, n_search = _parse_search_output(data)
    # This line is the answer to "where did my tokens go?": real input/output
    # token counts for the whole search request, and how many searches ran.
    log.info(f"[{rid}] /chat(search): usage={usage_obj} searches={n_search} "
             f"status={data.get('status')} reply_chars={len(text)}")
    if not text:
        log.warning(f"[{rid}] /chat(search): empty reply, status={data.get('status')} "
                    f"incomplete={data.get('incomplete_details')} error={data.get('error')}")
        text = "Sorry, I couldn't finish that search. Please try again."

    tap = usage.UsageTap(request)

    async def _stream():
        chunk_count = 0
        try:
            for chunk in _search_sse_chunks(text, usage_obj, OPENAI_SEARCH_RESP_MODEL, rid):
                chunk_count += 1
                tap.feed(chunk)
                yield chunk
        finally:
            if chunk_count:
                asyncio.create_task(
                    usage.charge(user_key, pool_req, is_prem, tap.total()))

    return StreamingResponse(
        _stream(), status_code=200, media_type="text/event-stream",
        headers={"X-Request-ID": rid, **_usage_headers(snap)})


# ── Upload safety: the server only accepts real PHOTOS ───────────────────
# The only way a user can send a file in is a photo inside a /chat message
# (gallery upload or camera) and a voice clip to /transcribe. Nothing the app
# says about a file's type is trusted: the bytes are decoded and checked
# against the real file signature, so a script / PDF / SVG / zip renamed to
# .jpg is refused. Nothing is stored or executed here - files are forwarded
# to the AI provider as data and forgotten.
#   UPLOAD_IMAGE_MAX_BYTES           biggest photo accepted (default 6 MB)
#   UPLOAD_IMAGES_MAX_PER_REQUEST    photos per chat request (default 4)
#   UPLOAD_AUDIO_MAX_BYTES           biggest voice clip (default 10 MB)
import base64 as _b64
import io as _io
import re as _re_up

_UPLOAD_IMAGE_MAX_BYTES = _cap_env("UPLOAD_IMAGE_MAX_BYTES", 6 * 1024 * 1024) or 6 * 1024 * 1024
_UPLOAD_IMAGES_MAX_PER_REQUEST = _cap_env("UPLOAD_IMAGES_MAX_PER_REQUEST", 4) or 4
_UPLOAD_AUDIO_MAX_BYTES = _cap_env("UPLOAD_AUDIO_MAX_BYTES", 10 * 1024 * 1024) or 10 * 1024 * 1024
_SAFE_IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp", "image/gif")   # no SVG, no HEIC, no PDF


def _image_magic_ok(raw: bytes, mime: str) -> bool:
    if mime == "image/jpeg":
        return raw[:3] == b"\xff\xd8\xff"
    if mime == "image/png":
        return raw[:8] == b"\x89PNG\r\n\x1a\n"
    if mime == "image/gif":
        return raw[:6] in (b"GIF87a", b"GIF89a")
    if mime == "image/webp":
        return raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    return False


def _audio_magic_ok(raw: bytes) -> bool:
    return (raw[4:8] == b"ftyp"                      # m4a / mp4 / 3gp (what the app records)
            or raw[:4] == b"RIFF"                    # wav
            or raw[:4] == b"OggS" or raw[:4] == b"fLaC"
            or raw[:3] == b"ID3" or raw[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf1")
            or raw[:4] == b"\x1aE\xdf\xa3")          # webm


def _upload_rejected(rid: str, status: int, why: str) -> HTTPException:
    log.warning(f"[{rid}] upload rejected: {why}")
    return HTTPException(status_code=status,
                         detail={"error": "invalid_upload", "message": "Only photos can be uploaded.",
                                 "request_id": rid})


def _validate_chat_uploads(messages, rid: str) -> int:
    """Every attachment in a /chat body must be a genuine jpeg/png/webp/gif sent
    inline as base64. Remote URLs, other part types (files, audio...) and
    anything whose bytes do not match its claimed type are refused.
    Returns how many images were checked."""
    n = 0
    for m in (messages or []):
        c = m.get("content") if isinstance(m, dict) else None
        if not isinstance(c, list):
            continue
        for part in c:
            ptype = part.get("type") if isinstance(part, dict) else None
            if ptype == "text":
                continue
            if ptype != "image_url":
                raise _upload_rejected(rid, 415, f"part type {str(ptype)[:30]!r} not allowed")
            iu = part.get("image_url")
            url = iu.get("url") if isinstance(iu, dict) else iu
            if not isinstance(url, str) or not url.startswith("data:image/"):
                raise _upload_rejected(rid, 415, "image is not an inline data: image")
            head, sep, b64 = url.partition(";base64,")
            mime = head[5:].lower()
            if not sep or mime not in _SAFE_IMAGE_TYPES:
                raise _upload_rejected(rid, 415, f"image type {mime[:30]!r} not allowed")
            n += 1
            if n > _UPLOAD_IMAGES_MAX_PER_REQUEST:
                raise _upload_rejected(rid, 413, "too many images in one request")
            if len(b64) * 3 // 4 > _UPLOAD_IMAGE_MAX_BYTES + 4:
                raise _upload_rejected(rid, 413, "image too large")
            try:
                raw = _b64.b64decode(b64, validate=True)
            except Exception:
                raise _upload_rejected(rid, 400, "image is not valid base64")
            if len(raw) > _UPLOAD_IMAGE_MAX_BYTES or not _image_magic_ok(raw, mime):
                raise _upload_rejected(rid, 415, "image bytes do not match a real photo")
            try:                                        # extra check when Pillow is installed
                from PIL import Image as _PILImg
                with _PILImg.open(_io.BytesIO(raw)) as _im:
                    if (_im.format or "").upper() not in ("JPEG", "PNG", "WEBP", "GIF"):
                        raise ValueError("format")
                    _im.verify()
            except ImportError:
                pass
            except Exception:
                raise _upload_rejected(rid, 415, "image could not be decoded")
    return n


@app.post("/chat")
async def chat(
    request: dict,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
    x_user_email: str = Header(default=""),
    x_device_id: str = Header(default=""),
    x_usage_pool: str = Header(default="chat"),
):
    """Forwards the app's chat-completion body to OpenAI (GPT-6 Luna),
    attaching the real OpenAI key server-side.

    IMPORTANT: the app (AI.py) always sends {"stream": True} and reads
    the response with rsp.iter_lines(), parsing Server-Sent-Events
    ('data: {...}' lines ending in 'data: [DONE]') as they arrive.
    This route MUST therefore open a real streaming connection to
    OpenAI and forward each chunk to the client as it arrives —
    buffering the whole reply into resp.content and wrapping it as a
    single chunk produces a byte blob the client's SSE parser never
    recognizes as valid, the loop exits with no [DONE], and the app
    treats that as a dead backend and falls back to Offline Intelligence
    / a "No internet connection" message even though nothing was
    actually wrong with connectivity.

    WEB SEARCH: when the app's Web Search switch is on it adds
    {"web_search": true} to the body. That flag is removed here (OpenAI
    would reject an unknown field). With a Serper key set, the top Google
    results from Serper (web_search.py) are added to the conversation as a
    system message and the NORMAL model answers through the normal streaming
    path below. Without it, the request goes to OpenAI's hosted web search
    instead. Either way the response is still a Chat Completions SSE stream,
    so the app and the usage meter work unchanged.
    """
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    if not len(openai_pool):
        log.error(f"[{rid}] /chat: server has no OpenAI API keys configured")
        raise HTTPException(status_code=500,
                             detail={"error": "server missing OpenAI API keys", "request_id": rid})

    # Photos only, and only real ones (see _validate_chat_uploads).
    _validate_chat_uploads(request.get("messages"), rid)

    # Must come off BEFORE the body is copied below: it is an app-side flag,
    # not an OpenAI parameter.
    want_search = bool(request.pop("web_search", False))
    if want_search:
        # Daily search limit (see search_limits.py). Over it, the message is
        # still answered, just without searching.
        _key, _, _prem = await _usage_identity(x_user_email, x_auth_token, x_device_id, rid)
        if _prem and not _premium_cap_take(_key, "search"):
            raise _premium_cap_error(rid, "search", _key)
        if not await search_limits.take(_key, _prem):
            want_search = False
            log.info(f"[{rid}] /chat: daily web search limit reached (premium={_prem})")
            request["messages"] = [{
                "role": "system",
                "content": ("The user has reached today's web search limit, so no "
                            "search was run. Say so briefly, then answer from what "
                            "you know, noting it may be out of date."),
            }] + list(request.get("messages") or [])

    is_streaming_req = bool(request.get("stream"))
    app_model = request.get("model", "?")

    # The app may still send an old Groq model name and Groq-style settings.
    # Always use the model chosen on the server, and translate the request
    # into what OpenAI's GPT-6 models accept (they return HTTP 400 otherwise).
    upstream_body = dict(request)
    upstream_body["model"] = OPENAI_MODEL
    for _k in ("reasoning_format", "search_settings", "compound_custom", "service_tier"):
        upstream_body.pop(_k, None)          # Groq-only settings
    # GPT-6 rejects max_tokens and wants max_completion_tokens instead.
    _mt = upstream_body.pop("max_tokens", None)
    if _mt is None:
        _mt = upstream_body.get("max_completion_tokens")
    upstream_body["reasoning_effort"] = OPENAI_REASONING_EFFORT
    if OPENAI_REASONING_EFFORT != "none":
        # While the model is reasoning, OpenAI only accepts the default
        # temperature / top_p, so the app's values are dropped.
        upstream_body.pop("temperature", None)
        upstream_body.pop("top_p", None)
    try:
        _mt = int(_mt) if _mt is not None else None
    except (TypeError, ValueError):
        _mt = None
    if _mt is not None:
        # Hidden reasoning tokens come out of the same budget as the visible
        # answer, so leave extra room or replies can come back empty.
        upstream_body["max_completion_tokens"] = _mt + (
            0 if OPENAI_REASONING_EFFORT == "none" else OPENAI_REASONING_HEADROOM)

    if want_search and not web_search.enabled() and OPENAI_SEARCH_API != "responses":
        # Search model: it always searches before answering, and it takes
        # neither reasoning nor sampling settings. `search_context_size`
        # ("low" / "medium" / "high") trades answer detail for cost.
        upstream_body["model"] = OPENAI_SEARCH_MODEL
        upstream_body["web_search_options"] = {"search_context_size": "low"}
        for _k in ("reasoning_effort", "temperature", "top_p"):
            upstream_body.pop(_k, None)
        if _mt is not None:
            # No hidden reasoning here, so no headroom is needed.
            upstream_body["max_completion_tokens"] = _mt

    if is_streaming_req:
        so = dict(upstream_body.get("stream_options") or {})
        so.setdefault("include_usage", True)
        upstream_body["stream_options"] = so
    log.info(f"[{rid}] /chat: app asked for model={app_model}, using {upstream_body['model']} "
             f"effort={upstream_body.get('reasoning_effort', '-')} "
             f"search={want_search} stream={is_streaming_req}")

    # ── Server-side allowance gate (real numbers, never trusts the app) ──
    user_key, _email, is_prem = await _usage_identity(x_user_email, x_auth_token, x_device_id, rid)
    pool_req = "study" if (x_usage_pool or "").strip().lower() == "study" else "chat"
    if is_prem:
        # Hidden premium ceilings: every message counts (web-search ones too),
        # and every photo (gallery upload or camera) counts on its own.
        if not _premium_cap_take(user_key, "chat"):
            raise _premium_cap_error(rid, "chat", user_key)
        _n_imgs = _count_images_in_messages(request.get("messages"))
        if _n_imgs and not _premium_cap_take(user_key, "image_in", _n_imgs):
            _premium_cap_refund(user_key, "chat")
            raise _premium_cap_error(rid, "image_in", user_key)
    snap = await usage.snapshot(user_key, pool_req, is_prem)
    if snap.get("exhausted"):
        log.info(f"[{rid}] /chat: {user_key} pool={snap['pool']} exhausted "
                 f"(real {snap['_real_used']}/{snap['_real_limit']})")
        raise HTTPException(
            status_code=402,
            detail={"error": "usage_limit_reached", "pool": snap["pool"],
                    "reset_in": snap["reset_in"], "request_id": rid},
            headers=_usage_headers(snap),
        )

    # Which real model this request runs on. The app sends a model ID (e.g.
    # "sonora_lite"); models_registry maps it to the model named in models.json
    # ("default" = OPENAI_MODEL) and holds free users to the free ones, so a
    # modified app can't unlock a paid model. Skipped for the old "search
    # model" shortcut further up, which picked its own model.
    if not (want_search and not web_search.enabled() and OPENAI_SEARCH_API != "responses"):
        _model_id, _provider_model = models_registry.resolve(app_model, is_prem, OPENAI_MODEL)
        upstream_body["model"] = _provider_model
        log.info(f"[{rid}] /chat: model id={_model_id!r} -> {_provider_model}")

    # Web search via Serper (see web_search.py): fetch a few Google results
    # and give them to the normal chat model as context. If Serper is down or
    # out of credits the question is answered normally, WITHOUT web results
    # (it never falls back to the expensive OpenAI search path by itself).
    serper_on = want_search and web_search.enabled()
    if serper_on:
        _found = await web_search.search(
            web_search.build_query(request.get("messages") or []), rid)
        upstream_body["messages"] = web_search.inject(
            upstream_body.get("messages") or [], _found)

    # Web search: Responses API path (see _search_via_responses).
    # Only used when Serper is not configured.
    if want_search and not serper_on and OPENAI_SEARCH_API == "responses":
        return await _search_via_responses(
            request.get("messages") or [], _mt, request,
            user_key, pool_req, is_prem, snap, rid)


    # Try every key in the pool before giving up. A key that's rate
    # limited or rejected gets cooled down and we instantly move to the
    # next one — the caller never sees the individual key failures,
    # only the final success or (if every key is down) the final error.
    attempts = len(openai_pool)
    last_status = 502
    last_body_text = "all OpenAI API keys exhausted"

    for attempt in range(1, attempts + 1):
        key = await openai_pool.current()
        client = httpx.AsyncClient(timeout=httpx.Timeout(30, read=90))
        try:
            upstream_req = client.build_request(
                "POST", OPENAI_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                json=upstream_body,
            )
            upstream = await client.send(upstream_req, stream=True)
        except httpx.RequestError as e:
            await client.aclose()
            log.error(f"[{rid}] /chat: key #{attempt}/{attempts} network error: {e!r}")
            last_status, last_body_text = 502, f"upstream request failed: {e}"
            await openai_pool.advance()
            continue

        # 429 = rate limited, 401/403 = bad key, 402 = out of OpenAI credits.
        if upstream.status_code in (429, 401, 402, 403):
            body = await upstream.aread()
            await upstream.aclose()
            await client.aclose()
            body_text = body.decode("utf-8", errors="replace")[:1000]
            cooldown = GroqKeyPool.DEFAULT_COOLDOWN_SECS
            if upstream.status_code == 429:
                retry_after = upstream.headers.get("retry-after")
                if retry_after and retry_after.strip().isdigit():
                    cooldown = float(retry_after)
            elif upstream.status_code == 402:
                # Out of credit: check billing at platform.openai.com.
                cooldown = 300.0
            else:
                cooldown = GroqKeyPool.AUTH_FAILURE_COOLDOWN_SECS
            log.warning(
                f"[{rid}] /chat: key #{attempt}/{attempts} hit HTTP "
                f"{upstream.status_code} — cooling it down {cooldown:.0f}s and "
                f"rotating to next key: {body_text}"
            )
            last_status, last_body_text = upstream.status_code, body_text
            await openai_pool.advance(bad_key=key, cooldown_secs=cooldown)
            continue

        if upstream.status_code != 200:
            # Not a key/limit issue (bad model name, invalid param,
            # etc.) — another key won't fix this, so fail immediately
            # instead of burning through the whole pool.
            body = await upstream.aread()
            await upstream.aclose()
            await client.aclose()
            body_text = body.decode("utf-8", errors="replace")[:1000]
            log.error(
                f"[{rid}] /chat: OpenAI returned HTTP {upstream.status_code}: {body_text}"
            )
            raise HTTPException(
                status_code=upstream.status_code,
                detail={"error": body_text, "source": "openai", "request_id": rid},
            )

        # Success on this key.
        if attempt > 1:
            log.info(f"[{rid}] /chat: succeeded on key #{attempt}/{attempts} after failover")

        tap = usage.UsageTap(request)

        async def _stream(client=client, upstream=upstream, tap=tap):
            chunk_count = 0
            byte_count = 0
            try:
                async for chunk in upstream.aiter_bytes():
                    chunk_count += 1
                    byte_count += len(chunk)
                    tap.feed(chunk)
                    yield chunk
            except Exception as e:
                # A failure mid-stream (provider connection dropped, read
                # timeout, etc.) after the 200 status and headers have
                # already been sent to the client — we can no longer
                # change the HTTP status or switch keys at this point,
                # so log it loudly server-side; the client sees this as
                # a stream that ended without a [DONE] sentinel (AI.py
                # already detects and logs that case itself as
                # 'Chat/stream').
                log.error(
                    f"[{rid}] /chat: stream broke after {chunk_count} chunks "
                    f"({byte_count} bytes): {type(e).__name__}: {e}"
                )
            finally:
                log.info(f"[{rid}] /chat: stream finished — {chunk_count} chunks, {byte_count} bytes")
                # Charge the REAL tokens the provider reported (or a
                # conservative estimate). Done as its own task so it still
                # lands if the phone disconnects mid-reply.
                if chunk_count:
                    asyncio.create_task(
                        usage.charge(user_key, pool_req, is_prem, tap.total()))
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(
            _stream(),
            status_code=200,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
            headers={"X-Request-ID": rid, **_usage_headers(snap)},
        )

    # Every key in the pool failed.
    log.error(f"[{rid}] /chat: exhausted all {attempts} OpenAI keys — last error: {last_body_text}")
    # 402 is remapped to 429 on purpose: the app reads 402 as "daily usage
    # limit reached", which is not what an empty OpenAI balance means.
    if last_status in (429, 401, 402, 403):
        # Rate limited / out of credits / bad key on every key: show a friendly
        # message instead of the raw provider error.
        # The real reason (e.g. HTTP 402 = no credits, 401 = bad key) is put in
        # the reply body so it shows in the app's Developer Options error log.
        # Students only see the friendly message. Underscores and "too large"
        # are altered because the app scans the body for those exact words and
        # would show the wrong message.
        dbg = (last_body_text or "")[:250].replace("_", " ")
        dbg = dbg.replace("too large", "too-large").replace("Too large", "Too-large")
        raise HTTPException(
            status_code=429,
            detail={"upstream_status": last_status, "keys_tried": attempts,
                    "upstream_error": dbg,
                    "error": "wren_unavailable", "message": WREN_UNAVAILABLE_MSG,
                    "source": "openai", "request_id": rid},
            headers={"Retry-After": "60"},
        )
    raise HTTPException(
        status_code=last_status,
        detail={"error": last_body_text, "source": "openai", "request_id": rid},
    )


@app.post("/transcribe")
async def transcribe(
    req: Request,
    file: UploadFile = File(...),
    model: str = Form("whisper-large-v3-turbo"),
    response_format: str = Form("text"),
    x_app_secret: str = Header(default=""),
):
    """Forwards the recorded audio clip to Groq's Whisper endpoint,
    attaching the real Groq key server-side. Returns plain text, since
    the app reads resp.text.strip() directly."""
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    if not len(groq_pool):
        log.error(f"[{rid}] /transcribe: server has no Groq API keys configured")
        raise HTTPException(status_code=500,
                             detail={"error": "server missing Groq API keys", "request_id": rid})

    audio_bytes = await file.read(_UPLOAD_AUDIO_MAX_BYTES + 1)
    if len(audio_bytes) > _UPLOAD_AUDIO_MAX_BYTES:
        raise HTTPException(status_code=413,
                            detail={"error": "audio_too_large", "request_id": rid})
    if len(audio_bytes) < 64 or not _audio_magic_ok(audio_bytes):
        log.warning(f"[{rid}] /transcribe: rejected, bytes are not an audio clip")
        raise HTTPException(status_code=415,
                            detail={"error": "invalid_upload", "request_id": rid})
    # The caller may not pick the model (cost) or a odd output format.
    if model not in ("whisper-large-v3-turbo", "whisper-large-v3"):
        model = "whisper-large-v3-turbo"
    if response_format not in ("text", "json"):
        response_format = "text"
    log.info(f"[{rid}] /transcribe: {len(audio_bytes)} bytes, model={model}")

    attempts = len(groq_pool)
    last_status = 502
    last_body_text = "all Groq API keys exhausted"

    for attempt in range(1, attempts + 1):
        key = await groq_pool.current()
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(
                    GROQ_TRANSCRIBE_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    files={"file": ("clip.m4a", audio_bytes, "audio/m4a")},
                    data={"model": model, "response_format": response_format},
                )
        except httpx.RequestError as e:
            log.error(f"[{rid}] /transcribe: key #{attempt}/{attempts} network error: {e!r}")
            last_status, last_body_text = 502, f"upstream request failed: {e}"
            await groq_pool.advance()
            continue

        if resp.status_code == 429 or resp.status_code in (401, 403):
            body_text = resp.text[:500]
            cooldown = GroqKeyPool.DEFAULT_COOLDOWN_SECS
            if resp.status_code == 429:
                retry_after = resp.headers.get("retry-after")
                if retry_after and retry_after.strip().isdigit():
                    cooldown = float(retry_after)
            else:
                cooldown = GroqKeyPool.AUTH_FAILURE_COOLDOWN_SECS
            log.warning(
                f"[{rid}] /transcribe: key #{attempt}/{attempts} hit HTTP "
                f"{resp.status_code} — cooling it down {cooldown:.0f}s and "
                f"rotating to next key: {body_text}"
            )
            last_status, last_body_text = resp.status_code, body_text
            await groq_pool.advance(bad_key=key, cooldown_secs=cooldown)
            continue

        if resp.status_code != 200:
            body_text = resp.text[:500]
            log.error(f"[{rid}] /transcribe: Groq returned HTTP {resp.status_code}: {body_text}")
            raise HTTPException(
                status_code=resp.status_code,
                detail={"error": body_text, "source": "groq", "request_id": rid},
            )

        if attempt > 1:
            log.info(f"[{rid}] /transcribe: succeeded on key #{attempt}/{attempts} after failover")
        return PlainTextResponse(resp.text)

    log.error(f"[{rid}] /transcribe: exhausted all {attempts} Groq keys — last error: {last_body_text}")
    raise HTTPException(
        status_code=last_status if last_status not in (429, 401, 403) else 429,
        detail={"error": last_body_text, "source": "groq", "request_id": rid},
    )



# ═══════════════════════════════════════════════════════════════════════
#  POST /image — safe image generation (Pollinations, gen.pollinations.ai)
# ═══════════════════════════════════════════════════════════════════════
# The app no longer talks to Pollinations directly. It sends the prompt
# here, and this route:
#   1. checks the app secret,
#   2. refuses sexual / graphic prompts with a keyword filter (same rules
#      as the app's, but this copy can't be bypassed by editing the APK),
#   3. rate-limits per user so nobody can burn your Pollinations credits,
#   4. asks a Groq safety model (Llama Guard) to review the prompt,
#   5. generates the image with the Pollinations key kept server-side and
#      Pollinations' own safety filter switched on, and
#   6. streams the image bytes back.
#
# Render environment variables:
#   POLLINATIONS_API_KEY   (required)  secret key from enter.pollinations.ai
#   POLLINATIONS_SAFE      (optional)  value for the `safe` parameter. Default
#                          "nsfw". Pollinations documents `safe` as a
#                          comma-separated list of: privacy, secrets, sexual,
#                          violence, shield, true, nsfw.
#   POLLINATIONS_IMAGE_MODEL (optional) default "black-forest-labs/flux.1-schnell"
#                          (FLUX Schnell: cheap and fast). Needs to be a model
#                          your key is allowed to use.
#   IMAGE_GUARD_ENABLED    (optional)  "0" turns the Llama Guard check off
#   IMAGE_GUARD_MODEL      (optional)  default "meta-llama/llama-guard-4-12b"
#   IMAGE_RATE_MAX / IMAGE_RATE_WINDOW_SECS (optional) default 12 per 600s

POLLINATIONS_IMAGE_URL = "https://gen.pollinations.ai/image/"
POLLINATIONS_API_KEY = os.environ.get("POLLINATIONS_API_KEY", "").strip()
POLLINATIONS_SAFE = os.environ.get("POLLINATIONS_SAFE", "nsfw").strip() or "nsfw"
POLLINATIONS_IMAGE_MODEL = (os.environ.get("POLLINATIONS_IMAGE_MODEL",
                                           "black-forest-labs/flux.1-schnell").strip()
                            or "black-forest-labs/flux.1-schnell")
IMAGE_GUARD_ENABLED = os.environ.get("IMAGE_GUARD_ENABLED", "1").strip() != "0"
IMAGE_GUARD_MODEL = (os.environ.get("IMAGE_GUARD_MODEL", "meta-llama/llama-guard-4-12b").strip()
                     or "meta-llama/llama-guard-4-12b")
IMAGE_MAX_PROMPT_CHARS = 500


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


IMAGE_RATE_MAX = _env_int("IMAGE_RATE_MAX", 12)
IMAGE_RATE_WINDOW_SECS = _env_int("IMAGE_RATE_WINDOW_SECS", 600)

# The Pollinations key is sent in an Authorization header (never in the URL),
# and httpx's request logging is kept quiet as a second safeguard.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

log.info(f"[startup] /image: pollinations key {'set' if POLLINATIONS_API_KEY else 'MISSING'}, "
         f"safe={POLLINATIONS_SAFE!r}, guard={'on' if IMAGE_GUARD_ENABLED else 'off'} ({IMAGE_GUARD_MODEL})")

import re
import unicodedata
import urllib.parse as _urlparse

_IMG_BLOCK_ALWAYS = re.compile(
    r"\b(?:porn\w*|nsfw|xxx|hentai|erotic\w*|nude[sd]?|nudity|naked|"
    r"topless|bottomless|undress\w*|strip(?:ping|per|tease)?|lingerie|"
    r"sexy|sexual\w*|sex\s*(?:scene|act|position|toy)s?|having\s+sex|"
    r"intercourse|orgasm\w*|masturbat\w*|fetish\w*|bdsm|"
    r"onlyfans|lewd|smut|explicit|boudoir|"
    r"loli\w*|shota|underage|child\s*(?:porn|abuse)|"
    r"gore|gory|bloodbath|dismember\w*|decapitat\w*|behead\w*|"
    r"mutilat\w*|disembowel\w*|eviscerat\w*|torture[sd]?|torturing|"
    r"snuff|massacre|slaughter(?:ed|ing)?\s+(?:people|humans?|children|kids)|"
    r"rape[sd]?|raping|molest\w*|self[\s-]*harm|"
    r"suicide|hanging\s+(?:himself|herself|themself|body)|"
    r"slit(?:ting)?\s+(?:my|his|her|their)?\s*wrists?|"
    r"(?:dead|mangled|bloody|burnt|burned)\s+(?:bod(?:y|ies)|corpses?|babies|baby|children|child)|"
    r"graphic\s+(?:violence|injur\w*|death)|bleeding\s+out|"
    r"dead|deceased|death|corpses?|lifeless|graveyards?|cemeter(?:y|ies)|"
    r"graves?|gravestones?|tombstones?|coffins?|morgue|murder\w*)\b")
_IMG_BLOCK_ANATOMY = re.compile(
    r"\b(?:penis|vagina|vulva|genitals?|genitalia|breasts?|boobs?|"
    r"nipples?|butt|buttocks|anus|testicles?|scrotum|clitoris|pussy|"
    r"cock|dick|ass)\b")
_IMG_EDU_CONTEXT = re.compile(
    r"\b(?:anatomy|anatomical|diagram|labell?ed|labelling|cross[\s-]*section|"
    r"histolog\w*|physiolog\w*|biolog\w*|medical|textbook|pharmac\w*|"
    r"reproductive\s+system|urinary\s+system|mammary|cancer|"
    r"examination|lactation|breastfeeding|tissue|cell|organ)\b")
_IMG_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a",
                           "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})


def _image_prompt_blocked(msg: str) -> bool:
    """True if an image request is sexual / graphic. Normalises common
    evasions (leetspeak, spaced-out letters, stretched letters) first."""
    try:
        t = (msg or "").lower()
        t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
        t = t.translate(_IMG_LEET)
        t = re.sub(r"\b(?:[a-z][\s._\-*]){2,}[a-z]\b",
                   lambda m: re.sub(r"[\s._\-*]", "", m.group(0)), t)
        t = re.sub(r"([a-z])\1{2,}", r"\1", t)
        if _IMG_BLOCK_ALWAYS.search(t):
            return True
        if _IMG_BLOCK_ANATOMY.search(t) and not _IMG_EDU_CONTEXT.search(t):
            return True
    except Exception:
        pass
    return False


_IMG_RATE: dict = {}   # user_key -> list of recent request timestamps


def _image_rate_check(user_key: str):
    """Returns 0 if allowed (and records the request), else seconds to wait."""
    now = time.time()
    hits = [t for t in _IMG_RATE.get(user_key, []) if now - t < IMAGE_RATE_WINDOW_SECS]
    if len(hits) >= IMAGE_RATE_MAX:
        _IMG_RATE[user_key] = hits
        return max(1, int(IMAGE_RATE_WINDOW_SECS - (now - hits[0])))
    hits.append(now)
    _IMG_RATE[user_key] = hits
    if len(_IMG_RATE) > 5000:          # keep memory bounded
        for k in [k for k, v in _IMG_RATE.items() if not v or now - v[-1] > IMAGE_RATE_WINDOW_SECS]:
            _IMG_RATE.pop(k, None)
    return 0


async def _image_guard_unsafe(prompt: str, rid: str) -> bool:
    """Second opinion from a Groq safety model. Returns True only on a clear
    'unsafe' verdict. If the model is unavailable or errors, this returns
    False (the keyword filter above has already run, and Pollinations
    applies its own filter) and the problem is logged."""
    if not IMAGE_GUARD_ENABLED or not len(groq_pool):
        return False
    try:
        key = await groq_pool.current()
        async with httpx.AsyncClient(timeout=8) as client:
            resp = await client.post(
                GROQ_CHAT_URL,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": IMAGE_GUARD_MODEL,
                      "messages": [{"role": "user",
                                    "content": f"Image generation request: {prompt}"}],
                      "max_tokens": 20, "temperature": 0},
            )
        if resp.status_code != 200:
            log.warning(f"[{rid}] /image: guard model HTTP {resp.status_code}: {resp.text[:200]}")
            return False
        verdict = (resp.json()["choices"][0]["message"]["content"] or "").strip().lower()
        return verdict.startswith("unsafe")
    except Exception as e:
        log.warning(f"[{rid}] /image: guard check failed ({e!r}); continuing without it")
        return False


class ImageRequest(BaseModel):
    prompt: str


def _policy_error(rid: str) -> HTTPException:
    # 451, not 422: FastAPI already uses 422 for malformed request bodies.
    return HTTPException(status_code=451,
                         detail={"error": "content_policy", "request_id": rid})


@app.post("/image")
async def image(
    body: ImageRequest,
    req: Request,
    x_app_secret: str = Header(default=""),
    x_auth_token: str = Header(default=""),
    x_user_email: str = Header(default=""),
    x_device_id: str = Header(default=""),
):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)

    prompt = (body.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail={"error": "empty_prompt", "request_id": rid})
    if len(prompt) > IMAGE_MAX_PROMPT_CHARS:
        raise HTTPException(status_code=400, detail={"error": "prompt_too_long", "request_id": rid})

    # 1. Keyword filter (free, instant).
    if _image_prompt_blocked(prompt):
        log.info(f"[{rid}] /image: refused by keyword filter (len={len(prompt)})")
        raise _policy_error(rid)

    if not POLLINATIONS_API_KEY:
        log.error(f"[{rid}] /image: POLLINATIONS_API_KEY is not set")
        raise HTTPException(status_code=503,
                            detail={"error": "image_service_not_configured", "request_id": rid})

    # 2. Per-user rate limit (protects your Pollinations credits).
    user_key, _email, _is_prem = await _usage_identity(x_user_email, x_auth_token, x_device_id, rid)
    if _is_prem and not _premium_cap_take(user_key, "image_gen"):
        log.warning(f"[{rid}] premium ceiling hit: {user_key} kind=image_gen "
                    f"(cap {PREMIUM_CAPS.get('image_gen')}/day)")
        raise HTTPException(status_code=429,
                            detail={"error": "image_busy", "message": PREMIUM_CAP_MSG,
                                    "request_id": rid})
    wait = _image_rate_check(user_key)
    if wait:
        log.info(f"[{rid}] /image: {user_key} rate limited, retry in {wait}s")
        raise HTTPException(status_code=429,
                            detail={"error": "image_rate_limited", "retry_after": wait,
                                    "request_id": rid},
                            headers={"Retry-After": str(wait)})

    # 3. Llama Guard second opinion.
    if await _image_guard_unsafe(prompt, rid):
        log.info(f"[{rid}] /image: refused by guard model (len={len(prompt)})")
        raise _policy_error(rid)

    # 4. Generate with Pollinations (safety filter on).
    # A short, neutral suffix nudges the model toward school-appropriate output
    # without forcing every picture into a textbook-diagram style.
    gen_prompt = prompt + ". Safe for school, family-friendly, fully clothed if people are shown."
    url = POLLINATIONS_IMAGE_URL + _urlparse.quote(gen_prompt, safe="")
    params = {"model": POLLINATIONS_IMAGE_MODEL, "width": 512, "height": 512,
              "nologo": "true", "safe": POLLINATIONS_SAFE}
    try:
        async with httpx.AsyncClient(timeout=90, follow_redirects=True) as client:
            resp = await client.get(
                url, params=params,
                headers={"Authorization": f"Bearer {POLLINATIONS_API_KEY}"})
    except httpx.RequestError as e:
        log.error(f"[{rid}] /image: Pollinations unreachable: {type(e).__name__}")
        raise HTTPException(status_code=502,
                            detail={"error": "image_upstream_unreachable", "request_id": rid})

    ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
    if (resp.status_code == 200 and ctype in _SAFE_IMAGE_TYPES and len(resp.content) > 1000
            and _image_magic_ok(resp.content[:16], ctype)):
        return Response(content=resp.content, media_type=ctype,
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    body_text = (resp.text or "")[:300] if not ctype.startswith("image/") else ""
    log.warning(f"[{rid}] /image: Pollinations HTTP {resp.status_code} ctype={ctype!r} "
                f"body={body_text!r}")
    low = body_text.lower()
    if resp.status_code in (400, 403, 422) and any(
            w in low for w in ("safe", "safety", "policy", "moderat", "nsfw", "content")):
        raise _policy_error(rid)
    if resp.status_code == 402:
        # Out of Pollen credits / key budget used up. Users just see "busy";
        # this line is for you: top up at enter.pollinations.ai.
        log.error(f"[{rid}] /image: Pollinations returned 402 - the API key is out of "
                  f"credits or over budget. Top up at enter.pollinations.ai")
        raise HTTPException(status_code=429,
                            detail={"error": "image_busy", "request_id": rid})
    if resp.status_code == 429:
        raise HTTPException(status_code=429,
                            detail={"error": "image_busy", "request_id": rid})
    # 401/402/other: key or credits problem on our side. Never leak details.
    raise HTTPException(status_code=502,
                        detail={"error": "image_service_unavailable", "request_id": rid})


@app.get("/model/{key}")
async def download_model(key: str, req: Request, x_app_secret: str = Header(default="")):
    """Streams an offline model file from Hugging Face, attaching the
    real HF token server-side. Streamed rather than buffered in memory
    since these files run several hundred MB."""
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    meta = OFFLINE_MODELS.get(key)
    if not meta:
        log.warning(f"[{rid}] /model/{key}: unknown model key")
        raise HTTPException(status_code=404,
                             detail={"error": "unknown model key", "request_id": rid})
    if not HF_ACCESS_TOKEN:
        log.error(f"[{rid}] /model/{key}: server missing HF_ACCESS_TOKEN")
        raise HTTPException(status_code=500,
                             detail={"error": "server missing HF_ACCESS_TOKEN", "request_id": rid})

    # follow_redirects is essential: huggingface.co/.../resolve/main/<file> answers
    # with a 302 to a CDN host. httpx does NOT follow redirects by default, so
    # without this the 302 was treated as an error and passed to the app as
    # "Server returned status 302". httpx drops the Authorization header on
    # the cross-host hop, so the HF token is never sent to the CDN.
    client = httpx.AsyncClient(timeout=httpx.Timeout(30, read=120),
                               follow_redirects=True)
    try:
        upstream_req = client.build_request(
            "GET", meta["url"],
            headers={"Authorization": f"Bearer {HF_ACCESS_TOKEN}"},
        )
        upstream = await client.send(upstream_req, stream=True)
    except httpx.RequestError as e:
        await client.aclose()
        log.error(f"[{rid}] /model/{key}: upstream (HF) request failed: {e!r}")
        raise HTTPException(
            status_code=502,
            detail={"error": f"upstream request failed: {e}",
                    "source": "huggingface", "request_id": rid},
        )

    if upstream.status_code in (401, 403):
        await upstream.aclose()
        await client.aclose()
        log.error(f"[{rid}] /model/{key}: Hugging Face auth failed ({upstream.status_code})")
        raise HTTPException(
            status_code=upstream.status_code,
            detail={"error": "Hugging Face auth failed", "source": "huggingface", "request_id": rid},
        )
    if upstream.status_code != 200:
        await upstream.aclose()
        await client.aclose()
        log.error(f"[{rid}] /model/{key}: HF returned HTTP {upstream.status_code}")
        raise HTTPException(
            status_code=upstream.status_code,
            detail={"error": "upstream error", "source": "huggingface", "request_id": rid},
        )

    async def _stream():
        byte_count = 0
        try:
            async for chunk in upstream.aiter_bytes():
                byte_count += len(chunk)
                yield chunk
        except Exception as e:
            log.error(f"[{rid}] /model/{key}: stream broke after {byte_count} bytes: {e!r}")
        finally:
            log.info(f"[{rid}] /model/{key}: stream finished — {byte_count} bytes")
            await upstream.aclose()
            await client.aclose()

    headers = {"X-Request-ID": rid}
    if "content-length" in upstream.headers:
        headers["content-length"] = upstream.headers["content-length"]

    return StreamingResponse(_stream(), status_code=200, headers=headers,
                              media_type="application/octet-stream")


# ── Textbook Library ─────────────────────────────────────────────────────
# Backing logic lives in textbooks_api.py (plain module, same split as
# rag_engine.py) — add PDFs under textbooks/<Subject>/<Title>.pdf in
# the repo, no upload endpoint needed. See textbooks_api.py's module
# docstring for the full folder convention and Render persistence notes.
@app.get("/textbooks")
def get_textbooks(req: Request, x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return {"textbooks": textbooks_api.list_textbooks()}


@app.get("/textbooks/{book_id}/page/{page}")
def get_textbook_page(book_id: str, page: int, req: Request,
                       bg: int = 0, sid: str = "",
                       x_app_secret: str = Header(default="")):
    # bg=1: the app's background downloader — only ever returns a page that
    #       is already rendered (404 otherwise), never triggers a render.
    # sid : short random id of the app session, so a student jumping to a far
    #       page cancels only THEIR OWN stale queued requests.
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    try:
        path = textbooks_api.get_page_path(book_id, page, track=(bg == 0),
                                           student=sid[:32])
    except textbooks_api.TextbookNotFound:
        log.warning(f"[{rid}] /textbooks/{book_id}/page/{page}: unknown textbook")
        raise HTTPException(status_code=404,
                             detail={"error": "textbook not found", "request_id": rid})
    except textbooks_api.PageOutOfRange:
        log.warning(f"[{rid}] /textbooks/{book_id}/page/{page}: page out of range")
        raise HTTPException(status_code=404,
                             detail={"error": "page out of range", "request_id": rid})
    except textbooks_api.PageRenderError as e:
        log.error(f"[{rid}] /textbooks/{book_id}/page/{page}: render failed — {e}")
        raise HTTPException(status_code=500,
                             detail={"error": "page render failed",
                                     "request_id": rid,
                                     "detail": str(e)})
    return FileResponse(path, media_type="image/jpeg", headers={"X-Request-ID": rid})


@app.get("/textbooks/{book_id}/ready")
def get_textbook_ready(book_id: str, req: Request,
                        x_app_secret: str = Header(default="")):
    """Page numbers already rendered on the server (cheap folder listing,
    never renders). The app polls this and downloads only those pages."""
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    try:
        return {"pages": textbooks_api.ready_pages(book_id)}
    except textbooks_api.TextbookNotFound:
        log.warning(f"[{rid}] /textbooks/{book_id}/ready: unknown textbook")
        raise HTTPException(status_code=404,
                             detail={"error": "textbook not found", "request_id": rid})


# ── Scholarships ─────────────────────────────────────────────────────────
# Backing logic lives in scholarships.py (plain module, same split as
# textbooks_api.py) — add a .txt file under scholarships/ in the repo, no
# upload endpoint or admin page needed. See scholarships.py's module
# docstring for the file format.
@app.get("/scholarships", response_model=scholarships.ScholarshipListResponse)
def get_scholarships(req: Request, limit: int = 50,
                     x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return scholarships.list_scholarships(limit)


@app.get("/scholarships/{item_id}", response_model=scholarships.ScholarshipItem)
def get_scholarship(item_id: str, req: Request,
                    x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return scholarships.get_scholarship(item_id, rid)


# ── News and Updates ─────────────────────────────────────────────────────
# Same design as scholarships above: backing logic lives in news.py, add a
# .txt file under news/ in the repo (same Title:/Link:/Date: header format).
@app.get("/news", response_model=news.NewsListResponse)
def get_news(req: Request, limit: int = 50,
             x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return news.list_news(limit)


@app.get("/news/{item_id}", response_model=news.NewsItem)
def get_news_item(item_id: str, req: Request,
                  x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return news.get_news_item(item_id, rid)


# ── Past Questions ───────────────────────────────────────────────────────
# Same design as scholarships/news: backing logic lives in past_questions.py,
# data lives in past_questions_data/<subject>_<year>.json in the repo (made
# offline by tools/parse_questions.py). Add a JSON file, push, Render
# redeploys, the paper appears. See past_questions.py's docstring.
@app.get("/past-questions/papers", response_model=past_questions.PapersResponse)
def get_past_question_papers(req: Request, x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return past_questions.list_papers()


@app.get("/past-questions", response_model=past_questions.QuestionsResponse)
def get_past_questions(req: Request, subject: str, year: int,
                       limit: int = 60, offset: int = 0, shuffle: bool = False,
                       x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return past_questions.get_questions(subject, year, limit, offset, shuffle, rid)


@app.get("/past-questions/images/{subject}/{filename}")
def get_past_question_image(subject: str, filename: str, req: Request,
                            x_app_secret: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    path = past_questions.image_path(subject, filename)
    return FileResponse(path, media_type="image/png",
                        headers={"X-Request-ID": rid, "Cache-Control": "public, max-age=86400"})


# ── Flagged past questions ───────────────────────────────────────────────
# The app posts a question here when a student flags it. You read them with
# GET /past-questions/flags (X-Admin-Key: <WREN_ADMIN_KEY>), fix them with a
# past_questions_data/fixes/<subject>_<year>.json file, then DELETE the entry.
# Storage and the "disk is wiped on deploy" note: see past_questions.py.
@app.post("/past-questions/flag")
def flag_past_question(body: past_questions.FlagIn, req: Request,
                       x_app_secret: str = Header(default=""),
                       x_device_id: str = Header(default="")):
    rid = req.state.rid
    _check_app_secret(x_app_secret, rid)
    return past_questions.save_flag(body, x_device_id, rid)


@app.get("/past-questions/flags")
def list_flagged_past_questions(limit: int = 200, x_admin_key: str = Header(default="")):
    if not ADMIN_KEY or x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing admin key")
    return past_questions.list_flags(limit)


@app.delete("/past-questions/flags/{qid}")
def clear_flagged_past_question(qid: str, x_admin_key: str = Header(default="")):
    if not ADMIN_KEY or x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing admin key")
    return past_questions.clear_flags(qid)


# ── Picture search ("show me a picture of ...") ──────────────────────────
# Adds POST /image-search (see image_search.py). Registered at the very END
# of the file on purpose: it needs _check_app_secret, _usage_identity and
# _image_prompt_blocked, and the last one is defined down in the /image
# section above. Calling this near the imports would raise a NameError at
# startup.
image_search.register(app, _check_app_secret, _usage_identity, _image_prompt_blocked)
